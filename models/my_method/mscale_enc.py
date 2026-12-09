import torch
from torch import nn
from einops import rearrange
from models.my_method.Attentions.Transformer_EncDec import Encoder, EncoderLayer
from models.my_method.Attentions.SelfAttention_Family import FullAttention, AttentionLayer
from models.my_method.build_model_util import TS_Segment
from models.my_method.Attentions.intra_scale_dozer import MultiScaleDozerAttention, save_block_mask_figure


class MultiScalePatchEncoder(nn.Module):
    """
    Multi-scale patch encoder with cross-patch full attention (encoder-only).
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_sizes = configs.patch_sizes          # list, e.g. [24, 12, 6]
        self.n_scales    = len(self.patch_sizes)
        self.in_channel  = configs.data_dim
        self.embed_dim   = configs.embed_dim
        self.pred_len    = configs.pred_len
        self.seq_len     = configs.seq_len
        self.local_windows = configs.local_windows
        self.strides = configs.strides

        # All scales share the same transformer dimension.
        # self.d_model = self.embed_dim * self.patch_sizes[0]
        self.d_model = configs.d_model
        d_ff         = configs.d_ff * self.patch_sizes[0]

        self.segments    = nn.ModuleList()   # TS_Segment per scale
        self.patch_embeds = nn.ModuleList()  # Linear(patch_size -> d_model) per scale
        self.pred_heads  = nn.ModuleList()   # Linear(seg_num*d_model -> pred_len) per scale

        for patch_size in self.patch_sizes:
            seg = TS_Segment(self.seq_len, patch_size)

            self.segments.append(seg)
            # Direct embedding: patch_size raw timestep values -> d_model
            self.patch_embeds.append(nn.Linear(patch_size, self.d_model))
            # After transformer: flatten (seg_num * d_model) -> pred_len
            self.pred_heads.append(
                nn.Linear(seg.seg_num * self.d_model, self.pred_len)
            )

        # Shared Cross-Patch Attention Transformer (Full Attention)
        self.pre_norm  = nn.LayerNorm(self.d_model)
        self.post_norm = nn.LayerNorm(self.d_model)
        seg_nums = [self.segments[i].seg_num for i in range(self.n_scales)]


        # Ablation variants (--abla_type):
        #   full         : DoZer intra-scale + temporal-overlap inter-scale (CPformer)
        #   single_scale : a single --patch_sizes value with DoZer sparse attention (no inter-scale blocks exist)
        #   single_scale_vanilla : a single --patch_sizes value with dense full attention (PatchTST-like)
        #   no_inter     : intra-scale only, off-diagonal blocks masked
        #   no_intra     : inter-scale only, diagonal blocks fully masked
        #   vanilla      : dense full attention over all tokens of all scales
        abla_type = getattr(configs, 'abla_type', 'full')
        assert abla_type in ['full', 'single_scale', 'single_scale_vanilla', 'no_inter', 'no_intra', 'vanilla'], \
            f"Unsupported abla_type: {abla_type}"
        if abla_type in ['single_scale', 'single_scale_vanilla']:
            assert self.n_scales == 1, f"{abla_type} ablation expects exactly one --patch_sizes value"

        # One mask figure per ablation type / patch configuration
        ps_tag = '-'.join(map(str, self.patch_sizes))
        mask_save_path = f'./results/block_masks/block_mask_{abla_type}_sl{self.seq_len}_ps{ps_tag}.png'
        mask_title = f'Block Mask [{abla_type}, seq_len={self.seq_len}, patch_sizes={"-".join(map(str, self.patch_sizes[::-1]))}]'
        use_full_attention = abla_type in ['vanilla', 'single_scale_vanilla']
        if use_full_attention:
            # Dense attention has no mask module; save the implied all-ones mask for comparison
            N_total = sum(seg_nums)
            save_block_mask_figure(torch.ones(N_total, N_total), seg_nums, mask_save_path, mask_title)

        def build_attention():
            if use_full_attention:
                return FullAttention(
                    False,
                    attention_dropout=configs.dropout,
                    output_attention=configs.output_attention,
                )
            return MultiScaleDozerAttention(
                seg_nums=seg_nums,
                patch_sizes=self.patch_sizes,
                local_windows=configs.local_windows,
                strides=configs.strides,
                attention_dropout=configs.dropout,
                output_attention=configs.output_attention,
                use_intra=abla_type != 'no_intra',
                use_inter=abla_type not in ['no_inter', 'single_scale'],
                mask_save_path=mask_save_path,
                mask_title=mask_title,
            )

        self.transformer = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        build_attention(),
                        self.d_model,
                        configs.n_heads,
                    ),
                    d_model=self.d_model,
                    d_ff=d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.encoder_depth)
            ],
            norm_layer=None,
        )

        # 3x1 Conv to fuse per-scale predictions into final output
        # Input:  [B, pred_len, n_scales * C]  (after permute: [B, n_scales*C, pred_len])
        # Output: [B, C, pred_len]
        # self.combine_conv = nn.Conv1d(
        #     in_channels=self.n_scales * self.in_channel,
        #     out_channels=self.in_channel,
        #     kernel_size=3,
        #     padding=1,
        # )
        self.combine_linear = nn.Linear(self.n_scales, 1)

    def forward(self, x_enc):
        B, T, C = x_enc.shape

        # Step 1: Per-scale embedding + patching
        scale_tokens = []
        for i, patch_size in enumerate(self.patch_sizes):
            # Segment raw series into patches: [B, 1, T, C] -> [B, 1, seg_num, patch_size, C]
            patches = self.segments[i](rearrange(x_enc, 'b t c -> b 1 t c'))

            # Rearrange to flat patch vectors: [(B*C), seg_num, patch_size]
            patches = rearrange(patches, 'b 1 seg_num p c -> (b c) seg_num p')

            # Embed patch_size timesteps -> d_model: [(B*C), seg_num, d_model]
            patches = self.patch_embeds[i](patches)
            scale_tokens.append(patches)

        # Step 2: Concatenate all scale tokens (Cross-Patch Attention input)
        # [(B*C), N_total, d_model]  where N_total = sum of seg_nums across scales
        all_tokens = torch.cat(scale_tokens, dim=1)
        # all_tokens = torch.stack(scale_tokens, -1)


        # Step 3: Full-attention Transformer  (Cross-Patch Attention)
        # try to text the performace with or without pre_norm here
        all_tokens = self.pre_norm(all_tokens)
        all_tokens, _ = self.transformer(all_tokens)
        all_tokens = self.post_norm(all_tokens)

        # Step 4: Split per-scale and apply prediction heads (Linear)
        scale_preds = []
        idx = 0
        for i in range(self.n_scales):
            seg_num = self.segments[i].seg_num

            # Extract tokens belonging to scale i
            tokens = all_tokens[:, idx:idx + seg_num, :]   # [(B*C), seg_num, d_model]
            idx += seg_num

            # Flatten and project to pred_len
            pred = self.pred_heads[i](tokens.reshape(B * C, -1))  # [(B*C), pred_len]
            pred = rearrange(pred, '(b c) t -> b t c', b=B, c=C)  # [B, pred_len, C]
            scale_preds.append(pred)

        # Step 5: Concatenate scale predictions + Linear -> final output
        # July 15 implementation, predict each forecasting value only from 4 (scales) at the same time step of same variable
        # [B, pred_len, C, n_scales]
        combined = torch.stack(scale_preds, -1)

        # Conv1d expects [B, channels, length]
        out = self.combine_linear(combined)  # [B, C, pred_len]
        out = rearrange(out, 'b h c 1 -> b h c')                            # [B, pred_len, C]

        return out
