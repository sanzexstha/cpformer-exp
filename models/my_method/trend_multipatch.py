import torch
from torch import nn
from einops import rearrange
from math import sqrt
from models.my_method.Attentions.Transformer_EncDec import Encoder, EncoderLayer
from models.my_method.Attentions.SelfAttention_Family import FullAttention, AttentionLayer
from models.my_method.build_model_util import TS_Segment, series_decomp_multi


class MultiScaleDozerAttention(nn.Module):
    """
    Block-structured sparse attention for multi-scale patch tokens.

    Intra-scale blocks (diagonal): DoZer sparse pattern (local window + stride).
    Inter-scale blocks (off-diagonal): full attention (all keys attended).

    The combined [N_total x N_total] mask encodes this structure once and is
    reused across forward passes.
    """

    def __init__(self, seg_nums, patch_sizes, local_windows, strides,
                 scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        n = len(seg_nums)
        # Allow a single value to be broadcast across all scales
        if isinstance(local_windows, int):
            local_windows = [local_windows] * n
        if isinstance(strides, int):
            strides = [strides] * n
        if len(local_windows) == 1:
            local_windows = local_windows * n
        if len(strides) == 1:
            strides = strides * n
        assert len(local_windows) == n, \
            f"local_windows has {len(local_windows)} values but there are {n} scales"
        assert len(strides) == n, \
            f"strides has {len(strides)} values but there are {n} scales"

        self.seg_nums = seg_nums          # [seg_num_s1, seg_num_s2, ...]
        self.patch_sizes = patch_sizes    # [patch_size_s1, patch_size_s2, ...]
        self.local_windows = local_windows  # [local_window_s1, local_window_s2, ...]
        self.strides = strides              # [stride_s1, stride_s2, ...]
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self._mask = None                 # lazily built and cached
        self._mask_device = None
        self._mask_sig = None             # signature of params used to build mask

    # ---------------------------------------------------------------------- #
    # Mask construction
    # ---------------------------------------------------------------------- #

    def _build_intra_sparse_mask(self, L, local_window, stride, device):
        """DoZer self-attention sparse mask for a single scale block of size L."""
        sparse = torch.zeros(L, L, device=device)
        if local_window:
            for w in range(local_window // 2 + 1):
                sparse = torch.diagonal_scatter(sparse, torch.ones(L - w, device=device),  w)
                sparse = torch.diagonal_scatter(sparse, torch.ones(L - w, device=device), -w)
        if stride:
            s = stride + 1
            for w in range(0, L, s):
                sparse = torch.diagonal_scatter(sparse, torch.ones(L - w, device=device),  w)
                sparse = torch.diagonal_scatter(sparse, torch.ones(L - w, device=device), -w)
        return sparse   # 1 = attend, 0 = masked

    def _build_inter_scale_block(self, seg_a, patch_a, seg_b, patch_b, device):
        """
        [seg_a x seg_b] block: 1 if patch i of scale a and patch j of scale b
        overlap in time, 0 otherwise.

        Patch i of scale a covers [i*patch_a, (i+1)*patch_a).
        Patch j of scale b covers [j*patch_b, (j+1)*patch_b).
        Overlap iff  i*patch_a < (j+1)*patch_b  AND  j*patch_b < (i+1)*patch_a.
        """
        i = torch.arange(seg_a, device=device)          # [seg_a]
        j = torch.arange(seg_b, device=device)          # [seg_b]
        start_a = (i * patch_a).unsqueeze(1)            # [seg_a, 1]
        end_a   = start_a + patch_a                     # [seg_a, 1]
        start_b = (j * patch_b).unsqueeze(0)            # [1, seg_b]
        end_b   = start_b + patch_b                     # [1, seg_b]
        return ((start_a < end_b) & (start_b < end_a)).float()   # [seg_a, seg_b]

    def _build_block_mask(self, device):
        """
        [N_total x N_total] mask:
          - diagonal blocks   → DoZer intra-scale pattern
          - off-diagonal blocks → 1 only where the two patches overlap in time
        """
        N = sum(self.seg_nums)
        mask = torch.zeros(N, N, device=device)
        offsets = []
        start = 0
        for seg_num in self.seg_nums:
            offsets.append(start)
            start += seg_num

        for a, (seg_a, off_a, patch_a, lw_a, st_a) in enumerate(
                zip(self.seg_nums, offsets, self.patch_sizes, self.local_windows, self.strides)):
            for b, (seg_b, off_b, patch_b) in enumerate(zip(self.seg_nums, offsets, self.patch_sizes)):
                if a == b:
                    mask[off_a:off_a + seg_a, off_b:off_b + seg_b] = \
                        self._build_intra_sparse_mask(seg_a, lw_a, st_a, device)
                else:
                    mask[off_a:off_a + seg_a, off_b:off_b + seg_b] = \
                        self._build_inter_scale_block(seg_a, patch_a, seg_b, patch_b, device)

        return mask   # [N_total, N_total], 1 = attend, 0 = masked

    def visualize_mask(self, device='cpu', save_path=None):
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import time
        if save_path is None:
            save_path = f'block_mask_{int(time.time())}.png'
        print(f'[visualize_mask] local_windows={self.local_windows} strides={self.strides}')
        print(f'[visualize_mask] mask sum={self._mask.sum().item():.0f}  saving to {save_path}')
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(self._mask.cpu().numpy(), cmap='Blues', aspect='equal')
        # Compute block offsets
        offsets = []
        off = 0
        for seg_num in self.seg_nums:
            offsets.append(off)
            off += seg_num
        # Draw inter-scale (green) first, then intra-scale (red) on top
        for a, (seg_a, off_a) in enumerate(zip(self.seg_nums, offsets)):
            for b, (seg_b, off_b) in enumerate(zip(self.seg_nums, offsets)):
                if a != b:
                    rect = mpatches.Rectangle(
                        (off_b - 0.5, off_a - 0.5), seg_b, seg_a,
                        linewidth=1, edgecolor='green', facecolor='none'
                    )
                    ax.add_patch(rect)
        for a, (seg_a, off_a) in enumerate(zip(self.seg_nums, offsets)):
            rect = mpatches.Rectangle(
                (off_a - 0.5, off_a - 0.5), seg_a, seg_a,
                linewidth=2, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
        ax.set_title('Block Mask (1=attend, 0=masked)\nRed = intra-scale  |  Green = inter-scale')
        plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f'Saved mask to {save_path}')

    # ---------------------------------------------------------------------- #
    # Forward
    # ---------------------------------------------------------------------- #

    def forward(self, queries, keys, values, attn_mask):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape
        scale = self.scale or 1. / sqrt(D)

        # Build block mask once; rebuild if device or params changed
        sig = (tuple(self.local_windows), tuple(self.strides))
        if self._mask is None or self._mask_device != queries.device or self._mask_sig != sig:
            self._mask = self._build_block_mask(queries.device)
            self._mask_device = queries.device
            self._mask_sig = sig
            print(f'[forward] rebuilding mask: local_windows={self.local_windows} strides={self.strides}')
            self.visualize_mask(device=str(queries.device))
        block_mask = self._mask   # [L_Q, L_K]

        # Sparse attention: only compute scores for unmasked (Q, K) pairs
        scores = torch.full((B, H, L_Q, L_K), float('-inf'), device=queries.device)
        for i in range(L_Q):
            sel = block_mask[i].nonzero(as_tuple=False).squeeze(-1)   # [nnz]
            if sel.numel() > 0:
                scores[:, :, i:i + 1, sel] = torch.einsum(
                    "blhe,bshe->bhls",
                    queries[:, i:i + 1, :, :],
                    keys[:, sel, :, :]
                )

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)


class MultiScalePatchEncoder(nn.Module):
    """
    Multi-scale patch encoder with cross-patch full attention (encoder-only).

    Architecture (from diagram):
      For each scale s with patch_sizes[s]:
        1. TS_Segment    : [B, 1, seq_len, C] -> [B, 1, seg_num_s, patch_size, C]
        2. Linear embed  : patch_size -> d_model  (the "8->d / 4->d / 2->d" in diagram)
           result         : [(B*C), seg_num_s, d_model]

      3. Concatenate all scales: [(B*C), N_total, d_model]
      4. Full-attention Transformer (Cross-Patch Attention)
      5. Split per scale; Linear head -> [(B*C), pred_len] -> [B, pred_len, C]
      6. Concat scale preds + 3x1 Conv1d -> [B, pred_len, C]

    TS_Segment is borrowed from the MTPNet repository.
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_sizes = configs.patch_sizes          # list, e.g. [24, 12, 6]
        self.n_scales    = len(self.patch_sizes)
        self.in_channel  = configs.data_dim
        self.embed_dim   = configs.embed_dim
        self.pred_len    = configs.pred_len
        self.seq_len     = configs.seq_len

        # All scales share the same transformer dimension.
        # Use embed_dim * largest_patch as d_model (consistent with MTPNet).
        self.d_model = self.embed_dim * self.patch_sizes[0]
        d_ff         = configs.d_ff * self.patch_sizes[0]

        # ------------------------------------------------------------------ #
        # Per-scale components
        # ------------------------------------------------------------------ #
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

        # ------------------------------------------------------------------ #
        # Shared Cross-Patch Attention Transformer
        #   Intra-scale blocks : DoZer sparse attention (local window + stride)
        #   Inter-scale blocks : full attention
        # ------------------------------------------------------------------ #
        seg_nums = [self.segments[i].seg_num for i in range(self.n_scales)]

        self.pre_norm  = nn.LayerNorm(self.d_model)
        self.post_norm = nn.LayerNorm(self.d_model)

        self.transformer = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        MultiScaleDozerAttention(
                            seg_nums=seg_nums,
                            patch_sizes=self.patch_sizes,
                            local_windows=getattr(configs, 'local_windows', getattr(configs, 'local_window', 3)),
                            strides=getattr(configs, 'strides', getattr(configs, 'stride', 7)),
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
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

        # ------------------------------------------------------------------ #
        # 3x1 Conv to fuse per-scale predictions into final output
        # Input:  [B, pred_len, n_scales * C]  (after permute: [B, n_scales*C, pred_len])
        # Output: [B, C, pred_len]
        self.combine_conv = nn.Conv1d(
            in_channels=self.n_scales * self.in_channel,
            out_channels=self.in_channel,
            kernel_size=3,
            padding=1,
        )

        # Decomposition (series_decomp_multi) + trend projection
        self.decomp_multi = series_decomp_multi(configs.moving_avg)
        self.trend_model  = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc):
        """
        Args:
            x_enc: [B, seq_len, C]
        Returns:
            [B, pred_len, C]
        """
        B, T, C = x_enc.shape

        # Step 0: Series decomposition -> seasonal + trend
        x_seasonal, x_trend = self.decomp_multi(x_enc)   # both [B, T, C]

        # Step 1: Per-scale embedding + patching -> common d_model tokens
        #         (applied to the seasonal component only)
        scale_tokens = []
        for i, patch_size in enumerate(self.patch_sizes):
            # Segment raw series into patches: [B, 1, T, C] -> [B, 1, seg_num, patch_size, C]
            patches = self.segments[i](rearrange(x_seasonal, 'b t c -> b 1 t c'))

            # Rearrange to flat patch vectors: [(B*C), seg_num, patch_size]
            patches = rearrange(patches, 'b 1 seg_num p c -> (b c) seg_num p')

            # Embed patch_size timesteps -> d_model: [(B*C), seg_num, d_model]
            patches = self.patch_embeds[i](patches)
            scale_tokens.append(patches)

        # Step 2: Concatenate all scale tokens (Cross-Patch Attention input)
        # [(B*C), N_total, d_model]  where N_total = sum of seg_nums across scales
        all_tokens = torch.cat(scale_tokens, dim=1)

        # Step 3: Full-attention Transformer  (Cross-Patch Attention)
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

        # ------------------------------------------------------------------ #
        # Step 5: Concatenate scale predictions + 3x1 Conv -> final output
        # ------------------------------------------------------------------ #
        # [B, pred_len, n_scales * C]
        combined = torch.cat(scale_preds, dim=-1)

        # Conv1d expects [B, channels, length]
        out = self.combine_conv(rearrange(combined, 'b t sc -> b sc t'))  # [B, C, pred_len]
        out = rearrange(out, 'b c t -> b t c')                            # [B, pred_len, C]

        # ------------------------------------------------------------------ #
        # Step 6: Add projected trend
        # ------------------------------------------------------------------ #
        # x_trend: [B, T, C] -> permute to [B, C, T] -> Linear -> [B, C, pred_len] -> [B, pred_len, C]
        trend_pred = self.trend_model(x_trend.permute(0, 2, 1))   # [B, C, pred_len]
        trend_pred = trend_pred.permute(0, 2, 1)                  # [B, pred_len, C]

        return out + trend_pred
