import torch
from torch import nn
from math import sqrt


def save_block_mask_figure(mask, seg_nums, save_path, title_prefix='Block Mask', reverse_scales=True):
    """Plot an [N_total x N_total] block mask with intra-scale (red) / inter-scale (green) borders.

    reverse_scales: display the scale blocks in reverse order (large patch scale first). Attention has no
    positional encoding across scales, so this is a pure permutation of the same mask.
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    if os.path.dirname(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if reverse_scales:
        starts = [sum(seg_nums[:i]) for i in range(len(seg_nums))]
        perm = torch.cat([torch.arange(s, s + n) for s, n in zip(starts[::-1], seg_nums[::-1])])
        mask = mask.detach().cpu()[perm][:, perm]
        seg_nums = list(seg_nums)[::-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(mask.detach().cpu().numpy(), cmap='Blues', aspect='equal', vmin=0, vmax=1)
    ax.set_xticks(range(mask.shape[1]))
    ax.set_yticks(range(mask.shape[0]))
    # Compute block offsets
    offsets = []
    off = 0
    for seg_num in seg_nums:
        offsets.append(off)
        off += seg_num
    # Draw inter-scale (green) first, then intra-scale (red) on top
    for a, (seg_a, off_a) in enumerate(zip(seg_nums, offsets)):
        for b, (seg_b, off_b) in enumerate(zip(seg_nums, offsets)):
            if a != b:
                rect = mpatches.Rectangle(
                    (off_b - 0.5, off_a - 0.5), seg_b, seg_a,
                    linewidth=1, edgecolor='green', facecolor='none'
                )
                ax.add_patch(rect)
    for a, (seg_a, off_a) in enumerate(zip(seg_nums, offsets)):
        rect = mpatches.Rectangle(
            (off_a - 0.5, off_a - 0.5), seg_a, seg_a,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)
    ax.set_title(f'{title_prefix} (1=attend, 0=masked)\nRed = intra-scale  |  Green = inter-scale')
    plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f'Saved mask to {save_path}')


class MultiScaleDozerAttention(nn.Module):
    """
    Block-structured sparse attention for multi-scale patch tokens.

    Intra-scale blocks (diagonal): DoZer sparse pattern (local window + stride).
    Inter-scale blocks (off-diagonal): attend only between patches that overlap in time.

    Ablation switches (default True = full CPformer):
      use_intra=False -> diagonal blocks fully masked (no attention within a scale, not even
                         to itself; requires >= 2 scales so every row keeps some key)
      use_inter=False -> off-diagonal blocks fully masked

    The combined [N_total x N_total] mask encodes this structure once and is
    reused across forward passes.
    """
    def __init__(self, seg_nums, patch_sizes, local_windows, strides,
                 scale=None, attention_dropout=0.1, output_attention=False,
                 use_intra=True, use_inter=True, mask_save_path="block_mask_1.png",
                 mask_title='Block Mask'):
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
        self.local_windows = local_windows
        self.strides = strides
        # Ablation switches: w/o intra -> diagonal blocks fully masked (no same-scale attention),
        #                    w/o inter -> off-diagonal blocks fully masked
        assert use_intra or n >= 2, "use_intra=False needs >= 2 scales, otherwise every key is masked"
        self.use_intra = use_intra
        self.use_inter = use_inter
        self.mask_save_path = mask_save_path
        self.mask_title = mask_title
        self.scale = scale
        self.patch_sizes = patch_sizes    # [patch_size_s1, patch_size_s2, ...]
        self._mask_device = None
        self._mask_sig = None

        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self._mask = None                 # lazily built and cached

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
                        self._build_intra_sparse_mask(seg_a, lw_a, st_a, device) if self.use_intra \
                        else torch.zeros(seg_a, seg_a, device=device)
                elif self.use_inter:
                    mask[off_a:off_a + seg_a, off_b:off_b + seg_b] = \
                        self._build_inter_scale_block(seg_a, patch_a, seg_b, patch_b, device)

        return mask   # [N_total, N_total], 1 = attend, 0 = masked

    def visualize_mask(self, device='cpu', save_path=None):
        save_block_mask_figure(self._mask, self.seg_nums, save_path or self.mask_save_path, self.mask_title)

    def forward(self, queries, keys, values, attn_mask):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape
        scale = self.scale or 1. / sqrt(D)
        if self._mask is None or self._mask_device != queries.device:
            self._mask = self._build_block_mask(queries.device)
            self._mask_device = queries.device
            print(f'[forward] rebuilding mask: local_windows={self.local_windows} strides={self.strides}')
            self.visualize_mask(device=str(queries.device))
            self._masked_out = self._mask == 0

        # Sparse attention: masked (Q, K) pairs get -inf, so only unmasked pairs carry weight.
        # Same result as scoring the unmasked pairs one query row at a time, in a single matmul.
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        scores = scores.masked_fill(self._masked_out, float('-inf'))

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)
