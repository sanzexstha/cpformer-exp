"""Computational-efficiency benchmark for the CPformer ablation variants.

Measure one setting (takes the same flags as run.py, appends one line to efficiency.txt):
    python scripts/efficiency.py --data ETTh1 --abla_type full --patch_sizes '24, 48, 96' ...
  Normally driven by:  EFFICIENCY=1 bash scripts/ablation.sh ETTh1 96
Summarise:
    python scripts/efficiency.py --table [--data ETTh1] [--result efficiency.txt]

Reported per setting:
  Params        trainable parameters
  Attn pairs    attended (query, key) pairs per layer (mask nnz; L^2 for dense attention)
  GFLOPs        theoretical forward FLOPs for ONE input window (all channels):
                Linear/Conv1d layers + 2*pairs*d_model each for QK^T and AV (sparsity respected)
  Infer ms      forward latency for one batch of --batch_size windows (no_grad)
  Train ms      forward+backward+step latency for one batch
  Mem MB        peak GPU memory of a training step
Latency is of the current implementation; the DoZer attention computes the dense score matrix and
masks it, so wall-clock and memory do not reflect the FLOP savings of sparsity.
"""
import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VARIANTS = [  # same order / names as scripts/ablation_table.py
    ('single_scale',         'Single-scale + DoZer Attention'),
    ('single_scale_vanilla', 'Single-scale + Vanilla Attention'),
    ('no_inter',             'Multi-scale w/o Inter-scale'),
    ('no_intra',             'Multi-scale w/o Intra-scale'),
    ('vanilla',              'Multi-scale + Vanilla Attention'),
    ('full',                 '**CPformer (Full)**'),
]


def count_flops(model, x):
    """Theoretical forward FLOPs (2*MACs) of Linear/Conv1d layers and attention matmuls."""
    import torch
    import torch.nn as nn
    from models.my_method.Attentions.SelfAttention_Family import FullAttention
    from models.my_method.Attentions.intra_scale_dozer import MultiScaleDozerAttention

    flops, pairs, hooks = [0], [], []

    def linear_hook(m, inp, out):
        flops[0] += 2 * out.numel() * m.in_features

    def conv_hook(m, inp, out):
        flops[0] += 2 * out.numel() * (m.in_channels // m.groups) * m.kernel_size[0]

    def attn_hook(m, inp, out):
        q, k = inp[0], inp[1]                # [B, L, H, E]
        B, L_Q, H, E = q.shape
        nnz = int(m._mask.sum().item()) if isinstance(m, MultiScaleDozerAttention) else L_Q * k.shape[1]
        pairs.append(nnz)
        flops[0] += 2 * 2 * B * H * nnz * E  # QK^T and AV over attended pairs only

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, (FullAttention, MultiScaleDozerAttention)):
            hooks.append(m.register_forward_hook(attn_hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return flops[0], pairs


def timed(fn, device, warmup=10, iters=50):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) / iters * 1e3


def measure(argv):
    import torch
    from run import get_args
    from models.my_method import mcformer

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--result', default='efficiency.txt')
    p.add_argument('--iters', type=int, default=50)
    own, rest = p.parse_known_args(argv)
    args = get_args(rest)
    args.wandb = False
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    args.device = device

    model = mcformer.Model(args).float().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.eval()
    flops, pairs = count_flops(model, torch.randn(1, args.seq_len, args.data_dim, device=device))

    x = torch.randn(args.batch_size, args.seq_len, args.data_dim, device=device)
    y = torch.randn(args.batch_size, args.pred_len, args.data_dim, device=device)

    def infer():
        with torch.no_grad():
            model(x)
    infer_ms = timed(infer, device, iters=own.iters)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    crit = torch.nn.L1Loss()

    def train_step():
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    train_step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    train_ms = timed(train_step, device, warmup=0, iters=own.iters)
    mem_mb = torch.cuda.max_memory_allocated(device) / 2 ** 20

    rec = dict(data=args.data, pred_len=args.pred_len, seq_len=args.seq_len, abla=args.abla_type,
               patch_sizes=args.patch_sizes, batch_size=args.batch_size, gpu=torch.cuda.get_device_name(device),
               params=n_params, attn_pairs=pairs[0] if pairs else 0, gflops=flops / 1e9,
               infer_ms=infer_ms, train_ms=train_ms, mem_mb=mem_mb)
    print(json.dumps(rec))
    with open(own.result, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def table(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--table', action='store_true')
    p.add_argument('--data', default=None, help='filter to one dataset')
    p.add_argument('--result', default='efficiency.txt')
    args = p.parse_args(argv)

    results = {}  # latest entry wins
    with open(args.result) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                results[(r['data'], r['seq_len'], r['pred_len'], r['abla'])] = r

    for data, sl, pl in sorted({k[:3] for k in results if args.data in (None, k[0])}):
        bs = next(r['batch_size'] for k, r in results.items() if k[:3] == (data, sl, pl))
        print(f'\n### {data} — seq_len {sl}, pred_len {pl} (batch {bs})\n')
        print('| Variant | Params | Attn pairs | GFLOPs | Infer ms | Train ms | Mem MB |')
        print('| ------- | -----: | ---------: | -----: | -------: | -------: | -----: |')
        for abla, name in VARIANTS:
            r = results.get((data, sl, pl, abla))
            if r is None:
                print(f'| {name} |' + ' — |' * 6)
                continue
            print(f"| {name} | {r['params'] / 1e6:.3f}M | {r['attn_pairs']} | {r['gflops']:.3f} "
                  f"| {r['infer_ms']:.1f} | {r['train_ms']:.1f} | {r['mem_mb']:.0f} |")


if __name__ == '__main__':
    if '--table' in sys.argv:
        table(sys.argv[1:])
    else:
        measure(sys.argv[1:])
