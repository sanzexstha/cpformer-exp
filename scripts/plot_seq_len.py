"""Plot MSE / MAE of the full CPformer against input length (seq_len) from result.txt.

Usage: python scripts/plot_seq_len.py [--data ETTh1] [--pred_len 96] [--abla full] [--out results/figures/...png]
The latest entry wins when a setting was run more than once; tagged runs are left out.
"""
import argparse
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--pred_len', type=int, default=96)
parser.add_argument('--abla', default='full')
parser.add_argument('--result', default='result.txt')
parser.add_argument('--out', default=None)
args = parser.parse_args()
out = args.out or f'results/figures/seq_len_{args.data}_pl{args.pred_len}_{args.abla}.png'

setting_re = re.compile(r'_mcformer_(?P<data>.+?)_ft\w+?_sl(?P<sl>\d+)_ll\d+_pl(?P<pl>\d+)_.*_abla(?P<abla>\w+?)\s*$')
metric_re = re.compile(r'mse:(?P<mse>[\d.eE+-]+), mae:(?P<mae>[\d.eE+-]+)')
results, setting = {}, None
with open(args.result) as f:
    for line in f:
        m = setting_re.search(line)
        if m:
            setting = m
            continue
        m = metric_re.search(line)
        if m and setting is not None:
            if (setting['data'], int(setting['pl']), setting['abla']) == (args.data, args.pred_len, args.abla):
                results[int(setting['sl'])] = (float(m['mse']), float(m['mae']))
            setting = None

seq_lens = sorted(results)
print('seq_len  MSE    MAE')
for sl in seq_lens:
    print(f'{sl:7d}  {results[sl][0]:.3f}  {results[sl][1]:.3f}')

ink, muted, grid, series = '#0b0b0b', '#898781', '#e1e0d9', '#2a78d6'
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, i, name in zip(axes, (0, 1), ('MSE', 'MAE')):
    vals = [results[sl][i] for sl in seq_lens]
    best = min(range(len(vals)), key=vals.__getitem__)
    ax.plot(seq_lens, vals, color=series, lw=2, marker='o', ms=6, zorder=3)
    ax.plot(seq_lens[best], vals[best], 'o', ms=10, mfc='none', mec=ink, mew=1.2, zorder=4)
    ax.annotate(f'{vals[best]:.3f}', (seq_lens[best], vals[best]), xytext=(0, -16), textcoords='offset points',
                ha='center', fontsize=9, color=ink)
    ax.set_xscale('log', base=2)
    ax.set_xticks(seq_lens)
    ax.set_xticklabels(seq_lens)
    ax.minorticks_off()
    ax.set_title(f'{name} ↓', loc='left', fontsize=11, color=ink)
    ax.set_xlabel('Input length (seq_len)', color=muted)
    ax.grid(axis='y', color=grid, lw=0.8)
    ax.tick_params(colors=muted, labelcolor='#52514e')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(grid)
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.25 or 0.01
    ax.set_ylim(lo - pad, hi + pad)
fig.suptitle(f'CPformer on {args.data}, pred_len {args.pred_len}: error vs input length', x=0.01, ha='left',
             fontsize=12, color=ink)
fig.tight_layout()
fig.savefig(out, dpi=200)
fig.savefig(out.replace('.png', '.pdf'))
print('saved', out)
