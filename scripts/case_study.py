"""Case study: forecasts of the ablation variants on individual test windows.

Uses the pred.npy saved by Exp_Main.test under results/<setting>/ (no retraining). The test loader is
unshuffled, so window i starts at row i of the test split; the input history is rebuilt from the CSV.

Usage: python scripts/case_study.py [--data ETTh1] [--seq_len 96] [--pred_len 336] [--channel OT]
                                    [--variants full,single_scale,vanilla] [--history 96]
                                    [--select both|median|gain] [--gain_vs no_inter]
Prints the per-window win rate of the full model against every variant, then plots windows chosen
by rule (not by eye):
  median  the window where Full's MSE is the median over the test set (a typical window)
  gain    the window where Full beats --gain_vs (default: the second --variants entry) by the most
--select both draws the two side by side; median / gain draw one panel.
--history limits how many of the last input steps are drawn (default: all seq_len).
--style itransformer draws one panel per --variants model on the same window, like Figure 13 of the
  iTransformer paper: input + forecast joined on one axis, Prediction (blue) vs GroundTruth (orange),
  normalised values. The window is --sample, or the first window of test batch --batch (their choice),
  or else chosen by --select median / gain.
--external NAME=DIR adds another model's saved pred.npy/true.npy (same test windows, same normalisation),
  e.g. --external iTransformer=results/itransformer --variants full,iTransformer
  A single-variable model (target-only / 'MS' runs such as TimeXer) is taken to forecast the last column (OT);
  its other channels are missing, so it is only scored with --channel_mse --channel OT.
"""
import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VARIANTS = [  # same order / names as scripts/ablation_table.py
    ('single_scale',         'Single-scale + DoZer'),
    ('single_scale_vanilla', 'Single-scale + Vanilla'),
    ('no_inter',             'Multi-scale w/o Inter-scale'),
    ('no_intra',             'Multi-scale w/o Intra-scale'),
    ('vanilla',              'Multi-scale + Vanilla'),
    ('full',                 'CPformer (Full)'),
]
SERIES_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']  # categorical slots 1-4, assigned in --variants order
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--seq_len', type=int, default=96)
parser.add_argument('--pred_len', type=int, default=336)
parser.add_argument('--channel', default='OT', help='column to plot')
parser.add_argument('--variants', default='full,single_scale,vanilla', help='forecasts to draw, full first')
parser.add_argument('--history', type=int, default=None, help='last input steps to draw (default: seq_len)')
parser.add_argument('--select', default='both', choices=['both', 'median', 'gain'])
parser.add_argument('--gain_vs', default=None, help="variant for the 'gain' window (default: second --variants)")
parser.add_argument('--external', action='append', default=[], metavar='NAME=DIR',
                    help='other model with pred.npy / true.npy in DIR (repeatable)')
parser.add_argument('--style', default='default', choices=['default', 'itransformer'])
parser.add_argument('--sample', type=int, default=None, help='test window index to draw (itransformer style)')
parser.add_argument('--batch', type=int, default=None,
                    help='draw the first window of this test batch, as the iTransformer code does (itransformer style)')
parser.add_argument('--cols', type=int, default=3, help='panels per row (itransformer style)')
parser.add_argument('--channel_mse', action='store_true',
                    help='score / select windows on --channel only (default: all channels)')
parser.add_argument('--out', default=None)
args = parser.parse_args()
plotted_names = args.variants.split(',')
PLOTTED = list(zip(plotted_names, SERIES_COLORS))
gain_vs = args.gain_vs or (plotted_names[1] if len(plotted_names) > 1 else 'single_scale')
history = args.history or args.seq_len
tag = ('' if args.select == 'both' else f'_{args.select}') + ('_chmse' if args.channel_mse else '')
if args.style == 'itransformer':
    tag = '_grid' + (f'_w{args.sample}' if args.sample is not None else
                     f'_b{args.batch}' if args.batch is not None else f'_{args.select}') \
          + ('_chmse' if args.channel_mse else '')
out = args.out or (f'results/figures/case_study_{args.data}_sl{args.seq_len}_pl{args.pred_len}_{args.channel}'
                   f'_{"-".join(plotted_names)}{tag}.png')

from run import get_args  # noqa: E402  (dataset path / split, same as training)
run_args = get_args(['--data', args.data, '--seq_len', str(args.seq_len), '--pred_len', str(args.pred_len)])

# ------------------------------------------------------------------ predictions
preds, true = {}, None
for abla, _ in VARIANTS:
    pattern = (f'results/finetune_mcformer_{args.data}_ftM_sl{args.seq_len}_ll*_pl{args.pred_len}_'
               f'*_abla{abla}')
    dirs = [d for d in glob.glob(pattern) if os.path.exists(f'{d}/pred.npy')]
    if not dirs:
        if abla in plotted_names:
            print(f'missing: {abla}')
        continue
    d = max(dirs, key=os.path.getmtime)
    preds[abla] = np.load(f'{d}/pred.npy')
    if abla == 'full':
        true = np.load(f'{d}/true.npy')
assert 'full' in preds, 'no saved predictions for the full model'
for spec in args.external:
    name, d = spec.split('=', 1)
    ext_true, ext_pred = np.load(f'{d}/true.npy'), np.load(f'{d}/pred.npy')
    n_common = min(len(ext_true), len(true))
    if ext_true.shape[-1] == 1 and true.shape[-1] > 1:  # target-only run: last column of the full data
        assert np.allclose(ext_true[:n_common, :, 0], true[:n_common, :, -1], atol=1e-4), \
            f'{name}: true.npy does not match the last (target) column of the CPformer test windows'
        full = np.full(ext_pred.shape[:2] + true.shape[2:], np.nan, dtype=ext_pred.dtype)
        full[..., -1] = ext_pred[..., 0]
        ext_pred = full
        print(f'{name}: target-only forecasts (last column); compare with --channel_mse')
    else:
        assert np.allclose(ext_true[:n_common], true[:n_common], atol=1e-4), \
            f'{name}: true.npy does not match the CPformer test windows (different split / scaling / seq_len?)'
    preds[name] = ext_pred
    VARIANTS.append((name, name))
    if len(ext_true) != len(true):
        print(f'{name}: {len(ext_true)} test windows vs {len(true)} for CPformer, comparing the first {n_common}')
    true = true[:n_common]

# ------------------------------------------------------------------ input history (same scaling as Dataset_MTS)
df = pd.read_csv(os.path.join(run_args.root_path, run_args.data_path))
values = df[df.columns[1:]].values
split = run_args.data_split
if split[0] < 1:
    train_num = int(len(df) * split[0]); test_num = int(len(df) * split[2]); val_num = len(df) - train_num - test_num
else:
    train_num, val_num, _ = split
mean, std = values[:train_num].mean(0), values[:train_num].std(0)
test = ((values - mean) / std)[train_num + val_num - args.seq_len:]
ch = list(df.columns[1:]).index(args.channel)

n = len(true)
assert np.allclose(test[args.seq_len:args.seq_len + args.pred_len], true[0], atol=1e-4), \
    'rebuilt test windows do not line up with true.npy'

# ------------------------------------------------------------------ per-window errors and win rates
cols = [ch] if args.channel_mse else slice(None)
for a in plotted_names:
    if a in preds and np.isnan(preds[a][:n, :, cols]).any():
        sys.exit(f'{a} only forecasts the target column; use --channel_mse --channel {df.columns[-1]}')
mse = {a: ((p[:n, :, cols] - true[:, :, cols]) ** 2).mean(axis=(1, 2)) for a, p in preds.items()}
mae = {a: np.abs(p[:n, :, cols] - true[:, :, cols]).mean(axis=(1, 2)) for a, p in preds.items()}
scope = f'channel {args.channel}' if args.channel_mse else 'all channels'
print(f'\n{args.data}, seq_len {args.seq_len}, pred_len {args.pred_len}: {n} test windows, MSE over {scope}\n')
print('| Model | MSE | MAE | Full better on (MSE) |')
print('| --- | ---: | ---: | ---: |')
for abla, name in VARIANTS:
    if abla not in mse:
        continue
    win = '—' if abla == 'full' else f'{(mse["full"] < mse[abla]).mean() * 100:.1f}% of windows'
    if np.isnan(mse[abla]).any():
        print(f'| {name} | n/a | n/a | target-only model, use --channel_mse |')
        continue
    print(f'| {name} | {mse[abla].mean():.3f} | {mae[abla].mean():.3f} | {win} |')

names = dict(VARIANTS)
ref = plotted_names[0]  # the windows are chosen by the first --variants entry's error
typical = int(np.argsort(mse[ref])[n // 2])
gain = int(np.argmax(mse[gain_vs] - mse[ref])) if gain_vs in mse and gain_vs != ref else typical
median_title = f'Typical window (median {names[ref].split(" (")[0]} error)'
cases = {'median': [(typical, median_title)],
         'gain':   [(gain, f'Largest gain over {names[gain_vs]}')],
         'both':   [(typical, median_title), (gain, f'Largest gain over {names[gain_vs]}')]}[args.select]
dates = df[df.columns[0]].values
print()
for i, title in cases:
    errs = ', '.join(f'{names[a]} {mse[a][i]:.3f}' for a, _ in PLOTTED if a in mse)
    print(f'{title}: test window {i}, forecast starts {dates[train_num + val_num + i]} | MSE {errs}')

# ------------------------------------------------------------------ iTransformer-style grid (normalised units)
if args.style == 'itransformer':
    if args.sample is not None:
        i, how = args.sample, f'test window {args.sample}'
    elif args.batch is not None:
        i, how = args.batch * run_args.batch_size, f'first window of test batch {args.batch}'
    else:
        i, how = cases[0][0], cases[0][1].lower()
    assert 0 <= i < n, f'window {i} is outside the {n} test windows'
    print(f'\nwindow {i} ({how}), forecast starts {dates[train_num + val_num + i]}')
    hist = test[i + args.seq_len - history:i + args.seq_len, ch]
    gt = np.concatenate([hist, true[i, :, ch]])
    models = [a for a in plotted_names if a in preds]
    rows = -(-len(models) // args.cols)
    cols = min(args.cols, len(models))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
    for ax, a in zip(axes.flat, models):
        pd_ = np.concatenate([hist, preds[a][i, :, ch]])
        ax.plot(pd_, label='Prediction', linewidth=2)      # drawn first -> default blue, as in their visual()
        ax.plot(gt, label='GroundTruth', linewidth=2)      # -> default orange
        ax.legend(loc='upper center')
        ax.set_title(names[a].replace(' (Full)', ''), fontsize=15, fontweight='bold')
        print(f'  {names[a]}: MSE {mse[a][i]:.3f}')
    for ax in list(axes.flat)[len(models):]:
        ax.axis('off')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches='tight')
    fig.savefig(out.replace('.png', '.pdf'), bbox_inches='tight')
    print(f'\nsaved {out}')
    sys.exit(0)

# ------------------------------------------------------------------ plot (original units)
def denorm(x):
    return x * std[ch] + mean[ch]

fig, axes = plt.subplots(1, len(cases), figsize=(6.5 * len(cases) if len(cases) > 1 else 7.5, 4.4), squeeze=False)
axes = axes[0]
t_hist = np.arange(-history, 0)
t_pred = np.arange(args.pred_len)
for ax, (i, title) in zip(axes, cases):
    hist = denorm(test[i + args.seq_len - history:i + args.seq_len, ch])
    ax.plot(t_hist, hist, color=MUTED, lw=1.5, label='Input')
    ax.plot(t_pred, denorm(true[i, :, ch]), color=INK, lw=1.5, label='Ground truth')
    for abla, color in PLOTTED:
        if abla in preds:
            ax.plot(t_pred, denorm(preds[abla][i, :, ch]), color=color, lw=2 if abla == 'full' else 1.5,
                    label=names[abla], zorder=3 if abla == 'full' else 2)
    ax.axvline(0, color=MUTED, lw=1, ls='--')
    errs = ' · '.join(f'{names[a].split(" (")[0]} {mse[a][i]:.3f}' for a, _ in PLOTTED if a in mse)
    ax.set_title(f'{title}: test window {i}\nMSE  {errs}', loc='left', fontsize=10, color=INK)
    ax.set_xlabel('Time step (0 = forecast start)', color=MUTED)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
axes[0].set_ylabel(args.channel, color=MUTED)
shown = f', last {history} input steps shown' if history < args.seq_len else ''
fig.suptitle(f'{args.data}: input {args.seq_len}, horizon {args.pred_len}, channel {args.channel}{shown} '
             f'(MSE over {scope}, normalised)', x=0.01, ha='left', fontsize=11 if len(cases) > 1 else 9.5,
             color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.01, 0.95), ncol=len(labels), frameon=False,
           fontsize=9, labelcolor=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.91))
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200)
fig.savefig(out.replace('.png', '.pdf'))
print(f'\nsaved {out}')
