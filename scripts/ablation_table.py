"""Build the ablation table (markdown) from result.txt written by Exp_Main.test.

Usage: python scripts/ablation_table.py [--data ETTh1] [--seq_len 96] [--result result.txt]
The latest entry wins when a (data, seq_len, pred_len, variant) setting was run more than once.
Tagged runs (--tag, e.g. from scripts/sensitivity.sh) are left out.
"""
import argparse
import re

VARIANTS = [
    ('single_scale', 'Single-scale + DoZer Attention',  '✗', '✓', '✗'),
    ('single_scale_vanilla', 'Single-scale + Vanilla Attention', '✗', '—', '✗'),
    ('no_inter',     'Multi-scale w/o Inter-scale',     '✓', '✓', '✗'),
    ('no_intra',     'Multi-scale w/o Intra-scale',     '✓', '✗', '✓'),
    ('vanilla',      'Multi-scale + Vanilla Attention', '✓', '—', '—'),
    ('full',         '**CPformer (Full)**',             '✓', '✓', '✓'),
]

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=None, help='filter to one dataset')
parser.add_argument('--seq_len', type=int, default=None, help='filter to one input length')
parser.add_argument('--result', default='result.txt')
args = parser.parse_args()

setting_re = re.compile(r'_mcformer_(?P<data>.+?)_ft\w+?_sl(?P<sl>\d+)_ll\d+_pl(?P<pl>\d+)_.*_abla(?P<abla>\w+?)\s*$')
metric_re = re.compile(r'mse:(?P<mse>[\d.eE+-]+), mae:(?P<mae>[\d.eE+-]+)')

results = {}  # (data, seq_len, pred_len, abla) -> (mse, mae)
setting = None
with open(args.result) as f:
    for line in f:
        m = setting_re.search(line)
        if m:
            setting = m
            continue
        m = metric_re.search(line)
        if m and setting is not None:
            key = (setting['data'], int(setting['sl']), int(setting['pl']), setting['abla'])
            results[key] = (float(m['mse']), float(m['mae']))
            setting = None

groups = sorted({k[:2] for k in results if args.data in (None, k[0]) and args.seq_len in (None, k[1])})
for data, sl in groups:
    pred_lens = sorted({k[2] for k in results if k[:2] == (data, sl)})
    for pl in pred_lens + ['Avg']:
        print(f'\n### {data} — seq_len {sl}, pred_len {pl}\n')
        print('| Variant | Multi-scale Patching | Intra-scale Attention | Inter-scale Attention | MSE ↓ | MAE ↓ |')
        print('| ------- | :---: | :---: | :---: | ----: | ----: |')
        for abla, name, ms, intra, inter in VARIANTS:
            if pl == 'Avg':
                vals = [results[(data, sl, p, abla)] for p in pred_lens if (data, sl, p, abla) in results]
                cell = (sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals)) \
                    if len(vals) == len(pred_lens) else None
            else:
                cell = results.get((data, sl, pl, abla))
            mse, mae = (f'{cell[0]:.3f}', f'{cell[1]:.3f}') if cell else ('—', '—')
            if abla == 'full' and cell:
                mse, mae = f'**{mse}**', f'**{mae}**'
            print(f'| {name} | {ms} | {intra} | {inter} | {mse} | {mae} |')
