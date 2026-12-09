"""Hyperparameter-sensitivity tables (markdown) from result.jsonl written by Exp_Main.test.

Usage: python scripts/sensitivity_table.py [--data ETTh1] [--result result.jsonl]
One table per (data, seq_len, swept parameter). Runs are recognised by their --tag
'<param>-<value>' (see scripts/sensitivity.sh); the latest entry wins on reruns.
"""
import argparse
import json

PARAMS = {  # tag prefix -> (display name, value parser for sorting)
    'lw':     ('Local window', int),
    'stride': ('Stride', int),
    'ps':     ('Patch sizes', lambda v: [int(p) for p in v.split('.')]),
    'dm':     ('d_model', int),
    'depth':  ('Encoder depth', int),
    'lr':     ('Learning rate', float),
}

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=None, help='filter to one dataset')
parser.add_argument('--result', default='result.jsonl')
args = parser.parse_args()

results = {}  # (data, seq_len, param, value, pred_len) -> (mse, mae)
with open(args.result) as f:
    for line in f:
        r = json.loads(line)
        param, _, value = (r.get('tag') or '').partition('-')
        if param in PARAMS and r['abla_type'] == 'full' and args.data in (None, r['data']):
            results[(r['data'], r['seq_len'], param, value, r['pred_len'])] = (r['mse'], r['mae'])

for data, sl, param in sorted({k[:3] for k in results}, key=lambda k: (k[0], k[1], list(PARAMS).index(k[2]))):
    name, parse = PARAMS[param]
    keys = [k for k in results if k[:3] == (data, sl, param)]
    values = sorted({k[3] for k in keys}, key=parse)
    pred_lens = sorted({k[4] for k in keys})
    print(f'\n### {data} — seq_len {sl} — {name}\n')
    print(f'| {name} | ' + ' | '.join(f'{pl} MSE | {pl} MAE' for pl in pred_lens) + ' | Avg MSE | Avg MAE |')
    print('| --- |' + ' ---: |' * (2 * len(pred_lens) + 2))
    rows = {}
    for v in values:
        cells = [results.get((data, sl, param, v, pl)) for pl in pred_lens]
        avg = None if None in cells else tuple(sum(c[i] for c in cells) / len(cells) for i in (0, 1))
        rows[v] = (cells, avg)
    best = min((r[1][0] for r in rows.values() if r[1]), default=None)
    for v, (cells, avg) in rows.items():
        out = [f'{c[0]:.3f} | {c[1]:.3f}' if c else '— | —' for c in cells]
        avg_s = '— | —' if avg is None else f'{avg[0]:.3f} | {avg[1]:.3f}'
        if avg and avg[0] == best:
            avg_s = f'**{avg[0]:.3f}** | **{avg[1]:.3f}**'
        print(f"| {v.replace('.', ', ')} | " + ' | '.join(out) + f' | {avg_s} |')
