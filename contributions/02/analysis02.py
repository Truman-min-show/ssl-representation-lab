#!/usr/bin/env python3
"""Verify the four exported CIFAR-100 MAE runs and plot missing PNGs.

  python contributions/02/analysis02.py --root contributions/02
  python contributions/02/analysis02.py --inspect
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

RUNS = ['cf_mae_raw', 'cf_mae_lp', 'cf_mae_r8', 'cf_mae_r16']
COLORS = {'cf_mae_raw':'#475569','cf_mae_lp':'#2563eb','cf_mae_r8':'#d97706','cf_mae_r16':'#15803d'}


def load_json(p):
    with p.open(encoding='utf-8') as f:
        return json.load(f)


def read_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check(ok, source):
    if not ok:
        raise ValueError(f'Inconsistent evidence: {source}')


def xy_rows(p, x, y, count):
    rows = read_csv(p)
    xy = [(int(r[x]), float(r[y])) for r in rows]
    check([i for i, _ in xy] == list(range(1, count + 1)), p)
    check(all(0 <= v <= 1 + 1e-12 for _, v in xy), p)
    return xy


def verify(root):
    summary = load_json(root/'summary.json')
    manifest = summary['manifest']
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    check(summary['packet'] == manifest['packet'] == 'cf_mae' and
          summary['owner'] == '02' and summary['operator'] == '01' and
          summary['mode'] == manifest['mode'] == 'trial' and
          summary['manifest_sha256'] == digest and
          summary['code_version'] == 'archive-' + manifest['release_sha256'], 'summary.json')
    entries = {r['id']: r for r in summary['runs']}
    check(len(summary['runs']) == 4 and set(entries) == set(RUNS), 'run IDs')
    curve, spectrum = {}, {}
    for name in RUNS:
        d = root/name
        run = load_json(d/'run.json')
        entry = entries[name]
        check(run['id'] == name and run['synthetic'] is False and
              run['seed'] == manifest['seed'] and
              run['n_val'] == entry['n_val'] == manifest['datasets']['cf']['n_val'] and
              all(run[k] == summary[k] for k in ('operator', 'mode', 'manifest_sha256', 'code_version')),
              d/'run.json')
        rows = read_csv(d/'stats.csv')
        stats = {r['metric']: float(r['value']) for r in rows}
        metrics = entry['metrics']
        check(len(stats) == len(rows) and len(metrics) == 15 and
              all(stats.get(k) == v for k, v in metrics.items()) and
              set(stats) == {k for k, v in metrics.items() if v is not None} |
              {'norm_std', 'intra_pairs', 'inter_pairs'}, d/'stats.csv')
        spectrum[name] = xy_rows(d/'spectrum.csv', 'k', 'cumulative_energy', run['feature_dim'])
        values = [v for _, v in spectrum[name]]
        check(values == sorted(values) and math.isclose(values[-1], 1) and
              all(math.isclose(values[k-1], metrics[f'feat_e{k}']) for k in (10, 50)),
              d/'spectrum.csv')
        if name != RUNS[0]:
            curve[name] = xy_rows(d/'curve.csv', 'epoch', 'val_top1', run['epochs'])
            check(run['selection'] == 'last' and run['reference'] == RUNS[0] and
                  curve[name][-1][1] == run['validation_top1'] == metrics['top1'], d/'curve.csv')
        print(f"[OK] {name}: operator={run['operator']} val_top1={metrics['top1']} E10={metrics['feat_e10']:.6f}")
    return curve, spectrum


def make_plot(root, file_name, records, xlabel, ylabel, title):
    path = root/file_name
    if path.exists():
        print(f'[SKIP] {path} already exists')
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[WARN] matplotlib is absent; no png created')
        return
    fig,ax=plt.subplots(figsize=(8,5))
    for name,xy in records.items():
        if xy:
            ax.plot([x for x,_ in xy],[y for _,y in xy],label=name.replace('cf_mae_',''),color=COLORS[name],linewidth=1.8)
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    with path.open('xb') as out:
        fig.savefig(out, format='png', dpi=180)
    print(f'[OK] wrote {path}')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--inspect', action='store_true', help='only show input columns and JSON keys')
    args = p.parse_args()
    root = args.root
    if args.inspect:
        for name in RUNS:
            d = root/name
            print(f"[{name}] run keys:", list(load_json(d/'run.json')))
            for file in sorted(d.glob('*.csv')):
                rows = read_csv(file)
                print(' ', file.name, len(rows), 'rows', list(rows[0]) if rows else [])
        return
    curve, spectrum = verify(root)
    make_plot(root, 'curve.png', curve, 'Epoch', 'Validation Top-1 (as stored)', 'CIFAR-100 MAE: validation accuracy')
    make_plot(root, 'spectrum.png', spectrum, 'Component rank', 'Cumulative spectral energy (as stored)', 'CIFAR-100 MAE: feature spectrum')


if __name__ == '__main__':
    main()
