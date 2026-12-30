#!/usr/bin/env python3
"""Summarise already exported cf_mae evidence, without training or changing originals.

Usage:
  python analysis02_supplement.py --root contributions/02
  python analysis02_supplement.py --root contributions/02 --inspect

Optional: matplotlib for PNGs. The script prints available CSV column names and
requires explicit --curve-x/--curve-y or --spectrum-x/--spectrum-y when ambiguous.
Missing data produce warnings, never made-up numerical results.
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
    if not p.is_file(): return None
    with p.open(encoding='utf-8') as f: return json.load(f)


def read_csv(p):
    if not p.is_file(): return []
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def col(columns, specified, names, kind):
    if specified:
        if specified not in columns:
            raise ValueError(f'{kind} field {specified!r} absent; available {columns}')
        return specified
    lower={x.casefold():x for x in columns}
    for name in names:
        if name.casefold() in lower:return lower[name.casefold()]
    return None


def xy_rows(p, x_override, y_override, x_names, y_names):
    rows=read_csv(p)
    if not rows: return None, f'No rows in {p}'
    columns=list(rows[0])
    x=col(columns,x_override,x_names,'x');y=col(columns,y_override,y_names,'y')
    if not x or not y:return None, f'Cannot infer x/y from {p}: columns={columns}'
    xy=[]
    for row in rows:
        try:
            a=float(row[x]); b=float(row[y])
            if math.isfinite(a) and math.isfinite(b):xy.append((a,b))
        except (ValueError,TypeError,KeyError):pass
    return sorted(xy), None


def make_plot(root, file_name, records, xlabel, ylabel, title):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[WARN] matplotlib is absent; no png created')
        return False
    fig,ax=plt.subplots(figsize=(8,5))
    for name,xy in records.items():
        if xy:
            ax.plot([x for x,_ in xy],[y for _,y in xy],label=name.replace('cf_mae_',''),color=COLORS[name],linewidth=1.8)
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    path=root/file_name
    if path.exists():
        print(f'[SKIP] {path} already exists; not overwriting')
    else:
        fig.savefig(path,dpi=180)
        print(f'[OK] wrote {path}')
    plt.close(fig)
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('contributions/02'))
    p.add_argument('--inspect',action='store_true',help='only show input columns and JSON keys')
    p.add_argument('--curve-x');p.add_argument('--curve-y')
    p.add_argument('--spectrum-x');p.add_argument('--spectrum-y')
    args=p.parse_args();root=args.root
    if not root.is_dir():raise SystemExit(f'Not found: {root}; put the exported four run directories here first')
    entries=[]
    for name in RUNS:
        d=root/name
        run=load_json(d/'run.json')
        print(f'\n[{name}] run.json={bool(run)}')
        if isinstance(run,dict):print('  run keys:',list(run))
        for base in ['curve.csv','spectrum.csv','stats.csv','head_spectrum.csv']:
            file=d/base; rows=read_csv(file)
            print(' ',base,':',len(rows),'rows',list(rows[0]) if rows else 'missing/empty')
        if not run:continue
        src={f.name:sha256(f) for f in sorted(d.iterdir()) if f.is_file() and f.suffix in ('.json','.csv')}
        entries.append({'id':name,'metrics':run.get('metrics'),
                        'final_test':run.get('final_test'),
                        'calibration':run.get('calibration'),
                        'lp_check':run.get('lp_check'),
                        'source_sha256':src})
    if args.inspect:return
    if len(entries)!=4:
        print('[WARN] fewer than four run.json files; no summary.json created')
    else:
        dest=root/'summary.json'
        summary={'format':'02 supplementary summary v1; not the repository official packet schema',
                 'packet_id':'cf_mae','runs':entries,
                 'metric_note':'Missing values are null and must not be interpreted as zero. Validate run.json metrics against official exports.'}
        if dest.exists():print('[SKIP] summary.json exists, not overwriting:',dest)
        else:
            dest.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print('[OK] wrote',dest)
    curve={}
    for name in RUNS[1:]:
        xy,err=xy_rows(root/name/'curve.csv',args.curve_x,args.curve_y,
                       ['epoch','step','round'],['val_top1','val_top1_accuracy','val_acc','validation_top1','validation_accuracy','accuracy_val'])
        if err:print('[WARN]',err)
        elif xy:curve[name]=xy
    if curve:make_plot(root,'curve.png',curve,'Epoch','Validation Top-1 (as stored)','CIFAR-100 MAE: validation accuracy')
    spectrum={}
    for name in RUNS:
        xy,err=xy_rows(root/name/'spectrum.csv',args.spectrum_x,args.spectrum_y,
                       ['rank','component','index','k'],['cumulative_energy','cumulative_energy_ratio','cum_energy','cumulative_ratio','energy_cumulative'])
        if err:print('[WARN]',err)
        elif xy:spectrum[name]=xy
    if spectrum:make_plot(root,'spectrum.png',spectrum,'Component rank','Cumulative spectral energy (as stored)','CIFAR-100 MAE: feature spectrum')
    print('\nReview generated figures for units, metric semantics, end epochs and input completeness before PR.')
    print('This script does NOT create findings02.md or review02.md without actual verified numbers.')

if __name__=='__main__':main()
