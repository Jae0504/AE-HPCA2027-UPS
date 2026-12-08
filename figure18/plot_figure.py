#!/usr/bin/env python3
"""Plot Figure 18 (UPS multi-thread scalability against Overlay-Only).

Reads summary.csv from run_all.sh: QPS bars (mean batch QPS) for Overlay-Only and UPS per thread
count, and the UPS / Overlay-Only QPS ratio on the right axis.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

CM = 1 / 2.54
C_OL, C_UPS, C_RATIO = '#D4915E', '#4878A8', '#1B2A4A'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='output path without extension')
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.summary)))
    threads = sorted({int(r['threads']) for r in rows})

    def qps(method):
        out = []
        for t in threads:
            r = [r for r in rows if int(r['threads']) == t and r['method'] == method]
            if len(r) != 1:
                raise SystemExit(f'{args.summary}: expected one {method} row for {t} threads')
            out.append(float(r[0]['mean_batch_qps']))
        return out
    ol, ups = qps('overlay_only'), qps('ups_cooperative')
    ratio = [u / o for u, o in zip(ups, ol)]

    plt.rcParams.update({
        'font.size': 12, 'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.linewidth': 0.6,
        'xtick.labelsize': 11, 'ytick.labelsize': 11, 'figure.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04, 'pdf.fonttype': 42,
    })
    fig, ax = plt.subplots(figsize=(7.5 * CM, 5.0 * CM))
    x = np.arange(len(threads))
    w = 0.36
    ax.bar(x - w / 2, ol, w, label='Overlay-Only', color=C_OL, edgecolor='#222222', linewidth=0.6, zorder=3)
    ax.bar(x + w / 2, ups, w, label='UPS', color=C_UPS, edgecolor='#222222', linewidth=0.6, zorder=3)
    ax.set_xlabel('Number of Threads', fontsize=12, labelpad=2)
    ax.set_ylabel('Queries per Second', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in threads])
    top = max(max(ol), max(ups))
    ax.set_ylim(0, top * 1.45)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: '0' if v == 0 else f'{v / 1000:g}k'))
    ax.grid(axis='y', which='major', alpha=0.20, zorder=0)
    ax.grid(axis='y', which='minor', alpha=0.35, linestyle=':', linewidth=0.3, zorder=0)
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)

    axr = ax.twinx()
    axr.plot(x, ratio, 'D-', color=C_RATIO, linewidth=1.2, markersize=4, zorder=5, clip_on=False)
    axr.set_ylabel('QPS Ratio', color=C_RATIO, labelpad=3, fontsize=12, fontweight='bold')
    axr.tick_params(axis='y', labelcolor=C_RATIO, labelsize=10)
    axr.set_ylim(0.55, 1.05)
    axr.axhline(y=1.0, color='gray', linestyle=':', linewidth=0.5, alpha=0.5)
    axr.axhspan(0.90, 1.0, alpha=0.04, color=C_RATIO, zorder=0)
    for i, r in enumerate(ratio):
        ax.text(x[i], top * (1.32 if i == 0 else 1.25), f'{r:.2f}', ha='center', va='bottom',
                fontsize=10, color=C_RATIO, fontweight='bold')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False,
              handlelength=0.8, handletextpad=0.3, columnspacing=0.6, fontsize=10)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out}.{ext}')
    print(f'Wrote {args.out}.pdf/.png')
    for t, o, u, r in zip(threads, ol, ups, ratio):
        print(f'  {t:>2} threads: Overlay-Only {o:8.0f} QPS  UPS {u:8.0f} QPS  ratio {r:.2f}')


if __name__ == '__main__':
    main()
