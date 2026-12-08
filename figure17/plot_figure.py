#!/usr/bin/env python3
"""Plot Figure 17 (UPS: uncoordinated vs cooperative IAA decompression over threads).

Reads results.csv files written by build/ups_threads (one run directory per thread count,
collected by run_all.sh into summary.csv) and draws per-query latency = 1e6 / mean batch QPS,
the definition used for the original figure (final_ups_optimization_v3.pdf).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import numpy as np

CM = 1 / 2.54
METHODS = [('ups_uncoordinated', 'Uncoordinated', '#8B8B8B'),
           ('ups_cooperative', 'Cooperative', '#4878A8')]


def load(summary):
    rows = list(csv.DictReader(open(summary)))
    threads = sorted({int(r['threads']) for r in rows})
    lat = {m: [] for m, _, _ in METHODS}
    for t in threads:
        for m, _, _ in METHODS:
            r = [r for r in rows if int(r['threads']) == t and r['method'] == m]
            if len(r) != 1:
                raise SystemExit(f'{summary}: expected one {m} row for {t} threads, found {len(r)}')
            lat[m].append(1e6 / float(r[0]['mean_batch_qps']))
    return threads, lat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='output path without extension')
    args = ap.parse_args()
    threads, lat = load(args.summary)

    plt.rcParams.update({
        'font.size': 12, 'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.linewidth': 0.6,
        'xtick.labelsize': 11, 'ytick.labelsize': 11, 'figure.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04, 'pdf.fonttype': 42,
    })
    fig, ax = plt.subplots(figsize=(7.5 * CM, 5.0 * CM))
    x = np.arange(len(threads))
    w = 0.38
    for i, (m, _, color) in enumerate(METHODS):
        ax.bar(x + (i - 0.5) * w, lat[m], w, color=color, alpha=0.85,
               edgecolor='#222222', linewidth=0.6, zorder=3)
    ax.set_yscale('log')
    ax.set_ylabel('Per-query Latency\n(µs, log)', fontsize=12)
    ax.set_xlabel('Number of Threads', fontsize=12, labelpad=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in threads])
    lo = min(min(v) for v in lat.values())
    hi = max(max(v) for v in lat.values())
    ax.set_ylim(lo * 0.55, hi * 2.8)
    ticks = [t for t in (20, 50, 100, 200, 500, 1000, 2000, 5000) if lo * 0.55 <= t <= hi * 2.8]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t:,}' for t in ticks])
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs='auto', numticks=50))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(axis='y', which='major', alpha=0.20, zorder=0)
    ax.grid(axis='y', which='minor', alpha=0.35, linestyle=':', linewidth=0.3, zorder=0)
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.legend(handles=[Patch(facecolor=c, alpha=0.85, edgecolor='#222222', label=l) for _, l, c in METHODS],
              loc='lower center', bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False,
              handlelength=1.0, handletextpad=0.3, columnspacing=0.8, fontsize=11)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out}.{ext}')
    print(f'Wrote {args.out}.pdf/.png')
    for t, a, b in zip(threads, lat['ups_uncoordinated'], lat['ups_cooperative']):
        print(f'  {t:>2} threads: uncoordinated {a:8.1f} us  cooperative {b:8.1f} us')


if __name__ == '__main__':
    main()
