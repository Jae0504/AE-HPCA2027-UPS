#!/usr/bin/env python3
"""Print Table 5 (energy per query, J) from a run's energy_repeats.csv, next to the paper's values.

Each cell is the mean over repeats of (search-call package energy / queries); the spread column
gives min-max over repeats as a percentage of the mean.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
ORDER = ['sift1m_pct1', 'sift1b_pct1', 'laion_pct1', 'hnm_pct1', 'arxiv_EPTCS',
         'sift1m_pct10', 'sift1b_pct10', 'laion_pct10', 'hnm_pct10', 'arxiv_null']
LABEL = dict(sift1m='SIFT1M', sift1b='SIFT1B', laion='LAION', hnm='H&M', arxiv='arXiv')
METHODS = ['overlay-only', 'overlay-sw', 'ups']


def fmt(x):
    return '-' if x is None else f'{x:.3g}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--config', type=Path, default=ROOT / 'configs/table5.json')
    args = ap.parse_args()
    paper = json.loads(args.config.read_text())['paper']['values']
    cells = defaultdict(list)
    meta = {}
    for r in csv.DictReader((args.run_dir / 'energy_repeats.csv').open()):
        cells[(r['condition'], r['method'])].append(float(r['energy_j_per_query']))
        meta[r['condition']] = (r['dataset'], r['selectivity_pct'], r['ef'])
    rows = []
    for cond in [c for c in ORDER if c in meta]:
        ds, sel, ef = meta[cond]
        row = dict(selectivity=f'{float(sel):g}%', dataset=LABEL[ds], condition=cond, ef=ef)
        for m in METHODS:
            v = cells.get((cond, m))
            mean = statistics.mean(v) if v else None
            row[m] = mean
            row[m + '_spread_pct'] = (max(v) - min(v)) / mean * 100 if v and mean else None
            row[m + '_paper'] = paper.get(cond, {}).get(m)
        o, u = row['overlay-only'], row['ups']
        row['ups_over_overlay_only'] = u / o if o and u else None
        po, pu = row['overlay-only_paper'], row['ups_paper']
        row['paper_ups_over_overlay_only'] = pu / po if po and pu else None
        rows.append(row)
    with (args.run_dir / 'table5.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('Energy/query (J), search call only. "measured (paper)"; spread = min-max over repeats.')
    print('| Selectivity | Dataset | ef | Overlay-Only | Overlay-SW | UPS | UPS/OO measured (paper) | max spread |')
    print('|---|---|---|---|---|---|---|---|')
    for r in rows:
        spread = max((r[m + '_spread_pct'] or 0) for m in METHODS)
        print(f"| {r['selectivity']} | {r['dataset']} | {r['ef']} | "
              + ' | '.join(f"{fmt(r[m])} ({fmt(r[m + '_paper'])})" for m in METHODS)
              + f" | {fmt(r['ups_over_overlay_only'])} ({fmt(r['paper_ups_over_overlay_only'])}) | {spread:.0f}% |")


if __name__ == '__main__':
    main()
