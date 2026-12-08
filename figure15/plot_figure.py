#!/usr/bin/env python3
"""Render the requested five methods using the unchanged original plot code."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import plot_qps_recall_8panel as original
from run_experiments import METHOD_KEYS, METHODS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True, help='a run directory from run_all.sh')
    parser.add_argument('--out-dir', type=Path, help='default: --data-dir')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    args.out_dir = args.out_dir or args.data_dir
    selected = [METHOD_KEYS[m] for m in args.methods]
    original.METHOD_ORDER[:] = selected
    series = {}
    for dataset, _ in original.DATASET_LAYOUT:
        rows = original.load_dataset_rows(dataset, str(args.data_dir / dataset / 'orig_out'))
        rows = [r for r in rows if r['method'] in selected]
        if not args.allow_partial:
            conditions = ('0.1', '0.6') if dataset == 'arxive' else ('1', '10')
            for selectivity in conditions:
                for method in selected:
                    if not any(r['method'] == method and str(r['selectivity_pct']) == selectivity for r in rows):
                        raise ValueError(f'Missing series: {dataset}/{selectivity}/{method}')
        series[dataset] = original.build_series(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    original.plot_figure(series, str(args.out_dir / 'qps_recall_5methods.png'))
    (args.out_dir / 'plot_inputs.json').write_text(json.dumps(dict(data_dir=str(args.data_dir.resolve()),
                    methods=args.methods, original_plot='plot_qps_recall_8panel.py'), indent=2) + '\n')
    print(args.out_dir / 'qps_recall_5methods.pdf')


if __name__ == '__main__':
    main()
