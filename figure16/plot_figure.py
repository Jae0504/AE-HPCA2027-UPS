#!/usr/bin/env python3
"""Plot measured decomposition in Figure 12's style; grouped figures are 4 cm tall.

Figure 16 artifact copy of plot_stacked_figure12_style.py. Changes from the original:
--input (a run's summary.csv) and --output are required; the external
style-reference directories are optional (the retained canvas metadata is used);
MPLCONFIGDIR is no longer forced. Plotting code and styling are unchanged.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'Figure 12 (latency based on threshold)'
GROUPED_AXIS_REFERENCE = ROOT / 'Figure 6 (Normalized sizeof overlay)_w_arxiv'
CANVAS_METADATA = ROOT / 'figure12_style_canvas.json'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from PIL import Image

DATASETS = [('sift1m', 'SIFT1M'), ('sift1b', 'SIFT1B'), ('laion', 'LAION'),
            ('hnm', 'H&M'), ('arxiv', 'arXiv')]
COMPONENTS = [
    ('graph_ns', 'Graph Traversal', 'Graph traversal, distance calculation and sorting', '#4878A8'),
    ('iaa_completion_wait_ns', '(TB) Wait', 'Immediate IAA wait', '#6BAED6'),
    ('job_issue_wq_ns', '(TB, FID) Submit', 'IAA job issue and submission backpressure', '#F2C94C'),
    ('sync_cpu_ns', 'Synchronization', 'Workload-aware synchronization', '#222222'),
    ('other_ns', 'Others', 'Other search work', '#888888'),
]


def fingerprint(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def reference_canvas():
    pdf = REFERENCE / 'out/sync_breakdown.pdf'
    if not pdf.exists():
        retained = json.loads(CANVAS_METADATA.read_text())
        return tuple(retained['figure_inches']), tuple(retained['png_pixels']), retained['dpi']
    match = re.search(rb'/MediaBox\s*\[([^\]]+)\]', pdf.read_bytes())
    if not match:
        raise ValueError('Cannot read the reference PDF MediaBox')
    x0, y0, x1, y1 = map(float, match.group(1).split())
    inches = ((x1 - x0) / 72, (y1 - y0) / 72)
    with Image.open(REFERENCE / 'out/sync_breakdown.png') as png:
        pixels = png.size
        dpi = round(png.info['dpi'][0])
    return inches, pixels, dpi


def load_data(path):
    with path.open(newline='') as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 10, 'Expected two conditions for each of five datasets'
    for row in data:
        total = int(row['total_search_ns'])
        ns = [int(row[key]) for key, *_ in COMPONENTS]
        assert total > 0 and all(n >= 0 for n in ns) and sum(ns) == total
        if 'measurement_schema_version' in row:
            assert row['measurement_schema_version'] == '2'
        else:
            # Exported plot CSVs retain all five counters, but omit the schema tag.
            assert {'plotted_x', 'plotted_scale', 'plotted_total'} <= row.keys(), \
                'Expected a version-2 summary or an exported decomposition CSV'
        for (key, *_), n in zip(COMPONENTS, ns):
            assert math.isclose(float(row[key.replace('_ns', '_pct')]),
                                100 * n / total, rel_tol=1e-10, abs_tol=1e-10)
    return data


def select(data, pct):
    condition = 'EPTCS' if pct == 1 else 'null'
    selected = []
    for dataset, _ in DATASETS:
        matches = [r for r in data if r['dataset'] == dataset and
                   (r['condition'] == condition if dataset == 'arxiv'
                    else math.isclose(float(r['selectivity_pct']), pct))]
        assert len(matches) == 1, (dataset, pct)
        selected.append(matches[0])
    return selected


def value(row, key, scale):
    if scale == 'percent':
        return 100 * int(row[key]) / int(row['total_search_ns'])
    count = int(row['queries_per_process']) * int(row['repeats'])
    return int(row[key]) / count / 1e6


def plot_record(row):
    record = {key: row[key] for key in
              ('dataset', 'condition', 'selectivity_pct', 'efSearch', 'recall_at_10',
               'queries_per_process', 'repeats', 'source_run', 'source_hostname')}
    for key, *_ in COMPONENTS:
        record[key] = int(row[key])
        record[key.replace('_ns', '_pct')] = value(row, key, 'percent')
        record[key.replace('_ns', '_mean_ms')] = value(row, key, 'latency')
    record['total_search_ns'] = int(row['total_search_ns'])
    record['mean_query_ms'] = float(row['mean_query_ms'])
    return record


def average_pair(left, right):
    assert left['dataset'] == right['dataset']
    record = {'dataset': left['dataset'], 'condition': 'average',
              'percentage_aggregation': 'Arithmetic mean of the two condition percentages',
              'condition_1_weight': .5, 'condition_2_weight': .5}
    for index, source in enumerate((left, right), start=1):
        for key, val in source.items():
            if key != 'dataset':
                record[f'condition_{index}_{key}'] = val
    for key, *_ in COMPONENTS:
        for suffix in ('_pct', '_mean_ms'):
            column = key.replace('_ns', suffix)
            record[column] = (left[column] + right[column]) / 2
    record['mean_query_ms'] = (left['mean_query_ms'] + right['mean_query_ms']) / 2
    assert math.isclose(sum(record[key.replace('_ns', '_pct')] for key, *_ in COMPONENTS),
                        100, abs_tol=1e-10)
    return record


def render(data, pcts, scale, output, inches, pixels, dpi, average=False, input_path=None):
    grouped = len(pcts) == 2 and not average
    selected = [[plot_record(row) for row in select(data, pct)] for pct in pcts]
    if average:
        assert pcts == [1, 10]
        selected = [[average_pair(left, right) for left, right in zip(*selected)]]
    fig, ax = plt.subplots(figsize=inches, dpi=dpi)
    fig.subplots_adjust(left=.102, right=.995, bottom=.26, top=.86)
    plotted = []
    for group, rows in enumerate(selected):
        for index, row in enumerate(rows):
            # Figure 6 uses equally spaced bar centers, including across groups.
            x = index + (-.25 if group == 0 else .25) if grouped else index
            width = .5 / 1.7 if grouped else .58
            bottom = 0.
            record = dict(row)
            record.update(plotted_x=x, plotted_scale=scale)
            if grouped:
                record['display_selectivity'] = (('0.1%' if group == 0 else '0.6%')
                    if row['dataset'] == 'arxiv' else f'{pcts[group]}%')
            for key, _, _, color in COMPONENTS:
                height = record[key.replace('_ns', '_pct' if scale == 'percent' else '_mean_ms')]
                ax.bar(x, height, width=width, bottom=bottom, color=color,
                       edgecolor='#222', linewidth=.4)
                bottom += height
            record['plotted_total'] = bottom
            plotted.append(record)

    if grouped:
        # Figure 6's two label rows: per-bar conditions, then dataset groups.
        ax.set_xticks([])
        ax.tick_params(axis='x', which='both', length=0)
        for record in plotted:
            ax.text(record['plotted_x'], -.03, record['display_selectivity'],
                    ha='center', va='top', fontsize=9, fontweight='bold',
                    fontfamily='Arial', transform=ax.get_xaxis_transform(), clip_on=False)
        for index, (_, name) in enumerate(DATASETS):
            ax.text(index, -.28, name, ha='center', va='top', fontsize=12,
                    fontweight='bold', fontfamily='Arial',
                    transform=ax.get_xaxis_transform(), clip_on=False)
        for boundary in range(len(DATASETS) + 1):
            ax.axvline(boundary - .5, color='black', linewidth=.8,
                       ymin=-.44, ymax=-.0004, clip_on=False)
        ax.set_xlim(-.5, len(DATASETS) - .5)
    else:
        ax.set_xticks(range(len(DATASETS)), [name for _, name in DATASETS],
                      fontsize=12, fontweight='bold', fontfamily='Arial')
        ax.tick_params(axis='x', pad=2)
    ax.tick_params(axis='y', labelsize=12)
    for label in ax.get_yticklabels():
        label.set_fontfamily('Arial')
        label.set_fontweight('bold')
    if scale == 'percent':
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(MultipleLocator(25))
        ax.set_ylabel('Time (%)', fontsize=12, fontweight='bold', labelpad=2)
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Latency (ms)', fontsize=12, fontweight='bold', labelpad=2)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(axis='y', which='major', linestyle='-', alpha=.3, linewidth=.6)
    ax.grid(axis='y', which='minor', linestyle=':', alpha=.2, linewidth=.4)
    ax.set_axisbelow(True)
    if average:
        suffix = 'average'
    elif grouped:
        suffix = 'all_conditions'
    else:
        suffix = f'{pcts[0]}pct'
    if not grouped:
        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold', labelpad=6)

    legend = fig.legend(handles=[Patch(color=color, label=label)
                                 for _, label, _, color in COMPONENTS],
        loc='upper center', bbox_to_anchor=(.54, .995), ncol=5,
        prop={'family': 'Arial', 'size': 12, 'weight': 'bold'},
        frameon=False, handlelength=.55, handleheight=.8,
        handletextpad=.2, columnspacing=.4, borderaxespad=0.)
    # Keep the current handle width and center a square in the existing legend row.
    for handle in legend.get_patches():
        side = handle.get_width()
        handle.set_y(handle.get_y() + (handle.get_height() - side) / 2)
        handle.set_height(side)
    fig.canvas.draw()
    bounds = legend.get_window_extent()
    # Keep the 12pt reference font while fitting the extra legend entry.
    if bounds.x0 < 0 or bounds.x1 > pixels[0]:
        legend.set_bbox_to_anchor((.5, .995))
        fig.canvas.draw()
        bounds = legend.get_window_extent()
    assert (bounds.x0 >= 0 and bounds.x1 <= pixels[0]
            and bounds.y0 >= 0 and bounds.y1 <= pixels[1]), 'Legend exceeds the fixed canvas'
    # Keep the legend clear of the axes without changing the exported canvas.
    legend_gap = 4 * dpi / 72
    fig.subplots_adjust(top=min(.86, (bounds.y0 - legend_gap) / pixels[1]))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axis_text = [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
    for text in axis_text:
        box = text.get_window_extent(renderer)
        # Locator may produce hidden ticks outside the data interval.
        if text in ax.get_yticklabels() and not (0 <= box.y0 + box.height/2 <= pixels[1]):
            continue
        assert box.x0 >= -1 and box.x1 <= pixels[0] + 1 and box.y0 >= -1, (text.get_text(), box)
    stem = output / f'query_time_decomposition_{suffix}_{scale}'
    files = []
    for extension in ('png', 'pdf', 'svg'):
        target = stem.with_suffix('.' + extension)
        fig.savefig(target, dpi=dpi, facecolor='white', bbox_inches=None)
        files.append(fingerprint(target))
    axes_position = list(ax.get_position().bounds)
    plt.close(fig)
    with Image.open(stem.with_suffix('.png')) as image:
        assert image.size == pixels, (image.size, pixels)
    csv_path = stem.with_suffix('.csv')
    # An exported plot CSV can also be the input; keep that source unchanged.
    if input_path is None or csv_path.resolve() != input_path.resolve():
        with csv_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(plotted[0]))
            writer.writeheader()
            writer.writerows(plotted)
    files.append(fingerprint(csv_path))
    return {'conditions': pcts, 'equal_condition_average': average,
            'rows': len(plotted), 'axes_position_fraction': axes_position, 'files': files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='Version-2 summary CSV or previously exported decomposition CSV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', choices=('percent', 'latency'), default='percent')
    parser.add_argument('--layout', choices=('separate', 'first', 'grouped', 'average'), default='grouped')
    parser.add_argument('--height-cm', type=float,
                        help='Figure height in cm; defaults to 4 for grouped figures and the reference height otherwise')
    args = parser.parse_args()
    if args.height_cm is not None and (not math.isfinite(args.height_cm) or args.height_cm <= 0):
        parser.error('--height-cm must be a positive finite number')
    data = load_data(args.input)
    inches, pixels, dpi = reference_canvas()
    reference_inches = inches
    height_cm = args.height_cm if args.height_cm is not None else (4.0 if args.layout == 'grouped' else None)
    if height_cm is not None:
        inches = (inches[0], height_cm / 2.54)
        pixels = (pixels[0], int(inches[1] * dpi))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 12, 'font.weight': 'bold',
                         'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    groups = [[1], [10]] if args.layout == 'separate' else [[1]] if args.layout == 'first' else [[1, 10]]
    artifacts = [render(data, pcts, args.scale, args.output, inches, pixels, dpi,
                        average=args.layout == 'average', input_path=args.input) for pcts in groups]
    manifest = {
        'input': fingerprint(args.input), 'script': fingerprint(Path(__file__)),
        'style_reference': (fingerprint(REFERENCE / 'plot_sync_breakdown.py')
                            if (REFERENCE / 'plot_sync_breakdown.py').exists()
                            else json.loads(CANVAS_METADATA.read_text())['style_reference']),
        'canvas_reference': (fingerprint(REFERENCE / 'out/sync_breakdown.pdf')
                             if (REFERENCE / 'out/sync_breakdown.pdf').exists()
                             else json.loads(CANVAS_METADATA.read_text())['canvas_reference']),
        'original_canvas_available': (REFERENCE / 'out/sync_breakdown.pdf').exists(),
        'retained_canvas_metadata': fingerprint(CANVAS_METADATA) if CANVAS_METADATA.exists() else None,
        'figure_inches': inches, 'figure_cm': [v * 2.54 for v in inches],
        'reference_figure_inches': reference_inches, 'height_override_cm': height_cm,
        'png_pixels': pixels, 'dpi': dpi, 'font': 'Arial Bold', 'font_pt': 12,
        'x_axis_title': '' if args.layout == 'grouped' else 'Dataset',
        'grouped_axis_reference': (fingerprint(GROUPED_AXIS_REFERENCE / 'plot_compression.py')
                                   if args.layout == 'grouped'
                                   and (GROUPED_AXIS_REFERENCE / 'plot_compression.py').exists() else None),
        'scale': args.scale, 'layout': args.layout,
        'components': [{'column': k, 'legend': label, 'description': full, 'color': color}
                       for k, label, full, color in COMPONENTS],
        'notes': [
            (f'Keep the reference width and set the figure height to {height_cm:g} cm; '
             'font sizes and measured values are unchanged.' if height_cm is not None else
             'Match the exported reference canvas exactly: 452.88 x 141.12 PDF points / 1258 x 392 pixels.'),
            'Reference source nominal figsize is 16 x 5 cm; its existing export uses 6.29 x 1.96 inches.',
            'Each stack uses the exclusive measured category nanoseconds; no component is estimated.',
            'Post-search safety drain is excluded; instrumentation overhead is included.',
            'Source hosts, recall points and query counts differ across datasets; retained in the plotted CSV.',
            'arXiv EPTCS/null selectivities are 0.146%/0.555%, not 1%/10%.',
            'Grouped view labels arXiv EPTCS/null as 0.1%/0.6%, rounded to one decimal; '
            'the original selectivities and conditions are retained in the CSV.',
            'For the average figure, each component is the arithmetic mean of the two condition values (50:50). '
            'In percent mode, percentages are averaged after normalizing each condition separately. '
            'Mean milliseconds are averaged separately and retained as diagnostic CSV columns.',
        ],
        'artifacts': artifacts,
    }
    path = args.output / f'figure12_style_{args.layout}_{args.scale}.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'png_pixels': pixels,
                      'figure_inches': inches, 'figures': len(artifacts), 'manifest': str(path)}))


if __name__ == '__main__':
    main()
