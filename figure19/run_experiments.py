#!/usr/bin/env python3
"""Measure FID/TB compression for Figure 19 and plot the memory breakdown.

One benchmark process per dataset compresses its FID and TB with LZ4, QPL
software Deflate, and the IAA hardware path, and checks every round trip. The
per-dataset rows are merged into a CSV in the reference format, compared with
the reference CSV, and plotted.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from build import BINARY, build
from plot_figure import DATASET_ORDER, REFERENCE_CSV, get_bars, load_csv

ROOT = Path(__file__).resolve().parent
ALGORITHMS = ('LZ4', 'Deflate', 'IAA')
FIELDS = ['dataset', 'data_type', 'algorithm', 'chunk_size_kb', 'n_elements', 'original_bytes',
          'compressed_bytes', 'compression_ratio', 'compression_cycles', 'verified']
EXPECTED_ROWS = {(t, a) for t in ('tb', 'fid') for a in ALGORITHMS} | {('metadata', 'none')}
TB_BYTES_PER_NODE = 32
PATH_KEYS = {'manifest', 'payload'}
REQUIRES_PAYLOAD = {'laion'}  # LAION's numeric FIDs are compressed as float32 payload values


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return [r for r in csv.DictReader(stream) if r.get('dataset')]


def write_rows(path, rows, fields):
    """Reference format: one block per dataset, separated by a blank line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        previous = None
        for row in rows:
            if previous is not None and row['dataset'] != previous:
                stream.write('\n')
            writer.writerow(row)
            previous = row['dataset']


def resolve(cfg, parent):
    for d in cfg['datasets']:
        for key in PATH_KEYS & d.keys():
            value = os.path.expandvars(os.path.expanduser(d[key]))
            if '$' in value:
                raise ValueError(f'Unresolved environment variable: {value}')
            d[key] = str(Path(value) if Path(value).is_absolute() else (parent / value).resolve())
    return cfg


def input_problems(d):
    """Missing or mis-sized inputs: the manifest, every FID (8 + N bytes) and TB (8 + 32N bytes)."""
    manifest = Path(d['manifest'])
    if not manifest.is_file():
        return [f'{manifest}: missing']
    problems = []
    if d['name'] in REQUIRES_PAYLOAD and not d.get('payload'):
        problems.append(f'{d["name"]}: set "payload"')
    if d.get('payload') and not Path(d['payload']).is_file():
        problems.append(f'{d["payload"]}: missing')
    meta = json.loads(manifest.read_text())
    n = meta['n_elements']
    for attribute in meta['attributes']:
        for key, size in (('fid_file', 8 + n), ('tb_file', 8 + TB_BYTES_PER_NODE * n)):
            path = manifest.parent / attribute[key]
            if not path.is_file():
                problems.append(f'{path}: missing')
            elif path.stat().st_size != size:
                problems.append(f'{path}: {path.stat().st_size} bytes, expected {size}')
    return problems


def iaa_hardware(numa):
    """Enabled IAA devices with accessible user work queues (on the selected NUMA node)."""
    if not shutil.which('accel-config'):
        raise RuntimeError('IAA measurements require accel-config to verify the configured device')
    profile = json.loads(subprocess.check_output(['accel-config', 'list', '-i']) or b'[]')
    devices = [d for d in profile if d['dev'].startswith('iax') and d.get('state') == 'enabled'
               and (numa < 0 or d.get('numa_node') == numa)]
    queues = ['/dev/iax/' + w['dev'] for d in devices for g in d.get('groups', [])
              for w in g.get('grouped_workqueues', []) if w.get('state') == 'enabled' and w.get('type') == 'user']
    if not queues:
        where = f' on NUMA node {numa}' if numa >= 0 else ''
        raise RuntimeError(f'No enabled IAA user work queue{where}; configure the device first')
    for queue in queues:
        os.close(os.open(queue, os.O_RDWR))
    return dict(devices=sorted(d['dev'] for d in devices), queues=queues)


def check_rows(name, rows):
    found = {(r['data_type'], r['algorithm']) for r in rows}
    problems = []
    if {r['dataset'] for r in rows} != {name} or len(rows) != len(found) or found != EXPECTED_ROWS:
        problems.append(f'rows {sorted(found)}')
    problems += [f'{r["data_type"]}/{r["algorithm"]} round trip failed' for r in rows if r['verified'] != 'true']
    return problems


def compare(reference, measured):
    """Per-row and per-bar comparison with the reference CSV (datasets present in both)."""
    ref = {(r['dataset'], r['data_type'], r['algorithm']): r for r in reference}
    rows = []
    for r in measured:
        old = ref.get((r['dataset'], r['data_type'], r['algorithm']))
        if old:
            rows.append(dict(dataset=r['dataset'], data_type=r['data_type'], algorithm=r['algorithm'],
                             reference_chunk_size_kb=old['chunk_size_kb'], measured_chunk_size_kb=r['chunk_size_kb'],
                             reference_original_bytes=old['original_bytes'], measured_original_bytes=r['original_bytes'],
                             reference_compressed_bytes=old['compressed_bytes'],
                             measured_compressed_bytes=r['compressed_bytes']))
    bars = []
    datasets = {r['dataset'] for r in measured} & {r['dataset'] for r in reference}
    old_data, new_data = load_csv(REFERENCE_CSV), load_csv_rows(measured)
    for dataset in [d for d in DATASET_ORDER if d in datasets]:
        for bar, old, new in zip(('S1', 'S2', 'IAA'), get_bars(old_data, dataset), get_bars(new_data, dataset)):
            bars.append(dict(dataset=dataset, bar=bar,
                             reference_total=f'{sum(v for v, _ in old):.6f}',
                             measured_total=f'{sum(v for v, _ in new):.6f}'))
    return rows, bars


def load_csv_rows(rows):
    data = {}
    for r in rows:
        data.setdefault(r['dataset'], {}).setdefault(r['data_type'], {})[r['algorithm']] = dict(
            original_bytes=int(r['original_bytes']), compressed_bytes=int(r['compressed_bytes']),
            n_elements=int(r['n_elements']))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['run', 'plan', 'check'], default='run',
                        help='plan: print the commands; check: verify the input files only')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments.final.json')
    parser.add_argument('--datasets', nargs='+', choices=DATASET_ORDER, default=list(DATASET_ORDER))
    parser.add_argument('--numa', type=int, help='NUMA node of the IAA device; the benchmark runs on its '
                                                 'CPUs (default: config; -1 disables binding)')
    parser.add_argument('--jobs', type=int, default=2, help='Parallel jobs if QPL must be built')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--fill-missing-from-reference', action='store_true',
                        help='Plot a partial run by taking unmeasured datasets from the reference CSV')
    parser.add_argument('--binary', type=Path, default=BINARY, help=argparse.SUPPRESS)
    parser.add_argument('--skip-hardware-check', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = resolve(json.loads(args.config.read_text()), args.config.resolve().parent)
    if args.numa is not None:
        cfg['numa'] = args.numa
    if cfg['numa'] < -1 or args.jobs < 1:
        parser.error('--numa must be >= -1 and --jobs positive')
    configured = {d['name']: d for d in cfg['datasets']}
    if set(args.datasets) - configured.keys():
        parser.error(f'Not in the config: {sorted(set(args.datasets) - configured.keys())}')
    selected = [configured[name] for name in DATASET_ORDER if name in args.datasets]
    binding = ['numactl', f'--cpunodebind={cfg["numa"]}'] if cfg['numa'] >= 0 else []

    def command(d, out):
        return [*binding, str(args.binary), '--dataset', d['name'], '--manifest', d['manifest'],
                *(['--payload', d['payload']] if d.get('payload') else []),
                '--out', str(out / 'raw' / f'{d["name"]}.csv')]

    if args.mode == 'plan':
        out = args.out_dir or ROOT / 'out/<run>'
        print(json.dumps([dict(dataset=d['name'], command=command(d, Path(out))) for d in selected], indent=2))
        return
    problems = [p for d in selected for p in input_problems(d)]
    if problems:
        raise FileNotFoundError('Set dataset paths in the config:\n' + '\n'.join(problems))
    if args.mode == 'check':
        print(f'Input files exist for {len(selected)} datasets.')
        return
    if binding and not shutil.which('numactl'):
        raise RuntimeError('Install numactl, or pass --numa -1 to disable binding')
    hardware = None if args.skip_hardware_check else iaa_hardware(cfg['numa'])
    if not args.skip_build:
        build(args.jobs)

    out = (args.out_dir or ROOT / 'out' / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    provenance = dict(status='running', started_utc=utc(), hostname=platform.node(), configuration=cfg,
                      hardware=hardware, binary=str(args.binary), binary_sha256=sha(args.binary), commands=[])
    dump(out / 'run.json', provenance)

    measured, failures = [], []
    for d in selected:
        cmd = command(d, out)
        log = out / 'raw' / f'{d["name"]}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        record = dict(dataset=d['name'], argv=cmd, log=str(log.relative_to(out)), started_utc=utc())
        provenance['commands'].append(record)
        dump(out / 'run.json', provenance)
        print(f'[{d["name"]}] {" ".join(cmd)}', flush=True)
        with log.open('w') as stream:
            record['returncode'] = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
        record['finished_utc'] = utc()
        result = out / 'raw' / f'{d["name"]}.csv'
        rows = read_rows(result) if result.is_file() else []
        problems = ([f'exit status {record["returncode"]}'] if record['returncode'] else []) + check_rows(d['name'], rows)
        record['problems'] = problems
        if problems:
            failures.append(d['name'])
            print(f'[{d["name"]}] FAILED: {"; ".join(problems)} (see {log})', flush=True)
        else:
            measured += rows
    provenance.update(status='failed' if failures else 'complete', failed=failures, finished_utc=utc())
    dump(out / 'run.json', provenance)
    if not measured:
        raise SystemExit(f'No dataset completed; see {out}')

    merged = out / 'fid_tb_compression.csv'
    write_rows(merged, measured, FIELDS)
    reference = read_rows(REFERENCE_CSV)
    row_cmp, bar_cmp = compare(reference, measured)
    for name, rows in (('comparison_rows.csv', row_cmp), ('comparison_bars.csv', bar_cmp)):
        if not rows:
            continue
        with (out / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(f'Wrote {merged}', flush=True)

    plot_input = merged
    missing = [d for d in DATASET_ORDER if d not in {r['dataset'] for r in measured}]
    if missing and args.fill_missing_from_reference:
        plot_input = out / 'plot_input_with_reference.csv'
        rows = ([dict(r, origin='measured') for r in measured] +
                [dict(r, origin='reference') for r in reference if r['dataset'] in missing])
        rows.sort(key=lambda r: DATASET_ORDER.index(r['dataset']))
        write_rows(plot_input, rows, [*FIELDS, 'origin'])
        print(f'Plotting with reference rows for: {", ".join(missing)}', flush=True)
    elif missing:
        print(f'Not plotted: the figure needs all five datasets (missing {", ".join(missing)}); '
              'pass --fill-missing-from-reference to use reference rows for them.', flush=True)
        args.no_plot = True
    if not args.no_plot:
        subprocess.run([sys.executable, str(ROOT / 'plot_figure.py'), '--csv', str(plot_input),
                        '--output', str(out / 'figure/memory_breakdown.png')], check=True)
    if failures:
        raise SystemExit(f'Failed datasets: {", ".join(failures)}; see {out}/run.json')


if __name__ == '__main__':
    main()
