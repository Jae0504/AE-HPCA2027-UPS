#!/usr/bin/env python3
"""Measure the Figure 16 query-time decomposition and plot it from the new CSV.

Each dataset/condition runs fresh native control and profile processes. The
stacked bars use only the profile processes: per category, the exclusive
nanoseconds summed over every profiled query, divided by their summed search time.
"""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys

from build import ROOT, DATASETS, binary_name, build

CATEGORIES = ['graph_ns', 'iaa_completion_wait_ns', 'job_issue_wq_ns', 'sync_cpu_ns', 'other_ns']
PATH_KEYS = {'graph', 'queries', 'manifest', 'payload', 'fid', 'tb', 'gt', 'cache_root'}
LARGE = ('sift1b', 'arxiv')
# Keys of a SIFT1B/arXiv condition read by the resident harness; its cache marker stores them.
HARNESS_KEYS = ('name', 'dataset', 'n', 'dim', 'graph', 'queries', 'fid', 'tb', 'manifest', 'field',
                'gid', 'eligible', 'predicate', 'gt', 'gt_format', 'fid_block_bytes', 'tb_block_bytes')
ENV = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_DYNAMIC='FALSE')


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_paths(value, parent, key=''):
    if isinstance(value, dict):
        return {k: resolve_paths(v, parent, k) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_paths(v, parent, key) for v in value]
    if key in PATH_KEYS and isinstance(value, str) and value:
        value = os.path.expandvars(os.path.expanduser(value))
        if '$' in value:
            raise ValueError(f'Unresolved environment variable: {value}')
        path = Path(value)
        return str(path if path.is_absolute() else (parent / path).resolve())
    return value


def affinity(cpu, numa):
    return ([] if cpu < 0 and numa < 0 else ['numactl',
            *([f'--physcpubind={cpu}'] if cpu >= 0 else []),
            *([f'--membind={numa}'] if numa >= 0 else [])])


def iaa_hardware(cfg):
    """Verify the configured IAA topology (same check as Figure 15); nothing is reconfigured."""
    if cfg['numa'] < 0 or cfg['cpu'] < 0:
        raise RuntimeError('IAA measurements require explicit CPU and NUMA bindings')
    if not Path(f'/sys/devices/system/cpu/cpu{cfg["cpu"]}/node{cfg["numa"]}').exists():
        raise RuntimeError('The selected CPU does not belong to the selected NUMA node')
    if not shutil.which('accel-config'):
        raise RuntimeError('IAA measurements require accel-config to verify the configured topology')
    profile = json.loads(subprocess.check_output(['accel-config', 'list', '-i']))
    devices = [d for d in profile if d['dev'].startswith('iax') and d.get('state') == 'enabled'
               and d.get('numa_node') == cfg['numa']]
    engines, queues = set(), []
    for device in devices:
        for group in device.get('groups', []):
            available = [w for w in group.get('grouped_workqueues', [])
                         if w.get('state') == 'enabled' and w.get('type') == 'user']
            if available:
                engines.update(e['dev'] for e in group.get('grouped_engines', []))
                queues.extend('/dev/iax/' + w['dev'] for w in available)
    if len(engines) != cfg['expected_iaa_engines'] or not queues:
        raise RuntimeError(f'IAA engines on NUMA {cfg["numa"]}: {len(engines)}; '
                           f'expected {cfg["expected_iaa_engines"]} with enabled user queues')
    for queue in queues:
        os.close(os.open(queue, os.O_RDWR))
    return dict(engines=sorted(engines), queues=queues, devices=devices)


def required_files(c):
    if c['dataset'] in LARGE:
        return [c[k] for k in ('graph', 'queries', 'fid', 'tb', 'gt')]
    return [c[k] for k in ('graph', 'queries', 'manifest')] + ([c['payload']] if c.get('payload') else [])


def harness_condition(c):
    return {k: c[k] for k in HARNESS_KEYS}


def cache_dir(cfg, c):
    """Caches are keyed by every harness input, so a changed path or block size gets a new cache."""
    digest = hashlib.sha256(json.dumps(harness_condition(c), sort_keys=True).encode()).hexdigest()[:16]
    return Path(cfg['cache_root']) / f'{c["name"]}-{digest}'


def harness_config(cfg, c, path):
    dump(path, dict(k=cfg['k'], warmup=0, queries_by_dataset={c['dataset']: c['num_queries']},
                    cache_root=str(cache_dir(cfg, c)), conditions=[harness_condition(c)]))


def external_label_payload(graph, payload, destination):
    """Reorder an internal-node-order payload by external label (H&M recall reference only).

    The H&M FID/TB and payload rows follow HNSW internal IDs, while the native
    exact-search reference indexes payload rows by external label.
    """
    import numpy as np
    with Path(graph).open('rb') as stream:
        header = struct.unpack('<6QiI3QdQ', stream.read(96))
    n, stride, label_offset = header[2], header[3], header[4]
    data = np.memmap(graph, dtype='u1', mode='r')
    labels = np.ndarray((n,), dtype='<u8', buffer=data, offset=96 + label_offset, strides=(stride,)).copy()
    if not np.array_equal(np.sort(labels), np.arange(n)):
        raise ValueError(f'{graph}: labels are not a permutation of 0..{n - 1}')
    rows = Path(payload).read_text().splitlines()
    if len(rows) != n:
        raise ValueError(f'{payload}: {len(rows)} rows, graph has {n} nodes')
    ordered = [None] * n
    for internal, external in enumerate(labels):
        ordered[int(external)] = json.loads(rows[internal])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w') as stream:
        for row in ordered:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    return dict(n=int(n), internal_external_mismatches=int(np.sum(labels != np.arange(n))))


def native_command(c, variant, prefix, bin_dir, cfg):
    command = [*affinity(cfg['cpu'], cfg['numa']), str(bin_dir / binary_name(c['dataset'], variant).name),
               '--dataset-type', c['dataset'], '--graph', c['graph'], '--query', c['queries'],
               '--k', str(cfg['k']), '--ef', str(c['ef']), '--num-queries', str(c['num_queries']),
               '--fidtb-manifest', c['manifest'], '--filter', c['predicate'],
               '--fid-block-size-bytes', str(c['fid_block_bytes']),
               '--tb-block-size-bytes', str(c['tb_block_bytes']),
               '--summary-out', f'{prefix}.summary.txt', '--topk-out', f'{prefix}.topk.tsv',
               '--per-query-out', f'{prefix}.queries.csv']
    if c.get('payload_for_run'):
        command += ['--payload-jsonl', c['payload_for_run']]
    if 'fid_hop_threshold' in c:
        command += ['--fid-hop-threshold', str(c['fid_hop_threshold'])]
    if variant == 'profile':
        command += ['--decomposition-out', f'{prefix}.decomposition']
    return command


def native_result(c, prefix):
    summary = dict(line.split(': ', 1) for line in Path(f'{prefix}.summary.txt').read_text().splitlines()
                   if ': ' in line)
    per_query = read_csv(f'{prefix}.queries.csv')
    if int(summary['queries_executed']) != c['num_queries'] or len(per_query) != c['num_queries']:
        raise ValueError(f'{prefix}: expected {c["num_queries"]} queries')
    if int(summary['selectivity_count']) != c['eligible']:
        raise ValueError(f'{prefix}: {summary["selectivity_count"]} eligible points, expected {c["eligible"]}')
    search_ns = sum(int(Decimal(r['search_time_ms']) * 1000000) for r in per_query)
    return dict(recall=float(summary['average_recall_at_k']), search_ns=search_ns,
                qps=c['num_queries'] * 1e9 / search_ns, execution_mode=summary.get('execution_mode', ''))


def harness_result(c, prefix):
    result = json.loads(Path(f'{prefix}.json').read_text())
    if int(result['queries']) != c['num_queries']:
        raise ValueError(f'{prefix}: expected {c["num_queries"]} queries')
    return dict(recall=float(result['recall']), search_ns=int(result['search_ns']), qps=float(result['qps']),
                execution_mode='resident_harness')


def decomposition_totals(path, queries):
    """Sum the exclusive categories of one profile process and check each query's conservation."""
    rows = read_csv(path)
    if len(rows) != queries:
        raise ValueError(f'{path}: {len(rows)} queries, expected {queries}')
    totals = {k: 0 for k in ['total_search_ns', *CATEGORIES]}
    for row in rows:
        values = {k: int(row[k]) for k in totals}
        if sum(values[k] for k in CATEGORIES) != values['total_search_ns'] or min(values.values()) < 0:
            raise ValueError(f'{path}: query {row["query_id"]} categories do not sum to its search time')
        for k in totals:
            totals[k] += values[k]
    return totals


def summary_row(c, profiles, controls, source_run, hostname):
    """One plot-input row (measurement schema version 2) from the profile processes."""
    totals = {k: sum(p[k] for p in profiles) for k in ['total_search_ns', *CATEGORIES]}
    total, count = totals['total_search_ns'], len(profiles) * c['num_queries']
    row = dict(dataset=c['dataset'], condition=c['condition'], selectivity_pct=c['selectivity_pct'],
               efSearch=c['ef'], recall_at_10=sum(p['recall'] for p in profiles) / len(profiles),
               queries_per_process=c['num_queries'], repeats=len(profiles),
               source_run=str(source_run), source_hostname=hostname)
    for key in CATEGORIES:
        row[key] = totals[key]
        row[key.replace('_ns', '_pct')] = 100 * totals[key] / total
        row[key.replace('_ns', '_mean_ms')] = totals[key] / count / 1e6
    row.update(total_search_ns=total, mean_query_ms=total / count / 1e6, measurement_schema_version=2,
               recall_min=min(p['recall'] for p in profiles), recall_max=max(p['recall'] for p in profiles),
               reference_recall_at_10=c.get('reference_recall', ''), eligible=c['eligible'],
               fid_block_bytes=c['fid_block_bytes'], tb_block_bytes=c['tb_block_bytes'])
    if 'fid_hop_threshold' in c:
        row['fid_hop_threshold'] = c['fid_hop_threshold']
    if controls:
        control = sum(p['search_ns'] for p in controls)
        row.update(control_search_ns=control, control_recall_at_10=sum(p['recall'] for p in controls) / len(controls),
                   control_mean_query_ms=control / (len(controls) * c['num_queries']) / 1e6,
                   instrumented_elapsed_change_pct=(total / count) / (control / (len(controls) * c['num_queries'])) * 100 - 100)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['run', 'plan', 'check'], default='run',
                        help='plan: print processes; check: input files only')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments.storage5.json')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--conditions', nargs='+', help='Condition names from the config (default: all selected datasets)')
    parser.add_argument('--repeats', type=int, help='Processes per variant (default: config, 3)')
    parser.add_argument('--profile-only', action='store_true', help='Skip the uninstrumented control processes')
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--numa', type=int)
    parser.add_argument('--expected-engines', type=int)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--bin-dir', type=Path, default=ROOT / 'build', help=argparse.SUPPRESS)
    parser.add_argument('--skip-hardware-check', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = resolve_paths(json.loads(args.config.read_text()), args.config.resolve().parent)
    for name in ('cpu', 'numa', 'repeats'):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if args.expected_engines is not None:
        cfg['expected_iaa_engines'] = args.expected_engines
    if cfg['repeats'] < 1 or cfg['k'] < 1 or args.jobs < 1 or cfg['cpu'] < -1 or cfg['numa'] < -1:
        parser.error('repeats, k and jobs must be positive; cpu/numa must be >= -1')
    selected = [c for c in cfg['conditions'] if c['dataset'] in args.datasets
                and (not args.conditions or c['name'] in args.conditions)]
    if args.conditions and set(args.conditions) - {c['name'] for c in selected}:
        parser.error('Unknown or excluded condition name')
    if not selected:
        parser.error('No conditions selected')
    variants = ['profile'] if args.profile_only else ['control', 'profile']
    processes = []
    for repeat in range(1, cfg['repeats'] + 1):
        # Rotate the condition order and alternate control/profile order between repeats.
        shift = (repeat - 1) % len(selected)
        for c in selected[shift:] + selected[:shift]:
            for variant in (variants if repeat % 2 else variants[::-1]):
                processes.append((c['name'], variant, repeat))
    if args.mode == 'plan':
        print(json.dumps(dict(conditions=[dict(c, required_files=required_files(c)) for c in selected],
                              processes=[dict(condition=n, variant=v, repeat=r) for n, v, r in processes]),
                         indent=2))
        return
    missing = sorted({p for c in selected for p in required_files(c) if not Path(p).is_file()})
    if missing:
        raise FileNotFoundError('Set dataset paths in the config; missing:\n' + '\n'.join(missing))
    if args.mode == 'check':
        print(f'Input files exist for {len(selected)} conditions.')
        return
    if (cfg['cpu'] >= 0 or cfg['numa'] >= 0) and not shutil.which('numactl'):
        raise RuntimeError('Install numactl, or pass --cpu -1 --numa -1 to disable binding')
    hardware = None if args.skip_hardware_check else iaa_hardware(cfg)
    if not args.skip_build:
        build(sorted({c['dataset'] for c in selected}), args.jobs)

    out = (args.out_dir or ROOT / 'out' / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    hostname = platform.node()
    provenance = dict(status='running', started_utc=utc(), hostname=hostname, configuration=cfg,
                      hardware=hardware, variants=variants, commands=[])
    dump(out / 'run.json', provenance)
    env = {**os.environ, **ENV}

    def execute(command, log, stdin=None):
        provenance['commands'].append(dict(argv=command, stdin=stdin, log=str(log.relative_to(out)), started_utc=utc()))
        dump(out / 'run.json', provenance)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as stream:
            result = subprocess.run(command, input=stdin, text=True, cwd=out, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Command failed ({result.returncode}); see {log}')

    try:
        conditions = {c['name']: c for c in selected}
        for c in selected:
            if c.get('payload_to_external_labels'):
                destination = out / 'inputs' / f'{c["name"]}_payload_external.jsonl'
                provenance.setdefault('prepared_inputs', {})[c['name']] = dict(
                    source=c['payload'], output=str(destination),
                    **external_label_payload(c['graph'], c['payload'], destination))
                c['payload_for_run'] = str(destination)
            else:
                c['payload_for_run'] = c.get('payload')
            if c['dataset'] in LARGE:
                c['harness_config'] = str(out / 'harness' / f'{c["name"]}.json')
                harness_config(cfg, c, Path(c['harness_config']))
                cache = cache_dir(cfg, c) / c['name']
                if not (cache / 'verified.json').is_file():
                    print(f'Preparing compressed FID/TB cache: {cache}', flush=True)
                    execute([*affinity(cfg['cpu'], cfg['numa']), str(args.bin_dir / binary_name(c['dataset'], 'cache').name),
                             str(c['harness_config']), c['name']], out / 'logs' / f'{c["name"]}_cache.log', 'quit\n')
                    if not (cache / 'verified.json').is_file():
                        raise RuntimeError(f'Cache builder did not produce {cache}')
        dump(out / 'run.json', provenance)

        records = []
        for name, variant, repeat in processes:
            c = conditions[name]
            folder = out / 'raw' / name
            prefix = folder / f'{variant}_r{repeat}'
            print(f'Running {name} {variant} repeat {repeat} (ef={c["ef"]})', flush=True)
            if c['dataset'] in LARGE:
                # warmup_passes: untimed passes over the same queries first, in the same process (their
                # output goes to <prefix>_warmupN.* and is not used). On SIFT1B the first pass of a
                # process is page-fault bound on the mmap'd 500 GB graph, ~100x slower than the rest.
                warm = cfg.get('warmup_passes', {}).get(c['dataset'], 0)
                requests = ''.join(f'{c["ef"]} {prefix}_warmup{i}\n' for i in range(warm))
                execute([*affinity(cfg['cpu'], cfg['numa']), str(args.bin_dir / binary_name(c['dataset'], variant).name),
                         str(c['harness_config']), name], Path(f'{prefix}.log'), f'{requests}{c["ef"]} {prefix}\nquit\n')
                result = harness_result(c, prefix)
            else:
                execute(native_command(c, variant, prefix, args.bin_dir, cfg), Path(f'{prefix}.log'))
                result = native_result(c, prefix)
            record = dict(condition=name, variant=variant, repeat=repeat, **result)
            if variant == 'profile':
                totals = decomposition_totals(f'{prefix}.decomposition.queries.csv', c['num_queries'])
                if totals['total_search_ns'] != result['search_ns']:
                    raise ValueError(f'{prefix}: profile categories do not sum to the measured search time')
                record.update(totals)
            records.append(record)
            write_csv(out / 'measurements.csv', records)

        rows = []
        for c in selected:
            profiles = [r for r in records if r['condition'] == c['name'] and r['variant'] == 'profile']
            controls = [r for r in records if r['condition'] == c['name'] and r['variant'] == 'control']
            rows.append(summary_row(c, profiles, controls, out, hostname))
            if c.get('reference_recall') is not None and abs(rows[-1]['recall_at_10'] - c['reference_recall']) > 1e-9:
                print(f'NOTE {c["name"]}: recall {rows[-1]["recall_at_10"]:.3f}, reference {c["reference_recall"]:.3f}', flush=True)
        write_csv(out / 'summary.csv', rows)
        provenance.update(status='complete', completed_utc=utc())

        plot_input = out / 'summary.csv'
        if len(rows) != 10 and not args.no_plot:
            print('Partial run: not plotting (the figure needs all 10 measured conditions).', flush=True)
            args.no_plot = True
        if not args.no_plot:
            subprocess.run([sys.executable, str(ROOT / 'plot_figure.py'), '--input', str(plot_input),
                            '--output', str(out / 'figure')], check=True)
    except BaseException as error:
        provenance.update(status='failed', error=str(error))
        raise
    finally:
        dump(out / 'run.json', provenance)
    print(f'Completed: {out}')


if __name__ == '__main__':
    main()
