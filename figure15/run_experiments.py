#!/usr/bin/env python3
"""Run five preserved methods on the Figure 15 conditions; record measured QPS only."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from build import ROOT, METHODS, DATASETS, binary, build

METHOD_KEYS = dict(zip(METHODS, ('in_search_filter_hnsw', 'overlay-only', 'updated_overlay_sw', 'ups_wo_sync', 'compass_iaa_8')))
PATH_KEYS = {'graph', 'queries', 'payload', 'manifest', 'fid', 'tb', 'gt', 'ground_truth_payload'}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def resolve_paths(value, parent, key=''):
    if isinstance(value, dict): return {k: resolve_paths(v, parent, k) for k, v in value.items()}
    if isinstance(value, list): return [resolve_paths(v, parent, key) for v in value]
    if key in PATH_KEYS and isinstance(value, str) and value:
        value = os.path.expandvars(os.path.expanduser(value))
        if '$' in value: raise ValueError(f'Unresolved environment variable: {value}')
        p = Path(value)
        return str(p if p.is_absolute() else (parent / p).resolve())
    return value


def effective(condition, method):
    c = copy.deepcopy(condition)
    c.update(c.get('method_parameters', {}).get(method, {}))
    # One path setting for single-field datasets, shared by every method.
    if c.get('field') and 'fid' in c and 'tb' in c:
        c['overlay']['overlays'][c['field']].update(fid=c['fid'], tb=c['tb'])
    for overlay in c['overlay']['overlays'].values():
        if 'numeric' in overlay and c.get('payload'):
            overlay['numeric']['payload'] = c['payload']
    return c


def uses_server(method, dataset):
    return ((method in ('overlay-sw', 'ups-immediate') and dataset in ('sift1b', 'arxiv'))
            or (method == 'ups' and dataset == 'sift1b'))


def requirements(c, method):
    paths = [c['graph'], c['queries']]
    if method == 'hnswlib' and c['dataset'] == 'sift1b': paths.append(c['gt'])
    if method == 'overlay-only':
        for v in c['overlay']['overlays'].values():
            paths += [v['fid'], v['tb']]
            if 'numeric' in v: paths.append(v['numeric']['payload'])
        if c['dataset'] in ('sift1b', 'arxiv'): paths.append(c['gt'])
    elif uses_server(method, c['dataset']):
        paths += [c[k] for k in ('fid', 'tb', 'gt')]
    elif method == 'hnswlib':
        if c['dataset'] not in ('sift1m', 'sift1b'): paths.append(c['payload'])
    else:
        paths.append(c['manifest'])
        if c.get('payload'): paths.append(c['payload'])
        for v in c['overlay']['overlays'].values(): paths += [v['fid'], v['tb']]
    return paths


def affinity(cpu, numa):
    return ([] if cpu < 0 and numa < 0 else ['numactl',
            *([f'--physcpubind={cpu}'] if cpu >= 0 else []),
            *([f'--membind={numa}'] if numa >= 0 else [])])


def iaa_hardware(cfg):
    """Read the configured topology; retain the original eight-engine check."""
    if cfg['numa'] < 0 or cfg['cpu'] < 0:
        raise RuntimeError('IAA measurements require explicit CPU and NUMA bindings')
    cpu_node = Path(f'/sys/devices/system/cpu/cpu{cfg["cpu"]}/node{cfg["numa"]}')
    if not cpu_node.exists():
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
        fd = os.open(queue, os.O_RDWR)
        os.close(fd)
    return dict(engines=sorted(engines), queues=queues, devices=devices)


def native_command(c, method, ef, queries, k, prefix, cpu, numa):
    dataset = c['dataset']
    dtype = ('sift' if dataset in ('sift1m', 'sift1b') else 'hnm' if dataset == 'arxiv' else dataset)
    if method in ('ups', 'ups-immediate') and dataset == 'sift1m': dtype = 'sift1m'
    command = [*affinity(cpu, numa), str(binary(method, dataset)), '--dataset-type', dtype,
               '--graph', c['graph'], '--query', c['queries'], '--filter', c['predicate'],
               '--ef', str(ef), '--k', str(k), '--num-queries', str(queries),
               '--summary-out', str(prefix) + '.summary.txt']
    if method == 'hnswlib':
        command += ['--search-mode', 'in_search_filter', '--topk-out', str(prefix) + '.topk.tsv',
                    '--per-query-out', str(prefix) + '.queries.csv']
        if dataset in ('sift1m', 'sift1b'): command += ['--nfilters', str(c['nfilters'])]
        else: command += ['--payload-order', c.get('payload_order', 'label')]
        # SIFT1B: read the precomputed exact filtered top-k instead of a brute-force scan of all
        # 1B vectors per query (~160 s/query, and it streams the whole 500 GB graph through the
        # page cache). Recall only; QPS already excludes it.
        if dataset == 'sift1b': command += ['--groundtruth', c['gt']]
    else:
        command += ['--fidtb-manifest', c['manifest'], '--fid-block-size-bytes', str(c['fid_block_bytes']),
                    '--tb-block-size-bytes', str(c['tb_block_bytes'])]
    if c.get('payload'): command += ['--payload-jsonl', c['payload']]
    return command


def materialize_manifest(c, destination):
    """Preserve metadata and point FID/TB fields at the configured dataset files."""
    data = json.loads(Path(c['manifest']).read_text())
    for attr in data.get('attributes', []):
        field = attr.get('key', attr.get('name'))
        if field in c['overlay']['overlays']:
            v = c['overlay']['overlays'][field]
            attr['fid_file'], attr['tb_file'] = v['fid'], v['tb']
        else:
            for name in ('fid_file', 'tb_file'):
                if name in attr and not Path(attr[name]).is_absolute():
                    attr[name] = str(Path(c['manifest']).parent / attr[name])
    dump(destination, data)
    c['manifest'] = str(destination)


def overlay_config(c, cfg, efs, queries, repeats, destination):
    condition = copy.deepcopy(c['overlay']['condition'])
    condition.update(name=c['name'], ef_search=efs)
    if c['dataset'] in ('sift1b', 'arxiv'):
        gt = Path(c['gt'])
        if c['gt_format'] == 'bin':
            converted = destination.with_suffix('.ivecs')
            with gt.open('rb') as source, converted.open('wb') as target:
                n, width = struct.unpack('<II', source.read(8))
                if n < queries or width != cfg['k']: raise ValueError('GT query count or k mismatch')
                for _ in range(queries):
                    row = source.read(width * 4)
                    if len(row) != width * 4: raise ValueError('Truncated GT')
                    target.write(struct.pack('<I', width) + row)
            gt = converted
        condition['ground_truth'] = str(gt)
        condition['ground_truth_mode'] = 'file'
    result = dict(dataset=c['dataset'], graph=c['graph'], queries=c['queries'],
                  query_format='bvecs' if c['dataset'] == 'sift1b' else 'fvecs',
                  vector_type='uint8' if c['dataset'] == 'sift1b' else 'float32',
                  expected_nodes=c['n'], k=cfg['k'], num_queries=queries, threads=1,
                  repeats=repeats, warmup_queries=1, ef_search=efs,
                  search_stop_mode=c['overlay']['search_stop_mode'], timing_mode='compass_per_query',
                  tb_only_traversal=True, allow_ef_below_k=True,
                  index_load_mode='mmap_readonly' if c['dataset'] == 'sift1b' else 'standard',
                  overlays=c['overlay']['overlays'], conditions=[condition])
    dump(destination, result)


def measurement(prefix, queries):
    json_path = Path(str(prefix) + '.json')
    if json_path.is_file():
        r = json.loads(json_path.read_text())
        return dict(queries=int(r['queries']), recall=float(r['recall']), qps=float(r['qps']))
    summary = dict(line.split(': ', 1) for line in Path(str(prefix) + '.summary.txt').read_text().splitlines() if ': ' in line)
    return dict(queries=int(summary['queries_executed']), recall=float(summary['average_recall_at_k']), qps=float(summary['qps']))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['run', 'plan', 'check', 'plot'], default='run')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments.storage5.json')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--conditions', nargs='+')
    parser.add_argument('--ef', nargs='+', type=int)
    parser.add_argument('--queries', type=int)
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--numa', type=int)
    parser.add_argument('--expected-engines', type=int)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-warmup', action='store_true',
                        help='skip the untimed page-cache warmup before each condition in warmup_datasets')
    args = parser.parse_args()
    if args.dry_run: args.mode = 'plan'
    if args.mode == 'plot':
        if args.out_dir is None: parser.error('--mode plot requires --out-dir RUN_DIRECTORY')
        subprocess.run([sys.executable, str(ROOT / 'plot_figure.py'), '--data-dir', str(args.out_dir),
                        '--out-dir', str(args.out_dir), '--methods', *args.methods], check=True)
        return
    cfg = resolve_paths(json.loads(args.config.read_text()), args.config.resolve().parent)
    for name in ('cpu', 'numa', 'repeats'):
        if getattr(args, name) is not None: cfg[name] = getattr(args, name)
    cfg['expected_iaa_engines'] = args.expected_engines if args.expected_engines is not None else cfg.get('expected_iaa_engines', 8)
    if args.queries is not None: cfg['query_counts'] = {d: args.queries for d in DATASETS}
    if cfg['k'] < 1 or cfg['repeats'] < 1 or min(cfg['query_counts'].values()) < 1 or args.jobs < 1 or cfg['expected_iaa_engines'] < 1:
        parser.error('k, repeats, queries, jobs, and expected-engines must be positive')
    if cfg['cpu'] < -1 or cfg['numa'] < -1 or (args.ef and min(args.ef) < 1):
        parser.error('cpu/numa must be >= -1 and ef must be positive')
    selected = [c for c in cfg['conditions'] if c['dataset'] in args.datasets
                and (not args.conditions or c['name'] in args.conditions)]
    if not selected: parser.error('No conditions selected')
    if args.conditions and set(args.conditions) - {c['name'] for c in selected}:
        parser.error('Unknown or excluded condition name')
    plan = []
    for condition in selected:
        for method in args.methods:
            c = effective(condition, method)
            efs = args.ef or c['ef_sweeps'][method]
            if not efs or min(efs) < 1: parser.error(f'No positive ef sweep for {c["name"]}/{method}')
            if uses_server(method, c['dataset']) and min(efs) < cfg['k']:
                parser.error(f'{c["name"]}/{method} requires ef >= k')
            plan.append(dict(condition=c['name'], dataset=c['dataset'], method=method,
                             binary=str(binary(method, c['dataset'])), ef=efs,
                             queries=cfg['query_counts'][c['dataset']],
                             repeats=cfg.get('method_repeats', {}).get(c['dataset'], {}).get(method, cfg['repeats']),
                             required_files=requirements(c, method)))
    if args.mode == 'plan':
        print(json.dumps(plan, indent=2)); return
    missing = sorted({p for task in plan for p in task['required_files'] if not Path(p).is_file()})
    if missing: raise FileNotFoundError('Set dataset paths in the config; missing:\n' + '\n'.join(missing))
    if args.mode == 'check':
        print(f'Input files exist for {len(plan)} method/condition combinations.'); return
    if (cfg['cpu'] >= 0 or cfg['numa'] >= 0) and not shutil.which('numactl'):
        raise RuntimeError('Install numactl, or use --cpu -1 --numa -1 for CPU-only tests')
    hardware = iaa_hardware(cfg) if any(m.startswith('ups') for m in args.methods) else None
    # Datasets whose graph is mmap'd (SIFT1B, 500 GB) get one untimed warmup pass per condition,
    # so every method of that condition then runs against the same warm page cache.
    warmup = set() if args.no_warmup else set(cfg.get('warmup_datasets', [])) & {c['dataset'] for c in selected}
    if not args.skip_build:
        build(sorted(set(args.methods) | ({'overlay-only'} if warmup else set()), key=METHODS.index), args.datasets, args.jobs)
    for task in plan:
        if not Path(task['binary']).is_file(): raise FileNotFoundError(task['binary'])
    out = (args.out_dir or ROOT / 'out' / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    provenance = dict(status='running', configuration=cfg, hardware=hardware, plan=plan, commands=[])
    dump(out / 'run.json', provenance)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    records = []

    def execute(command, log, text=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        provenance['commands'].append(dict(argv=command, stdin=text, log=str(log.relative_to(out))))
        dump(out / 'run.json', provenance)
        with log.open('w') as stream:
            subprocess.run(command, input=text, text=True, cwd=out, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    try:
        conditions = {c['name']: c for c in selected}
        warmed = set()
        for task in plan:
            method, name, dataset = task['method'], task['condition'], task['dataset']
            if dataset in warmup and name not in warmed:
                # Untimed: overlay-only at the largest ef of any method over all the condition's
                # queries pulls the graph pages the queries traverse into the page cache.
                warmed.add(name)
                c = effective(conditions[name], 'overlay-only')
                ef = max(max(e) for e in c['ef_sweeps'].values())
                folder = out / 'warmup' / name
                print(f'Warmup (untimed): {name} overlay-only ef={ef}', flush=True)
                overlay_config(c, cfg, [ef], task['queries'], 1, folder / 'config.json')
                execute([*affinity(cfg['cpu'], cfg['numa']), str(binary('overlay-only', dataset)), '--config',
                         str(folder / 'config.json'), '--output', str(folder / 'raw.csv')], folder / 'run.log')
            c = effective(conditions[name], method)
            folder = out / 'measurements' / method / name
            folder.mkdir(parents=True)
            config_path = folder / 'config.json'
            print(f'Running {method}: {name} ({len(task["ef"])} ef values)', flush=True)
            samples = []
            if method == 'overlay-only':
                overlay_config(c, cfg, task['ef'], task['queries'], task['repeats'], config_path)
                path = folder / 'raw.csv'
                execute([*affinity(cfg['cpu'], cfg['numa']), task['binary'], '--config', str(config_path), '--output', str(path)], folder / 'run.log')
                samples = [dict(ef=int(r['ef_search']), queries=int(r['queries']), recall=float(r['recall']), qps=float(r['qps']))
                           for r in csv.DictReader(path.open())]
            elif uses_server(method, dataset):
                resident = dict(cfg, conditions=[c], cache_root=str(folder / 'cache'))
                dump(config_path, resident)
                command = [*affinity(cfg['cpu'], cfg['numa']), task['binary'], str(config_path), name]
                if method == 'overlay-sw':
                    execute([*command, 'prepare'], folder / 'prepare.log'); command.append('serve')
                requests = []
                for ef in task['ef']:
                    for repeat in range(task['repeats']):
                        prefix = (folder / f'ef{ef}_r{repeat}').relative_to(out)
                        requests.append(f'{ef} {prefix}\n')
                execute(command, folder / 'run.log', ''.join(requests) + 'quit\n')
                for ef in task['ef']:
                    for repeat in range(task['repeats']):
                        samples.append(dict(ef=ef, **measurement(folder / f'ef{ef}_r{repeat}', task['queries'])))
            else:
                if method != 'hnswlib': materialize_manifest(c, folder / 'manifest.json')
                for ef in task['ef']:
                    for repeat in range(task['repeats']):
                        prefix = folder / f'ef{ef}_r{repeat}'
                        execute(native_command(c, method, ef, task['queries'], cfg['k'], prefix, cfg['cpu'], cfg['numa']), Path(str(prefix) + '.log'))
                        samples.append(dict(ef=ef, **measurement(prefix, task['queries'])))
            for ef in task['ef']:
                runs = [r for r in samples if r['ef'] == ef]
                if len(runs) != task['repeats']: raise ValueError('Missing repetitions')
                if any(r['queries'] != task['queries'] or not math.isfinite(r['qps']) or r['qps'] <= 0
                       or not math.isfinite(r['recall']) or not 0 <= r['recall'] <= 1 for r in runs):
                    raise ValueError('Invalid measured QPS, recall, or query count')
                count = sum(r['queries'] for r in runs)
                records.append(dict(dataset='arxive' if dataset == 'arxiv' else dataset,
                    selectivity_pct=c['selectivity_pct'], method=METHOD_KEYS[method], ef=ef, k=cfg['k'],
                    queries_executed=count, recall=sum(r['recall']*r['queries'] for r in runs)/count,
                    qps=count/sum(r['queries']/r['qps'] for r in runs), status='OK',
                    qps_kind='measured', measurement_repeats=task['repeats'], summary_path=str(folder)))
            write_csv(out / 'completed_measurements.csv', records)
        for c in selected:
            dataset = 'arxive' if c['dataset'] == 'arxiv' else c['dataset']
            subset = [r for r in records if r['dataset'] == dataset and r['selectivity_pct'] == c['selectivity_pct']]
            if dataset == 'arxive': relative = Path(dataset) / 'orig_out' / ('results_EPTCS.csv' if c['selectivity_pct'] == 0.1 else 'results_null.csv')
            else: relative = Path(dataset) / 'orig_out/filter_method_compare' / f'results_{int(c["selectivity_pct"])}pct.csv'
            write_csv(out / relative, subset)
        provenance['status'] = 'complete'
        if not args.no_plot:
            subprocess.run([sys.executable, str(ROOT / 'plot_figure.py'), '--data-dir', str(out),
                            '--out-dir', str(out), '--methods', *args.methods, '--allow-partial'], check=True)
    except BaseException as error:
        provenance.update(status='failed', error=str(error)); raise
    finally:
        dump(out / 'run.json', provenance)
    print(f'Completed: {out}')


if __name__ == '__main__':
    main()
