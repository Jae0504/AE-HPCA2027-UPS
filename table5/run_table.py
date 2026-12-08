#!/usr/bin/env python3
"""Table 5: energy per query (CPU package RAPL over the search call only).

Runs Overlay-Only, Overlay-SW and UPS through figure15's harnesses, built with -DENERGY_PROBE into
figure15/build_energy/ (see figure15/methods/common/energy_probe.hpp). Each condition runs at one
efSearch with its configured query count, `repeats` times; every search call appends
"<energy_uj> <window_ns>" to measurements/<method>/<condition>/energy.txt. Energy per query of one
repeat is that repeat's summed energy / its queries; the table reports the mean over repeats.
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

TABLE5 = Path(__file__).resolve().parent
sys.path.insert(0, str(TABLE5.parent / 'figure15'))
import build  # noqa: E402  (figure15/build.py)
import run_experiments as f15  # noqa: E402  (figure15/run_experiments.py)

ORDER = ['sift1m_pct1', 'sift1b_pct1', 'laion_pct1', 'hnm_pct1', 'arxiv_EPTCS',
         'sift1m_pct10', 'sift1b_pct10', 'laion_pct10', 'hnm_pct10', 'arxiv_null']


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k == 'method_parameters':
            for m, p in v.items():
                out.setdefault('method_parameters', {}).setdefault(m, {}).update(p)
        elif k not in ('ef', 'queries'):
            out[k] = v
    return out


def read_energy(path, queries, repeats, skip=0):
    rows = [tuple(map(int, line.split())) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) != queries * (repeats + skip):
        raise RuntimeError(f'{path}: {len(rows)} search-call samples, expected {queries}x{repeats + skip}')
    rows = rows[queries * skip:]
    out = []
    for r in range(repeats):
        chunk = rows[r * queries:(r + 1) * queries]
        uj, ns = sum(e for e, _ in chunk), sum(t for _, t in chunk)
        out.append(dict(repeat=r, energy_j_per_query=uj / 1e6 / queries, window_s=ns / 1e9,
                        avg_watts=uj / 1e6 / (ns / 1e9) if ns else float('nan'),
                        zero_samples=sum(1 for e, _ in chunk if e == 0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=TABLE5 / 'configs/table5.json')
    ap.add_argument('--conditions', nargs='+', help='subset of condition names')
    ap.add_argument('--methods', nargs='+', choices=['overlay-only', 'overlay-sw', 'ups'])
    ap.add_argument('--repeats', type=int)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args()

    t5 = json.loads(args.config.read_text())
    base_path = (args.config.resolve().parent / t5['base_config']).resolve()
    cfg = f15.resolve_paths(json.loads(base_path.read_text()), base_path.parent)
    repeats = args.repeats or t5['repeats']
    methods = args.methods or t5['methods']
    wanted = [c for c in t5['conditions'] if not args.conditions or c['name'] in args.conditions]
    if args.conditions and len(wanted) != len(args.conditions):
        ap.error('unknown condition name')
    by_name = {c['name']: c for c in cfg['conditions']}
    conditions = [(merge(by_name[w['name']], f15.resolve_paths(w, args.config.resolve().parent)), w) for w in wanted]

    build.use_energy_probe()
    datasets = sorted({c['dataset'] for c, _ in conditions})
    if not args.skip_build:
        build.build(methods, datasets, args.jobs)
    hardware = f15.iaa_hardware(cfg) if 'ups' in methods else None

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    f15.dump(out / 'run.json', dict(table5_config=t5, base_config=str(base_path), repeats=repeats,
                                    methods=methods, hardware=hardware))
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    cpu, numa = cfg['cpu'], cfg['numa']

    def execute(command, log, energy_file, text=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as stream:
            stream.write('$ ' + ' '.join(map(str, command)) + '\n'); stream.flush()
            subprocess.run(command, input=text, text=True, cwd=out, check=True, stdout=stream,
                           stderr=subprocess.STDOUT, env={**env, 'ENERGY_PROBE_OUT': str(energy_file)})

    rows = []
    for base_c, w in conditions:
        name, dataset, ef, nq = base_c['name'], base_c['dataset'], w['ef'], w['queries']
        # In-process warmup repeats, measured but dropped: on SIFT1B the first pass of every process
        # is page-fault bound (~100x slower) even after the untimed warmup process.
        skip = t5.get('warmup_repeats', {}).get(dataset, 0)
        runs = repeats + skip
        if dataset in cfg.get('warmup_datasets', []):
            # Untimed, as in figure15: overlay-only at the largest ef pulls the graph pages into cache.
            c = f15.effective(base_c, 'overlay-only')
            folder = out / 'warmup' / name
            folder.mkdir(parents=True, exist_ok=True)
            print(f'Warmup (untimed): {name} overlay-only ef={ef}', flush=True)
            f15.overlay_config(c, cfg, [ef], nq, 1, folder / 'config.json')
            execute([*f15.affinity(cpu, numa), str(build.binary('overlay-only', dataset)), '--config',
                     str(folder / 'config.json'), '--output', str(folder / 'raw.csv')],
                    folder / 'run.log', folder / 'energy.txt')
        for method in methods:
            c = f15.effective(base_c, method)
            folder = out / 'measurements' / method / name
            folder.mkdir(parents=True, exist_ok=True)
            energy = folder / 'energy.txt'
            energy.unlink(missing_ok=True)
            print(f'Running {method}: {name} ef={ef} queries={nq} x{repeats}'
                  + (f' (+{skip} warmup)' if skip else ''), flush=True)
            samples = []
            if method == 'overlay-only':
                f15.overlay_config(c, cfg, [ef], nq, runs, folder / 'config.json')
                (folder / 'raw.csv').unlink(missing_ok=True)
                execute([*f15.affinity(cpu, numa), str(build.binary(method, dataset)), '--config',
                         str(folder / 'config.json'), '--output', str(folder / 'raw.csv')], folder / 'run.log', energy)
                for r in csv.DictReader((folder / 'raw.csv').open()):
                    samples.append(dict(queries=int(r['queries']), recall=float(r['recall']), qps=float(r['qps'])))
            elif f15.uses_server(method, dataset):
                cfg1 = dict(cfg, query_counts={**cfg['query_counts'], dataset: nq})
                f15.dump(folder / 'config.json', dict(cfg1, conditions=[c], cache_root=str(folder / 'cache')))
                command = [*f15.affinity(cpu, numa), str(build.binary(method, dataset)), str(folder / 'config.json'), name]
                if method == 'overlay-sw':
                    execute([*command, 'prepare'], folder / 'prepare.log', folder / 'prepare_energy.txt')
                    command.append('serve')
                prefixes = [folder / f'ef{ef}_r{r}' for r in range(runs)]
                execute(command, folder / 'run.log', energy,
                        ''.join(f'{ef} {p.relative_to(out)}\n' for p in prefixes) + 'quit\n')
                samples = [f15.measurement(p, nq) for p in prefixes]
            else:
                f15.materialize_manifest(c, folder / 'manifest.json')
                for r in range(runs):
                    prefix = folder / f'ef{ef}_r{r}'
                    execute(f15.native_command(c, method, ef, nq, cfg['k'], prefix, cpu, numa),
                            Path(str(prefix) + '.log'), energy)
                    samples.append(f15.measurement(prefix, nq))
            if len(samples) != runs or any(s['queries'] != nq for s in samples):
                raise RuntimeError(f'{name}/{method}: unexpected query counts {samples}')
            for s, e in zip(samples[skip:], read_energy(energy, nq, repeats, skip)):
                rows.append(dict(condition=name, dataset=dataset, selectivity_pct=c['selectivity_pct'],
                                 method=method, ef=ef, queries=nq, **e, recall=s['recall'], qps=s['qps']))
            f15.write_csv(out / 'energy_repeats.csv', rows)
    print(f'Completed: {out}')


if __name__ == '__main__':
    main()
