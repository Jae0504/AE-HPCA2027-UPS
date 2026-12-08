#!/usr/bin/env python3
"""Build the Figure 16 native/profile binaries against checkout-local QPL.

SIFT1M, H&M and LAION use the copied COMPASS sources in methods/compass/.
SIFT1B and arXiv use the resident harness in methods/large/. Compiler flags are
those recorded for the source measurements.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BUILD = ROOT / 'build'
METHODS = ROOT / 'methods'
COMMON = METHODS / 'common'
COMPASS = METHODS / 'compass'
LARGE = METHODS / 'large'
SEARCH = COMPASS / 'cpp_examples/filter_search_examples'
LARGE_HNSW = LARGE / 'vendor/end_to_end/vectordb/hnswlib'
LARGE_SOURCES = {
    'sift1b': LARGE / 'vendor/end_to_end/vectordb/cpp_examples/filter_search_examples/sift1b_exact_match/compass_search_w_iaa_async_grouping.cpp',
    'arxiv': LARGE / 'vendor/micro_rebuttal/high_cardinality_exact_match/compass_search_w_iaa_async_grouping_submitter.cpp',
}
QPL_LIB = REPO / 'build/qpl/sources/libqpl.a'
QPL_INCLUDE = REPO / 'qpl/include'
OPT = ['-Ofast', '-std=c++17']
DATASETS = ('sift1m', 'hnm', 'laion', 'sift1b', 'arxiv')


def binary_name(dataset, variant):
    """variant: control, profile, or cache (SIFT1B/arXiv cache builder)."""
    return BUILD / f'{dataset}_{variant}'


def compass_includes():
    return [COMMON, QPL_INCLUDE, *[COMPASS / 'hnswlib' / d for d in
                                   ('filter_search_hnswlib', 'filter_search_iaa', 'build_fid_tb')]]


def targets(datasets=DATASETS):
    tasks = []
    for dataset in datasets:
        if dataset in ('sift1m', 'hnm'):
            case = 'exact_match' if dataset == 'sift1m' else 'multiple_exact_match'
            arch = (['-march=x86-64', '-mno-avx', '-mno-avx2', '-mno-avx512f'] if dataset == 'sift1m'
                    else ['-march=native'])
            for variant in ('control', 'profile'):
                source = SEARCH / case / f'direct_{variant}.cpp'
                cmd = ['g++', *OPT, '-fopenmp', '-ftree-vectorize', '-DNDEBUG', '-Wall', '-Wextra', '-pthread',
                       *arch, *[f'-I{p}' for p in compass_includes()], str(source),
                       '-o', str(binary_name(dataset, variant)), str(QPL_LIB), '-ldl']
                tasks.append((dataset, variant, source, cmd, [COMPASS, COMMON]))
        elif dataset == 'laion':
            for variant, name in (('control', 'search_laion.cpp'), ('profile', 'profile_laion.cpp')):
                source = SEARCH / 'range_search' / name
                cmd = ['g++', *OPT, '-march=native', '-fopenmp', '-ftree-vectorize', '-DNDEBUG', '-pthread',
                       *[f'-I{p}' for p in compass_includes()], str(source), str(QPL_LIB), '-ldl',
                       '-o', str(binary_name(dataset, variant))]
                tasks.append((dataset, variant, source, cmd, [COMPASS, COMMON]))
        else:
            native = LARGE_SOURCES[dataset]
            includes = [COMMON, LARGE / 'include', QPL_INCLUDE, *[LARGE_HNSW / d for d in
                        ('filter_search_hnswlib', 'filter_search_iaa', 'build_fid_tb')]]
            for variant in ('control', 'profile', 'cache'):
                source = native.with_suffix('.profile.cpp') if variant == 'profile' else native
                cmd = ['g++', *OPT, '-march=native', '-fopenmp', '-ftree-vectorize', '-DNDEBUG', '-pthread',
                       *[f'-I{p}' for p in includes], f'-DNATIVE_SOURCE="{source}"']
                if dataset == 'sift1b': cmd.append('-DBENCH_SIFT1B')
                if variant == 'profile': cmd.append('-DDECOMPOSITION_PROFILE')
                if variant == 'cache': cmd.append('-DFIGURE16_BUILD_CACHE')
                cmd += [str(LARGE / 'src/search.cpp'), str(QPL_LIB), '-ldl', '-o', str(binary_name(dataset, variant))]
                tasks.append((dataset, variant, source, cmd, [LARGE, COMMON]))
    return tasks


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def newest(paths):
    return max(p.stat().st_mtime_ns for d in paths for p in Path(d).rglob('*') if p.is_file())


def build(datasets=DATASETS, jobs=2, force=False):
    BUILD.mkdir(exist_ok=True)
    (BUILD / 'tmp').mkdir(exist_ok=True)
    if not QPL_LIB.is_file():
        subprocess.run(['make', '-C', str(REPO), 'qpl', f'JOBS={jobs}'], check=True)
    manifest_path = BUILD / 'build_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    def compile_one(task):
        dataset, variant, source, cmd, trees = task
        binary = binary_name(dataset, variant)
        key = binary.name
        inputs = max(newest(trees), QPL_LIB.stat().st_mtime_ns, Path(__file__).stat().st_mtime_ns)
        old = previous.get(key)
        if (not force and binary.is_file() and old and old['command'] == cmd
                and binary.stat().st_mtime_ns >= inputs):
            print('UP-TO-DATE', key, flush=True)
            return key, old
        print('BUILD', key, flush=True)
        log = binary.with_suffix('.build.log')
        with log.open('w') as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'TMPDIR': str(BUILD / 'tmp')})
        if result.returncode:
            raise RuntimeError(f'Build failed for {key}; see {log}')
        return key, dict(dataset=dataset, variant=variant, command=cmd, source=str(source),
                         source_sha256=sha(source), binary_sha256=sha(binary), log=str(log))

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        records = dict(executor.map(compile_one, targets(datasets)))
    manifest = {**previous, **records}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(records)} binaries ready in {BUILD}', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--force', action='store_true', help='Rebuild even if binaries are up to date')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    build(args.datasets, args.jobs, args.force)


if __name__ == '__main__':
    main()
