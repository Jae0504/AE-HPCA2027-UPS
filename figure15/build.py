#!/usr/bin/env python3
"""Build the copied Figure 15 implementations against checkout-local QPL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
METHODS = ('hnswlib', 'overlay-only', 'overlay-sw', 'ups-immediate', 'ups')
DATASETS = ('sift1m', 'sift1b', 'laion', 'hnm', 'arxiv')
CASES = dict(sift1m='exact_match', sift1b='sift1b_exact_match',
             laion='range_search', hnm='multiple_exact_match')
SEARCH = Path('end_to_end/vectordb/cpp_examples/filter_search_examples')
HNSW = Path('end_to_end/vectordb/hnswlib')
# Build variant. table5/ calls use_energy_probe() to build the same sources with -DENERGY_PROBE
# into build_energy/ (methods/common/energy_probe.hpp); Figure 15 uses build/ without it.
BUILD_DIR = ROOT / 'build'
VARIANT_FLAGS = []


def use_energy_probe():
    global BUILD_DIR, VARIANT_FLAGS
    BUILD_DIR, VARIANT_FLAGS = ROOT / 'build_energy', ['-DENERGY_PROBE']


def binary(method, dataset):
    return BUILD_DIR / (f'{method}_{dataset}' if method != 'overlay-only' else 'overlay-only')


def build(methods=METHODS, datasets=DATASETS, jobs=2):
    out = BUILD_DIR
    out.mkdir(exist_ok=True)
    qpl = REPO / 'build/qpl/sources/libqpl.a'
    if any(m.startswith('ups') for m in methods) and not qpl.is_file():
        subprocess.run(['make', '-C', str(REPO), 'qpl', f'JOBS={jobs}'], check=True)
    ipp = Path(os.environ.get('IPP_ROOT', '/opt/intel/oneapi/ipp/latest'))
    ipp_include = Path(os.environ.get('IPP_INCLUDE', str(ipp / 'include')))
    if not (ipp_include / 'ipp.h').is_file():
        ipp_include = ipp_include / 'ipp'
    ipp_lib = Path(os.environ.get('IPP_LIB', str(ipp / 'lib')))
    if 'overlay-sw' in methods and not (ipp_include / 'ipp.h').is_file():
        raise RuntimeError('Overlay-SW requires Intel IPP; set IPP_ROOT (or IPP_INCLUDE and IPP_LIB).')
    tasks = []
    for method in methods:
        for dataset in (datasets if method != 'overlay-only' else datasets[:1]):
            flags = ['-Ofast', '-std=c++17', '-march=native', '-fopenmp', '-ftree-vectorize', '-DNDEBUG', '-pthread']
            includes, libs, extra = [], [], []
            if method == 'overlay-only':
                base = ROOT / 'methods/overlay_only'
                source = base / 'search_overlay.cpp'
            elif method == 'hnswlib':
                base = ROOT / 'methods/hnswlib/native'
                source = base / (SEARCH / CASES[dataset] / 'hnswlib_filter_search.cpp' if dataset != 'arxiv'
                                 else Path('micro_rebuttal/high_cardinality_exact_match/hnswlib_filter_search.cpp'))
                includes = [base / HNSW / 'filter_search_hnswlib', base / HNSW / 'build_fid_tb',
                            ROOT / 'methods/ups_immediate/include']
            elif method == 'overlay-sw':
                sw = ROOT / 'methods/overlay_sw'
                base = sw / 'large' if dataset in ('sift1b', 'arxiv') else sw
                source = base / 'src' / ('search.cpp' if dataset in ('sift1b', 'arxiv') else f'search_{dataset}.cpp')
                if dataset == 'sift1b': extra += ['-DBENCH_SIFT1B']
                if dataset not in ('sift1b', 'arxiv'):
                    flags = ['-O3', '-std=c++17', '-pthread']
                includes = [sw / 'include', base / 'include', base / 'vendor' / HNSW / 'filter_search_hnswlib',
                            base / 'vendor' / HNSW / 'filter_search_hnswlib_with_lz4',
                            base / 'vendor' / HNSW / 'build_fid_tb', REPO / 'qpl/include', ipp_include]
                extra += ['-DSW_CODEC_DEFLATE=0']
                libs = ['-llz4', f'-L{ipp_lib}', f'-Wl,--disable-new-dtags,-rpath,{ipp_lib}', '-lippdc', '-lipps', '-lippcore', '-ldl']
            else:
                base = ROOT / 'methods' / ('ups_immediate' if method == 'ups-immediate' else 'ups')
                native = base / ('vendor' if method == 'ups-immediate' else 'native')
                includes = [base / 'include', ROOT / 'methods/ups/include', ROOT / 'methods/ups_immediate/include',
                            native / HNSW / 'filter_search_hnswlib', native / HNSW / 'filter_search_iaa',
                            native / HNSW / 'build_fid_tb', REPO / 'qpl/include']
                if method == 'ups-immediate':
                    source = base / 'src' / ('search.cpp' if dataset in ('sift1b', 'arxiv') else f'search_{dataset}.cpp')
                elif dataset == 'sift1b':
                    source = base / 'src/search_sift1b.cpp'
                else:
                    source = out / f'ups_{dataset}.cpp'
                    subprocess.run(['python3', str(base / 'prepare.py'), '--compass-root', str(native),
                                    '--dataset', dataset, '--output', str(source)], check=True,
                                   stdout=subprocess.DEVNULL)
                if dataset == 'sift1b': extra += ['-DBENCH_SIFT1B']
                libs = [str(qpl), '-ldl']
            command = [os.environ.get('CXX', 'g++'), *flags, *VARIANT_FLAGS, *extra,
                       *[f'-I{p}' for p in [ROOT / 'methods/common', *includes]], str(source), *libs, '-o', str(binary(method, dataset))]
            tasks.append((method, dataset, command))
    # Hash copied headers too, so an edit never silently reuses a stale binary.
    source_hash = hashlib.sha256()
    for p in sorted((ROOT / 'methods').rglob('*')):
        if p.is_file() and p.suffix in ('.h', '.hpp', '.cpp', '.py'):
            source_hash.update(p.read_bytes())
    state = source_hash.hexdigest()

    def compile_one(task):
        method, dataset, command = task
        target = binary(method, dataset)
        stamp = target.with_suffix('.build.json')
        expected = dict(command=command, sources_sha256=state,
                        qpl_mtime=qpl.stat().st_mtime_ns if method.startswith('ups') else None)
        if target.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == expected:
            print('Up to date:', target.name, flush=True)
            return
        log = target.with_suffix('.build.log')
        print('Building:', target.name, flush=True)
        with log.open('w') as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Build failed: {target.name}; see {log}\n{log.read_text()[-4000:]}')
        stamp.write_text(json.dumps(expected, indent=2) + '\n')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(compile_one, tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1: parser.error('--jobs must be positive')
    build(args.methods, args.datasets, args.jobs)


if __name__ == '__main__':
    main()
