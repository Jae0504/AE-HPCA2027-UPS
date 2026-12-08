#!/usr/bin/env python3
"""Build the Figure 19 FID/TB compression benchmark against checkout-local QPL.

The flags are those of the source measurement's Makefile. LZ4 comes from the
system (liblz4-dev); QPL is the repository's static library.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BUILD = ROOT / 'build'
METHODS = ROOT / 'methods'
SOURCE = METHODS / 'compression.cpp'
BINARY = BUILD / 'compression'
QPL_LIB = REPO / 'build/qpl/sources/libqpl.a'
QPL_INCLUDE = REPO / 'qpl/include'


def command():
    return ['g++', '-O3', '-std=c++17', '-Wall', '-Wextra', f'-I{QPL_INCLUDE}', f'-I{METHODS}',
            str(SOURCE), '-o', str(BINARY), str(QPL_LIB), '-ldl', '-llz4']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(jobs=2, force=False):
    BUILD.mkdir(exist_ok=True)
    if not QPL_LIB.is_file():
        subprocess.run(['make', '-C', str(REPO), 'qpl', f'JOBS={jobs}'], check=True)
    manifest_path = BUILD / 'build_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    cmd = command()
    inputs = max(p.stat().st_mtime_ns for p in (*METHODS.iterdir(), QPL_LIB, Path(__file__)))
    if (not force and BINARY.is_file() and previous.get('command') == cmd
            and BINARY.stat().st_mtime_ns >= inputs):
        print('UP-TO-DATE', BINARY.name, flush=True)
        return previous
    print('BUILD', BINARY.name, flush=True)
    log = BUILD / 'compression.build.log'
    with log.open('w') as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, 'TMPDIR': str(BUILD)})
    if result.returncode:
        raise RuntimeError(f'Build failed; see {log}')
    record = dict(command=cmd, source_sha256=sha(SOURCE), binary_sha256=sha(BINARY), log=str(log))
    manifest_path.write_text(json.dumps(record, indent=2) + '\n')
    print(f'Built {BINARY}', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2, help='Parallel jobs if QPL must be built first')
    parser.add_argument('--force', action='store_true', help='Rebuild even if the binary is up to date')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    build(args.jobs, args.force)


if __name__ == '__main__':
    main()
