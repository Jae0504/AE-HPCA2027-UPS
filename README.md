# HPCA 2027 UPS artifact

Each figure or table has its own directory with one entry script, `run_all.sh`.
It builds what it needs, measures, writes CSVs under the directory's `out/`,
and plots or prints the result. `bash <dir>/run_all.sh --help` lists its options.

| Directory | Result | Command |
| --- | --- | --- |
| `figure3/` | Decompression vs. graph traversal | `bash figure3/run_all.sh` |
| `figure13/` | Roofline: distance vs. IAA/LZ4 decompression | `bash figure13/run_all.sh` |
| `figure15/` | QPS vs. recall, 5 methods | `bash figure15/run_all.sh`  |
| `figure16/` | Query-time decomposition | `bash figure16/run_all.sh` |
| `figure17/` | UPS uncoordinated vs. cooperative, 1–32 threads | `bash figure17/run_all.sh` |
| `figure18/` | UPS vs. Overlay-Only scalability | `bash figure18/run_all.sh` |
| `figure19/` | FID/TB memory breakdown | `bash figure19/run_all.sh`  |
| `table4/` | Concurrent queries with P distinct predicates | `bash table4/run_all.sh` |
| `table5/` | Energy per query (search call, CPU package RAPL) | `bash table5/run_all.sh` |

## Clone

```bash
git clone --recurse-submodules https://github.com/Jae0504/AE-HPCA2027-UPS.git
cd AE-HPCA2027-UPS
```

| Submodule | Upstream | Commit |
| --- | --- | --- |
| `hnswlib` | https://github.com/nmslib/hnswlib | `ca426729609b3221563047ceb269cc1213e0d376` |
| `qpl` | https://github.com/intel/qpl | `dc670af5511f0dbd84c2f32012f0664d6fcc6684` |

## Dependencies

Linux x86-64, GNU Make, CMake ≥ 3.15, NASM, LZ4/zlib development libraries,
Python 3.10 with numpy/matplotlib (`requirements.txt`), Intel IPP (Overlay-SW in
figure15) and an Intel IAA device (UPS methods). QPL is built from the submodule
into `build/qpl` (`make qpl`); no system-wide QPL install is needed.

Versions used on the measurement server (janux-spr4, Xeon Gold 6438Y+, 32 cores,
one NUMA node, CPU frequency pinned at 2.0 GHz):

| Component | Version |
| --- | --- |
| GCC | 11.4.0 |
| C++ standard | C++17 (figure3/13/15/16/19, table5), C++20 (figure17/18, table4) |
| Python | 3.10.12 (numpy 1.26.4, matplotlib 3.8.3) |
| Intel IPP | 2022.3 (`/opt/intel/oneapi/ipp/2022.3`) |
| Intel QPL | v2.0.0 (submodule) |
| CMake | 3.30.4 |

Build the shared libraries once after cloning:

```bash
bash run_build.sh
```

It applies `patches/hnswlib-mmap-loader.patch` to the `hnswlib` submodule (the
read-only mmap loader figure3 uses for the ~500 GB SIFT1B graph; skipped if
already applied), compile-checks the patched headers, and builds QPL into
`build/qpl/sources/libqpl.a`. Each `run_all.sh` then builds its own binaries
(`make figure15 figure16 figure17 figure19 table4` builds them ahead of time).

## IAA setup

The UPS methods need an IAA user work queue with 8 engines on NUMA 0 (here
`iax1`, `wq1.0`). The configuration and `/dev/iax` ownership reset on reboot:

```bash
sudo bash figure13/configure_iaa.sh --engines 8 --numa-node 0 && sudo chown -R $(id -un) /dev/iax
```

The work queue's max transfer size is set to the device maximum, so 2 MB
blocks decompress correctly.

## Data

Datasets are read from `/storage5/jykang5` (graphs, queries, fid_tb,
groundtruth). The paths are in each directory's `configs/` (figure15/16:
`experiments.storage5.json`, figure19: `experiments.final.json`, figure17 and
table4: `configs/*.json`) or in `run_all.sh` (figure3, figure13).

The SIFT1B filtered ground truth (exact top-10 over the 1B base) was computed
on this server with `figure15/tools/filtered_gt.cpp` and is stored in
`/storage5/jykang5/groundtruth_gen/sift1b/gt_{1,10}pct_k10.ivecs`.

## FID/TB generation

`src/build_fid_tb/` holds the code that builds the filter-ID (FID) and TB files
for a graph (the experiments read existing FID/TB files; nothing here is built by
`run_build.sh` or `run_all.sh`). It is the most recent builder (from the h/m sensitivity experiment) and writes the format
the experiments read: one uint8 FID per node and a 256-bit TB per node, plus
`manifest.json` and `build_fid_tb.log`. TB parameters:

| Option | Meaning | Default |
| --- | --- | --- |
| `--hop-limit H` | max level-0 hops from an isolated PMN to a PMN (stage 3) | 1000000000 (unbounded: search until found) |
| `--merge-depth M` | BFS depth for merging subgraphs within M hops (stage 4.5); 0 skips | 10 |
| `--isolated-connection-factor` | paths kept per isolated PMN | 1 |
| `--steiner-factor`, `--ep-factor` | Steiner-tree terminals / entry-point paths | 1 / 5 |

Build it, then run it (example: SIFT1M, 100 filters, the settings of the current data):

```bash
make -C src/build_fid_tb
src/build_fid_tb/build/build_fid_tb --dataset-type sift --benchmark sift1m \
  --graph /storage5/jykang5/graphs/sift_m128_efc200.bin --dim 128 --n 1000000 \
  --out-dir OUT --threads 32 --nfilters 100 \
  --steiner-factor 4 --ep-factor 4 --isolated-connection-factor 5
```
