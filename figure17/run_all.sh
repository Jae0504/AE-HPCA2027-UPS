#!/usr/bin/env bash
# figure17/run_all.sh — Figure 17: UPS uncoordinated vs cooperative IAA decompression.
#
# Workload (EM, 10% selectivity, recall@10 = 0.957): SIFT1M, synthetic_id_bucket == 5,
# HNSW M=128 efc=200, ef=300, k=10, 100 queries/run, 3 warmup + 100 measured runs, one IAA
# device with 8 engines (NUMA 0). Distance is scalar (no AVX/SIMD; see Makefile). For each thread count T in 1 2 4 8 16 32, threads are pinned to
# CPUs 0..T-1 and each method runs in its own process with identical parameters (alternating the
# two methods in one process lets one disturb the other's cache state; measured separately, the
# 1-thread latencies agree as in the original):
#   Uncoordinated — each worker decompresses FID/TB blocks into its own buffer (no sharing).
#   Cooperative   — workers share decoded blocks; each block is decompressed once (UPS).
#   Overlay-Only  — raw FID/TB resident, no IAA. Not in this figure; measured here so that
#                   figure18/run_all.sh (Overlay-Only vs UPS) can plot from this run directory.
# Before measuring, the binary checks that every method returns exactly the overlay-only top-10
# for every query and computes recall against brute-force filtered ground truth.
# Each (threads, method) is run in REPS separate processes (default 3; one process varies by about
# +-5% at 1 thread) and the plot uses the median process. Plotted per-query latency =
# 1e6 / mean batch QPS (the original figure's definition).
#
# Outputs: out/run_<UTC>/T<threads>_<method>_r<rep>/{results,batches,query_latencies,reference_recall}.csv,
#          out/run_<UTC>/all_processes.csv (every process), summary.csv (median per point),
#          out/run_<UTC>/ups_optimization.{pdf,png}
#
# Usage: bash figure17/run_all.sh [--threads 1 2 4 8 16 32] [--reps 3] [--runs 100] [--warmup 3]
#                                 [--out-dir PATH] [--no-plot]
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$DIR")"
THREADS=(1 2 4 8 16 32)
RUNS=""; WARMUP=""; PLOT=1; REPS=3
OUT="$DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) shift; THREADS=(); while [[ $# -gt 0 && "$1" != --* ]]; do THREADS+=("$1"); shift; done ;;
    --runs) RUNS="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --out-dir) OUT="$2"; shift 2 ;;
    --no-plot) PLOT=0; shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# One IAA device with 8 engines and an accessible user work queue (bash figure13/run_all.sh, or
# sudo bash figure13/configure_iaa.sh --engines 8, restores it after a reboot).
bash "$REPO/figure13/configure_iaa.sh" --engines 8 --numa-node 0 --check >/dev/null || {
  echo "ERROR: need 8 IAA engines with a user work queue on NUMA 0:" >&2
  echo "  sudo bash $REPO/figure13/configure_iaa.sh --engines 8 --numa-node 0 && sudo chown -R \$(id -un) /dev/iax" >&2
  exit 1; }

make -C "$DIR" >/dev/null
mkdir -p "$OUT"
echo "=== [figure17] threads=${THREADS[*]} out=$OUT ==="
METHODS=(overlay_only ups_uncoordinated ups_cooperative)
for t in "${THREADS[@]}"; do
 echo "--- $t thread(s)"
 for m in "${METHODS[@]}"; do
  python3 - "$DIR/configs/sift1m_10pct.json" "$OUT/config_T${t}_$m.json" "$t" "$RUNS" "$WARMUP" "$m" <<'EOF'
import json, sys
src, dst, t, runs, warmup, method = sys.argv[1:]
c = json.load(open(src)); t = int(t)
c.update(threads=t, cpu_ids=list(range(t)), methods=[method])
if runs: c['runs'] = int(runs)
if warmup: c['warmup'] = int(warmup)
json.dump(c, open(dst, 'w'), indent=2)
EOF
  for ((r = 0; r < REPS; r++)); do
    numactl --membind=0 "$DIR/build/ups_threads" "$OUT/config_T${t}_$m.json" "$OUT/T${t}_${m}_r$r" \
      | grep -E '^P=' | sed "s/^/  rep $r: /" || exit 1
  done
 done
done

python3 - "$OUT" "$REPS" "${THREADS[*]}" "${METHODS[@]}" <<'EOF'
import csv, sys
out, reps, threads, methods = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(), sys.argv[4:]
every, median = [], []
for t in threads:
    for m in methods:
        rows = []
        for r in range(reps):
            row = next(csv.DictReader(open(f'{out}/T{t}_{m}_r{r}/results.csv')))
            row['process'] = r; rows.append(row)
        every += rows
        median.append(sorted(rows, key=lambda x: float(x['mean_batch_qps']))[len(rows) // 2])
for name, rows in (('all_processes.csv', every), ('summary.csv', median)):
    with open(f'{out}/{name}', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
EOF
if ((PLOT)); then
  python3 "$DIR/plot_figure.py" --summary "$OUT/summary.csv" --out "$OUT/ups_optimization"
fi
echo "=== [figure17] done: $OUT ==="
