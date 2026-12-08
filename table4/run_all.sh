#!/usr/bin/env bash
# table4/run_all.sh — Table 4: concurrent queries with P distinct predicates.
#
# SIFT1M, 32 workers pinned to CPUs 0-31 (NUMA 0). Worker t evaluates predicate t % P, where the
# predicates are synthetic_id_bucket == 0..31 (1% each), for P = 1 2 4 8 16 32. efSearch is chosen
# per P so that recall@10 lies in [0.955, 0.970] (the benchmark tunes and validates it against
# exact filtered ground truth). k=10, 128 queries/run, 3 warmup + 100 measured runs, one IAA
# device with 8 engines. Method: UPS with a shared IAA FID scan (fused decompress + equality scan)
# and shared on-demand TB decompression; every IAA job is traced.
# The benchmark (src/, built by build.py) is the predicate-scalability reviewer experiment.
#
# Outputs: out/run_<UTC>/measurements/{batches,query_latencies,jobs,...}.csv and
#          out/run_<UTC>/table4.csv; the table is printed at the end.
#
# Usage: bash table4/run_all.sh [--runs 100] [--warmup 3] [--out-dir PATH]
#        bash table4/run_all.sh --table-only RUN_DIR      (recompute the table from a run)
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$DIR")"
RUNS=""; WARMUP=""
OUT="$DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --out-dir) OUT="$2"; shift 2 ;;
    --table-only) python3 "$DIR/table.py" "$2/measurements" --csv "$2/table4.csv"; exit 0 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

bash "$REPO/figure13/configure_iaa.sh" --engines 8 --numa-node 0 --check >/dev/null || {
  echo "ERROR: need 8 IAA engines with a user work queue on NUMA 0:" >&2
  echo "  sudo bash $REPO/figure13/configure_iaa.sh --engines 8 --numa-node 0 && sudo chown -R \$(id -un) /dev/iax" >&2
  exit 1; }
[[ -f "$REPO/build/qpl/sources/libqpl.a" ]] || make -C "$REPO" qpl
python3 "$DIR/build.py"

mkdir -p "$OUT"
python3 - "$DIR/configs/sift1m_1pct.json" "$OUT/config.json" "$RUNS" "$WARMUP" <<'EOF'
import json, sys
src, dst, runs, warmup = sys.argv[1:]
c = json.load(open(src))
if runs: c['runs'] = int(runs)
if warmup: c['warmup'] = int(warmup)
json.dump(c, open(dst, 'w'), indent=2)
EOF
echo "=== [table4] out=$OUT ==="
OMP_NUM_THREADS=1 numactl --physcpubind=0-31 --membind=0 \
  "$DIR/build/predicate_scalability_review" "$OUT/config.json" "$OUT/measurements" | tee "$OUT/stdout.log"
python3 "$DIR/table.py" "$OUT/measurements" --csv "$OUT/table4.csv"
echo "=== [table4] done: $OUT ==="
