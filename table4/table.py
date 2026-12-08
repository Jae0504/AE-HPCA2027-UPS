#!/usr/bin/env python3
"""Compute Table 4 (concurrent queries with P distinct predicates) from a measurement directory.

Columns, all from the UPS method (ups_fid_shared) over the measured runs:
  QPS                 total queries / total batch wall time
  p99 (ms)            nearest-rank 99th percentile of per-query search latency
  #FID jobs/query     FID jobs (IAA fused decompress + equality scan, qpl op 0x20) / queries
  #TB jobs/query      TB jobs (IAA decompress, qpl op 0x00) / queries
  #FID retries/job    QPL queue-busy resubmissions per FID job
  TB wait latency     mean TB job time from request to completion (submission, queueing, device), us
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

METHOD = 'ups_fid_shared'
OP_TB, OP_FID = 0, 32


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('measurements', type=Path)
    ap.add_argument('--csv', type=Path, help='write the table here as CSV')
    args = ap.parse_args()
    m = args.measurements

    queries, wall, ef, recall = defaultdict(int), defaultdict(float), {}, {}
    for r in csv.DictReader(open(m / 'batches.csv')):
        if r['method'] != METHOD:
            continue
        p = int(r['unique_predicates'])
        queries[p] += int(r['queries']); wall[p] += float(r['wall_seconds'])
        ef[p], recall[p] = r['efSearch'], float(r['recall_at_10'])
    lat = defaultdict(list)
    for r in csv.DictReader(open(m / 'query_latencies.csv')):
        if r['method'] == METHOD:
            lat[int(r['unique_predicates'])].append(int(r['latency_ns']))
    jobs = defaultdict(lambda: dict(n=0, retries=0, wait_ns=0))
    for r in csv.DictReader(open(m / 'jobs.csv')):
        if r['method'] != METHOD:
            continue
        j = jobs[(int(r['unique_predicates']), int(r['operation']))]
        j['n'] += 1; j['retries'] += int(r['retries'])
        j['wait_ns'] += int(r['done_ns']) - int(r['requested_ns'])

    rows = []
    for p in sorted(queries):
        q = queries[p]
        if len(lat[p]) != q:
            raise SystemExit(f'P={p}: {len(lat[p])} latency samples for {q} queries')
        s = sorted(lat[p])
        p99 = s[max(1, math.ceil(0.99 * len(s))) - 1]
        fid, tb = jobs[(p, OP_FID)], jobs[(p, OP_TB)]
        rows.append(dict(P=p, efSearch=ef[p], recall_at_10=f'{recall[p]:.4f}', QPS=round(q / wall[p]),
                         p99_ms=f'{p99 / 1e6:.2f}', fid_jobs_per_query=f'{fid["n"] / q:.3g}',
                         tb_jobs_per_query=f'{tb["n"] / q:.3g}',
                         fid_retries_per_job=f'{fid["retries"] / fid["n"]:.3g}' if fid['n'] else '0',
                         tb_wait_latency_us=round(tb['wait_ns'] / tb['n'] / 1000) if tb['n'] else 0))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    head = ['P', 'QPS', 'p99 (ms)', '#FID jobs/query', '#TB jobs/query', '#FID retries/job', 'TB wait latency (us)', 'efSearch', 'recall@10']
    keys = ['P', 'QPS', 'p99_ms', 'fid_jobs_per_query', 'tb_jobs_per_query', 'fid_retries_per_job', 'tb_wait_latency_us', 'efSearch', 'recall_at_10']
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for r in rows:
        print('| ' + ' | '.join(f'{r[k]:,}' if k == 'QPS' else str(r[k]) for k in keys) + ' |')


if __name__ == '__main__':
    main()
