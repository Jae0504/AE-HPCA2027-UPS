#!/usr/bin/env python3
"""Build the Table 4 benchmark (copied from HPCA_revision/experiments/predicate_scalability/build_review.py).

The sources in src/ are the original predicate-scalability benchmark; this script writes the
instrumented variant (UPS shared FID scan + per-job IAA telemetry) to build/ and compiles it.
Changes from the original script: paths (src/ -> build/, this checkout's QPL) and no hash manifest.
"""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
BUILD = ROOT / 'build'
REPO = ROOT.parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Instrumentation anchor count {text.count(old)}: {old[:80]}')
    return text.replace(old, new, 1)


def main():
    BUILD.mkdir(exist_ok=True)
    original = (SRC / 'predicate_scalability.cpp').read_text()
    text = original
    setup = original[original.index('int run_experiment('):original.index('    // Validate against the original traversal')]
    setup = setup.replace('int run_experiment(', 'int run_review_experiment(', 1)
    (BUILD / 'review_setup.inc').write_text(setup)
    text = replace(text, 'using Clock = std::chrono::steady_clock;',
                   'using Clock = std::chrono::steady_clock;\n#include "review_metrics.hpp"')
    start, end = text.index('void ensure_checked('), text.index('struct CooperativeView')
    text = text[:start] + '''void ensure_checked(std::vector<uint8_t>& raw, std::atomic<uint8_t>& state,
                    const compass_iaa_filter::detail::IaaBlockStorage& storage,
                    size_t bid, size_t bsize,
                    compass_iaa_filter::detail::QplJobHandle* decomp,
                    uint64_t& retries) {
    auto s = state.load(std::memory_order_acquire);
    if (s == 2) { if (review_metrics::active) ++review_metrics::active->ready_hits; return; }
    if (s == 0) {
        uint8_t expected = 0;
        if (state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            if (review_metrics::active) ++review_metrics::active->owners;
            try {
                review_metrics::execute(decomp->job(), [&](qpl_job* job) {
                    job->op = qpl_op_decompress;
                    job->next_in_ptr = const_cast<uint8_t*>(storage.compressed_blocks[bid].data());
                    job->available_in = static_cast<uint32_t>(storage.compressed_blocks[bid].size());
                    job->next_out_ptr = raw.data() + bid * bsize;
                    job->available_out = static_cast<uint32_t>(storage.raw_block_sizes[bid]);
                    job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST;
                }, retries);
                if (decomp->job()->total_out != storage.raw_block_sizes[bid])
                    throw std::runtime_error("IAA decoded length mismatch");
                state.store(2, std::memory_order_release); return;
            } catch (...) { state.store(3, std::memory_order_release); throw; }
        }
    }
    review_metrics::wait_ready(state);
}

''' + text[end:]
    local = (SRC / 'uncoordinated.hpp').read_text()
    start, end = local.index('    auto* job = decomp->job();'), local.index('    ready = 1;')
    local = local[:start] + '''    review_metrics::execute(decomp->job(), [&](qpl_job* job) {
        job->op = qpl_op_decompress;
        job->next_in_ptr = const_cast<uint8_t*>(storage.compressed_blocks[bid].data());
        job->available_in = static_cast<uint32_t>(storage.compressed_blocks[bid].size());
        job->next_out_ptr = raw.data() + bid * bsize;
        job->available_out = static_cast<uint32_t>(storage.raw_block_sizes[bid]);
        job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST;
    }, retries);
    if (decomp->job()->total_out != storage.raw_block_sizes[bid])
        throw std::runtime_error("Private decoded length mismatch");
''' + local[end:]
    (BUILD / 'review_uncoordinated.hpp').write_text(local)
    text = replace(text, '#include "uncoordinated.hpp"', '#include "review_uncoordinated.hpp"\n#include "ups_predicate_scan.hpp"')
    text = replace(text, 'enum class SearchMode { OverlayOnly, Cooperative, Uncoordinated };',
                   'enum class SearchMode { OverlayOnly, Cooperative, Uncoordinated, UpsShared, UpsPrivate };')
    text = replace(text, '    throw std::runtime_error("Unknown method: " + method);',
                   '    if (method == "ups_fid_shared") return SearchMode::UpsShared;\n'
                   '    if (method == "ups_fid_private") return SearchMode::UpsPrivate;\n'
                   '    throw std::runtime_error("Unknown method: " + method);')
    text = replace(text, '    size_t fid_blocks = 0, tb_blocks = 0;\n};',
                   '    size_t fid_blocks = 0, tb_blocks = 0;\n'
                   '    std::vector<review_metrics::Worker> telemetry;\n'
                   '    review_metrics::Activity activity;\n'
                   '    uint64_t fid_output_bytes = 0;\n};')
    text = replace(text, '    int64_t latency_ns = 0;\n};',
                   '    int64_t latency_ns = 0;\n    std::array<hnswlib::labeltype,10> ids{};\n};')
    text = replace(text, '                const References& refs) {',
                   '                const References& refs, UpsOutputs* ups = nullptr) {')
    text = replace(text, '    if (mode == SearchMode::Cooperative) shared.reset_states();',
                   '    if (mode == SearchMode::Cooperative || ups) shared.reset_states();\n'
                   '    if (ups) { ups->reset(predicates, unique_count, mode == SearchMode::UpsPrivate); ups->acquire(); }')
    text = replace(text, '    std::vector<WorkerResult> workers(nt);',
                   '    std::vector<WorkerResult> workers(nt);\n    std::vector<review_metrics::Worker> telemetry(nt);')
    text = replace(text, '                int pid = tid % unique_count;',
                   '                auto scan_job = ups ? compass_iaa_filter::detail::make_hardware_job("FID scan worker") : nullptr;\n'
                   '                int pid = tid % unique_count;\n'
                   '                auto& trace = telemetry[tid]; trace.predicate = pid;\n'
                   '                review_metrics::active = cfg.value("trace_jobs", true) ? &trace : nullptr;')
    text = replace(text, '                    auto begin = Clock::now();',
                   '                    trace.query = qid;\n'
                   '                    if (!trace.first_query_ns) trace.first_query_ns = review_metrics::now_ns();\n'
                   '                    auto begin = Clock::now();')
    text = replace(text, '                    auto end = Clock::now();',
                   '                    auto end = Clock::now();\n'
                   '                    trace.last_query_ns = review_metrics::now_ns();')
    text = replace(text, '                    worker.samples.push_back({tid, qid, pid,\n'
                   '                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()});',
                   '                    Sample sample{tid, qid, pid,\n'
                   '                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()};\n'
                   '                    if (result.size() != 10) throw std::runtime_error("Expected ten results");\n'
                   '                    for (size_t rank = 0; rank < 10; ++rank) sample.ids[rank] = result[rank].second;\n'
                   '                    worker.samples.push_back(sample);')
    text = replace(text, '                else {\n                    UncoordinatedView local_view',
                   '                else if (mode == SearchMode::UpsShared || mode == SearchMode::UpsPrivate) {\n'
                   '                    UpsView view{shared, *ups, mode == SearchMode::UpsPrivate ? size_t(tid) : size_t(pid),\n'
                   '                                 predicates[pid], scan_job.get(), job.get(), worker.retries};\n'
                   '                    search_queries(view);\n'
                   '                } else {\n                    UncoordinatedView local_view')
    text = replace(text, '    auto t1 = Clock::now();\n    Batch batch;',
                   '    auto t1 = Clock::now();\n    if (ups) ups->release();\n    Batch batch;')
    text = replace(text, '    return batch;\n}',
                   '    if (ups) {\n'
                   '        batch.fid_blocks = ups->ready_blocks(); batch.fid_output_bytes = ups->ready_output_bytes();\n'
                   '        for (size_t i = 0; i < shared.tb_num_blocks; ++i)\n'
                   '            batch.tb_blocks += shared.tb_block_state[i].load() == 2;\n'
                   '    }\n'
                   '    batch.activity = review_metrics::activity(telemetry);\n'
                   '    batch.telemetry = std::move(telemetry);\n    return batch;\n}')
    text = text[:text.index('int main(int argc, char** argv) {')] + '#include "review_driver.hpp"\n'
    (BUILD / 'review_benchmark.cpp').write_text(text)
    cmd = ['g++', '-Ofast', '-std=c++20', '-march=native', '-fopenmp', '-ftree-vectorize',
           '-DNDEBUG', '-Wall', '-Wextra', '-pthread', '-Isrc', '-Ibuild', f'-I{REPO}/qpl/include',
           'build/review_benchmark.cpp', '-o', 'build/predicate_scalability_review',
           f'{REPO}/build/qpl/sources/libqpl.a', '-ldl', '-lpthread']
    (ROOT / 'build/tmp').mkdir(exist_ok=True)
    with (ROOT / 'build/review.compile.log').open('w') as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, TMPDIR=str(ROOT / 'build/tmp')))
    print('Built build/predicate_scalability_review', flush=True)


if __name__ == '__main__':
    main()
