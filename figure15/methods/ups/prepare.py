#!/usr/bin/env python3
"""Generate direct-output UPS sources, preserving native scheduling/search loops.

The input remains an immutable copy-producing source. Relative native includes
are resolved at generation, so the generated translation unit can live locally.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
NATIVE = {
    'sift1m': 'end_to_end/vectordb/cpp_examples/filter_search_examples/exact_match/compass_search_w_iaa_async_grouping.cpp',
    'laion': 'end_to_end/vectordb/cpp_examples/filter_search_examples/range_search/compass_search_w_iaa_only_tb.cpp',
    'hnm': 'end_to_end/vectordb/cpp_examples/filter_search_examples/multiple_exact_match/compass_search_w_iaa.cpp',
    'arxiv': 'micro_rebuttal/high_cardinality_exact_match/compass_search_w_iaa_async_grouping_submitter.cpp',
}
ENERGY = {
    'sift1b': 'sift1b_exact_match/compass_search_w_iaa_async_grouping.cpp',
    'sift1m': 'exact_match/compass_search_w_iaa_async_grouping.cpp',
    'arxiv': 'exact_match/compass_search_w_iaa_async_grouping.cpp',
    'laion': 'range_search/compass_search_w_iaa_only_tb.cpp',
    'hnm': 'multiple_exact_match/compass_search_w_iaa.cpp',
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'Expected one occurrence, got {s.count(old)}: {old[:120]}')
    return s.replace(old, new)


def span(s, name):
    at = s.index(name + '(')
    start = s.rfind('\n', 0, at) + 1
    opening = s.index('{', at)
    depth = 0
    tokens = r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]'
    for t in re.finditer(tokens, s[opening:], re.S):
        if t[0] == '{':
            depth += 1
        elif t[0] == '}':
            depth -= 1
            if depth == 0:
                return start, opening, opening + t.end()
    raise ValueError(f'Unclosed function: {name}')


def edit_function(s, name, edit):
    a, _, b = span(s, name)
    return s[:a] + edit(s[a:b]) + s[b:]


def absolute_includes(s, source):
    def resolve(m):
        if m[1] in ('direct_output_audit.hpp', 'hnswlib.h', 'compass_iaa_filter.h'):
            return m[0]  # Headers supplied by the configured -I directories.
        p = source.parent / m[1]
        if not p.is_file():
            raise FileNotFoundError(f'Missing preserved native dependency: {p}')
        return '#include "' + str(p.resolve()) + '"'
    return re.sub(r'^#include "([^"\n]+)"', resolve, s, flags=re.M)


def patch(before, dataset):
    if 'UPS_DIRECT_OUTPUT_IMPLEMENTATION' in before:
        raise ValueError('Refusing to patch an already generated direct-output source')
    s = before
    fid_name = 'submit_fid_scan_jobs' if dataset == 'hnm' else 'submit_fid_scan_job'
    fid_dest = ('cache->leaves[leaf_idx].fid_blocks[block_id].matches.data()'
                if dataset == 'hnm' else 'cache->fid_blocks[block_id].matches.data()')

    def fid(part):
        part = once(part, 'job->next_out_ptr = out.data();',
                    f'job->next_out_ptr = {fid_dest};\n'
                    '            UPS_DIRECT_BIND(job, job->next_out_ptr, raw_len, out.data(), true);')
        pattern = r'std::copy_n\(out.begin\(\), produced, block.matches.begin\(\)\);'
        if dataset == 'hnm':
            pattern = r'std::copy\(\s*out.begin\(\),\s*out.begin\(\) \+ produced,\s*block.matches.begin\(\)\);'
        part, n = re.subn(pattern, 'UPS_DIRECT_COMPLETE(job); // IAA already wrote the search bitmap.', part)
        if n != 1:
            raise ValueError(f'Expected one FID copy, got {n}')
        return part
    s = edit_function(s, fid_name, fid)

    def tb(part):
        if dataset == 'laion':
            dest = 'cache->tb_outputs[block_id].data()'
        elif dataset == 'hnm':
            dest = 'cache->leaves[leaf_idx].tb_query_mask.data() + dst_offset'
        else:
            dest = 'cache->tb_query_mask.data() + dst_offset'
        part = once(part, 'job->next_out_ptr = out.data();',
                    f'job->next_out_ptr = {dest};\n'
                    '                UPS_DIRECT_BIND(job, job->next_out_ptr, segment_len, out.data(), false);')
        if dataset != 'laion':
            # Setup is immediate, but capture slice bounds explicitly as well.
            part = re.sub(r'(\[&, [^\]\n]*local_hi)([^\]\n]*)(\]\(qpl_job\*)',
                          lambda m: m[1] + m[2] + ', dst_offset' + m[3], part)
        pattern = (r'for \(size_t i = 0; i < produced; \+\+i\) \{\s*'
                   r'(?:const size_t dst_offset = \(span_offset \+ i\) % bytes_per_bucket;\s*)?'
                   r'(?:cache->|complete_cache\.)tb_query_mask\[dst_offset(?: \+ i)?\] \|= out\[i\];\s*\}')
        part, n = re.subn(pattern, 'UPS_DIRECT_COMPLETE(job); // No output copy or TB merge here.', part)
        if n != 1:
            raise ValueError(f'Expected one TB completion merge, got {n}')
        return part
    s = edit_function(s, 'submit_tb_prefetch_jobs', tb)

    if dataset == 'laion':
        s = once(s, 'struct AsyncRangeQueryCache {\n', '''struct AsyncRangeQueryCache {
    // One stable output per TB extract. Different buckets can overlap in the
    // logical mask, so they must not DMA into a shared final bitmap.
    std::vector<std::vector<uint8_t>> tb_outputs;
    std::vector<size_t> tb_output_starts;
''')
        def allocate(part):
            return once(part, '    AsyncRangeQueryCache cache;', '''    AsyncRangeQueryCache cache;
    cache.tb_outputs.resize(runtime.tb_storage.block_count());
    cache.tb_output_starts.resize(runtime.tb_storage.block_count());
    for (const auto& plan : runtime.tb_job_plans) {
        if (!cache.tb_outputs.at(plan.block_id).empty() || runtime.tb_bytes_per_bucket == 0)
            throw std::runtime_error("Duplicate/invalid direct TB output plan");
        cache.tb_outputs[plan.block_id].resize(plan.segment_len);
        cache.tb_output_starts[plan.block_id] = plan.span_offset % runtime.tb_bytes_per_bucket;
    }''')
        s = edit_function(s, 'make_preallocated_query_cache', allocate)
        def match(part):
            return once(part, '    return (cache->tb_query_mask[byte_idx] & bit) != 0;', '''    // Consume the IAA outputs in place. OR only the requested predicate bit;
    // the completion callback never copies/merges an entire output buffer.
    const size_t stride = runtime.tb_bytes_per_bucket;
    for (uint32_t block_id : runtime.tb_blocks_by_byte[byte_idx]) {
        const auto& output = cache->tb_outputs[block_id];
        size_t offset = (byte_idx + stride - cache->tb_output_starts[block_id]) % stride;
        for (; offset < output.size(); offset += stride) {
            if ((output[offset] & bit) != 0) return true;
        }
    }
    return false;''')
        s = edit_function(s, 'tb_match_node', match)

    search = {'laion': 'search_with_async_range_filter',
              'hnm': 'search_with_async_multi_eq_filter'}.get(dataset, 'search_with_async_eq_filter')
    a, _, b = span(before, search)
    x, _, y = span(s, search)
    if before[a:b] != s[x:y]:
        raise ValueError('Native search/synchronization body changed')
    proof = {'search_body_unchanged': True, 'search_sha256': digest(before[a:b]),
             'fid_output': 'preallocated search bitmap',
             'tb_output': 'persistent extract buffers read in place' if dataset == 'laion' else 'preallocated search TB mask slices'}
    # Everything from the end of the helper/search section to EOF is untouched,
    # including the full native energy enable/query-loop/disable boundary.
    if before[b:] != s[y:]:
        raise ValueError('Native measurement/energy loop changed')
    proof['measurement_tail_unchanged'] = True
    proof['measurement_tail_sha256'] = digest(before[b:])
    s = once(s, 'namespace fs = std::filesystem;',
             '#include "direct_output_audit.hpp"\n'
             '#define UPS_DIRECT_OUTPUT_IMPLEMENTATION 1\n\nnamespace fs = std::filesystem;')
    return s, proof


def generate(source, output, dataset, *, energy=False, reference=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    before = source.read_text()
    after, proof = (before, {'reference_copy_implementation': True}) if reference else patch(before, dataset)
    after = absolute_includes(after, source)
    if not reference:
        # Table 5 energy window around the timed search call (no-op unless built with -DENERGY_PROBE).
        after = once(after, 'const auto search_start = std::chrono::steady_clock::now();',
                     'ENERGY_PROBE_BEGIN();\n        const auto search_start = std::chrono::steady_clock::now();')
        after = once(after, 'const auto search_end = std::chrono::steady_clock::now();',
                     'const auto search_end = std::chrono::steady_clock::now();\n        ENERGY_PROBE_END();')
        after = '#include "energy_probe.hpp"\n' + after
    if energy and dataset == 'arxiv':
        after = '#define COMPASS_ENABLE_HNM_MANIFEST_EXACT_MATCH 1\n' + after
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(after)
    proof.update(source=str(source), source_sha256=digest(before), output=str(output),
                 output_sha256=digest(after), dataset=dataset, energy=energy)
    output.with_suffix('.preservation.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compass-root', type=Path, default=ROOT / 'native')
    p.add_argument('--source', type=Path)
    p.add_argument('--dataset', choices=sorted(set(NATIVE) | set(ENERGY)), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--energy', action='store_true')
    p.add_argument('--reference', action='store_true')
    a = p.parse_args()
    if not a.energy and not a.source and a.dataset not in NATIVE:
        p.error(f'{a.dataset} requires --energy or an explicit --source')
    source = a.source or (a.compass_root / 'micro_rebuttal/power_consumption_profile' / ENERGY[a.dataset]
                          if a.energy else a.compass_root / NATIVE[a.dataset])
    generate(source, a.output, a.dataset, energy=a.energy, reference=a.reference)


if __name__ == '__main__':
    main()
