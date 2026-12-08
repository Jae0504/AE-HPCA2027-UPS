// Filtered exact top-10 L2 groundtruth for SIFT1B.
// Brute-force over base vectors whose FID byte == gid, for the first NQ queries.
// Output: ivecs (per query: uint32 count(=K) then K uint32 base-indices).
//
// Usage: filtered_gt <base.bvecs> <query.bvecs> <fid.bin> <gid> <out.ivecs>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

static constexpr int   DIM = 128;
static constexpr size_t REC = 4 + DIM;   // 132 bytes per bvecs record
static constexpr int   NQ  = 100;        // first 100 queries
static constexpr int   K   = 10;

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "Usage: %s base.bvecs query.bvecs fid.bin gid out.ivecs\n", argv[0]);
        return 1;
    }
    const char* base_path  = argv[1];
    const char* query_path = argv[2];
    const char* fid_path   = argv[3];
    const int   gid        = atoi(argv[4]);
    const char* out_path   = argv[5];

    // ---- Load first NQ queries into RAM (as int for fast math) ----
    std::vector<int> qvec((size_t)NQ * DIM);
    {
        FILE* qf = fopen(query_path, "rb");
        if (!qf) { perror("open query"); return 1; }
        for (int q = 0; q < NQ; ++q) {
            int32_t d = 0;
            if (fread(&d, 4, 1, qf) != 1) { fprintf(stderr, "query read dim fail q=%d\n", q); return 1; }
            if (d != DIM) { fprintf(stderr, "query dim mismatch q=%d d=%d\n", q, d); return 1; }
            uint8_t tmp[DIM];
            if (fread(tmp, 1, DIM, qf) != DIM) { fprintf(stderr, "query read vec fail q=%d\n", q); return 1; }
            for (int j = 0; j < DIM; ++j) qvec[(size_t)q * DIM + j] = (int)tmp[j];
        }
        fclose(qf);
    }

    // ---- mmap FID file, build list of matching base indices ----
    size_t N = 0;
    std::vector<uint32_t> matches;
    {
        int fd = open(fid_path, O_RDONLY);
        if (fd < 0) { perror("open fid"); return 1; }
        struct stat st; fstat(fd, &st);
        size_t fsz = st.st_size;
        const uint8_t* fmap = (const uint8_t*)mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
        if (fmap == MAP_FAILED) { perror("mmap fid"); return 1; }
        // 8-byte header: uint32 N, uint32 (reserved); then N bytes.
        uint32_t hdrN; memcpy(&hdrN, fmap, 4);
        N = (size_t)hdrN;
        const uint8_t* fb = fmap + 8;
        if (8 + N != fsz) {
            fprintf(stderr, "WARN: fid size %zu != 8 + N(%zu)\n", fsz, N);
        }
        matches.reserve(N / 50);
        for (size_t i = 0; i < N; ++i)
            if ((int)fb[i] == gid) matches.push_back((uint32_t)i);
        munmap((void*)fmap, fsz);
        close(fd);
    }
    printf("N=%zu gid=%d matching_vectors=%zu\n", N, gid, matches.size());
    fflush(stdout);

    // ---- mmap base vectors read-only ----
    int bfd = open(base_path, O_RDONLY);
    if (bfd < 0) { perror("open base"); return 1; }
    struct stat bst; fstat(bfd, &bst);
    size_t bsz = bst.st_size;
    const uint8_t* bmap = (const uint8_t*)mmap(nullptr, bsz, PROT_READ, MAP_SHARED, bfd, 0);
    if (bmap == MAP_FAILED) { perror("mmap base"); return 1; }

    // Global per-query top-K kept as a simple sorted-ascending arrays guarded later by merge.
    // Strategy: each thread keeps, per query, a max-heap of size K (by distance). Merge at end.
    struct Cand { int64_t dist; uint32_t id; };

    const size_t M = matches.size();
    int nthreads = omp_get_max_threads();

    // thread-local heaps: [thread][query] -> vector<Cand> used as max-heap, size<=K
    std::vector<std::vector<std::vector<Cand>>> local(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        local[t].assign(NQ, {});
        for (int q = 0; q < NQ; ++q) local[t][q].reserve(K + 1);
    }

    auto cmp = [](const Cand& a, const Cand& b){ return a.dist < b.dist; }; // max-heap on dist

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& myheaps = local[tid];
        #pragma omp for schedule(dynamic, 4096)
        for (size_t m = 0; m < M; ++m) {
            uint32_t bi = matches[m];
            const uint8_t* bv = bmap + (size_t)bi * REC + 4; // skip 4-byte dim
            // load base vector once
            int bvi[DIM];
            for (int j = 0; j < DIM; ++j) bvi[j] = (int)bv[j];
            for (int q = 0; q < NQ; ++q) {
                const int* qv = &qvec[(size_t)q * DIM];
                int64_t dist = 0;
                for (int j = 0; j < DIM; ++j) {
                    int d = bvi[j] - qv[j];
                    dist += (int64_t)d * d;
                }
                auto& h = myheaps[q];
                if (h.size() < (size_t)K) {
                    h.push_back({dist, bi});
                    std::push_heap(h.begin(), h.end(), cmp);
                } else if (dist < h.front().dist) {
                    std::pop_heap(h.begin(), h.end(), cmp);
                    h.back() = {dist, bi};
                    std::push_heap(h.begin(), h.end(), cmp);
                }
            }
        }
    }

    // ---- Merge thread-local heaps per query, take global top-K ----
    std::vector<std::vector<Cand>> final_(NQ);
    for (int q = 0; q < NQ; ++q) {
        std::vector<Cand> pool;
        for (int t = 0; t < nthreads; ++t)
            for (auto& c : local[t][q]) pool.push_back(c);
        std::sort(pool.begin(), pool.end(),
                  [](const Cand& a, const Cand& b){
                      return a.dist != b.dist ? a.dist < b.dist : a.id < b.id; });
        if ((int)pool.size() > K) pool.resize(K);
        final_[q] = std::move(pool);
    }

    munmap((void*)bmap, bsz);
    close(bfd);

    // ---- Write ivecs ----
    FILE* of = fopen(out_path, "wb");
    if (!of) { perror("open out"); return 1; }
    for (int q = 0; q < NQ; ++q) {
        uint32_t cnt = (uint32_t)final_[q].size();
        if (cnt != (uint32_t)K)
            fprintf(stderr, "WARN: query %d has only %u candidates (< K)\n", q, cnt);
        fwrite(&cnt, 4, 1, of);
        for (auto& c : final_[q]) {
            uint32_t id = c.id;
            fwrite(&id, 4, 1, of);
        }
    }
    fclose(of);

    // ---- Validation print for query 0 ----
    printf("query0 top-%d (id:dist ascending):\n", K);
    for (auto& c : final_[0])
        printf("  %u : %lld\n", c.id, (long long)c.dist);
    fflush(stdout);
    return 0;
}
