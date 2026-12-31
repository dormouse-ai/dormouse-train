// CPU gates for EXPONENT-IDEAS-2: ENA (exact PPM suffix prior) and ECRD (k-suffix repetition).
// Read-only on data; train.bin and heldout.bin only. No GPU, no disk dumps.
//
// Compile: g++ -O3 -march=native -fopenmp -o /tmp/opencode/exponent_cpu_gates exponent_cpu_gates.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <string>
#include <vector>
#include <chrono>
#include <parallel/algorithm>
#include <omp.h>

static const char *TRAIN_PATH = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin";
static const char *HELDOUT_PATH = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin";
static const char *TOKBYTES_PATH = "/tmp/opencode/tok_bytes.bin";
static const uint64_t POLY_B = 11400714819323198485ull; // odd golden-ratio constant

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static std::vector<uint16_t> load_u16(const char *path, size_t *out_n = nullptr) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz % 2) { fprintf(stderr, "odd size %s\n", path); exit(1); }
    std::vector<uint16_t> v((size_t)sz / 2);
    size_t got = fread(v.data(), 2, v.size(), f);
    fclose(f);
    if (got != v.size()) { fprintf(stderr, "short read %s\n", path); exit(1); }
    if (out_n) *out_n = v.size();
    return v;
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------- ECRD -------------------------
struct EcrdStats {
    uint64_t Npos = 0;
    uint64_t distinct = 0;
    uint64_t maxn = 0;
    unsigned __int128 sum_n2 = 0;
    uint64_t pos_rep = 0; // positions with n_c >= 2
    uint64_t pos_rep3 = 0, pos_rep4 = 0;
    // bins by n_c: [1], [2], [3-4], [5-8], [9-16], [17-64], [65-256], [257-1024], [>1024]
    uint64_t bins_ctx[9] = {0};
    uint64_t bins_pos[9] = {0};
};

static int bin_of(uint64_t n) {
    if (n == 1) return 0;
    if (n == 2) return 1;
    if (n <= 4) return 2;
    if (n <= 8) return 3;
    if (n <= 16) return 4;
    if (n <= 64) return 5;
    if (n <= 256) return 6;
    if (n <= 1024) return 7;
    return 8;
}

static EcrdStats compute_ecrd(const std::vector<uint16_t> &tok, size_t ntok, int k) {
    const size_t M = ntok - k + 1;
    std::vector<uint64_t> h(M);
    const uint64_t B = POLY_B;
    uint64_t powB = 1;
    for (int i = 0; i < k - 1; i++) powB *= B;
    uint64_t hh = 0;
    for (int j = 0; j < k; j++) hh = hh * B + (uint64_t)tok[j] + 1;
    for (size_t i = 0; i < M; i++) {
        h[i] = splitmix64(hh);
        if (i + 1 < M) {
            hh = (hh - ((uint64_t)tok[i] + 1) * powB) * B + ((uint64_t)tok[i + k] + 1);
        }
    }
    double t0 = now_s();
    __gnu_parallel::sort(h.begin(), h.end());
    double t1 = now_s();
    fprintf(stderr, "ecrd k=%d ntok=%zu M=%zu sort_s=%.1f\n", k, ntok, M, t1 - t0);
    EcrdStats st;
    st.Npos = M;
    auto process = [&](uint64_t cnt) {
        st.distinct++;
        if (cnt > st.maxn) st.maxn = cnt;
        st.sum_n2 += (unsigned __int128)cnt * cnt;
        if (cnt >= 2) st.pos_rep += cnt;
        if (cnt >= 3) st.pos_rep3 += cnt;
        if (cnt >= 4) st.pos_rep4 += cnt;
        int b = bin_of(cnt);
        st.bins_ctx[b]++;
        st.bins_pos[b] += cnt;
    };
    uint64_t run = 1;
    for (size_t i = 1; i < M; i++) {
        if (h[i] == h[i - 1]) run++;
        else { process(run); run = 1; }
    }
    process(run);
    return st;
}

static long double ecrd_m(const EcrdStats &s) {
    return (long double)s.sum_n2 / (long double)s.Npos;
}
static long double ecrd_r(const EcrdStats &s) {
    return (long double)s.pos_rep / (long double)s.Npos;
}

static void print_ecrd_json(FILE *f, const char *tag, int k, const EcrdStats &s) {
    long double m = ecrd_m(s), r = ecrd_r(s);
    const char *bl = "1,2,3-4,5-8,9-16,17-64,65-256,257-1024,>1024";
    fprintf(f, "  {\"tag\":\"%s\",\"k\":%d,\"positions\":%llu,\"distinct_contexts\":%llu,"
               "\"m_k\":%.6Lf,\"r_k\":%.6Lf,\"r_k_ge3\":%.6Lf,\"r_k_ge4\":%.6Lf,"
               "\"max_n_c\":%llu,\"eff_distinct\":%.1Lf,\"bins\":\"%s\",\"bins_ctx\":[",
            tag, k, (unsigned long long)s.Npos, (unsigned long long)s.distinct,
            m, r, (long double)s.pos_rep3 / s.Npos, (long double)s.pos_rep4 / s.Npos,
            (unsigned long long)s.maxn, (long double)s.Npos / m, bl);
    for (int i = 0; i < 9; i++) fprintf(f, "%s%llu", i ? "," : "", (unsigned long long)s.bins_ctx[i]);
    fprintf(f, "],\"bins_pos\":[");
    for (int i = 0; i < 9; i++) fprintf(f, "%s%llu", i ? "," : "", (unsigned long long)s.bins_pos[i]);
    fprintf(f, "]}");
}

static int mode_ecrd(const char *json_path) {
    size_t n = 0;
    std::vector<uint16_t> train = load_u16(TRAIN_PATH, &n);
    fprintf(stderr, "train tokens=%zu\n", n);
    const size_t PREFIX = 32768000; // 4000 steps * 8192 tok
    FILE *f = fopen(json_path, "w");
    if (!f) { perror(json_path); return 1; }
    fprintf(f, "{\n \"schema\":\"exp-cpu-gates-ecrd-v1\",\n \"train_path\":\"%s\",\n \"train_tokens\":%zu,\n \"prefix_tokens\":%zu,\n \"results\":[\n", TRAIN_PATH, n, PREFIX);
    bool first = true;
    for (int k : {4, 8, 16}) {
        for (int prefix = 0; prefix < 2; prefix++) {
            size_t nt = prefix ? PREFIX : n;
            EcrdStats s = compute_ecrd(train, nt, k);
            if (!first) fprintf(f, ",\n");
            first = false;
            char tag[32];
            snprintf(tag, sizeof(tag), prefix ? "prefix32.768M" : "full_train");
            print_ecrd_json(f, tag, k, s);
            if (!prefix) {
                printf("ECRD %s k=%d M=%llu distinct=%llu m_k=%.6Lf r_k=%.6Lf r_ge3=%.6Lf max_n=%llu bins_pos=[",
                       tag, k, (unsigned long long)s.Npos, (unsigned long long)s.distinct,
                       ecrd_m(s), ecrd_r(s), (long double)s.pos_rep3 / s.Npos, (unsigned long long)s.maxn);
                for (int i = 0; i < 9; i++) printf("%s%llu", i ? "," : "", (unsigned long long)s.bins_pos[i]);
                printf("]\n");
                fflush(stdout);
            } else {
                printf("ECRD %s k=%d M=%llu distinct=%llu m_k=%.6Lf r_k=%.6Lf r_ge3=%.6Lf max_n=%llu\n",
                       tag, k, (unsigned long long)s.Npos, (unsigned long long)s.distinct,
                       ecrd_m(s), ecrd_r(s), (long double)s.pos_rep3 / s.Npos, (unsigned long long)s.maxn);
                fflush(stdout);
            }
        }
    }
    fprintf(f, "\n ]\n}\n");
    fclose(f);
    return 0;
}

// ------------------------- ENA: PPM over SA -------------------------
// SA-IS (AtCoder-style), 32-bit symbols, 0..upper.
static void sa_naive(const std::vector<int> &s, std::vector<int> &sa) {
    int n = (int)s.size();
    sa.resize(n);
    for (int i = 0; i < n; i++) sa[i] = i;
    std::sort(sa.begin(), sa.end(), [&](int l, int r) {
        if (l == r) return false;
        while (l < n && r < n) {
            if (s[l] != s[r]) return s[l] < s[r];
            l++; r++;
        }
        return l == n;
    });
}
static void sa_doubling(const std::vector<int> &s, std::vector<int> &sa) {
    int n = (int)s.size();
    sa.resize(n);
    std::vector<int> rnk(s.begin(), s.end()), tmp(n);
    for (int i = 0; i < n; i++) sa[i] = i;
    for (int k = 1; k < n; k *= 2) {
        auto cmp = [&](int x, int y) {
            if (rnk[x] != rnk[y]) return rnk[x] < rnk[y];
            int rx = x + k < n ? rnk[x + k] : -1;
            int ry = y + k < n ? rnk[y + k] : -1;
            return rx < ry;
        };
        std::sort(sa.begin(), sa.end(), cmp);
        tmp[sa[0]] = 0;
        for (int i = 1; i < n; i++) tmp[sa[i]] = tmp[sa[i - 1]] + (cmp(sa[i - 1], sa[i]) ? 1 : 0);
        std::swap(tmp, rnk);
        if (rnk[sa[n - 1]] == n - 1) break;
    }
}
static void sa_is(const std::vector<int> &s, int upper, std::vector<int> &sa) {
    const int n = (int)s.size();
    if (n == 0) { sa.clear(); return; }
    if (n == 1) { sa = {0}; return; }
    if (n == 2) { sa = (s[0] < s[1]) ? std::vector<int>{0, 1} : std::vector<int>{1, 0}; return; }
    if (n < 10) { sa_naive(s, sa); return; }
    if (n < 40) { sa_doubling(s, sa); return; }
    std::vector<uint8_t> ls(n);
    for (int i = n - 2; i >= 0; i--) {
        ls[i] = (s[i] == s[i + 1]) ? ls[i + 1] : (s[i] < s[i + 1]);
    }
    std::vector<int> sum_l(upper + 2, 0), sum_s(upper + 2, 0);
    for (int i = 0; i < n; i++) {
        if (!ls[i]) sum_s[s[i]]++;
        else sum_l[s[i] + 1]++;
    }
    for (int i = 0; i <= upper; i++) {
        sum_s[i] += sum_l[i];
        if (i < upper) sum_l[i + 1] += sum_s[i];
    }
    auto induce = [&](const std::vector<int> &lms) {
        std::fill(sa.begin(), sa.end(), -1);
        std::vector<int> buf(upper + 2);
        memcpy(buf.data(), sum_s.data(), sizeof(int) * (upper + 1));
        for (int d : lms) {
            if (d == n) continue;
            sa[buf[s[d]]++] = d;
        }
        memcpy(buf.data(), sum_l.data(), sizeof(int) * (upper + 2));
        sa[buf[s[n - 1]]++] = n - 1;
        for (int i = 0; i < n; i++) {
            int v = sa[i];
            if (v >= 1 && !ls[v - 1]) sa[buf[s[v - 1]]++] = v - 1;
        }
        memcpy(buf.data(), sum_l.data(), sizeof(int) * (upper + 2));
        for (int i = n - 1; i >= 0; i--) {
            int v = sa[i];
            if (v >= 1 && ls[v - 1]) sa[--buf[s[v - 1] + 1]] = v - 1;
        }
    };
    sa.assign(n, -1);
    std::vector<int> lms_map(n + 1, -1);
    int m = 0;
    for (int i = 1; i < n; i++) {
        if (!ls[i - 1] && ls[i]) lms_map[i] = m++;
    }
    std::vector<int> lms;
    lms.reserve(m);
    for (int i = 1; i < n; i++) {
        if (!ls[i - 1] && ls[i]) lms.push_back(i);
    }
    induce(lms);
    if (m) {
        std::vector<int> sorted_lms;
        sorted_lms.reserve(m);
        for (int v : sa) if (lms_map[v] != -1) sorted_lms.push_back(v);
        std::vector<int> rec_s(m);
        int rec_upper = 0;
        rec_s[lms_map[sorted_lms[0]]] = 0;
        for (int i = 1; i < m; i++) {
            int l = sorted_lms[i - 1], r = sorted_lms[i];
            int end_l = (lms_map[l] + 1 < m) ? lms[lms_map[l] + 1] : n;
            int end_r = (lms_map[r] + 1 < m) ? lms[lms_map[r] + 1] : n;
            bool same = true;
            if (end_l - l != end_r - r) same = false;
            else {
                while (l < end_l) {
                    if (s[l] != s[r]) break;
                    l++; r++;
                }
                if (l == n || s[l] != s[r]) same = false;
            }
            if (!same) rec_upper++;
            rec_s[lms_map[sorted_lms[i]]] = rec_upper;
        }
        std::vector<int> rec_sa;
        sa_is(rec_s, rec_upper, rec_sa);
        for (int i = 0; i < m; i++) sorted_lms[i] = lms[rec_sa[i]];
        induce(sorted_lms);
    }
}

struct Query {
    uint32_t start; // index in heldout vector
    uint8_t len;
    uint32_t lo, hi; // SA interval [lo,hi)
    uint32_t occ;    // hi-lo (occurrences of the string)
    uint32_t n;      // occurrences with a following token (pos+len < N)
    uint32_t V;      // distinct following tokens
};

struct FlatMap {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals;
    size_t mask, sz;
    FlatMap(size_t cap_pow2) : keys(cap_pow2, UINT64_MAX), vals(cap_pow2, 0), mask(cap_pow2 - 1), sz(0) {}
    inline uint32_t find_or_insert(uint64_t key, bool &inserted) {
        if ((sz + 1) * 10 >= keys.size() * 7) rehash(keys.size() * 2);
        size_t i = (size_t)key & mask;
        while (true) {
            if (keys[i] == UINT64_MAX) {
                keys[i] = key; vals[i] = (uint32_t)sz; sz++; inserted = true; return vals[i];
            }
            if (keys[i] == key) { inserted = false; return vals[i]; }
            i = (i + 1) & mask;
        }
    }
    inline int find(uint64_t key) const {
        size_t i = (size_t)key & mask;
        while (true) {
            if (keys[i] == key) return (int)vals[i];
            if (keys[i] == UINT64_MAX) return -1;
            i = (i + 1) & mask;
        }
    }
    void rehash(size_t ncap) {
        std::vector<uint64_t> nk(ncap, UINT64_MAX);
        std::vector<uint32_t> nv(ncap, 0);
        size_t nmask = ncap - 1;
        for (size_t i = 0; i < keys.size(); i++) {
            if (keys[i] != UINT64_MAX) {
                size_t j = (size_t)keys[i] & nmask;
                while (nk[j] != UINT64_MAX) j = (j + 1) & nmask;
                nk[j] = keys[i]; nv[j] = vals[i];
            }
        }
        keys.swap(nk); vals.swap(nv); mask = nmask;
    }
};

// hash of a substring seq[0..len) with token+1
static inline uint64_t hash_seq(const uint16_t *seq, int len) {
    uint64_t h = 0;
    for (int j = 0; j < len; j++) h = h * POLY_B + (uint64_t)seq[j] + 1;
    return splitmix64(h ^ ((uint64_t)len * 0x9E3779B97F4A7C15ull));
}

static int mode_ena(const char *json_path) {
    size_t ntrain = 0;
    std::vector<uint16_t> train = load_u16(TRAIN_PATH, &ntrain);
    size_t nheld = 0;
    std::vector<uint16_t> held = load_u16(HELDOUT_PATH, &nheld);
    std::vector<uint8_t> bytelen;
    {
        FILE *fb = fopen(TOKBYTES_PATH, "rb");
        if (!fb) { perror(TOKBYTES_PATH); return 1; }
        fseek(fb, 0, SEEK_END); long sz = ftell(fb); fseek(fb, 0, SEEK_SET);
        bytelen.resize(sz);
        if (fread(bytelen.data(), 1, sz, fb) != (size_t)sz) { fprintf(stderr, "short tokbytes\n"); return 1; }
        fclose(fb);
    }
    fprintf(stderr, "train=%zu held=%zu bytelen=%zu\n", ntrain, nheld, bytelen.size());
    if (nheld != 64 * 2049) { fprintf(stderr, "heldout size mismatch\n"); return 1; }
    const int MAXO = 16;

    // build suffix array
    double t0 = now_s();
    std::vector<int> s(ntrain);
    for (size_t i = 0; i < ntrain; i++) s[i] = (int)train[i];
    int upper = 0;
    for (size_t i = 0; i < ntrain; i++) if (s[i] > upper) upper = s[i];
    std::vector<int> sa;
    sa_is(s, upper, sa);
    fprintf(stderr, "SA built n=%zu upper=%d time_s=%.1f\n", ntrain, upper, now_s() - t0);
    std::vector<int>().swap(s);

    // Build all substring queries: for each window w, each position u in [0,2048],
    // each length m in [1, min(17, u+1)] ending at u.
    const size_t NQSLOT = 64ull * 2049ull * 18ull; // [w][u][m], m=1..17 stored at m
    std::vector<uint32_t> gram_qid(NQSLOT, UINT32_MAX);
    auto slot = [](int w, int u, int m) -> size_t { return ((size_t)w * 2049 + u) * 18 + m; };
    FlatMap qmap(1u << 22); // ~4M slots, initial; will grow if needed
    std::vector<Query> queries;
    queries.reserve(2500000);
    for (int w = 0; w < 64; w++) {
        size_t base = (size_t)w * 2049;
        for (int u = 0; u <= 2048; u++) {
            int maxm = std::min(17, u + 1);
            for (int m = 1; m <= maxm; m++) {
                size_t start = base + (u - m + 1);
                uint64_t key = hash_seq(&held[start], m);
                if (key == UINT64_MAX) key = UINT64_MAX - 1;
                bool ins = false;
                uint32_t qid = qmap.find_or_insert(key, ins);
                if (ins) {
                    Query q; q.start = (uint32_t)start; q.len = (uint8_t)m;
                    q.lo = q.hi = q.occ = q.n = q.V = 0;
                    queries.push_back(q);
                }
                gram_qid[slot(w, u, m)] = qid;
            }
        }
    }
    fprintf(stderr, "queries unique=%zu slots filled=%zu\n", queries.size(), (size_t)64 * 2049 * 18);
    qmap = FlatMap(1); // release
    // Resolve SA intervals + followers in parallel
    const int N = (int)ntrain;
    const uint16_t *tr = train.data();
    const int *sap = sa.data();
    int nthreads = omp_get_max_threads();
    fprintf(stderr, "resolving %zu queries with %d threads...\n", queries.size(), nthreads);
    t0 = now_s();
    double t_mark = t0;
    #pragma omp parallel
    {
        std::vector<uint32_t> mark(32773, 0);
        uint32_t stamp = 0;
        #pragma omp for schedule(dynamic, 128)
        for (long long qi = 0; qi < (long long)queries.size(); qi++) {
            Query &q = queries[qi];
            const uint16_t *pat = &held[q.start];
            const int len = q.len;
            auto cmp = [&](int pos) -> int {
                for (int j = 0; j < len; j++) {
                    if (pos + j >= N) return -1;
                    uint16_t tv = tr[pos + j];
                    if (tv != pat[j]) return tv < pat[j] ? -1 : 1;
                }
                return 0;
            };
            // lower_bound cmp>=0
            int lo = 0, hi = N;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (cmp(sap[mid]) < 0) lo = mid + 1; else hi = mid;
            }
            int l0 = lo;
            // upper_bound cmp>0
            lo = l0; hi = N;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (cmp(sap[mid]) <= 0) lo = mid + 1; else hi = mid;
            }
            int l1 = lo;
            q.lo = (uint32_t)l0; q.hi = (uint32_t)l1; q.occ = (uint32_t)(l1 - l0);
            uint32_t nf = 0, V = 0;
            if (l1 > l0) {
                stamp++;
                if (stamp == 0) { std::fill(mark.begin(), mark.end(), 0); stamp = 1; }
                for (int i = l0; i < l1; i++) {
                    int pos = sap[i];
                    if (pos + len < N) {
                        nf++;
                        uint16_t y = tr[pos + len];
                        if (mark[y] != stamp) { mark[y] = stamp; V++; }
                    }
                }
            }
            q.n = nf; q.V = V;
        }
    }
    fprintf(stderr, "query resolve done time_s=%.1f\n", now_s() - t0);

    // unigram counts
    std::vector<uint64_t> unig(32773, 0);
    for (size_t i = 0; i < ntrain; i++) unig[train[i]]++;
    const long double Vunig = 32773.0L;
    auto p0 = [&](int y) -> long double {
        return ((long double)unig[y] + 0.5L) / ((long double)ntrain + 0.5L * Vunig);
    };
    // eval
    static const double LN2 = 0.693147180559945309417232121458176568;
    double tb0 = now_s();
    long double sum_nats[3] = {0, 0, 0}; // order 4, 8, 16
    long double sum_bytes = 0;
    double win_bpb[3][64];
    long long scored = 0;
    for (int w = 0; w < 64; w++) {
        long double wnats[3] = {0, 0, 0};
        long double wbytes = 0;
        size_t base = (size_t)w * 2049;
        for (int t = 1; t <= 2048; t++) {
            int y = held[base + t];
            long double bytes = bytelen[y];
            wbytes += bytes;
            long double p = p0(y);
            long double p4 = -1, p8 = -1, p16 = -1;
            int maxl = std::min(MAXO, t);
            int l4 = std::min(4, t), l8 = std::min(8, t), l16 = std::min(16, t);
            for (int l = 1; l <= maxl; l++) {
                uint32_t qc_id = gram_qid[slot(w, t - 1, l)];
                const Query &qc = queries[qc_id];
                if (qc.n > 0) {
                    uint32_t qy_id = gram_qid[slot(w, t, l + 1)];
                    const Query &qy = queries[qy_id];
                    long double Nc = (long double)qy.occ;
                    long double n = (long double)qc.n;
                    long double V = (long double)qc.V;
                    p = (Nc + V * p) / (n + V);
                }
                if (l == l4) p4 = p;
                if (l == l8) p8 = p;
                if (l == l16) p16 = p;
            }
            if (p4 < 0) p4 = p;
            if (p8 < 0) p8 = p;
            if (p16 < 0) p16 = p;
            long double ps[3] = {p4, p8, p16};
            for (int m = 0; m < 3; m++) {
                if (!(ps[m] > 0)) { fprintf(stderr, "bad p\n"); exit(1); }
                long double nats = -logl(ps[m]);
                wnats[m] += nats;
                sum_nats[m] += nats;
            }
            sum_bytes += bytes;
            scored++;
        }
        for (int m = 0; m < 3; m++) win_bpb[m][w] = (double)(wnats[m] / (wbytes * LN2));
    }
    double eval_s = now_s() - tb0;
    fprintf(stderr, "eval done scored=%lld bytes=%.0Lf time_s=%.1f\n", scored, sum_bytes, eval_s);
    // eval context coverage (for ECRD relevance)
    long double cov[3][5] = {{0}}; // orders 4,8,16: seen, rep2, rep3, mean_n, positions
    int ks[3] = {4, 8, 16};
    for (int oi = 0; oi < 3; oi++) {
        int l = ks[oi];
        long long pos = 0, seen = 0, rep2 = 0, rep3 = 0;
        long double sumn = 0;
        for (int w = 0; w < 64; w++)
            for (int t = l; t <= 2048; t++) {
                uint32_t qc_id = gram_qid[slot(w, t - 1, l)];
                const Query &qc = queries[qc_id];
                pos++;
                if (qc.n > 0) seen++;
                if (qc.n >= 2) rep2++;
                if (qc.n >= 3) rep3++;
                sumn += qc.n;
            }
        cov[oi][0] = (long double)seen / pos;
        cov[oi][1] = (long double)rep2 / pos;
        cov[oi][2] = (long double)rep3 / pos;
        cov[oi][3] = sumn / pos;
        cov[oi][4] = pos;
    }
    // report
    FILE *f = fopen(json_path, "w");
    if (!f) { perror(json_path); return 1; }
    const char *names[3] = {"ppm_order4", "ppm_order8", "ppm_order16"};
    fprintf(f, "{\n \"schema\":\"exp-cpu-gates-ena-v1\",\n \"train_path\":\"%s\",\n \"train_tokens\":%zu,\n \"heldout_path\":\"%s\",\n \"scored_tokens\":%lld,\n \"scored_bytes\":%.0Lf,\n \"bytes_per_token_scored\":%.9Lf,\n \"models\":{\n",
            TRAIN_PATH, ntrain, HELDOUT_PATH, scored, sum_bytes, sum_bytes / scored);
    for (int m = 0; m < 3; m++) {
        double mean = 0, var = 0;
        for (int w = 0; w < 64; w++) mean += win_bpb[m][w];
        mean /= 64;
        for (int w = 0; w < 64; w++) var += (win_bpb[m][w] - mean) * (win_bpb[m][w] - mean);
        double se = sqrt(var / 63 / 64);
        long double bpb = sum_nats[m] / (sum_bytes * LN2);
        long double nats_per_tok = sum_nats[m] / scored;
        fprintf(f, "  \"%s\":{\"bpb\":%.6Lf,\"nats_per_token\":%.6Lf,\"total_nats\":%.4Lf,\"window_mean_bpb\":%.6f,\"window_se_bpb\":%.6f,\"window_sd_bpb\":%.6f}%s\n",
                names[m], bpb, nats_per_tok, sum_nats[m], mean, se, sqrt(var / 63), (m < 2 ? "," : ""));
        printf("ENA %s bpb=%.6Lf nats/tok=%.6Lf window_mean=%.6f se=%.6f sd=%.6f\n",
               names[m], bpb, nats_per_tok, mean, se, sqrt(var / 63));
    }
    fprintf(f, " },\n \"eval_context_coverage\":{\n");
    for (int oi = 0; oi < 3; oi++) {
        fprintf(f, "  \"k%d\":{\"positions\":%.0Lf,\"seen_frac\":%.6Lf,\"repeat2_frac\":%.6Lf,\"repeat3_frac\":%.6Lf,\"mean_n_c\":%.6Lf}%s\n",
                ks[oi], cov[oi][4], cov[oi][0], cov[oi][1], cov[oi][2], cov[oi][3], oi < 2 ? "," : "");
        printf("ENA eval_cov k=%d positions=%.0Lf seen=%.6Lf rep2=%.6Lf rep3=%.6Lf mean_n=%.6Lf\n",
               ks[oi], cov[oi][4], cov[oi][0], cov[oi][1], cov[oi][2], cov[oi][3]);
    }
    fprintf(f, " },\n \"queries_unique\":%zu,\n \"sa_time_s\":%.1f,\n \"eval_time_s\":%.1f\n}\n", queries.size(), t_mark - t0 + (now_s() - tb0) - eval_s, eval_s);
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    if (getenv("GATES_TRAIN")) TRAIN_PATH = getenv("GATES_TRAIN");
    if (getenv("GATES_HELD")) HELDOUT_PATH = getenv("GATES_HELD");
    if (getenv("GATES_TOKBYTES")) TOKBYTES_PATH = getenv("GATES_TOKBYTES");
    if (argc < 2) { fprintf(stderr, "usage: %s ecrd <json> | ena <json>\n", argv[0]); return 2; }
    if (!strcmp(argv[1], "ecrd")) {
        const char *out = argc > 2 ? argv[2] : "/tmp/opencode/ecrd.json";
        return mode_ecrd(out);
    }
    if (!strcmp(argv[1], "ena")) {
        const char *out = argc > 2 ? argv[2] : "/tmp/opencode/ena.json";
        return mode_ena(out);
    }
    return 2;
}
