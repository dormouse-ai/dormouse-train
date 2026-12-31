// CGW training-stream PPM-4 entropy H_t (exact interpolated Witten-Bell) over train.bin.
// Builds SA-IS over 319.8M train tokens; resolves all unique 1..4-token contexts that
// occur in the exact 4000-step training stream (seed 7, pack_docs 4) plus the 64
// eval-contract windows (for validation against cgw_ppm_tokens.bin).
// Output: H_train.bin (float32 [4000*8192]) + H_eval.bin (float32 [64*2048]) + JSON.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <parallel/algorithm>
#include <omp.h>

static const char *TRAIN_PATH = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin";
static const char *HELD_PATH = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin";
static const char *STARTS_PATH = "/dev/shm/cgw_work/starts.bin";
static const char *OUT_DIR = "/dev/shm/cgw_work";
static const int VOCAB = 32773;
static const int NSTEPS = 4000;
static const int SEQ = 8192;
static const int DOC = 2048;
static const int NWIN = 64;

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static std::vector<uint16_t> load_u16(const char *path, size_t *out_n = nullptr) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz % 2) { fprintf(stderr, "odd size %s\n", path); exit(1); }
    std::vector<uint16_t> v((size_t)sz / 2);
    if (fread(v.data(), 2, v.size(), f) != v.size()) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    if (out_n) *out_n = v.size();
    return v;
}
static std::vector<int64_t> load_i64(const char *path, size_t expect) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    std::vector<int64_t> v(expect);
    if (fread(v.data(), 8, expect, f) != expect) { fprintf(stderr, "short starts\n"); exit(1); }
    fclose(f);
    return v;
}

// ---------- SA-IS (AtCoder-style), same as cgw_ppm.cpp ----------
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
    for (int i = n - 2; i >= 0; i--) ls[i] = (s[i] == s[i + 1]) ? ls[i + 1] : (s[i] < s[i + 1]);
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
    for (int i = 1; i < n; i++) if (!ls[i - 1] && ls[i]) lms_map[i] = m++;
    std::vector<int> lms;
    lms.reserve(m);
    for (int i = 1; i < n; i++) if (!ls[i - 1] && ls[i]) lms.push_back(i);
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

static inline uint64_t pack_ctx(const uint16_t *tr, size_t end_pos, int len) {
    // left-aligned lanes: token j (earliest) at bits 48-16j, stored as token+1.
    uint64_t key = 0;
    size_t start = end_pos - (size_t)len + 1;
    for (int j = 0; j < len; j++)
        key |= ((uint64_t)tr[start + j] + 1ull) << (48 - 16 * j);
    return key;
}

struct Level {
    int l = 0;
    std::vector<uint64_t> keys;   // sorted left-aligned keys
    std::vector<double> H;        // entropy per key
    std::vector<uint32_t> lo, hi; // SA interval
    std::vector<uint32_t> sid;    // suffix key index in l-1
    std::vector<uint64_t> off;    // CSR offsets (levels 1..3)
    std::vector<uint16_t> fy;
    std::vector<uint32_t> fc;
    std::vector<double> fp;
};

int main() {
    double T0 = now_s();
    size_t N = 0, NH = 0;
    std::vector<uint16_t> tr = load_u16(TRAIN_PATH, &N);
    std::vector<uint16_t> held = load_u16(HELD_PATH, &NH);
    auto starts = load_i64(STARTS_PATH, NSTEPS);
    fprintf(stderr, "train=%zu held=%zu starts=%zu\n", N, NH, starts.size());
    if (NH != (size_t)NWIN * 2049) { fprintf(stderr, "heldout size mismatch\n"); return 1; }

    // unigram p0
    std::vector<uint64_t> unig(VOCAB, 0);
    for (size_t i = 0; i < N; i++) unig[tr[i]]++;
    std::vector<double> p0(VOCAB);
    long double H0 = 0.0L;
    for (int y = 0; y < VOCAB; y++) {
        long double p = ((long double)unig[y] + 0.5L) / ((long double)N + 0.5L * VOCAB);
        p0[y] = (double)p;
        H0 -= p * logl(p);
    }
    fprintf(stderr, "H0(unigram)=%.9Lf\n", H0);

    // suffix array
    double ts = now_s();
    std::vector<int> s(N);
    for (size_t i = 0; i < N; i++) s[i] = (int)tr[i];
    int upper = 0;
    for (size_t i = 0; i < N; i++) if (s[i] > upper) upper = s[i];
    std::vector<int> sa;
    sa_is(s, upper, sa);
    std::vector<int>().swap(s);
    fprintf(stderr, "SA built n=%zu upper=%d time_s=%.1f\n", N, upper, now_s() - ts);

    // sorted first-4-token codes in SA order
    ts = now_s();
    std::vector<uint64_t> code4(N);
    #pragma omp parallel for schedule(static)
    for (long long pos = 0; pos < (long long)N; pos++) {
        uint64_t v = 0;
        for (int j = 0; j < 4 && (size_t)pos + j < N; j++)
            v |= ((uint64_t)tr[pos + j] + 1ull) << (48 - 16 * j);
        code4[pos] = v;
    }
    std::vector<uint64_t> sa_code(N);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)N; i++) sa_code[i] = code4[sa[i]];
    std::vector<uint64_t>().swap(code4);
    fprintf(stderr, "sa_code time_s=%.1f\n", now_s() - ts);

    std::vector<Level> lv(5);
    for (int l = 1; l <= 4; l++) {
        ts = now_s();
        Level &L = lv[l];
        L.l = l;
        size_t per_doc_tr = (size_t)(DOC - (l - 1));
        size_t ntr = (size_t)NSTEPS * 4 * per_doc_tr;
        size_t nhe = (size_t)NWIN * per_doc_tr;
        std::vector<uint64_t> keys(ntr + nhe);
        #pragma omp parallel for schedule(static)
        for (long long sd = 0; sd < (long long)(NSTEPS * 4); sd++) {
            size_t st = (size_t)sd / 4, d = (size_t)sd % 4;
            size_t base = (size_t)starts[st] + d * DOC;
            size_t out = (size_t)sd * per_doc_tr;
            for (int p = l - 1; p < DOC; p++)
                keys[out + (p - (l - 1))] = pack_ctx(tr.data(), base + p, l);
        }
        #pragma omp parallel for schedule(static)
        for (long long w = 0; w < NWIN; w++) {
            size_t base = (size_t)w * 2049;
            size_t out = ntr + (size_t)w * per_doc_tr;
            for (int u = l - 1; u < DOC; u++)
                keys[out + (u - (l - 1))] = pack_ctx(held.data(), base + u, l);
        }
        __gnu_parallel::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        size_t C = keys.size();
        L.keys = std::move(keys);
        L.H.assign(C, 0.0);
        L.lo.assign(C, 0);
        L.hi.assign(C, 0);
        if (l > 1) L.sid.assign(C, 0);
        fprintf(stderr, "[l=%d] keys=%zu gen+sort+uniq %.1fs\n", l, C, now_s() - ts);

        // resolve SA intervals by linear merge sweep (keys ascending, sa_code sorted)
        ts = now_s();
        uint64_t lowmask = (l == 4) ? 0ull : ((1ull << (16 * (4 - l))) - 1ull);
        uint32_t i = 0;
        for (size_t ci = 0; ci < C; ci++) {
            uint64_t K = L.keys[ci];
            uint64_t Kh = K | lowmask;
            while (i < (uint32_t)N && sa_code[i] < K) i++;
            L.lo[ci] = i;
            while (i < (uint32_t)N && sa_code[i] <= Kh) i++;
            L.hi[ci] = i;
        }
        fprintf(stderr, "[l=%d] intervals %.1fs\n", l, now_s() - ts);

        // suffix ids
        if (l > 1) {
            ts = now_s();
            const auto &PK = lv[l - 1].keys;
            #pragma omp parallel for schedule(static)
            for (long long ci = 0; ci < (long long)C; ci++) {
                uint64_t sk = L.keys[ci] << 16;
                auto it = std::lower_bound(PK.begin(), PK.end(), sk);
                if (it == PK.end() || *it != sk) {
                    fprintf(stderr, "missing suffix l=%d ci=%lld\n", l, ci);
                    exit(1);
                }
                L.sid[ci] = (uint32_t)(it - PK.begin());
            }
            fprintf(stderr, "[l=%d] suffix ids %.1fs\n", l, now_s() - ts);
        }

        // lookup helper for suffix probability of follower y
        // previous level CSR is sorted by y per context.
        auto lookup_prev_p = [&](const Level &P, uint32_t sid, uint16_t y) -> double {
            uint64_t a = P.off[sid], b = P.off[sid + 1];
            // binary search fy[a:b]
            while (a < b) {
                uint64_t mid = a + (b - a) / 2;
                if (P.fy[mid] < y) a = mid + 1;
                else b = mid;
            }
            if (a >= P.off[sid + 1] || P.fy[a] != y) return -1.0;
            return P.fp[a];
        };

        // Pass 1: n, V, H
        ts = now_s();
        std::vector<uint32_t> ncnt(C, 0), vcnt(C, 0);
        #pragma omp parallel
        {
            std::vector<uint32_t> cnt(VOCAB, 0);
            std::vector<uint16_t> touched;
            touched.reserve(4096);
            #pragma omp for schedule(dynamic, 16)
            for (long long ci = 0; ci < (long long)C; ci++) {
                uint32_t lo = L.lo[ci], hi = L.hi[ci];
                touched.clear();
                uint32_t nn = 0;
                for (uint32_t ii = lo; ii < hi; ii++) {
                    size_t pos = (size_t)sa[ii];
                    if (pos + (size_t)l < N) {
                        uint16_t y = tr[pos + l];
                        if (cnt[y] == 0) touched.push_back(y);
                        cnt[y]++;
                        nn++;
                    }
                }
                ncnt[ci] = nn;
                vcnt[ci] = (uint32_t)touched.size();
                if (nn == 0) {
                    L.H[ci] = (l == 1) ? (double)H0 : lv[l - 1].H[L.sid[ci]];
                } else {
                    double n = (double)nn, V = (double)vcnt[ci];
                    double denom = n + V;
                    double b = V / denom;
                    double Hprev = (l == 1) ? (double)H0 : lv[l - 1].H[L.sid[ci]];
                    long double h = (long double)b * Hprev - (long double)b * logl(b);
                    uint32_t sid = (l > 1) ? L.sid[ci] : 0;
                    for (uint16_t y : touched) {
                        double pp;
                        if (l == 1) pp = p0[y];
                        else {
                            pp = lookup_prev_p(lv[l - 1], sid, y);
                            if (pp < 0) { fprintf(stderr, "missing follower p l=%d ci=%lld y=%u\n", l, ci, y); exit(1); }
                        }
                        double ql = ((double)cnt[y] + V * pp) / denom;
                        h += (long double)b * pp * ((long double)logl(b) + (long double)logl(pp));
                        h -= (long double)ql * logl(ql);
                        cnt[y] = 0;
                    }
                    L.H[ci] = (double)h;
                }
            }
        }
        fprintf(stderr, "[l=%d] pass1 H %.1fs meanH=%.6f\n", l, now_s() - ts,
                [&]() { long double acc = 0; for (double h : L.H) acc += h; return (double)(acc / (long double)C); }());

        if (l <= 3) {
            // offsets
            ts = now_s();
            L.off.assign(C + 1, 0);
            for (size_t ci = 0; ci < C; ci++) L.off[ci + 1] = L.off[ci] + vcnt[ci];
            uint64_t P = L.off[C];
            L.fy.resize(P);
            L.fc.resize(P);
            L.fp.resize(P);
            fprintf(stderr, "[l=%d] CSR pairs=%llu alloc %.1fs\n", l, (unsigned long long)P, now_s() - ts);
            ts = now_s();
            #pragma omp parallel
            {
                std::vector<uint32_t> cnt(VOCAB, 0);
                std::vector<uint16_t> touched;
                touched.reserve(4096);
                #pragma omp for schedule(dynamic, 16)
                for (long long ci = 0; ci < (long long)C; ci++) {
                    uint32_t lo = L.lo[ci], hi = L.hi[ci];
                    touched.clear();
                    for (uint32_t ii = lo; ii < hi; ii++) {
                        size_t pos = (size_t)sa[ii];
                        if (pos + (size_t)l < N) {
                            uint16_t y = tr[pos + l];
                            if (cnt[y] == 0) touched.push_back(y);
                            cnt[y]++;
                        }
                    }
                    std::sort(touched.begin(), touched.end());
                    double n = (double)ncnt[ci], V = (double)vcnt[ci];
                    double denom = n + V;
                    uint32_t sid = (l > 1) ? L.sid[ci] : 0;
                    uint64_t base = L.off[ci];
                    for (size_t j = 0; j < touched.size(); j++) {
                        uint16_t y = touched[j];
                        uint32_t c = cnt[y];
                        double pp = (l == 1) ? p0[y] : lookup_prev_p(lv[l - 1], sid, y);
                        if (pp < 0) { fprintf(stderr, "missing follower p2 l=%d ci=%lld y=%u\n", l, ci, y); exit(1); }
                        double pl = ((double)c + V * pp) / denom;
                        L.fy[base + j] = y;
                        L.fc[base + j] = c;
                        L.fp[base + j] = pl;
                        cnt[y] = 0;
                    }
                }
            }
            fprintf(stderr, "[l=%d] pass2 CSR fill %.1fs\n", l, now_s() - ts);
        }
        // free interval temp arrays after level done (keep keys,H,CSR)
        L.lo.clear(); L.lo.shrink_to_fit();
        L.hi.clear(); L.hi.shrink_to_fit();
        if (l <= 3) { L.sid.clear(); L.sid.shrink_to_fit(); }
        // l==4 CSR not built; sid needed no more
    }

    // ---- output training H ----
    double ts2 = now_s();
    const size_t NTOK = (size_t)NSTEPS * SEQ;
    std::vector<float> Hout(NTOK);
    #pragma omp parallel for schedule(static)
    for (long long sdi = 0; sdi < (long long)(NSTEPS * 4); sdi++) {
        size_t st = (size_t)sdi / 4, d = (size_t)sdi % 4;
        size_t base = (size_t)starts[st] + d * DOC;
        size_t outbase = (size_t)sdi * DOC;
        for (int p = 0; p < DOC; p++) {
            int l = (p + 1 < 4) ? (p + 1) : 4;
            uint64_t key = pack_ctx(tr.data(), base + p, l);
            const auto &K = lv[l].keys;
            auto it = std::lower_bound(K.begin(), K.end(), key);
            if (it == K.end() || *it != key) { fprintf(stderr, "missing output key s=%zu d=%zu p=%d l=%d\n", st, d, p, l); exit(1); }
            Hout[outbase + p] = (float)lv[l].H[it - K.begin()];
        }
    }
    {
        FILE *f = fopen((std::string(OUT_DIR) + "/H_train.bin").c_str(), "wb");
        if (!f) { perror("H_train.bin"); return 1; }
        fwrite(Hout.data(), sizeof(float), NTOK, f);
        fclose(f);
    }
    fprintf(stderr, "H_train written %.1fs\n", now_s() - ts2);

    // ---- output heldout H (validation) ----
    std::vector<float> Heval((size_t)NWIN * DOC);
    #pragma omp parallel for schedule(static)
    for (long long w = 0; w < NWIN; w++) {
        size_t base = (size_t)w * 2049;
        size_t outbase = (size_t)w * DOC;
        for (int u = 0; u < DOC; u++) {
            int l = (u + 1 < 4) ? (u + 1) : 4;
            uint64_t key = pack_ctx(held.data(), base + u, l);
            const auto &K = lv[l].keys;
            auto it = std::lower_bound(K.begin(), K.end(), key);
            if (it == K.end() || *it != key) { fprintf(stderr, "missing eval key w=%lld u=%d l=%d\n", w, u, l); exit(1); }
            Heval[outbase + u] = (float)lv[l].H[it - K.begin()];
        }
    }
    {
        FILE *f = fopen((std::string(OUT_DIR) + "/H_eval.bin").c_str(), "wb");
        if (!f) { perror("H_eval.bin"); return 1; }
        fwrite(Heval.data(), sizeof(float), Heval.size(), f);
        fclose(f);
    }
    // validate against cgw_ppm_tokens.bin (double H, double s, uint32 n, uint32 V)
    double maxdiff = 0.0, sumdiff = 0.0;
    int ndiff = 0;
    {
        FILE *f = fopen("/tmp/opencode/cgw_ppm_tokens.bin", "rb");
        if (f) {
            struct Tok { double H; double s; uint32_t n, V; };
            std::vector<Tok> toks(NWIN * DOC);
            if (fread(toks.data(), sizeof(Tok), toks.size(), f) == toks.size()) {
                for (size_t i = 0; i < toks.size(); i++) {
                    double d = fabs(toks[i].H - (double)Heval[i]);
                    if (d > maxdiff) maxdiff = d;
                    sumdiff += d;
                    if (d > 1e-4) ndiff++;
                }
                fprintf(stderr, "VALIDATION eval H: maxdiff=%.3e meandiff=%.3e ndiff>1e-4=%d\n",
                        maxdiff, sumdiff / toks.size(), ndiff);
            }
            fclose(f);
        } else {
            fprintf(stderr, "no cgw_ppm_tokens.bin for validation\n");
        }
    }
    // stats on training H
    long double mean = 0; std::vector<float> sorted = Hout;
    for (float h : Hout) mean += h;
    mean /= (long double)NTOK;
    __gnu_parallel::sort(sorted.begin(), sorted.end());
    auto q = [&](double f) { return sorted[(size_t)(f * (sorted.size() - 1))]; };
    const double eps = 1.0;
    long double inv_mean = 0;
    for (float h : Hout) inv_mean += 1.0 / (eps + h);
    inv_mean /= (long double)NTOK;
    FILE *fj = fopen((std::string(OUT_DIR) + "/cgw_H_stats.json").c_str(), "w");
    if (fj) {
        fprintf(fj,
            "{\n \"schema\":\"exp-cgw-train-H-v1\",\n \"train_tokens\":%zu,\n"
            " \"positions\":%zu,\n \"mean_H\":%.9Lf,\n \"min_H\":%.9f,\n"
            " \"p01\":%.9f, \"p10\":%.9f, \"p25\":%.9f, \"p50\":%.9f, \"p75\":%.9f, \"p90\":%.9f, \"p99\":%.9f,\n"
            " \"max_H\":%.9f,\n \"eps\":%.3f,\n \"inv_mean\":%.9Lf,\n"
            " \"eval_maxdiff_vs_cgw\":%.6e,\n \"eval_meandiff_vs_cgw\":%.6e,\n"
            " \"wall_s\":%.1f\n}\n",
            N, NTOK, mean, sorted.front(), q(0.01), q(0.10), q(0.25), q(0.50), q(0.75), q(0.90), q(0.99),
            sorted.back(), eps, inv_mean, maxdiff, sumdiff / (double)(NWIN * DOC), now_s() - T0);
        fclose(fj);
    }
    printf("CGW_TRAIN_DONE positions=%zu mean_H=%.6Lf p50=%.4f p99=%.4f maxdiff=%.2e wall_s=%.1f\n",
           NTOK, mean, q(0.50), q(0.99), maxdiff, now_s() - T0);
    return 0;
}
