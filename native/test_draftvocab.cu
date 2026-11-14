// N5 G221: the truncated draft head (research/n5/plans/2026-11-10_g221_draft_head.md).
//   host: the configuration matrix and the sidecar loader's validation (native/draft_vocab.h);
//   GPU: the gathered head's logits at column j are byte-identical to the full head's at map[j] (the real 7B shape
//   K 3584 x V 152064 and an odd one), and draft_advance(_rows) map a compact argmax to its id (nullptr: unchanged).
//   `test_draftvocab trap`: an out-of-range id in the device map traps (the caller expects a non-zero exit).
// Build: make build/test_draftvocab; run under tools/measuring_lock.py run --.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "draft_vocab.h"

void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st);
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
void launch_gather_cols(const uint32_t* src, uint32_t* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
void launch_gather_cols(const __half* src, __half* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
void launch_draft_advance(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                          int32_t* list, float* plist, cudaStream_t st, const int32_t* map);
void launch_draft_advance_rows(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                               int32_t* list, float* plist, int M, int chain, cudaStream_t st, const int32_t* map);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static int fails = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { printf("FAIL %s\n", what.c_str()); ++fails; }
}
static bool throws(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}

static void test_config() {
    using carthage::draft_vocab_config;
    const std::string cb = "/m/x.cbin";
    expect(draft_vocab_config(nullptr, nullptr, cb).n == 0, "unset / unset -> off");
    expect(draft_vocab_config("0", "/never/opened", cb).n == 0, "N 0 -> off, the path ignored");
    auto c = draft_vocab_config("32768", nullptr, cb);
    expect(c.n == 32768 && c.path == "/m/x.draftvocab.bin", "N set, path unset -> the default path");
    c = draft_vocab_config("64", "/p/v.bin", cb);
    expect(c.n == 64 && c.path == "/p/v.bin", "N and path set");
    for (const char* bad : {"", "abc", "-64", "100", "64x", " 64", "99999999999"})
        expect(throws([&] { draft_vocab_config(bad, nullptr, cb); }), std::string("N '") + bad + "' throws");
    expect(throws([&] { draft_vocab_config(nullptr, "/p/v.bin", cb); }), "a path without N throws");
    expect(throws([&] { draft_vocab_config("64", "", cb); }), "an empty path throws");
}

// a sidecar in tools/make_draftvocab.py's layout
static std::vector<uint8_t> sidecar(const std::vector<int32_t>& ids, uint32_t V, uint64_t csize,
                                    const std::vector<uint8_t>& index, const std::string& man = "{\"inputs\": []}") {
    std::vector<uint8_t> b(96, 0);
    memcpy(b.data(), "CDVOCAB1", 8);
    const uint32_t f[4] = {1, V, (uint32_t)ids.size(), (uint32_t)man.size()};
    memcpy(&b[8], f, 16);
    memcpy(&b[24], &csize, 8);
    auto digest = [](const uint8_t* p, size_t n, uint8_t* out) {
        carthage::Sha256 s;
        s.update(p, n);
        const std::string h = s.hex();
        for (int i = 0; i < 32; ++i) out[i] = (uint8_t)std::stoi(h.substr(2 * i, 2), nullptr, 16);
    };
    digest(index.data(), index.size(), &b[32]);
    digest((const uint8_t*)man.data(), man.size(), &b[64]);
    b.insert(b.end(), man.begin(), man.end());
    while (b.size() % 4) b.push_back(0);
    const uint8_t* p = (const uint8_t*)ids.data();
    b.insert(b.end(), p, p + 4 * ids.size());
    return b;
}

static std::string put(const std::vector<uint8_t>& b) {
    char path[] = "/tmp/test_draftvocab_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0 || write(fd, b.data(), b.size()) != (ssize_t)b.size()) { printf("cannot write %s\n", path); exit(1); }
    close(fd);
    return path;
}

static void test_loader() {
    const int V = 256;
    std::vector<uint8_t> index(512);
    for (size_t i = 0; i < index.size(); ++i) index[i] = (uint8_t)(i * 7);
    std::vector<int32_t> ids(V);
    for (int i = 0; i < V; ++i) ids[i] = (i * 37 + 11) % V;  // a frequency order: not ascending
    auto load = [&](const std::vector<uint8_t>& b, int n, uint64_t cs = 1000, const std::vector<uint8_t>* idx = nullptr) {
        const std::string p = put(b);
        const std::vector<uint8_t>& ix = idx ? *idx : index;
        try {
            auto d = carthage::draft_vocab_load(p, V, cs, ix.data(), ix.size(), n);
            unlink(p.c_str());
            return d;
        } catch (...) { unlink(p.c_str()); throw; }
    };
    const auto good = sidecar(ids, V, 1000, index);
    for (int n : {64, 128, 256}) {
        auto d = load(good, n);
        std::vector<int32_t> want(ids.begin(), ids.begin() + n);
        std::sort(want.begin(), want.end());
        expect(d.map == want, "N " + std::to_string(n) + ": the first N ids, ascending");
        expect(d.sha256.size() == 64, "the file sha256");
    }
    expect(throws([&] { load(good, 32); }), "N % 64 != 0");
    expect(throws([&] { load(good, 320); }), "N > V");
    auto bad = good; bad[0] ^= 1;
    expect(throws([&] { load(bad, 64); }), "bad magic");
    bad = good; bad.pop_back();
    expect(throws([&] { load(bad, 64); }), "truncated");
    bad = good; bad.push_back(0);
    expect(throws([&] { load(bad, 64); }), "trailing byte");
    bad = good; bad[8] = 2;
    expect(throws([&] { load(bad, 64); }), "version 2");
    expect(throws([&] { load(sidecar(std::vector<int32_t>(ids.begin(), ids.begin() + 192), V, 1000, index), 64); }),
           "count != V");
    auto dup = ids; dup[5] = dup[6];
    expect(throws([&] { load(sidecar(dup, V, 1000, index), 64); }), "a duplicated id");
    auto oor = ids; oor[3] = V;
    expect(throws([&] { load(sidecar(oor, V, 1000, index), 64); }), "an id >= V");
    oor[3] = -1;
    expect(throws([&] { load(sidecar(oor, V, 1000, index), 64); }), "a negative id");
    bad = good; bad[96] ^= 1;  // a manifest byte
    expect(throws([&] { load(bad, 64); }), "manifest hash mismatch");
    expect(throws([&] { load(good, 64, 1001); }), "another .cbin (size)");
    auto other = index; other[100] ^= 1;
    expect(throws([&] { load(good, 64, 1000, &other); }), "another .cbin (index hash)");
    expect(throws([] { carthage::draft_vocab_load("/nonexistent/x.bin", 256, 0, nullptr, 0, 64); }), "missing file");
}

// the gathered head == the full head at the mapped columns, byte for byte (W4 g128)
static void test_gather(int K, int V, int N, std::mt19937& rng) {
    const int W = K / 8, G = K / 128;
    std::vector<uint32_t> qw((size_t)W * V);
    std::vector<__half> sc((size_t)G * V), of((size_t)G * V);
    for (auto& w : qw) w = rng();
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (auto& s : sc) s = __float2half(u(rng) * 0.02f);
    for (auto& o : of) o = __float2half(u(rng) * 0.1f);
    std::vector<int32_t> perm;  // the ids 1 .. V-2, shuffled: both ends are placed explicitly
    for (int i = 1; i < V - 1; ++i) perm.push_back(i);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> map{0};
    map.insert(map.end(), perm.begin(), perm.begin() + (N - 2));
    map.push_back(V - 1);
    std::swap(map[0], map[N / 2]);  // non-monotonic, with ids 0 and V-1 at interior / last positions
    std::vector<__half> x(K);
    for (auto& v : x) v = __float2half(u(rng));
    uint32_t *dqw, *gqw; __half *dsc, *dof, *gsc, *gof, *dx, *yf, *yg; int32_t *dmap, *a, *asum; float* xs;
    CK(cudaMalloc(&dqw, qw.size() * 4)); CK(cudaMalloc(&dsc, sc.size() * 2)); CK(cudaMalloc(&dof, of.size() * 2));
    CK(cudaMalloc(&gqw, (size_t)W * N * 4)); CK(cudaMalloc(&gsc, (size_t)G * N * 2)); CK(cudaMalloc(&gof, (size_t)G * N * 2));
    CK(cudaMalloc(&dmap, N * 4)); CK(cudaMalloc(&dx, K * 2)); CK(cudaMalloc(&yf, (size_t)V * 2)); CK(cudaMalloc(&yg, (size_t)N * 2));
    CK(cudaMalloc(&a, K)); CK(cudaMalloc(&xs, K / 64 * 4)); CK(cudaMalloc(&asum, K / 64 * 4));
    CK(cudaMemcpy(dqw, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dof, of.data(), of.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmap, map.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), K * 2, cudaMemcpyHostToDevice));
    launch_gather_cols(dqw, gqw, W, V, dmap, N, 0);
    launch_gather_cols(dsc, gsc, G, V, dmap, N, 0);
    launch_gather_cols(dof, gof, G, V, dmap, N, 0);
    CK(cudaGetLastError());
    std::vector<uint32_t> hg((size_t)W * N);
    std::vector<__half> hs((size_t)G * N), ho((size_t)G * N);
    CK(cudaMemcpy(hg.data(), gqw, hg.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), gsc, hs.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho.data(), gof, ho.size() * 2, cudaMemcpyDeviceToHost));
    bool tens = true;
    for (int r = 0; r < W && tens; ++r)
        for (int j = 0; j < N; ++j) tens &= hg[(size_t)r * N + j] == qw[(size_t)r * V + map[j]];
    for (int r = 0; r < G && tens; ++r)
        for (int j = 0; j < N; ++j)
            tens &= !memcmp(&hs[(size_t)r * N + j], &sc[(size_t)r * V + map[j]], 2) &&
                    !memcmp(&ho[(size_t)r * N + j], &of[(size_t)r * V + map[j]], 2);
    const std::string tag = "K " + std::to_string(K) + " V " + std::to_string(V) + " N " + std::to_string(N);
    expect(tens, tag + ": gathered qweight / scales / offsets");
    launch_quantize_per_token(dx, a, xs, asum, 1, K, 0);
    launch_qlinear(4, a, xs, asum, dqw, dsc, dof, nullptr, yf, 1, V, K, 128, 0);
    launch_qlinear(4, a, xs, asum, gqw, gsc, gof, nullptr, yg, 1, N, K, 128, 0);
    CK(cudaDeviceSynchronize());
    std::vector<__half> hf(V), hgl(N);
    CK(cudaMemcpy(hf.data(), yf, V * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgl.data(), yg, N * 2, cudaMemcpyDeviceToHost));
    bool same = true;
    for (int j = 0; j < N; ++j) same &= !memcmp(&hgl[j], &hf[map[j]], 2);
    expect(same, tag + ": logits byte-identical at the mapped columns");
    for (void* p : {(void*)dqw, (void*)gqw, (void*)dsc, (void*)dof, (void*)gsc, (void*)gof, (void*)dmap, (void*)dx,
                    (void*)yf, (void*)yg, (void*)a, (void*)xs, (void*)asum})
        CK(cudaFree(p));
}

static void test_advance() {
    int32_t *am, *tok, *step, *list, *map; int64_t* pos; float *pr, *pl;
    CK(cudaMalloc(&am, 16)); CK(cudaMalloc(&tok, 16)); CK(cudaMalloc(&step, 4)); CK(cudaMalloc(&list, 64));
    CK(cudaMalloc(&map, 16)); CK(cudaMalloc(&pos, 32)); CK(cudaMalloc(&pr, 16)); CK(cudaMalloc(&pl, 64));
    const int32_t hm[4] = {7, 151643, 9, 20000};  // index 1 holds an EOS id: the compact index differs from the id
    const int32_t ha[4] = {1, 3, 0, 2};
    const float hp[4] = {0.5f, 0.25f, 0.125f, 1.f};
    CK(cudaMemcpy(map, hm, 16, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(am, ha, 16, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(pr, hp, 16, cudaMemcpyHostToDevice));
    for (const int32_t* mp : {(const int32_t*)map, (const int32_t*)nullptr}) {
        CK(cudaMemset(step, 0, 4)); CK(cudaMemset(pos, 0, 32)); CK(cudaMemset(list, 0xff, 64));
        launch_draft_advance(am, pr, tok, pos, step, list, pl, 0, mp);
        int32_t t, l, s; int64_t p;
        CK(cudaMemcpy(&t, tok, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&l, list, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&s, step, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&p, pos, 8, cudaMemcpyDeviceToHost));
        const int32_t want = mp ? hm[ha[0]] : ha[0];
        expect(t == want && l == want && s == 1 && p == 1, mp ? "draft_advance maps (EOS id)" : "draft_advance, no map");
        // rows: M = 4, chain 2
        CK(cudaMemset(step, 0, 4)); CK(cudaMemset(pos, 0, 32)); CK(cudaMemset(list, 0xff, 64));
        launch_draft_advance_rows(am, pr, tok, pos, step, list, pl, 4, 2, 0, mp);
        int32_t ht[4], hl[8];
        CK(cudaMemcpy(ht, tok, 16, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hl, list, 32, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int r = 0; r < 4; ++r) ok &= ht[r] == (mp ? hm[ha[r]] : ha[r]) && hl[r * 2] == ht[r];
        expect(ok, mp ? "draft_advance_rows maps" : "draft_advance_rows, no map");
    }
    for (void* p : {(void*)am, (void*)tok, (void*)step, (void*)list, (void*)map, (void*)pos, (void*)pr, (void*)pl})
        CK(cudaFree(p));
}

static void test_map_proposal() {
    struct Q { std::vector<int> id; std::vector<double> p, dense; };
    const std::vector<int32_t> map = {7, 151643, 9, 20000};  // ascending order is the loader's; any map maps
    Q q{{1, 3, 0}, {0.5, 0.3, 0.2}, std::vector<double>(4, 9.0)};  // a compact nucleus with a width-N dense table
    carthage::draft_vocab_map_proposal(q, map, 152064);
    expect(q.id == std::vector<int>({151643, 20000, 7}), "proposal ids mapped to token ids");
    bool ok = q.dense.size() == 152064 && q.dense[151643] == 0.5 && q.dense[20000] == 0.3 && q.dense[7] == 0.2;
    double rest = 0;
    for (double v : q.dense) rest += v;
    expect(ok && rest == 1.0, "the dense table at width V, zero outside the kept ids");
    Q bad{{4}, {1.0}, {}};
    bool threw = false;
    try { carthage::draft_vocab_map_proposal(bad, map, 152064); } catch (const std::out_of_range&) { threw = true; }
    expect(threw, "a compact id outside the map throws");
}

static int trap() {  // a device map id >= V: the gather traps; the launch's error surfaces at the sync
    uint32_t *src, *dst; int32_t* map;
    CK(cudaMalloc(&src, 64 * 4)); CK(cudaMalloc(&dst, 64 * 4)); CK(cudaMalloc(&map, 64 * 4));
    std::vector<int32_t> hm(64);
    for (int i = 0; i < 64; ++i) hm[i] = i;
    hm[10] = 64;
    CK(cudaMemcpy(map, hm.data(), 64 * 4, cudaMemcpyHostToDevice));
    launch_gather_cols(src, dst, 1, 64, map, 64, 0);
    const cudaError_t e = cudaDeviceSynchronize();
    printf("trap: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess ? 0 : 3;
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "trap")) return trap();
    test_config();
    test_loader();
    std::mt19937 rng(20261110);
    test_gather(3584, 152064, 32768, rng);  // the served 7B head
    test_gather(3584, 152064, 64, rng);
    test_gather(256, 1000, 192, rng);       // V % 64 != 0, the tail block
    test_advance();
    test_map_proposal();
    printf(fails ? "test_draftvocab: %d FAILED\n" : "test_draftvocab: all passed\n", fails);
    return fails ? 1 : 0;
}
