// Runs the Nemotron Decision kernels (the launchers of csrc/decision_*.cu, built against the host stand-in of this
// directory) on deterministic inputs and writes every input and output to a tape. `tests/decision_kernel_sources.rs`
// reads the tape and compares each output with the host twin of its kernel.
//
// Tape: records of { u32 name length, name, u8 dtype (0 f32, 1 u16, 2 u32, 3 i32), u64 count, little-endian data }.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int gb_decision_embed(const void* table, const void* ids, void* out, int rows, int hidden, int vocab, void* stream);
int gb_decision_rmsnorm(const void* x, const void* w, void* out, int rows, int dim, float eps, void* stream);
int gb_decision_act_quant(const void* x, void* y, int rows, int cols, int mode, float inv_scale, float rscale, void* stream);
int gb_decision_scale(void* y, size_t n, float s, void* stream);
int gb_decision_axpy(void* h, const void* y, size_t n, float s, void* stream);
int gb_decision_swiglu(void* g, const void* u, size_t n, void* stream);
int gb_decision_gather(const void* src, const void* idx, void* dst, int n, int width, void* stream);
int gb_decision_rope_yarn_h128(void* q, void* k, const void* positions, const void* gains, const void* cost, const void* sint, int rows, void* stream);
int gb_decision_attn_q32kv8_h128(const void* q, const void* k, const void* v, const void* tail_start, const void* tail_end, void* out, int rows, int shared, void* stream);
}

static FILE* tape = nullptr;

template <class T>
static void put(const std::string& name, int dtype, const std::vector<T>& v) {
    const uint32_t n = (uint32_t)name.size();
    const uint64_t count = v.size();
    const uint8_t d = (uint8_t)dtype;
    fwrite(&n, 4, 1, tape);
    fwrite(name.data(), 1, n, tape);
    fwrite(&d, 1, 1, tape);
    fwrite(&count, 8, 1, tape);
    fwrite(v.data(), sizeof(T), v.size(), tape);
}
static void f32(const std::string& n, const std::vector<float>& v) { put(n, 0, v); }
static void u16(const std::string& n, const std::vector<uint16_t>& v) { put(n, 1, v); }
static void u32(const std::string& n, const std::vector<uint32_t>& v) { put(n, 2, v); }
static void i32(const std::string& n, const std::vector<int32_t>& v) { put(n, 3, v); }

static void ok(int rc, const char* what) {
    if (rc != 0) {
        fprintf(stderr, "%s: launcher returned %d\n", what, rc);
        exit(2);
    }
}
static void refused(int rc, const char* what) {
    if (rc != 1) {
        fprintf(stderr, "%s: launcher returned %d, not cudaErrorInvalidValue\n", what, rc);
        exit(2);
    }
}

// splitmix64, as the crate's test Rng
static uint64_t state = 0x1234567;
static uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float uniform(float lo, float hi) { return lo + (hi - lo) * ((float)(next() >> 40) / 16777216.0f); }
static std::vector<float> vec(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = uniform(lo, hi);
    return v;
}
// mostly small, a few large: what a residual stream looks like to the quantizer
static std::vector<float> activations(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = uniform(-1.0f, 1.0f);
        v[i] = i % 23 == 0 ? x * 400.0f : (i % 23 < 4 ? x * 12.0f : x);
    }
    return v;
}
static uint16_t bf16_of(float f) {  // round to nearest even
    uint32_t b;
    memcpy(&b, &f, 4);
    return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: driver TAPE\n");
        return 2;
    }
    tape = fopen(argv[1], "wb");
    if (!tape) return 2;

    {   // embedding gather: an id past the table gives a zero row
        const int rows = 9, hidden = 48, vocab = 37;
        std::vector<uint16_t> table(vocab * hidden);
        for (auto& t : table) t = bf16_of(uniform(-2.0f, 2.0f));
        std::vector<uint32_t> ids = {0, 36, 5, 5, 40, 17, 1, 22, 9};
        std::vector<float> out(rows * hidden, -7.0f);
        ok(gb_decision_embed(table.data(), ids.data(), out.data(), rows, hidden, vocab, nullptr), "embed");
        u16("embed.table", table); u32("embed.ids", ids); u32("embed.hidden", {(uint32_t)hidden}); f32("embed.out", out);
        refused(gb_decision_embed(nullptr, ids.data(), out.data(), rows, hidden, vocab, nullptr), "embed without a table");
    }
    for (int dim : {300, 4096, 64}) {  // RMSNorm: a width that is not a multiple of the 128 threads, the served one, a short one
        const int rows = 3;
        auto x = activations((size_t)rows * dim);
        auto w = vec(dim, 0.2f, 3.0f);
        std::vector<float> out((size_t)rows * dim);
        ok(gb_decision_rmsnorm(x.data(), w.data(), out.data(), rows, dim, 1e-5f, nullptr), "rmsnorm");
        const std::string p = "rmsnorm" + std::to_string(dim);
        f32(p + ".x", x); f32(p + ".w", w); u32(p + ".dim", {(uint32_t)dim}); f32(p + ".out", out);
        refused(gb_decision_rmsnorm(x.data(), w.data(), x.data(), rows, dim, 1e-5f, nullptr), "rmsnorm in place");
    }
    {   // the activation quantizer: every mode, several scales, a NaN, values past every clamp
        const int rows = 4, cols = 96;
        auto x = activations((size_t)rows * cols);
        x[5] = 1e9f; x[6] = -1e9f; x[40] = 0.0f; x[41] = -0.0f;
        for (int i = 48; i < 64; ++i) x[i] = 0.0f;            // an all-zero block
        for (int i = 64; i < 80; ++i) x[i] = 1e-12f * (i - 70);  // a block whose scale rounds to zero
        x[200] = NAN;
        f32("quant.x", x); u32("quant.cols", {(uint32_t)cols});
        const float scales[] = {1.0f, 0.0173f, 3.5f, 0.25f, 211.0f};
        int n = 0;
        for (int mode = 0; mode <= 2; ++mode) {
            for (float scale : scales) {
                if (mode == 0 && scale != 1.0f) continue;
                const float inv = 1.0f / scale, rscale = 1.0f / inv;
                std::vector<uint16_t> y((size_t)rows * cols, 0xffff);
                ok(gb_decision_act_quant(x.data(), y.data(), rows, cols, mode, inv, rscale, nullptr), "act_quant");
                const std::string p = "quant" + std::to_string(n++);
                u32(p + ".mode", {(uint32_t)mode}); f32(p + ".scale", {scale}); u16(p + ".y", y);
            }
        }
        u32("quant.cases", {(uint32_t)n});
        std::vector<uint16_t> y(16);
        refused(gb_decision_act_quant(x.data(), y.data(), 1, 24, 1, 1.0f, 1.0f, nullptr), "act_quant with a width that is not blocks of 16");
        refused(gb_decision_act_quant(x.data(), y.data(), 1, 16, 3, 1.0f, 1.0f, nullptr), "act_quant with an unknown mode");
    }
    {   // the elementwise kernels across a block boundary (256 threads a block)
        const size_t n = 700;
        auto y = activations(n);
        auto h = activations(n);
        auto scaled = y;
        ok(gb_decision_scale(scaled.data(), n, 0.00317f, nullptr), "scale");
        auto sum = h;
        ok(gb_decision_axpy(sum.data(), y.data(), n, 0.00317f, nullptr), "axpy");
        auto g = vec(n, -12.0f, 12.0f);
        g[0] = 0.0f; g[1] = 90.0f; g[2] = -90.0f; g[3] = -800.0f;
        auto u = vec(n, -4.0f, 4.0f);
        auto act = g;
        ok(gb_decision_swiglu(act.data(), u.data(), n, nullptr), "swiglu");
        f32("elem.y", y); f32("elem.h", h); f32("elem.scaled", scaled); f32("elem.sum", sum);
        f32("elem.g", g); f32("elem.u", u); f32("elem.act", act);
        const int rows = 10, width = 70;
        std::vector<uint32_t> idx = {9, 0, 4, 4, 7};
        std::vector<float> picked(idx.size() * width);
        ok(gb_decision_gather(y.data(), idx.data(), picked.data(), (int)idx.size(), width, nullptr), "gather");
        u32("gather.idx", idx); u32("gather.width", {(uint32_t)width}); u32("gather.rows", {(uint32_t)rows}); f32("gather.out", picked);
    }
    const int Q = 32 * 128, KV = 8 * 128;
    {   // RoPE: positions that restart, as a packed read's, and a gain on some rows
        const int rows = 7, table_rows = 12;
        auto cost = vec((size_t)table_rows * 64, -1.0f, 1.0f);
        auto sint = vec((size_t)table_rows * 64, -1.0f, 1.0f);
        std::vector<int32_t> positions = {0, 1, 2, 3, 2, 3, 11};
        std::vector<float> gains = {1.0f, 1.0f, 1.0f, 1.0703125f, 1.0f, 1.0703125f, 1.109375f};
        auto q = activations((size_t)rows * Q);
        auto k = activations((size_t)rows * KV);
        f32("rope.q_in", q); f32("rope.k_in", k);
        ok(gb_decision_rope_yarn_h128(q.data(), k.data(), positions.data(), gains.data(), cost.data(), sint.data(), rows, nullptr), "rope");
        i32("rope.positions", positions); f32("rope.gains", gains); f32("rope.cos", cost); f32("rope.sin", sint);
        f32("rope.q_out", q); f32("rope.k_out", k);
    }
    struct Layout {
        const char* name;
        int shared;
        std::vector<uint32_t> start, end;
    };
    const std::vector<Layout> layouts = {
        // every row reads every row: 7 keys, a count the four-key tile does not divide
        {"attn_full", 7, std::vector<uint32_t>(7, 7), std::vector<uint32_t>(7, 7)},
        // a state of 3 rows and questions of 2 and 4 rows: the second question's keys are 0..3 and 5..9
        {"attn_packed", 3, {3, 3, 3, 3, 3, 5, 5, 5, 5}, {3, 3, 3, 5, 5, 9, 9, 9, 9}},
        // one row, one key
        {"attn_one", 1, {1}, {1}},
    };
    for (const auto& l : layouts) {
        const int rows = (int)l.start.size();
        auto q = vec((size_t)rows * Q, -1.5f, 1.5f);
        auto k = vec((size_t)rows * KV, -1.5f, 1.5f);
        auto v = vec((size_t)rows * KV, -3.0f, 3.0f);
        std::vector<float> out((size_t)rows * Q, -7.0f);
        ok(gb_decision_attn_q32kv8_h128(q.data(), k.data(), v.data(), l.start.data(), l.end.data(), out.data(), rows, l.shared, nullptr), l.name);
        const std::string p = l.name;
        f32(p + ".q", q); f32(p + ".k", k); f32(p + ".v", v);
        u32(p + ".shared", {(uint32_t)l.shared}); u32(p + ".start", l.start); u32(p + ".end", l.end); f32(p + ".out", out);
    }
    {   // one score far above the rest: the online softmax must not overflow, and returns that key's value
        const int rows = 6;
        std::vector<float> q((size_t)rows * Q, 0.0f), k((size_t)rows * KV, 0.0f);
        auto v = vec((size_t)rows * KV, -2.0f, 2.0f);
        for (int i = 0; i < Q; ++i) q[2 * Q + i] = 30.0f;
        for (int i = 0; i < KV; ++i) { k[4 * KV + i] = 30.0f; k[1 * KV + i] = -30.0f; }
        std::vector<uint32_t> full(rows, rows);
        std::vector<float> out((size_t)rows * Q, -7.0f);
        ok(gb_decision_attn_q32kv8_h128(q.data(), k.data(), v.data(), full.data(), full.data(), out.data(), rows, rows, nullptr), "attn_peaked");
        f32("attn_peaked.q", q); f32("attn_peaked.k", k); f32("attn_peaked.v", v);
        u32("attn_peaked.shared", {(uint32_t)rows}); u32("attn_peaked.start", full); u32("attn_peaked.end", full); f32("attn_peaked.out", out);
        refused(gb_decision_attn_q32kv8_h128(q.data(), k.data(), v.data(), full.data(), full.data(), q.data(), rows, rows, nullptr), "attention in place");
        refused(gb_decision_attn_q32kv8_h128(q.data(), k.data(), v.data(), full.data(), full.data(), out.data(), rows, rows + 1, nullptr), "more shared keys than rows");
    }
    fclose(tape);
    return 0;
}
