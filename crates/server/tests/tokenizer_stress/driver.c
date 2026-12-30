/* Drives the vendored native tokenizer (crates/server/csrc/toks) the way crates/server/src/tokenizer.rs does, on many texts. Every buffer
 * ends at a page that nothing may touch, and each text is also given once right behind such a page: one byte read or written outside stops
 * the program, in the C code and in the assembly, which a sanitizer cannot see into. A write in front of a result is found by the marked
 * bytes there. Built and run by tools/check_tokenizer_memory.py.
 *
 *   driver TOKENIZER.json CASES OUT TIER SEED
 *
 * CASES  [u32 length][bytes] a case; a length with the top bit set marks arbitrary bytes instead of a text (memory checks only)
 * OUT    for each text and each of the server's two modes: [u32 n][n ids], for the comparison with the `tokenizers` package
 * TIER   TOKS_TIER_* of toks.h, the kernels to use: 0 the machine's best, 1 scalar, 2 NEON, 3 AVX2, 4 AVX-512
 *
 * Exit code 0 and one line of counts; 1 and the first fault; 5 when this machine cannot run TIER. A fault in a buffer ends the program with a
 * signal. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>

#include "toks.h"

#define THREADS 4
#define RAW_CASE 0x80000000u
/* the scratch of the server's one-thread path: a 4 MiB memo and a 4 MiB cache */
#define SCRATCH (TOKS_SCRATCH_MEMO_MIB(4) | TOKS_SCRATCH_CACHE_MIB(4))
/* the server renders its own templates and never truncates or pads */
#define PLAIN (TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD)

static uint64_t case_number, random_state;
static size_t page;

#define FAIL(...)                                                                    \
    do {                                                                             \
        fprintf(stderr, "FAIL in case %llu: ", (unsigned long long)case_number);     \
        fprintf(stderr, __VA_ARGS__);                                                \
        fputc('\n', stderr);                                                         \
        exit(1);                                                                     \
    } while (0)

static uint64_t draw(uint64_t below) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 7;
    random_state ^= random_state << 17;
    return random_state % below;
}

static void *need(void *p) {
    if (!p) {
        fputs("out of memory\n", stderr);
        exit(3);
    }
    return p;
}

/* ---- buffers between two forbidden pages ---- */

typedef struct {
    uint8_t *map;
    size_t room;
    /* the bytes in front of the buffer, up to 64, where the forbidden page is farther away: they must stay as `ending` marked them */
    uint8_t *front;
    size_t marked;
} guarded;

static guarded text_before_end, text_after_start, ids_out, scratch_exact, scratch_used, ids_in, small_out, bytes_out;

static void intact(const guarded *g) {
    for (size_t i = 0; i < g->marked; i++)
        if (g->front[i] != 0xA5) FAIL("byte %zu in front of a buffer was written", g->marked - i);
}

static void all_intact(void) {
    const guarded *all[] = {&text_before_end, &ids_out, &scratch_exact, &scratch_used, &ids_in, &small_out, &bytes_out};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) intact(all[i]);
}

static uint8_t *fit(guarded *g, size_t bytes) {
    if (!g->map || g->room < bytes) {
        if (g->map) munmap(g->map, g->room + 2 * page);
        g->room = (bytes / page + 1) * page;
        g->map = mmap(NULL, g->room + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (g->map == MAP_FAILED || mprotect(g->map + page, g->room, PROT_READ | PROT_WRITE)) {
            perror("mmap");
            exit(3);
        }
    }
    return g->map + page;
}

/* `bytes` bytes whose end touches the forbidden page behind them */
static void *ending(guarded *g, size_t bytes) {
    intact(g);
    uint8_t *at = fit(g, bytes) + g->room - bytes;
    g->marked = g->room - bytes < 64 ? g->room - bytes : 64;
    g->front = at - g->marked;
    memset(g->front, 0xA5, g->marked);
    return at;
}

/* `bytes` bytes that begin right after the forbidden page in front of them */
static void *beginning(guarded *g, size_t bytes) { return fit(g, bytes); }

/* ---- the checks ---- */

typedef struct {
    const toks_ctx *ctx;
    toks_par *pool;
    uint32_t n_ids;
    /* the scratch that is used again and again, as a server thread uses its own */
    void *warm;
    uint64_t warm_len;
    /* counts for the last line */
    uint64_t texts, raw, ids, short_rooms, cuts, several_threads;
} state;

/* The used scratch, made anew only when a longer text than ever before comes. */
static void *used_scratch(state *s, uint64_t len) {
    if (!s->warm || len > s->warm_len) {
        uint64_t bytes = toks_scratch_bytes(s->ctx, len, SCRATCH);
        s->warm = ending(&scratch_used, bytes);
        s->warm_len = len;
        if (toks_scratch_init(s->ctx, s->warm, bytes, SCRATCH)) FAIL("toks_scratch_init of a buffer of its own size");
    }
    return s->warm;
}

/* The ids of `text`, from a new scratch of exactly the size the library asks for. The caller frees them. */
static uint32_t *encode(state *s, const void *text, uint64_t len, uint32_t flags, int64_t *n) {
    uint64_t bound = toks_encode_bound(s->ctx, len), bytes = toks_scratch_bytes(s->ctx, len, SCRATCH);
    uint32_t *out = ending(&ids_out, bound * 4);
    void *scratch = ending(&scratch_exact, bytes);
    int64_t rc = toks_scratch_init(s->ctx, scratch, bytes, SCRATCH);
    if (rc) FAIL("toks_scratch_init of exactly %llu bytes gives %lld", (unsigned long long)bytes, (long long)rc);
    *n = toks_encode(s->ctx, text, len, flags, out, bound, scratch);
    if (*n < 0 || (uint64_t)*n > bound) FAIL("%lld ids from %llu bytes", (long long)*n, (unsigned long long)len);
    uint32_t *ids = need(malloc((size_t)*n * 4 + 4));
    memcpy(ids, out, (size_t)*n * 4);
    for (int64_t i = 0; i < *n; i++)
        if (ids[i] >= s->n_ids) FAIL("id %u of a table of %u", ids[i], s->n_ids);
    return ids;
}

static void same_ids(const char *what, const uint32_t *got, int64_t n_got, const uint32_t *want, int64_t n) {
    if (n_got != n || memcmp(got, want, (size_t)n * 4)) FAIL("%s: other ids (%lld, and %lld before)", what, (long long)n_got, (long long)n);
}

/* The same ids from a used scratch, with the forbidden page in front of the text, and into room for fewer ids than there are. */
static void check_rooms(state *s, const uint8_t *text, const uint8_t *text_at_start, uint64_t len, uint32_t flags, const uint32_t *ids,
                        int64_t n) {
    uint64_t bound = toks_encode_bound(s->ctx, len), n_ids = (uint64_t)n;
    void *scratch = used_scratch(s, len);
    uint32_t *out = ending(&ids_out, bound * 4);
    memset(out, 0xA5, bound * 4);
    same_ids("a used scratch", out, toks_encode(s->ctx, text_at_start, len, flags, out, bound, scratch), ids, n);
    const uint64_t rooms[] = {0, 1, n_ids / 2, n_ids ? n_ids - 1 : 0};
    for (size_t i = 0; i < sizeof rooms / sizeof *rooms; i++) {
        uint64_t room = rooms[i] < n_ids ? rooms[i] : n_ids;
        uint32_t *few = ending(&small_out, room * 4);
        int64_t m = toks_encode(s->ctx, text, len, flags, room ? few : NULL, room, scratch);
        if (m != n || memcmp(few, ids, room * 4)) FAIL("room for %llu of %lld ids gives %lld", (unsigned long long)room, (long long)n, (long long)m);
        s->short_rooms++;
    }
}

/* Cut where the library says a text may be cut, the parts give the whole text's ids. */
static void check_cuts(state *s, const uint8_t *text, uint64_t len, uint32_t flags, const uint32_t *ids, int64_t n) {
    uint64_t cuts[8];
    uint32_t want = 2 + (uint32_t)draw(7);
    int64_t found = toks_split_points(s->ctx, text, len, flags, want, cuts, 8, NULL);
    if (found < 0 || found >= want) FAIL("%lld cuts where %u parts were asked for", (long long)found, want);
    void *scratch = used_scratch(s, len);
    uint64_t from = 0;
    int64_t at = 0;
    for (int64_t i = 0; i <= found; i++) {
        uint64_t to = i < found ? cuts[i] : len;
        if (to < from || to > len) FAIL("cut %lld at %llu of %llu bytes", (long long)i, (unsigned long long)to, (unsigned long long)len);
        /* each part between forbidden pages of its own, so that it cannot be read beyond its ends either */
        uint8_t *part = ending(&bytes_out, to - from);
        memcpy(part, text + from, to - from);
        uint64_t bound = toks_encode_bound(s->ctx, to - from);
        uint32_t *out = ending(&ids_out, bound * 4);
        int64_t m = toks_encode(s->ctx, part, to - from, flags | (i ? TOKS_CONTINUATION : 0), out, bound, scratch);
        if (m < 0 || (uint64_t)m > bound || m > n - at || memcmp(out, ids + at, (size_t)m * 4)) FAIL("part %lld of a cut text gives other ids", (long long)i);
        at += m;
        from = to;
    }
    if (at != n) FAIL("the parts of a cut text give %lld of %lld ids", (long long)at, (long long)n);
    s->cuts += (uint64_t)found;
}

static void check_threads(state *s, const uint8_t *text, uint64_t len, uint32_t flags, const uint32_t *ids, int64_t n) {
    uint64_t bound = toks_encode_bound(s->ctx, len);
    uint32_t *out = ending(&ids_out, bound * 4);
    memset(out, 0xA5, bound * 4);
    same_ids("several threads", out, toks_par_encode(s->pool, text, len, flags, out, bound), ids, n);
    toks_par_info info = {.size = sizeof info};
    if (toks_par_get_info(s->pool, &info)) FAIL("toks_par_get_info");
    s->several_threads += info.last > 1;
}

/* Back to text: sized by a call without a buffer, into exactly that room, into half of it, and as a reply is sent, a few ids at a time. */
static void check_decode(state *s, const uint32_t *ids, int64_t n) {
    uint32_t *in = ending(&ids_in, (size_t)n * 4);
    memcpy(in, ids, (size_t)n * 4);
    for (uint32_t skip_special = 0; skip_special < 2; skip_special++) {
        int64_t bytes = toks_decode(s->ctx, in, (uint64_t)n, skip_special, NULL, 0);
        if (bytes < 0) FAIL("toks_decode gives %lld", (long long)bytes);
        uint8_t *out = ending(&bytes_out, (size_t)bytes);
        if (toks_decode(s->ctx, in, (uint64_t)n, skip_special, bytes ? out : NULL, (uint64_t)bytes) != bytes)
            FAIL("toks_decode into exactly %lld bytes", (long long)bytes);
        uint8_t *whole = need(malloc((size_t)bytes + 1));
        memcpy(whole, out, (size_t)bytes);
        size_t half = (size_t)bytes / 2;
        uint8_t *few = ending(&bytes_out, half);
        if (toks_decode(s->ctx, in, (uint64_t)n, skip_special, half ? few : NULL, half) != bytes || memcmp(few, whole, half))
            FAIL("toks_decode into half the room");

        toks_stream stream;
        toks_stream_init(s->ctx, &stream, skip_special);
        size_t sent = 0;
        for (int64_t i = 0; i <= n;) {
            uint64_t k = i < n ? 1 + draw(i < 4096 ? 5 : 500) : 0; /* the last turn is the flush */
            if (k > (uint64_t)(n - i)) k = (uint64_t)(n - i);
            uint64_t room = toks_stream_bound(s->ctx, k ? k : 1);
            uint8_t *piece = ending(&small_out, room);
            int64_t w = k ? toks_stream_push(s->ctx, &stream, in + i, k, piece, room) : toks_stream_flush(s->ctx, &stream, piece, room);
            if (w < 0 || (uint64_t)w > room) FAIL("a stream of ids gives %lld at id %lld", (long long)w, (long long)i);
            if (sent + (size_t)w > (size_t)bytes || memcmp(whole + sent, piece, (size_t)w)) FAIL("a stream of ids gives other text at id %lld", (long long)i);
            sent += (size_t)w;
            if (!k) break;
            i += (int64_t)k;
        }
        if (sent != (size_t)bytes) FAIL("a stream of ids gives %zu of %lld bytes", sent, (long long)bytes);
        free(whole);
    }
}

/* Ids in an order no text gives, and ids beyond the table, which must be refused. */
static void check_any_ids(state *s) {
    uint64_t n = 1 + draw(64);
    uint32_t *in = ending(&ids_in, n * 4);
    for (uint64_t i = 0; i < n; i++) in[i] = (uint32_t)draw(s->n_ids);
    int64_t bytes = toks_decode(s->ctx, in, n, 0, NULL, 0);
    if (bytes >= 0) {
        uint8_t *out = ending(&bytes_out, (size_t)bytes);
        if (toks_decode(s->ctx, in, n, 0, bytes ? out : NULL, (uint64_t)bytes) != bytes) FAIL("toks_decode of any ids");
    }
    const uint32_t beyond[] = {s->n_ids, s->n_ids + 1 + (uint32_t)draw(1000), UINT32_MAX};
    for (size_t i = 0; i < sizeof beyond / sizeof *beyond; i++) {
        in[draw(n)] = beyond[i];
        if (toks_decode(s->ctx, in, n, 0, NULL, 0) != TOKS_E_ID) FAIL("id %u of a table of %u is not refused", beyond[i], s->n_ids);
    }
}

static void check_case(state *s, const uint8_t *bytes, uint64_t len, int is_text, FILE *out) {
    uint8_t *text = ending(&text_before_end, len), *text_at_start = beginning(&text_after_start, len);
    memcpy(text, bytes, len);
    memcpy(text_at_start, bytes, len);
    /* the server's two modes: added tokens are recognized (its own template text), or none is (a user's text) */
    const uint32_t modes[] = {PLAIN | TOKS_ADDED_ALL, PLAIN | TOKS_ADDED_NONE};
    for (size_t mode = 0; mode < 2; mode++) {
        int64_t n;
        uint32_t *ids = encode(s, text, len, modes[mode], &n);
        check_rooms(s, text, text_at_start, len, modes[mode], ids, n);
        if (len) check_cuts(s, text, len, modes[mode], ids, n);
        if (len >= 4096 || !draw(16)) check_threads(s, text, len, modes[mode], ids, n);
        check_decode(s, ids, n);
        if (is_text) {
            uint32_t count = (uint32_t)n;
            if (fwrite(&count, 4, 1, out) != 1 || fwrite(ids, 4, count, out) != count) {
                perror("OUT");
                exit(3);
            }
        }
        s->ids += (uint64_t)n;
        free(ids);
    }
    check_any_ids(s);
    all_intact();
    *(is_text ? &s->texts : &s->raw) += 1;
}

/* One text that the pool shares between threads: all texts, one after another, over and over. The library measures from which length a second
 * thread pays; on a busy machine that grows without end, so the text stops at 512 KiB. */
static void check_long(state *s, const uint8_t *all, uint64_t all_len) {
    toks_par_info info = {.size = sizeof info};
    if (toks_par_get_info(s->pool, &info)) FAIL("toks_par_get_info");
    if (!all_len || !info.min_bytes) return; /* 0: this tokenizer's texts are never shared */
    uint64_t least = info.min_bytes < (1u << 16) ? 1u << 16 : info.min_bytes, len = 2 * (least < (1u << 18) ? least : (1u << 18));
    uint8_t *text = ending(&text_before_end, len);
    for (uint64_t at = 0; at < len; at += all_len) memcpy(text + at, all, all_len < len - at ? all_len : len - at);
    /* no text ends inside a character: the server passes valid utf-8 */
    for (uint64_t end = len; end && (text[end - 1] & 0x80); end--) text[end - 1] = 'x';
    for (int mode = 0; mode < 2; mode++) {
        int64_t n;
        uint32_t flags = PLAIN | (mode ? TOKS_ADDED_NONE : TOKS_ADDED_ALL), *ids = encode(s, text, len, flags, &n);
        for (int turn = 0; turn < 3; turn++) check_threads(s, text, len, flags, ids, n);
        check_cuts(s, text, len, flags, ids, n);
        free(ids);
    }
    all_intact();
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fputs("usage: driver TOKENIZER.json CASES OUT TIER SEED\n", stderr);
        return 2;
    }
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0); /* a fault that is found leaves no core file */
    page = (size_t)sysconf(_SC_PAGESIZE);
    random_state = strtoull(argv[5], NULL, 10) * 2654435769u + 88172645463325252ull;
    toks_diag why = {0};
    toks_load_opts load = {.size = sizeof load, .tier = (uint32_t)atoi(argv[4]), .diag = &why};
    toks_ctx *ctx = NULL;
    int64_t rc = toks_load(&ctx, argv[1], &load);
    if (rc) {
        fprintf(stderr, "%s does not load (%lld): %s\n", argv[1], (long long)rc, why.what);
        return rc == TOKS_E_TIER ? 5 : 4;
    }
    toks_info info = {.size = sizeof info};
    toks_get_info(ctx, &info);
    state s = {.ctx = ctx, .n_ids = info.n_ids};
    used_scratch(&s, 64 * 1024);
    if (toks_par_create(&s.pool, ctx, THREADS, TOKS_SCRATCH_MEMO_MIB(0))) FAIL("toks_par_create");
    FILE *cases = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    if (!cases || !out) {
        perror("CASES or OUT");
        return 3;
    }
    uint8_t *bytes = NULL, *all = NULL;
    uint64_t all_len = 0;
    for (uint32_t head; fread(&head, 4, 1, cases) == 1; case_number++) {
        uint64_t len = head & ~RAW_CASE;
        bytes = need(realloc(bytes, len + 1));
        if (fread(bytes, 1, len, cases) != len) FAIL("CASES ends inside a case");
        check_case(&s, bytes, len, !(head & RAW_CASE), out);
        if (!(head & RAW_CASE)) {
            all = need(realloc(all, all_len + len + 1));
            memcpy(all + all_len, bytes, len);
            all_len += len;
        }
    }
    check_long(&s, all, all_len);
    if (fclose(out)) {
        perror("OUT");
        return 3;
    }
    fclose(cases);
    toks_par_destroy(s.pool);
    toks_unload(ctx);
    free(bytes);
    free(all);
    /* paths: TOKS_PATH_*, the stages that run on their compiled code instead of the general one */
    printf("tier=%u algorithm=%u paths=%u texts=%llu raw=%llu ids=%llu short_rooms=%llu cuts=%llu several_threads=%llu\n", info.tier,
           info.algorithm, info.paths, (unsigned long long)s.texts, (unsigned long long)s.raw, (unsigned long long)s.ids,
           (unsigned long long)s.short_rooms, (unsigned long long)s.cuts, (unsigned long long)s.several_threads);
    return 0;
}
