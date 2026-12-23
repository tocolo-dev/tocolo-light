#include "tocolo_light.h"
#include <assert.h>
#include <string.h>

static void check_many_tiles(int32_t id) {
    enum { N = 259 };
    const uint8_t *inputs[N];
    size_t lengths[N];
    uint64_t counts[N];
    tocolo_light_token_range ranges[N];
    uint8_t text[512];
    memset(text, ' ', sizeof text);
    text[0] = 'a';
    text[257] = 'b';
    const size_t sizes[] = {256, 256, 256, 512, 511, 257, 192, 1, 0};
    for (size_t i = 0; i < N; ++i) {
        inputs[i] = text;
        lengths[i] = sizes[i % (sizeof sizes / sizeof sizes[0])];
        counts[i] = 999;
        ranges[i].low = ranges[i].median = ranges[i].high = 999;
    }

    /* A late UTF-8 error must leave every previously validated tile untouched. */
    inputs[N - 1] = (const uint8_t *)"\xff";
    lengths[N - 1] = 1;
    const int32_t mode = TOCOLO_LIGHT_BALANCED;
    assert(tocolo_light_v3_tokens_batch(id, mode, inputs, lengths, N, counts)
           == TOCOLO_LIGHT_INVALID_UTF8);
    assert(tocolo_light_v3_tokens_range_batch(mode, inputs, lengths, N, ranges)
           == TOCOLO_LIGHT_INVALID_UTF8);
    for (size_t i = 0; i < N; ++i) {
        assert(counts[i] == 999);
        assert(ranges[i].low == 999 && ranges[i].median == 999 && ranges[i].high == 999);
    }

    inputs[N - 1] = text;
    assert(tocolo_light_v3_tokens_batch(id, mode, inputs, lengths, N, counts) == 0);
    assert(tocolo_light_v3_tokens_range_batch(mode, inputs, lengths, N, ranges) == 0);
    for (size_t i = 0; i < N; ++i) {
        tocolo_light_result result;
        tocolo_light_token_range expected;
        assert(tocolo_light_v3_estimate(id, mode, inputs[i], lengths[i], &result) == 0);
        assert(tocolo_light_v3_tokens_range(mode, inputs[i], lengths[i], &expected) == 0);
        assert(counts[i] == result.tokens);
        assert(ranges[i].low == expected.low && ranges[i].median == expected.median
               && ranges[i].high == expected.high);
    }
}

int main(void) {
    _Static_assert(sizeof(tocolo_light_result) == 16, "Unexpected ABI");
    assert(tocolo_light_v1_abi_version() == 1);
    int32_t id = tocolo_light_v1_resolve((const uint8_t *)"gpt-4o", 6);
    assert(id >= 0);
    assert(strcmp(tocolo_light_v1_family_name(id), "o200k") == 0);
    assert(tocolo_light_v1_family_name(-1) == NULL);
    assert(tocolo_light_v1_resolve(NULL, 0) == TOCOLO_LIGHT_UNKNOWN_FAMILY);
    tocolo_light_result result = {0};
    assert(tocolo_light_v1_estimate(id, TOCOLO_LIGHT_FAST, NULL, 0, &result) == 0);
    assert(tocolo_light_v1_estimate(id, TOCOLO_LIGHT_FULL,
                                   (const uint8_t *)"hello world", 11, &result) == 0);
    assert(result.tokens == 2 && result.sampled_bytes == 11);
    assert(tocolo_light_v1_estimate(id, 0, (const uint8_t *)"\xff", 1,
                                   &result) == TOCOLO_LIGHT_INVALID_UTF8);
    assert(tocolo_light_v1_estimate(id, 4, NULL, 0, &result) == TOCOLO_LIGHT_INVALID_MODE);
    assert(tocolo_light_v1_estimate(id, 0, NULL, 2, &result) == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(result.tokens == 2 && result.sampled_bytes == 11);

    /* Unified v3 C ABI checks (additive, preserves v1 contract). */
    tocolo_light_result v3 = {0};
    assert(tocolo_light_v3_estimate(id, TOCOLO_LIGHT_SELECTIVE,
                                    (const uint8_t *)"hello world", 11, &v3) == 0);
    assert(v3.tokens == 2 && v3.sampled_bytes == 11);
    assert(tocolo_light_v3_estimate_valid_utf8(id, TOCOLO_LIGHT_FULL,
                                               (const uint8_t *)"hello world", 11, &v3) == 0);
    assert(v3.tokens >= 2 && v3.tokens <= 3 && v3.sampled_bytes == 11);
    assert(tocolo_light_v3_estimate(id, 5, NULL, 0, &v3) == TOCOLO_LIGHT_INVALID_MODE);
    assert(tocolo_light_v3_estimate(id, TOCOLO_LIGHT_SELECTIVE,
                                    (const uint8_t *)"\xff", 1, &v3) == TOCOLO_LIGHT_INVALID_UTF8);
    uint64_t cut = 999;
    assert(tocolo_light_v3_prefix_within_tokens(id, (const uint8_t *)"\xff", 1, 2, &cut)
           == TOCOLO_LIGHT_INVALID_UTF8);
    assert(cut == 999);
    assert(tocolo_light_v3_prefix_within_tokens(id, (const uint8_t *)"hello world from C", 18,
                                                2, &cut) == 0);
    assert(cut > 0 && cut < 18);
    uint64_t cut_trusted = 0;
    assert(tocolo_light_v3_prefix_within_tokens_valid_utf8(
               id, (const uint8_t *)"hello world from C", 18, 2, &cut_trusted) == 0);
    assert(cut == cut_trusted);

    /* Handle-free v3 Stream (40B) and Fragment monoid (64B) C ABI checks. */
    _Static_assert(sizeof(tocolo_light_v3_stream) == 40, "Unexpected stream ABI");
    _Static_assert(sizeof(tocolo_light_v3_fragment) == 64, "Unexpected fragment ABI");
    tocolo_light_v3_stream st = {{0}};
    uint64_t stok = 0;
    assert(tocolo_light_v3_stream_init(id, &st) == 0);
    assert(tocolo_light_v3_stream_push(&st, (const uint8_t *)"hello ", 6, &stok) == 0);
    tocolo_light_v3_stream snap = st;
    assert(tocolo_light_v3_stream_push_valid_utf8(&st, (const uint8_t *)"world", 5, &stok) == 0);
    assert(tocolo_light_v3_estimate(id, TOCOLO_LIGHT_FULL,
                                    (const uint8_t *)"hello world", 11, &v3) == 0);
    assert(stok == v3.tokens);
    uint64_t snap_tok = 0;
    assert(tocolo_light_v3_stream_tokens(&snap, &snap_tok) == 0);
    assert(snap_tok >= 1 && snap_tok <= stok);

    tocolo_light_v3_fragment f1 = {{0}}, f2 = {{0}}, fj = {{0}};
    uint64_t ftok = 0, avg_tok = 0;
    assert(tocolo_light_v3_fragment_prepare(id, (const uint8_t *)"hello ", 6, &f1) == 0);
    assert(tocolo_light_v3_fragment_prepare_valid_utf8(id, (const uint8_t *)"world", 5, &f2) == 0);
    assert(tocolo_light_v3_fragment_join(&f1, &f2, &fj) == 0);
    assert(tocolo_light_v3_fragment_tokens(&fj, &ftok) == 0);
    assert(ftok == v3.tokens);
    assert(tocolo_light_v3_fragment_averaged_tokens(&fj, &avg_tok) == 0);
    assert(avg_tok >= 2 && avg_tok <= 11);

    /* A rejected checkpoint leaves both caller-owned state and output alone. */
    tocolo_light_v3_stream broken = snap;
    broken.bytes[39] = 0xff;
    tocolo_light_v3_stream original = broken;
    uint64_t untouched = 1234;
    assert(tocolo_light_v3_stream_push(&broken, (const uint8_t *)"!", 1, &untouched)
           == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(untouched == 1234 && memcmp(&original, &broken, sizeof(broken)) == 0);
    tocolo_light_v3_fragment inconsistent = f2;
    inconsistent.bytes[49] ^= 1; /* first and last three bytes overlap */
    assert(tocolo_light_v3_fragment_tokens(&inconsistent, &untouched)
           == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(untouched == 1234);

    /* O(1) stream resume checks. */
    tocolo_light_v3_stream rst = {{0}};
    assert(tocolo_light_v3_stream_resume(id, NULL, 0, 1, &rst) == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(tocolo_light_v3_stream_resume(id, (const uint8_t *)"hello ", 6, 0, &rst)
           == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(tocolo_light_v3_stream_resume(id, (const uint8_t *)"hello ", 6, snap_tok, &rst) == 0);
    uint64_t rtok = 0;
    assert(tocolo_light_v3_stream_push_valid_utf8(&rst, (const uint8_t *)"world", 5, &rtok) == 0);
    assert(rtok + 1 >= stok && stok + 1 >= rtok);

    /* Universal profile (26), shorthands, and loose resolution. */
    assert(tocolo_light_v3_resolve((const uint8_t *)"universal", 9) == TOCOLO_LIGHT_UNIVERSAL);
    assert(tocolo_light_v3_resolve((const uint8_t *)"auto", 4) == TOCOLO_LIGHT_UNIVERSAL);
    assert(tocolo_light_v3_resolve((const uint8_t *)"gpt", 3) == id);
    assert(strcmp(tocolo_light_v3_profile_name(TOCOLO_LIGHT_UNIVERSAL), "universal") == 0);
    assert(tocolo_light_v3_resolve_loose((const uint8_t *)"gpt-6-mini", 10) == id);
    assert(tocolo_light_v3_resolve_loose((const uint8_t *)"future-llm-2028", 15) == TOCOLO_LIGHT_UNIVERSAL);
    assert(tocolo_light_v3_estimate(TOCOLO_LIGHT_UNIVERSAL, TOCOLO_LIGHT_SELECTIVE,
                                    (const uint8_t *)"hello world", 11, &v3) == 0);
    assert(v3.tokens >= 2 && v3.sampled_bytes == 11);

    tocolo_light_token_range tr = {0, 0, 0};
    assert(tocolo_light_v3_tokens_range(TOCOLO_LIGHT_SELECTIVE,
                                        (const uint8_t *)"hello world", 11, &tr) == 0);
    assert(tr.low > 0 && tr.low <= tr.median && tr.median <= tr.high);
    assert(tr.median == v3.tokens);
    assert(tocolo_light_v3_tokens_range_valid_utf8(TOCOLO_LIGHT_SELECTIVE,
                                                   (const uint8_t *)"hello world", 11, &tr) == 0);
    assert(tocolo_light_v3_tokens_range(TOCOLO_LIGHT_SELECTIVE,
                                        (const uint8_t *)"\xff", 1, &tr) == TOCOLO_LIGHT_INVALID_UTF8);

    uint64_t wlen = 0;
    const char *words = "alpha beta gamma delta";
    assert(tocolo_light_v3_prefix_within_tokens_at(id, (const uint8_t *)words, strlen(words), 3,
                                                   TOCOLO_LIGHT_SPLIT_WORD, &wlen) == 0);
    assert(wlen > 0 && wlen <= strlen(words));
    assert(tocolo_light_v3_prefix_within_tokens_at_valid_utf8(id, (const uint8_t *)words,
                                                              strlen(words), 3,
                                                              TOCOLO_LIGHT_SPLIT_CHAR, &wlen) == 0);
    assert(tocolo_light_v3_prefix_within_tokens_at(id, (const uint8_t *)words, strlen(words), 3,
                                                   99, &wlen) == TOCOLO_LIGHT_INVALID_MODE);

    tocolo_light_tool_overhead tov = {0, 0};
    assert(tocolo_light_v3_tool_overhead(id, &tov) == 0);
    assert(tov.base > 0 && tov.per_tool > 0);
    assert(tocolo_light_v3_tool_overhead(TOCOLO_LIGHT_UNIVERSAL, &tov) == 0);
    assert(tov.base > 0 && tov.per_tool > 0);

    /* Zero-allocation L2-tiled batch C ABI checks. */
    assert(tocolo_light_v3_tokens_batch(id, TOCOLO_LIGHT_SELECTIVE, NULL, NULL, 0, NULL) == 0);
    const uint8_t *bptrs[3] = {NULL, (const uint8_t *)"hello world", (const uint8_t *)"00000000"};
    const size_t blens[3] = {0, 11, 8};
    uint64_t bout[3] = {77, 88, 99};
    assert(tocolo_light_v3_tokens_batch(id, TOCOLO_LIGHT_SELECTIVE, bptrs, blens, 3, bout) == 0);
    assert(bout[0] == 0 && bout[1] == 2 && bout[2] >= 1 && bout[2] <= 8);
    uint64_t bout_trusted[3] = {0, 0, 0};
    assert(tocolo_light_v3_tokens_batch_valid_utf8(id, TOCOLO_LIGHT_SELECTIVE, bptrs, blens, 3,
                                                   bout_trusted) == 0);
    assert(bout[0] == bout_trusted[0] && bout[1] == bout_trusted[1] && bout[2] == bout_trusted[2]);
    const uint8_t *bad_ptrs[2] = {(const uint8_t *)"ok", (const uint8_t *)"\xff"};
    const size_t bad_lens[2] = {2, 1};
    uint64_t bad_out[2] = {1234, 5678};
    assert(tocolo_light_v3_tokens_batch(id, TOCOLO_LIGHT_SELECTIVE, bad_ptrs, bad_lens, 2,
                                        bad_out) == TOCOLO_LIGHT_INVALID_UTF8);
    assert(bad_out[0] == 1234 && bad_out[1] == 5678);
    check_many_tiles(id);

    /* Wave 22: null-output precedence on media C ABI and negative media profile name lookup. */
    assert(tocolo_light_media_profile_name(-1) == NULL);
    assert(tocolo_light_media_profile_name(999) == NULL);
    assert(tocolo_light_media_image(-1, 100, 100, 0, NULL) == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(tocolo_light_media_audio(-1, 16000, 16000, NULL) == TOCOLO_LIGHT_INVALID_BUFFER);
    assert(tocolo_light_media_video(-1, 100, 100, 0, 1000, 0, NULL) == TOCOLO_LIGHT_INVALID_BUFFER);
}
