/* Compile as a downstream C11 consumer against the published header and library. */
#include "lexcount.h"
#include <assert.h>
#include <string.h>

static void expect_error(char *json, const char *fragment) {
    assert(json && strstr(json, "\"error\":") && strstr(json, fragment));
    lexcount_v2_free(json);
}

int main(void) {
    assert(lexcount_v2_abi_version() == 2);
    /* Output-only slots can be fresh C storage. Only inspect after success
       or where the API explicitly initializes an error result. */
    LexcountCounter *counter;
    assert(!lexcount_v2_open("gpt-4o", NULL, 1, &counter) && counter);

    /* UTF-8 for é, NUL, 東京. Include an empty row between nonempty rows. */
    const uint8_t input[] = {0xc3, 0xa9, 0, 0xe6, 0x9d, 0xb1, 0xe4, 0xba, 0xac};
    const size_t lengths[] = {2, sizeof input, 3, 0};
    for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; ++i) {
        char *ordinary = lexcount_v2_text(counter, input, lengths[i]);
        char *updated = lexcount_v2_recount(counter, input, lengths[i]);
        assert(ordinary && updated && strcmp(ordinary, updated) == 0);
        lexcount_v2_free(ordinary);
        lexcount_v2_free(updated);
    }
    const size_t ends[] = {2, 2, 3, 9};
    uint64_t counts[4] = {0};
    assert(!lexcount_v2_text_batch(counter, input, sizeof input, ends, 4, counts));
    assert(counts[0] == 1 && counts[1] == 0 && counts[2] == 1 && counts[3] == 1);
    assert(!lexcount_v2_text_batch(counter, NULL, 0, NULL, 0, NULL));

    /* A bad boundary late in the batch must leave every caller-owned slot alone. */
    const size_t split[] = {2, 3, 4, 9};
    for (size_t i = 0; i < 4; ++i) counts[i] = UINT64_MAX;
    expect_error(lexcount_v2_text_batch(counter, input, sizeof input, split, 4, counts), "offsets");
    for (size_t i = 0; i < 4; ++i) assert(counts[i] == UINT64_MAX);

    uint8_t fits;
    assert(!lexcount_v2_fits(counter, input, sizeof input, 3, &fits) && fits);
    size_t n;
    uint64_t *pairs;
    assert(!lexcount_v2_token_spans(counter, input, sizeof input, &pairs, &n));
    const uint64_t expected[] = {0, 2, 2, 3, 3, 9};
    assert(n == 3 && pairs && !memcmp(pairs, expected, sizeof expected));
    lexcount_v2_free_u64_array(pairs);
    pairs = counts;
    assert(!lexcount_v2_token_spans(counter, NULL, 0, &pairs, &n));
    assert(!pairs && n == 0);
    lexcount_v2_free_u64_array(pairs);

    LexcountStream *stream;
    assert(!lexcount_v2_stream_new(counter, &stream) && stream);
    lexcount_v2_close(counter);
    /* Stream owns its engine and may finish a split code point after its parent closes. */
    assert(!lexcount_v2_stream_feed_bytes(stream, input, 1));
    assert(!lexcount_v2_stream_feed_bytes(stream, input + 1, sizeof input - 1));
    uint64_t tokens;
    assert(!lexcount_v2_stream_tokens(stream, &tokens) && tokens == 3);
    char *finish = lexcount_v2_stream_finish(stream);
    assert(finish && !strstr(finish, "\"error\":"));
    lexcount_v2_free(finish);
    expect_error(lexcount_v2_stream_finish(stream), "already finished");
    lexcount_v2_stream_close(stream);
    return 0;
}
