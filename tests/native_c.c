/* Compile as a downstream C11 consumer against the published header and library. */
#include "tocolo.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void expect_error(char *json, const char *fragment) {
    assert(json && strstr(json, "\"error\":") && strstr(json, fragment));
    tocolo_v2_free(json);
}

int main(void) {
    assert(tocolo_v2_abi_version() == 2);
    const char *cache = getenv("TOCOLO_TEST_CACHE");
    if (cache && *cache) {
        TocoloCounter *pair;
        assert(!tocolo_v2_open("nlpai-lab/KURE-Reranker-nano", cache, 1, &pair) && pair);
        const uint8_t query[] = "한글[SEP]";
        const uint8_t doc[] = "<s>\t</s>\0<mask>";
        char *count = tocolo_v2_rerank_pair(pair, query, sizeof query - 1, doc, sizeof doc - 1);
        assert(count && strstr(count, "\"tokens\":15") && strstr(count, "kure_nano"));
        tocolo_v2_free(count);
        count = tocolo_v2_rerank_pair(pair, NULL, 0, NULL, 0);
        assert(count && strstr(count, "\"tokens\":3"));
        tocolo_v2_free(count);
        expect_error(tocolo_v2_rerank_pair(pair, NULL, 1, NULL, 0), "byte buffer");
        expect_error(tocolo_v2_rerank_pair(pair, NULL, 0, (const uint8_t *)"\xff", 1), "utf-8");
        tocolo_v2_close(pair);
    }
    /* Output-only slots can be fresh C storage. Only inspect after success
       or where the API explicitly initializes an error result. */
    TocoloCounter *counter;
    assert(!tocolo_v2_open("gpt-4o", NULL, 1, &counter) && counter);

    /* UTF-8 for é, NUL, 東京. Include an empty row between nonempty rows. */
    const uint8_t input[] = {0xc3, 0xa9, 0, 0xe6, 0x9d, 0xb1, 0xe4, 0xba, 0xac};
    const size_t lengths[] = {2, sizeof input, 3, 0};
    for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; ++i) {
        char *ordinary = tocolo_v2_text(counter, input, lengths[i]);
        char *updated = tocolo_v2_recount(counter, input, lengths[i]);
        assert(ordinary && updated && strcmp(ordinary, updated) == 0);
        tocolo_v2_free(ordinary);
        tocolo_v2_free(updated);
    }
    const size_t ends[] = {2, 2, 3, 9};
    uint64_t counts[4] = {0};
    assert(!tocolo_v2_text_batch(counter, input, sizeof input, ends, 4, counts));
    assert(counts[0] == 1 && counts[1] == 0 && counts[2] == 1 && counts[3] == 1);
    assert(!tocolo_v2_text_batch(counter, NULL, 0, NULL, 0, NULL));

    /* A bad boundary late in the batch must leave every caller-owned slot alone. */
    const size_t split[] = {2, 3, 4, 9};
    for (size_t i = 0; i < 4; ++i) counts[i] = UINT64_MAX;
    expect_error(tocolo_v2_text_batch(counter, input, sizeof input, split, 4, counts), "offsets");
    for (size_t i = 0; i < 4; ++i) assert(counts[i] == UINT64_MAX);

    uint8_t fits;
    assert(!tocolo_v2_fits(counter, input, sizeof input, 3, &fits) && fits);
    size_t n;
    uint64_t *pairs;
    assert(!tocolo_v2_token_spans(counter, input, sizeof input, &pairs, &n));
    const uint64_t expected[] = {0, 2, 2, 3, 3, 9};
    assert(n == 3 && pairs && !memcmp(pairs, expected, sizeof expected));
    tocolo_v2_free_u64_array(pairs);
    pairs = counts;
    assert(!tocolo_v2_token_spans(counter, NULL, 0, &pairs, &n));
    assert(!pairs && n == 0);
    tocolo_v2_free_u64_array(pairs);

    TocoloStream *stream;
    assert(!tocolo_v2_stream_new(counter, &stream) && stream);
    tocolo_v2_close(counter);
    /* Stream owns its engine and may finish a split code point after its parent closes. */
    assert(!tocolo_v2_stream_feed_bytes(stream, input, 1));
    assert(!tocolo_v2_stream_feed_bytes(stream, input + 1, sizeof input - 1));
    uint64_t tokens;
    assert(!tocolo_v2_stream_tokens(stream, &tokens) && tokens == 3);
    char *finish = tocolo_v2_stream_finish(stream);
    assert(finish && !strstr(finish, "\"error\":"));
    tocolo_v2_free(finish);
    expect_error(tocolo_v2_stream_finish(stream), "already finished");
    tocolo_v2_stream_close(stream);
    return 0;
}
