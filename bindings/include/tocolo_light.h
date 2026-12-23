#ifndef TOCOLO_LIGHT_H
#define TOCOLO_LIGHT_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Every result is a raw text estimate. No framing, media or strict bounds. */
#define TOCOLO_LIGHT_METHOD "tocolo-light-v1"
#define TOCOLO_LIGHT_V3_METHOD "tocolo-light-v3"
#define TOCOLO_LIGHT_V3_AVERAGED_METHOD "tocolo-light-v3-averaged"
#define TOCOLO_LIGHT_CHAT_METHOD "tocolo-light-chat-v1"
#define TOCOLO_LIGHT_MEDIA_METHOD "tocolo-light-media-v1"
enum { TOCOLO_LIGHT_BALANCED = 0, TOCOLO_LIGHT_FAST = 1, TOCOLO_LIGHT_FULL = 2,
       TOCOLO_LIGHT_TINY = 3, TOCOLO_LIGHT_SELECTIVE = 4 };
enum { TOCOLO_LIGHT_UNIVERSAL = 26 };
enum { TOCOLO_LIGHT_DETAIL_AUTO = 0, TOCOLO_LIGHT_DETAIL_LOW = 1,
       TOCOLO_LIGHT_DETAIL_MEDIUM = 2, TOCOLO_LIGHT_DETAIL_HIGH = 3,
       TOCOLO_LIGHT_DETAIL_ORIGINAL = 4 };
enum { TOCOLO_LIGHT_OK = 0, TOCOLO_LIGHT_UNKNOWN_FAMILY = -1,
       TOCOLO_LIGHT_INVALID_UTF8 = -2, TOCOLO_LIGHT_INVALID_MODE = -3,
       TOCOLO_LIGHT_INVALID_BUFFER = -4, TOCOLO_LIGHT_MEDIA_UNSUPPORTED = -5,
       TOCOLO_LIGHT_MEDIA_INVALID = -6, TOCOLO_LIGHT_MEDIA_OVERFLOW = -7 };

typedef struct {
    uint64_t tokens;
    uint64_t sampled_bytes;
} tocolo_light_result;

uint32_t tocolo_light_v1_abi_version(void);
/* Nonnegative ID on success, negative error code on failure. */
int32_t tocolo_light_v1_resolve(const uint8_t *model, size_t len);
/* Library-owned, permanent string or NULL if id is invalid. Never free it. */
const char *tocolo_light_v1_family_name(int32_t id);

/* Buffer rules for all functions, including batches:
   All input lengths are bytes, excluding any terminator. Embedded NUL is valid.
   Nonempty data must point into one readable, immutable buffer. A zero length
   permits NULL. Keep out writable and separate from all inputs for the call.
   On success the return value is zero. Errors leave the result untouched.
   All typed arrays must be aligned and contain the requested number of elements.
   Keep both the input arrays and every backing buffer immutable until return.
   Each _valid_utf8 function requires valid UTF-8 for the ENTIRE input, even
   if the implementation samples or only reads a prefix. Otherwise use the
   corresponding checked function. Invalid pointers cannot be made safe by
   checking UTF-8. Use distinct streams or synchronize shared stream updates,
   reads and copies. No allocations, handles or ownership transfer. */
int32_t tocolo_light_v1_estimate(int32_t id, int32_t mode, const uint8_t *data,
                                 size_t len, tocolo_light_result *out);

/* Trusted adapters ONLY. Passing invalid UTF-8 here is undefined behavior.
   This skips the linear validation pass when validity is already guaranteed. */
int32_t tocolo_light_v1_estimate_valid_utf8(int32_t id, int32_t mode,
                                            const uint8_t *data, size_t len,
                                            tocolo_light_result *out);

/* Unified all-26 (+ TOCOLO_LIGHT_UNIVERSAL = 26) v3 estimator.
   tocolo_light_v3_resolve accepts all v1 names plus "universal"/"auto" (-> 26).
   tocolo_light_v3_resolve_loose never returns UNKNOWN_FAMILY: it trims ASCII
   whitespace, tries exact lookup and provider/family prefix heuristics, and
   falls back to TOCOLO_LIGHT_UNIVERSAL. */
int32_t tocolo_light_v3_resolve(const uint8_t *model, size_t len);
int32_t tocolo_light_v3_resolve_loose(const uint8_t *model, size_t len);
const char *tocolo_light_v3_profile_name(int32_t id);

int32_t tocolo_light_v3_estimate(int32_t id, int32_t mode, const uint8_t *data,
                                 size_t len, tocolo_light_result *out);

/* Trusted adapters ONLY for the v3 estimator. All input bytes must already be
   valid UTF-8, including bytes outside the sample. */
int32_t tocolo_light_v3_estimate_valid_utf8(int32_t id, int32_t mode,
                                            const uint8_t *data, size_t len,
                                            tocolo_light_result *out);

/* Zero-allocation L2-tiled batch token counting for count strings.
   Writes count u64 token estimates into out. On failure, out is untouched.
   When count == 0, data, lens, and out may be NULL. */
int32_t tocolo_light_v3_tokens_batch(int32_t id, int32_t mode,
                                     const uint8_t *const *data,
                                     const size_t *lens, size_t count,
                                     uint64_t *out);

/* Trusted adapters ONLY for v3 batch token counting. All count inputs must
   already be valid UTF-8. */
int32_t tocolo_light_v3_tokens_batch_valid_utf8(int32_t id, int32_t mode,
                                                const uint8_t *const *data,
                                                const size_t *lens,
                                                size_t count, uint64_t *out);

/* Find the UTF-8 byte length of a prefix whose v3 Full token estimate
   does not exceed max_tokens. This checked entry validates the full input
   before the allocation-free prefix scan.
   The bounded lookahead can miss a longer fitting prefix.
   Writes the valid UTF-8 byte offset to *out_bytes. Errors leave *out_bytes untouched. */
int32_t tocolo_light_v3_prefix_within_tokens(int32_t id, const uint8_t *data,
                                             size_t len, uint64_t max_tokens,
                                             uint64_t *out_bytes);

/* Trusted adapters ONLY for v3 prefix budget search. All input bytes must
   already be valid UTF-8. */
int32_t tocolo_light_v3_prefix_within_tokens_valid_utf8(int32_t id,
                                                        const uint8_t *data,
                                                        size_t len,
                                                        uint64_t max_tokens,
                                                        uint64_t *out_bytes);

/* Caller-owned, handle-free, zero-allocation v3 Stream (40 bytes) and
   associative Fragment monoid (64 bytes). Copy by value to checkpoint.
   Treat these bytes as opaque. Only reuse trusted snapshots from the same
   scorer version. Structural validation cannot verify accumulated scores. */
typedef struct {
    uint8_t bytes[40];
} tocolo_light_v3_stream;

typedef struct {
    uint8_t bytes[64];
} tocolo_light_v3_fragment;

int32_t tocolo_light_v3_stream_init(int32_t id, tocolo_light_v3_stream *stream);
/* Resume from a known raw-prefix token count. The checked entry validates
   the entire prefix first. The trusted _valid_utf8 entry is O(1), using the
   length and at most the final three bytes. Returns INVALID_BUFFER if
   emptiness disagrees with known_tokens == 0 or known_tokens > prefix_len. */
int32_t tocolo_light_v3_stream_resume(int32_t id, const uint8_t *prefix,
                                      size_t prefix_len, uint64_t known_tokens,
                                      tocolo_light_v3_stream *out_stream);
int32_t tocolo_light_v3_stream_resume_valid_utf8(
    int32_t id, const uint8_t *prefix, size_t prefix_len, uint64_t known_tokens,
    tocolo_light_v3_stream *out_stream);
int32_t tocolo_light_v3_stream_push(tocolo_light_v3_stream *stream,
                                    const uint8_t *data, size_t len,
                                    uint64_t *out_tokens);
int32_t tocolo_light_v3_stream_push_valid_utf8(tocolo_light_v3_stream *stream,
                                               const uint8_t *data, size_t len,
                                               uint64_t *out_tokens);
int32_t tocolo_light_v3_stream_tokens(const tocolo_light_v3_stream *stream,
                                      uint64_t *out_tokens);

int32_t tocolo_light_v3_fragment_prepare(int32_t id, const uint8_t *data,
                                         size_t len,
                                         tocolo_light_v3_fragment *out);
int32_t tocolo_light_v3_fragment_prepare_valid_utf8(int32_t id,
                                                    const uint8_t *data,
                                                    size_t len,
                                                    tocolo_light_v3_fragment *out);
int32_t tocolo_light_v3_fragment_join(const tocolo_light_v3_fragment *left,
                                      const tocolo_light_v3_fragment *right,
                                      tocolo_light_v3_fragment *out);
int32_t tocolo_light_v3_fragment_tokens(const tocolo_light_v3_fragment *fragment,
                                        uint64_t *out_tokens);
/* O(1) parity-averaged token count (eliminates odd-byte edit flicker). */
int32_t tocolo_light_v3_fragment_averaged_tokens(
    const tocolo_light_v3_fragment *fragment, uint64_t *out_tokens);

/* Approximate per-message and reply-primer framing overhead for chat templates. */
typedef struct {
    uint32_t per_message;
    uint32_t per_name;
    uint32_t reply_primer;
} tocolo_light_chat_overhead;

int32_t tocolo_light_v3_chat_overhead(int32_t id,
                                      tocolo_light_chat_overhead *out);

/* Split boundary codes for boundary-aware truncation and chunking. */
enum {
    TOCOLO_LIGHT_SPLIT_CHAR = 0,
    TOCOLO_LIGHT_SPLIT_WORD = 1,
    TOCOLO_LIGHT_SPLIT_LINE = 2,
    TOCOLO_LIGHT_SPLIT_PARAGRAPH = 3
};

int32_t tocolo_light_v3_prefix_within_tokens_at(int32_t id, const uint8_t *data,
                                                size_t len, uint64_t max_tokens,
                                                int32_t boundary,
                                                uint64_t *out_bytes);
int32_t tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
    int32_t id, const uint8_t *data, size_t len, uint64_t max_tokens,
    int32_t boundary, uint64_t *out_bytes);

/* Compute the UTF-8 byte advance within a chunk [first_char_len, len] so that
   the trailing overlap fits within overlap_tokens (Mode::Full), snapping to a
   word start when boundary != TOCOLO_LIGHT_SPLIT_CHAR. Single O(overlap_bytes) pass. */
int32_t tocolo_light_v3_overlap_start(int32_t id, const uint8_t *data,
                                      size_t len, uint64_t overlap_tokens,
                                      int32_t boundary, uint64_t *out_bytes);
int32_t tocolo_light_v3_overlap_start_valid_utf8(
    int32_t id, const uint8_t *data, size_t len, uint64_t overlap_tokens,
    int32_t boundary, uint64_t *out_bytes);

typedef struct {
    uint32_t base;
    uint32_t per_tool;
} tocolo_light_tool_overhead;

int32_t tocolo_light_v3_tool_overhead(int32_t id,
                                      tocolo_light_tool_overhead *out);

typedef struct {
    uint64_t low;
    uint64_t median;
    uint64_t high;
} tocolo_light_token_range;

int32_t tocolo_light_v3_tokens_range(int32_t mode, const uint8_t *bytes,
                                     size_t len, tocolo_light_token_range *out);
int32_t tocolo_light_v3_tokens_range_valid_utf8(int32_t mode,
                                                const uint8_t *bytes,
                                                size_t len,
                                                tocolo_light_token_range *out);
int32_t tocolo_light_v3_tokens_range_batch(int32_t mode,
                                           const uint8_t *const *data,
                                           const size_t *lens, size_t count,
                                           tocolo_light_token_range *out);
int32_t tocolo_light_v3_tokens_range_batch_valid_utf8(
    int32_t mode, const uint8_t *const *data, const size_t *lens, size_t count,
    tocolo_light_token_range *out);

/* Zero-allocation, metadata-only multimodal token accounting.
   Never resolves text family names (such as "o200k") — requires specific model IDs. */
typedef struct {
    uint64_t image;
    uint64_t audio;
    uint64_t video;
    uint8_t clipped_audio;
    uint8_t reserved[7];
} tocolo_light_media_counts;

int32_t tocolo_light_media_resolve(const uint8_t *model, size_t len);
const char *tocolo_light_media_profile_name(int32_t id);
int32_t tocolo_light_media_image(int32_t id, uint32_t width, uint32_t height,
                                 int32_t detail,
                                 tocolo_light_media_counts *out);
int32_t tocolo_light_media_audio(int32_t id, uint64_t frames, uint32_t rate,
                                 tocolo_light_media_counts *out);
int32_t tocolo_light_media_video(int32_t id, uint32_t width, uint32_t height,
                                 int32_t detail, uint64_t millis,
                                 uint8_t soundtrack,
                                 tocolo_light_media_counts *out);
#ifdef __cplusplus
}
#endif
#endif
