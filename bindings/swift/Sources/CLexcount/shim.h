#ifndef LEXCOUNT_SWIFT_SHIM_H
#define LEXCOUNT_SWIFT_SHIM_H

#include "lexcount.h"

/* Aliasing-safe const void * forwarding shims for Swift UnsafeRawPointer buffers,
   avoiding UnsafeRawBufferPointer.bindMemory(to: UInt8.self) on borrowed Data. */

static inline char *lexcount_swift_stream_push_bytes(
    LexcountStream *stream,
    const void *bytes,
    size_t len,
    uint64_t *out
) {
    return lexcount_v2_stream_push_bytes(stream, (const uint8_t *)bytes, len, out);
}

static inline char *lexcount_swift_stream_feed_bytes(
    LexcountStream *stream,
    const void *bytes,
    size_t len
) {
    return lexcount_v2_stream_feed_bytes(stream, (const uint8_t *)bytes, len);
}

static inline char *lexcount_swift_open_artifact(
    const char *model,
    const void *data,
    size_t len,
    uint8_t exact_text,
    LexcountCounter **out
) {
    return lexcount_v2_open_artifact(model, (const uint8_t *)data, len, exact_text, out);
}

static inline char *lexcount_swift_open_tokenizer_bytes(
    const char *name,
    const char *format,
    const char *pattern,
    const void *data,
    size_t len,
    LexcountCounter **out
) {
    return lexcount_v2_open_tokenizer_bytes(name, format, pattern, (const uint8_t *)data, len, out);
}

static inline char *lexcount_swift_media(
    const LexcountCounter *counter,
    const void *data,
    size_t len,
    const char *options_json
) {
    return lexcount_v2_media(counter, (const uint8_t *)data, len, options_json);
}

#endif
