#ifndef TOCOLO_H
#define TOCOLO_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct TocoloCounter TocoloCounter;
typedef struct TocoloPool TocoloPool;
typedef struct TocoloStream TocoloStream;

/* Keep each handle live until all calls using it return. Close it exactly once.
   Keep input buffers readable and unchanged during the call. Output slots
   may be uninitialized, but must be aligned, writable, and separate from all
   inputs and other outputs. Read outputs only on success unless specified.
   Use the same library to free returned JSON (including errors) with
   tocolo_v2_free and library-allocated arrays with tocolo_v2_free_u64_array.
   Caller-provided buffers, including the batch output, remain caller-owned. */

/* Returns the C ABI major version (2). */
uint32_t tocolo_v2_abi_version(void);

/* UTF-8 NUL-terminated strings. cache may be NULL. Returns NULL on success.
   On failure *out is NULL and the caller owns the JSON error string. */
char *tocolo_v2_open(const char *model, const char *cache, uint8_t exact_text, TocoloCounter **out);

/* Open a catalog model using in-memory artifact bytes verified against its pinned SHA-256. */
char *tocolo_v2_open_artifact(const char *model, const uint8_t *data, size_t len, uint8_t exact_text, TocoloCounter **out);

/* Load a custom local tokenizer ("hf_json", "tiktoken", "tekken", "sentencepiece").
   pattern may be NULL except when format is "tiktoken". Returns NULL on success. */
char *tocolo_v2_open_tokenizer_bytes(const char *name, const char *format, const char *pattern, const uint8_t *data, size_t len, TocoloCounter **out);
char *tocolo_v2_open_tokenizer_file(const char *name, const char *format, const char *pattern, const char *path, TocoloCounter **out);

/* Returns owned JSON {"model":..., "quality":..., "unit":..., "method":...} without running the tokenizer. */
char *tocolo_v2_counter_info(const TocoloCounter *counter);

/* Request and response schemas are documented in docs/architecture.md.
   Returned JSON belongs to the caller. Concurrent counts on a live handle are allowed. */
char *tocolo_v2_count(const TocoloCounter *counter, const char *request);

/* utf8 is a borrowed buffer of len bytes, valid until this call returns. */
char *tocolo_v2_text(const TocoloCounter *counter, const uint8_t *utf8, size_t len);

/* Same JSON result and borrowed input as tocolo_v2_text. Opts this handle
   into keeping one previous document (up to 4 MiB) for incremental recounting.
   Pass empty input to discard it. Ordinary text calls never use this cache. */
char *tocolo_v2_recount(const TocoloCounter *counter, const uint8_t *utf8, size_t len);

/* Count one complete reranker input, before truncation or padding. Both
   UTF-8 buffers are borrowed for this call and may contain embedded NUL.
   An empty buffer may be NULL. Release the JSON result with tocolo_v2_free. */
char *tocolo_v2_rerank_pair(const TocoloCounter *counter, const uint8_t *query, size_t query_len,
                           const uint8_t *document, size_t document_len);

/* Borrowed buffers are valid for the duration of the call. On success these
   return NULL and write counts directly. Errors are owned tocolo_v2_free JSON strings.
   ends has n cumulative byte offsets ending at len, out has room for n uint64s.
   Empty buffers may be NULL. On error the output array is untouched. */
char *tocolo_v2_text_tokens(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t *out);
char *tocolo_v2_text_batch(const TocoloCounter *counter, const uint8_t *utf8, size_t len, const size_t *ends, size_t n, uint64_t *out);

/* Direct UTF-8 buffer stratified sampling & sampled context check without JSON-encoding
   the input text. options_json may be NULL for defaults. Returns owned JSON. */
char *tocolo_v2_estimate_sampled(const TocoloCounter *counter, const uint8_t *utf8, size_t len, const char *options_json);
char *tocolo_v2_check_context_sampled(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t reserved_output, uint8_t provisional, const char *options_json);

/* Direct UTF-8 text budget, special-token, and boundary-offset fast paths without JSON
   serialization of input/output text.
   special_mode: 0 = default, 1 = ordinary_only, 2 = allow_all.
   boundary: 0 = token, 1 = line, 2 = paragraph, 3 = sentence.
   Array outputs (*out_pairs: 2 * count [start, end] byte offsets; *out_ends: count cumulative end
   byte offsets; *out_triples: 3 * count [start, end, tokens]) are NULL when *out_count == 0 and
   must be freed with tocolo_v2_free_u64_array(). */
char *tocolo_v2_fits(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t budget, uint8_t *out_fits);
char *tocolo_v2_truncate_byte_len(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t budget, size_t *out_byte_len);
char *tocolo_v2_text_tokens_with_special(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint8_t special_mode, uint64_t *out_tokens);
char *tocolo_v2_token_spans(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t **out_pairs, size_t *out_count);
char *tocolo_v2_chunks_ends(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t budget, uint64_t **out_ends, size_t *out_count);
char *tocolo_v2_chunk_with_meta(const TocoloCounter *counter, const uint8_t *utf8, size_t len, uint64_t max_tokens, uint64_t overlap_tokens, uint8_t boundary, uint64_t **out_triples, size_t *out_count);
void tocolo_v2_free_u64_array(uint64_t *ptr);

/* options selects image (detail), wav (direction), audio (direction, allow_resample), or pdf; returns owned JSON. */
char *tocolo_v2_media(const TocoloCounter *counter, const uint8_t *data, size_t len, const char *options);

/* Pools share verified tokenizers. Close the pool after pending opens finish.
   Each opened counter lives independently and is closed using tocolo_v2_close. */
char *tocolo_v2_pool_new(const char *cache, TocoloPool **out);
char *tocolo_v2_pool_open(const TocoloPool *pool, const char *model, uint8_t exact_text, TocoloCounter **out);
char *tocolo_v2_pool_len(const TocoloPool *pool, size_t *out);
char *tocolo_v2_pool_preload(const TocoloPool *pool, const char *models_json, uint8_t exact_text);
char *tocolo_v2_pool_evict(const TocoloPool *pool, const char *model, uint8_t *out_evicted);
char *tocolo_v2_pool_clear(const TocoloPool *pool);
char *tocolo_v2_pool_compare(const TocoloPool *pool, const char *options_json);
char *tocolo_v2_pool_compare_text(const TocoloPool *pool, const uint8_t *utf8, size_t len, const char *options_json);
void tocolo_v2_pool_close(TocoloPool *pool);

/* Multi-model text/request comparison & offline cost routing; returns owned JSON array.
   tocolo_v2_compare_text passes the raw UTF-8 buffer directly (options_json omits text/request). */
char *tocolo_v2_compare(const char *options_json);
char *tocolo_v2_compare_text(const uint8_t *utf8, size_t len, const char *options_json);

/* Owned JSON responses; model_info accepts exact catalog IDs or provider-prefixed IDs. */
char *tocolo_v2_models(void);
char *tocolo_v2_model_info(const char *id);
char *tocolo_v2_artifacts(void);

/* Incremental streaming token counter (amortized O(N) on prose with flush seams;
   use feed/feed_bytes for O(1) lazy buffering on unbroken seam-free runs).
   Owns a clone of the counter engine; close with tocolo_v2_stream_close independently
   of the parent counter. prices_json in tocolo_v2_stream_cost* may be NULL for bundled prices. */
char *tocolo_v2_stream_new(const TocoloCounter *counter, TocoloStream **out);
char *tocolo_v2_stream_push(TocoloStream *stream, const uint8_t *utf8, size_t len, uint64_t *out);
char *tocolo_v2_stream_push_bytes(TocoloStream *stream, const uint8_t *bytes, size_t len, uint64_t *out);
char *tocolo_v2_stream_feed(TocoloStream *stream, const uint8_t *utf8, size_t len);
char *tocolo_v2_stream_feed_bytes(TocoloStream *stream, const uint8_t *bytes, size_t len);
char *tocolo_v2_stream_reset(TocoloStream *stream);
char *tocolo_v2_stream_tokens(const TocoloStream *stream, uint64_t *out);
char *tocolo_v2_stream_counters(const TocoloStream *stream, uint64_t *out_total_bytes, uint64_t *out_chunk_count);
char *tocolo_v2_stream_stats(const TocoloStream *stream);
char *tocolo_v2_stream_cost(const TocoloStream *stream, const char *prices_json);
char *tocolo_v2_stream_cost_with_input(const TocoloStream *stream, uint64_t input_tokens, const char *prices_json);
char *tocolo_v2_stream_finish(TocoloStream *stream);
void tocolo_v2_stream_close(TocoloStream *stream);

void tocolo_v2_free(char *response);
/* Close exactly once, after all counts on this handle have completed. */
void tocolo_v2_close(TocoloCounter *counter);
#ifdef __cplusplus
}
#endif
#endif
