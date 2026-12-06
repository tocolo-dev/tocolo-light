#ifndef LEXCOUNT_H
#define LEXCOUNT_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct LexcountCounter LexcountCounter;
/* UTF-8 NUL-terminated strings. cache may be NULL. Returns NULL on success.
   On failure *out is NULL and the caller owns the JSON error string. */
char *lexcount_v1_open(const char *model, const char *cache, uint8_t exact_text, LexcountCounter **out);
/* Request and response schemas are documented in docs/architecture.md.
   Returned JSON belongs to the caller. Concurrent counts on a live handle are allowed. */
char *lexcount_v1_count(const LexcountCounter *counter, const char *request);
/* utf8 is a borrowed buffer of len bytes, valid until this call returns. */
char *lexcount_v1_text(const LexcountCounter *counter, const uint8_t *utf8, size_t len);
/* Borrowed buffers are valid for the duration of the call. On success these
   return NULL and write counts directly. Errors are owned v1_free JSON strings.
   ends has n cumulative byte offsets ending at len, out has room for n uint64s.
   Empty buffers may be NULL. On error the output array is untouched. */
char *lexcount_v2_text_tokens(const LexcountCounter *, const uint8_t *, size_t len, uint64_t *out);
char *lexcount_v2_text_batch(const LexcountCounter *, const uint8_t *, size_t len, const size_t *ends, size_t n, uint64_t *out);
/* options selects image (detail), wav (direction), or pdf; returns owned JSON. */
char *lexcount_v2_media(const LexcountCounter *, const uint8_t *, size_t len, const char *options);
/* Pools share verified tokenizers. Close the pool after pending opens finish.
   Each opened counter lives independently and is closed using v1_close. */
typedef struct LexcountPool LexcountPool;
char *lexcount_v2_pool_new(const char *cache, LexcountPool **out);
char *lexcount_v2_pool_open(const LexcountPool *, const char *model, uint8_t exact, LexcountCounter **out);
void lexcount_v2_pool_close(LexcountPool *);
/* Owned JSON responses; model_info uses the exact catalog identifier. */
char *lexcount_v2_models(void);
char *lexcount_v2_model_info(const char *id);
void lexcount_v1_free(char *response);
/* Close exactly once, after all counts on this handle have completed. */
void lexcount_v1_close(LexcountCounter *counter);
#ifdef __cplusplus
}
#endif
#endif
