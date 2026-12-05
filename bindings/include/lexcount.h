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
void lexcount_v1_free(char *response);
/* Close exactly once, after all counts on this handle have completed. */
void lexcount_v1_close(LexcountCounter *counter);
#ifdef __cplusplus
}
#endif
#endif
