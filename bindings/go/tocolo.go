// Package tocolo provides Go cgo bindings for the offline Tocolo C ABI (`tocolo_v2_*`).
package tocolo

/*
#cgo CFLAGS: -I.
#cgo LDFLAGS: -ltocolo
#include <stdlib.h>
#include "tocolo.h"
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unicode/utf8"
	"unsafe"
)

func takeOwned(raw *C.char) (string, error) {
	if raw == nil {
		return "", errors.New("tocolo returned NULL")
	}
	defer C.tocolo_v2_free(raw)
	return C.GoString(raw), nil
}

func extractError(raw string) error {
	var payload struct {
		Error *string `json:"error"`
	}
	if json.Unmarshal([]byte(raw), &payload) == nil && payload.Error != nil {
		return errors.New(*payload.Error)
	}
	return errors.New(raw)
}

func takeJSON(raw *C.char) (string, error) {
	out, err := takeOwned(raw)
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(out, `{"error":`) {
		return "", extractError(out)
	}
	return out, nil
}

func checkErr(raw *C.char) error {
	if raw == nil {
		return nil
	}
	msg, err := takeOwned(raw)
	if err != nil {
		return err
	}
	return extractError(msg)
}

func checkNul(s, name string) error {
	if strings.IndexByte(s, 0) >= 0 {
		return fmt.Errorf("%s must not contain NUL bytes", name)
	}
	return nil
}

func bytePtr(data []byte) *C.uint8_t {
	if len(data) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&data[0]))
}

func strPtr(s string) *C.uint8_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(s)))
}

func ensureABI() error {
	ver := uint32(C.tocolo_v2_abi_version())
	if ver != 2 {
		return fmt.Errorf("incompatible Tocolo native library ABI version %d (expected 2)", ver)
	}
	return nil
}

// ABIVersion returns the compiled C ABI major version (2).
func ABIVersion() uint32 { return uint32(C.tocolo_v2_abi_version()) }

// ModelsJSON returns the embedded model catalog as a JSON array string.
func ModelsJSON() (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	return takeJSON(C.tocolo_v2_models())
}

// ArtifactsJSON returns the pinned tokenizer artifact catalog as a JSON object string.
func ArtifactsJSON() (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	return takeJSON(C.tocolo_v2_artifacts())
}

// ModelInfoJSON resolves a model ID (exact, provider-prefixed, or dated snapshot) as JSON.
func ModelInfoJSON(id string) (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	if err := checkNul(id, "model"); err != nil {
		return "", err
	}
	cid := C.CString(id)
	defer C.free(unsafe.Pointer(cid))
	return takeJSON(C.tocolo_v2_model_info(cid))
}

// SpecialMode controls how special tokens are counted in TextTokensWithSpecial.
type SpecialMode uint8

const (
	SpecialDefault      SpecialMode = 0
	SpecialOrdinaryOnly SpecialMode = 1
	SpecialAllowAll     SpecialMode = 2
)

// ChunkBoundary controls preferred semantic split points in ChunkWith.
type ChunkBoundary uint8

const (
	BoundaryToken     ChunkBoundary = 0
	BoundaryLine      ChunkBoundary = 1
	BoundaryParagraph ChunkBoundary = 2
	BoundarySentence  ChunkBoundary = 3
)

// TokenSpan holds the half-open UTF-8 byte range [Start, End) of one token.
type TokenSpan struct {
	Start uint64
	End   uint64
}

// ChunkMeta holds byte offsets and token count for one chunk emitted by ChunkWith.
type ChunkMeta struct {
	StartByte uint64
	EndByte   uint64
	Tokens    uint64
}

// StreamCounters holds O(1) non-flushing streamed byte and chunk totals.
type StreamCounters struct {
	TotalBytes uint64
	ChunkCount uint64
}

// CompareJSON compares text or a structured request across multiple models and returns JSON.
func CompareJSON(optionsJSON string) (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	return takeJSON(C.tocolo_v2_compare(copt))
}

// CompareTextJSON compares a raw UTF-8 string across multiple models without JSON-escaping text.
// optionsJSON must omit `text` and `request`.
func CompareTextJSON(text, optionsJSON string) (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.tocolo_v2_compare_text(strPtr(text), C.size_t(len(text)), copt))
	runtime.KeepAlive(text)
	return out, err
}

// Keep the lock, native pointer and finalizer on one GC-managed object.
// Copying a public wrapper must not create a second owner or detach its
// native pointer from the finalizer guarding the object's lifetime.
type nativeHandle[T comparable] struct {
	mu      sync.RWMutex
	handle  T
	release func(T)
}

func newHandle[T comparable](ptr T, release func(T)) *nativeHandle[T] {
	h := &nativeHandle[T]{handle: ptr, release: release}
	runtime.SetFinalizer(h, (*nativeHandle[T]).close)
	return h
}

func (h *nativeHandle[T]) acquire() bool {
	if h == nil {
		return false // Zero-valued wrapper.
	}
	h.mu.RLock()
	var zero T
	if h.handle == zero {
		h.mu.RUnlock()
		return false
	}
	return true
}

func (h *nativeHandle[T]) close() {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	var zero T
	if h.handle != zero {
		runtime.SetFinalizer(h, nil)
		h.release(h.handle)
		h.handle = zero
	}
}

// Counter wraps an opaque native TocoloCounter. Copies share lifetime and close state.
type Counter struct {
	*nativeHandle[*C.TocoloCounter]
}

func newCounter(raw *C.TocoloCounter) *Counter {
	return &Counter{newHandle(raw, func(h *C.TocoloCounter) { C.tocolo_v2_close(h) })}
}

// Open opens a model counter. Pass cache == "" for no on-disk tokenizer cache.
func Open(model, cache string, exactText bool) (*Counter, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if err := checkNul(model, "model"); err != nil {
		return nil, err
	}
	if err := checkNul(cache, "cache"); err != nil {
		return nil, err
	}
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var ccache *C.char
	if cache != "" {
		ccache = C.CString(cache)
		defer C.free(unsafe.Pointer(ccache))
	}
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	var raw *C.TocoloCounter
	if err := checkErr(C.tocolo_v2_open(cmodel, ccache, exact, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null counter")
	}
	return newCounter(raw), nil
}

// OpenArtifact opens a catalog model using in-memory artifact bytes verified against its pinned SHA-256.
func OpenArtifact(model string, data []byte, exactText bool) (*Counter, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if err := checkNul(model, "model"); err != nil {
		return nil, err
	}
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	var raw *C.TocoloCounter
	err := checkErr(C.tocolo_v2_open_artifact(cmodel, bytePtr(data), C.size_t(len(data)), exact, &raw))
	runtime.KeepAlive(data)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null counter")
	}
	return newCounter(raw), nil
}

// OpenTokenizerBytes loads a custom local tokenizer ("hf_json", "tiktoken", "tekken", "sentencepiece") from raw bytes.
// Pass pattern == "" except when format is "tiktoken".
func OpenTokenizerBytes(name, format, pattern string, data []byte) (*Counter, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if err := checkNul(name, "name"); err != nil {
		return nil, err
	}
	if err := checkNul(format, "format"); err != nil {
		return nil, err
	}
	if err := checkNul(pattern, "pattern"); err != nil {
		return nil, err
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	cfmt := C.CString(format)
	defer C.free(unsafe.Pointer(cfmt))
	var cpat *C.char
	if pattern != "" {
		cpat = C.CString(pattern)
		defer C.free(unsafe.Pointer(cpat))
	}
	var raw *C.TocoloCounter
	err := checkErr(C.tocolo_v2_open_tokenizer_bytes(cname, cfmt, cpat, bytePtr(data), C.size_t(len(data)), &raw))
	runtime.KeepAlive(data)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null counter")
	}
	return newCounter(raw), nil
}

// OpenTokenizerFile loads a custom local tokenizer from a filesystem path.
// Pass pattern == "" except when format is "tiktoken".
func OpenTokenizerFile(name, format, pattern, path string) (*Counter, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if err := checkNul(name, "name"); err != nil {
		return nil, err
	}
	if err := checkNul(format, "format"); err != nil {
		return nil, err
	}
	if err := checkNul(pattern, "pattern"); err != nil {
		return nil, err
	}
	if err := checkNul(path, "path"); err != nil {
		return nil, err
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	cfmt := C.CString(format)
	defer C.free(unsafe.Pointer(cfmt))
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var cpat *C.char
	if pattern != "" {
		cpat = C.CString(pattern)
		defer C.free(unsafe.Pointer(cpat))
	}
	var raw *C.TocoloCounter
	if err := checkErr(C.tocolo_v2_open_tokenizer_file(cname, cfmt, cpat, cpath, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null counter")
	}
	return newCounter(raw), nil
}

// Close releases the native handle. Safe to call concurrently, multiple times, and on nil.
func (c *Counter) Close() {
	if c != nil {
		c.nativeHandle.close()
	}
}

func (c *Counter) acquire() bool {
	return c != nil && c.nativeHandle.acquire()
}

// InfoJSON returns `{"model": ..., "quality": ..., "unit": ..., "method": ...}`.
func (c *Counter) InfoJSON() (string, error) {
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_counter_info(c.handle))
	runtime.KeepAlive(c)
	return out, err
}

// TextTokens counts raw UTF-8 text tokens with zero JSON overhead.
func (c *Counter) TextTokens(text string) (uint64, error) {
	if !c.acquire() {
		return 0, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var out C.uint64_t
	err := checkErr(C.tocolo_v2_text_tokens(c.handle, strPtr(text), C.size_t(len(text)), &out))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// TextJSON returns JSON `{"tokens":..., "quality":..., "unit":..., "method":...}` for raw UTF-8 text.
func (c *Counter) TextJSON(text string) (string, error) {
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_text(c.handle, strPtr(text), C.size_t(len(text))))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	return out, err
}

// RecountJSON reuses work across edits. An empty string clears the bounded document cache.
func (c *Counter) RecountJSON(text string) (string, error) {
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_recount(c.handle, strPtr(text), C.size_t(len(text))))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	return out, err
}

// RerankPairJSON counts a formatted query and one document before truncation or padding.
func (c *Counter) RerankPairJSON(query, document string) (string, error) {
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_rerank_pair(c.handle, strPtr(query), C.size_t(len(query)),
		strPtr(document), C.size_t(len(document))))
	runtime.KeepAlive(query)
	runtime.KeepAlive(document)
	runtime.KeepAlive(c)
	return out, err
}

// EstimateSampledJSON runs stratified sampling directly on a UTF-8 string without JSON-encoding the text.
// Pass optionsJSON == "" for default SampleOptions.
func (c *Counter) EstimateSampledJSON(text, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	var copt *C.char
	if optionsJSON != "" {
		copt = C.CString(optionsJSON)
		defer C.free(unsafe.Pointer(copt))
	}
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_estimate_sampled(c.handle, strPtr(text), C.size_t(len(text)), copt))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	return out, err
}

// CheckContextSampledJSON runs sampled context-window checking directly on a UTF-8 string without JSON-encoding the text.
// Pass optionsJSON == "" for default limits and SampleOptions.
func (c *Counter) CheckContextSampledJSON(text string, reservedOutput uint64, provisional bool, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	var copt *C.char
	if optionsJSON != "" {
		copt = C.CString(optionsJSON)
		defer C.free(unsafe.Pointer(copt))
	}
	var prov C.uint8_t
	if provisional {
		prov = 1
	}
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_check_context_sampled(
		c.handle, strPtr(text), C.size_t(len(text)), C.uint64_t(reservedOutput), prov, copt,
	))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	return out, err
}

// TextBatch counts a slice of UTF-8 strings in a single native FFI call.
func (c *Counter) TextBatch(texts []string) ([]uint64, error) {
	if len(texts) == 0 {
		if !c.acquire() {
			return nil, errors.New("closed counter")
		}
		c.mu.RUnlock()
		return []uint64{}, nil
	}
	const maxInt = int(^uint(0) >> 1)
	total := 0
	for _, s := range texts {
		if len(s) > maxInt-total {
			return nil, errors.New("batch input exceeds maximum buffer size")
		}
		total += len(s)
	}
	buf := make([]byte, 0, total)
	ends := make([]C.size_t, len(texts))
	for i, s := range texts {
		buf = append(buf, s...)
		ends[i] = C.size_t(len(buf))
	}
	res := make([]uint64, len(texts))
	if !c.acquire() {
		return nil, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	err := checkErr(C.tocolo_v2_text_batch(
		c.handle, bytePtr(buf), C.size_t(len(buf)), &ends[0], C.size_t(len(ends)), (*C.uint64_t)(unsafe.Pointer(&res[0])),
	))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(ends)
	runtime.KeepAlive(res)
	runtime.KeepAlive(c)
	if err != nil {
		return nil, err
	}
	return res, nil
}

// CountJSON dispatches any structured `tocolo_v2_count` JSON request
// (`count_request`, `profile_request`, `trim_request`, `token_spans`, `fits`, `chunk_with`, `cost`, etc.).
func (c *Counter) CountJSON(requestJSON string) (string, error) {
	if err := checkNul(requestJSON, "requestJSON"); err != nil {
		return "", err
	}
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	creq := C.CString(requestJSON)
	defer C.free(unsafe.Pointer(creq))
	out, err := takeJSON(C.tocolo_v2_count(c.handle, creq))
	runtime.KeepAlive(c)
	return out, err
}

// MediaJSON counts raw encoded media bytes (image, wav, audio, pdf) using a JSON options object.
func (c *Counter) MediaJSON(data []byte, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.tocolo_v2_media(c.handle, bytePtr(data), C.size_t(len(data)), copt))
	runtime.KeepAlive(data)
	runtime.KeepAlive(c)
	return out, err
}

// Fits checks whether valid UTF-8 text fits within budget tokens without JSON overhead.
func (c *Counter) Fits(text string, budget uint64) (bool, error) {
	if !utf8.ValidString(text) {
		return false, errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return false, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var out C.uint8_t
	err := checkErr(C.tocolo_v2_fits(c.handle, strPtr(text), C.size_t(len(text)), C.uint64_t(budget), &out))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if err != nil {
		return false, err
	}
	return out != 0, nil
}

// Truncate returns a UTF-8 prefix of text that fits the token budget without copying the string.
// The result can be shorter than the longest fitting prefix.
func (c *Counter) Truncate(text string, budget uint64) (string, error) {
	if !utf8.ValidString(text) {
		return "", errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return "", errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var byteLen C.size_t
	err := checkErr(C.tocolo_v2_truncate_byte_len(c.handle, strPtr(text), C.size_t(len(text)), C.uint64_t(budget), &byteLen))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if err != nil {
		return "", err
	}
	return text[:int(byteLen)], nil
}

// TextTokensWithSpecial counts tokens with explicit special-token handling without JSON overhead.
func (c *Counter) TextTokensWithSpecial(text string, mode SpecialMode) (uint64, error) {
	if !utf8.ValidString(text) {
		return 0, errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return 0, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var out C.uint64_t
	err := checkErr(C.tocolo_v2_text_tokens_with_special(c.handle, strPtr(text), C.size_t(len(text)), C.uint8_t(mode), &out))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// TokenSpans returns exact UTF-8 byte ranges for every token without JSON serialization.
func (c *Counter) TokenSpans(text string) ([]TokenSpan, error) {
	if !utf8.ValidString(text) {
		return nil, errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return nil, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var raw *C.uint64_t
	var count C.size_t
	err := checkErr(C.tocolo_v2_token_spans(c.handle, strPtr(text), C.size_t(len(text)), &raw, &count))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if raw != nil {
		defer C.tocolo_v2_free_u64_array(raw)
	}
	if err != nil {
		return nil, err
	}
	n := int(count)
	if n == 0 {
		return []TokenSpan{}, nil
	}
	flat := unsafe.Slice((*uint64)(unsafe.Pointer(raw)), n*2)
	out := make([]TokenSpan, n)
	for i := 0; i < n; i++ {
		out[i] = TokenSpan{Start: flat[i*2], End: flat[i*2+1]}
	}
	return out, nil
}

// Chunks splits text into non-overlapping slices fitting within budget tokens, sliced directly off text.
func (c *Counter) Chunks(text string, budget uint64) ([]string, error) {
	if !utf8.ValidString(text) {
		return nil, errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return nil, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var raw *C.uint64_t
	var count C.size_t
	err := checkErr(C.tocolo_v2_chunks_ends(c.handle, strPtr(text), C.size_t(len(text)), C.uint64_t(budget), &raw, &count))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if raw != nil {
		defer C.tocolo_v2_free_u64_array(raw)
	}
	if err != nil {
		return nil, err
	}
	n := int(count)
	if n == 0 {
		return []string{}, nil
	}
	ends := unsafe.Slice((*uint64)(unsafe.Pointer(raw)), n)
	out := make([]string, n)
	prev := 0
	for i, e := range ends {
		end := int(e)
		out[i] = text[prev:end]
		prev = end
	}
	return out, nil
}

// ChunkWith splits text into budgeted chunks with optional token overlap and boundary preference.
func (c *Counter) ChunkWith(text string, maxTokens, overlapTokens uint64, boundary ChunkBoundary) ([]ChunkMeta, error) {
	if !utf8.ValidString(text) {
		return nil, errors.New("text must be valid UTF-8")
	}
	if !c.acquire() {
		return nil, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var raw *C.uint64_t
	var count C.size_t
	err := checkErr(C.tocolo_v2_chunk_with_meta(
		c.handle, strPtr(text), C.size_t(len(text)), C.uint64_t(maxTokens), C.uint64_t(overlapTokens), C.uint8_t(boundary), &raw, &count,
	))
	runtime.KeepAlive(text)
	runtime.KeepAlive(c)
	if raw != nil {
		defer C.tocolo_v2_free_u64_array(raw)
	}
	if err != nil {
		return nil, err
	}
	n := int(count)
	if n == 0 {
		return []ChunkMeta{}, nil
	}
	flat := unsafe.Slice((*uint64)(unsafe.Pointer(raw)), n*3)
	out := make([]ChunkMeta, n)
	for i := 0; i < n; i++ {
		out[i] = ChunkMeta{
			StartByte: flat[i*3],
			EndByte:   flat[i*3+1],
			Tokens:    flat[i*3+2],
		}
	}
	return out, nil
}

// StreamCounter wraps an incremental TocoloStream. Copies share one stream and close state.
// The native stream serializes updates. Submit deltas in the intended order.
type StreamCounter struct {
	*nativeHandle[*C.TocoloStream]
}

func newStreamCounter(raw *C.TocoloStream) *StreamCounter {
	return &StreamCounter{newHandle(raw, func(h *C.TocoloStream) { C.tocolo_v2_stream_close(h) })}
}

// Stream opens a new incremental streaming token counter.
func (c *Counter) Stream() (*StreamCounter, error) {
	if !c.acquire() {
		return nil, errors.New("closed counter")
	}
	defer c.mu.RUnlock()
	var raw *C.TocoloStream
	err := checkErr(C.tocolo_v2_stream_new(c.handle, &raw))
	runtime.KeepAlive(c)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null stream")
	}
	return newStreamCounter(raw), nil
}

// Push feeds the next UTF-8 output delta and returns cumulative output tokens.
func (s *StreamCounter) Push(delta string) (uint64, error) {
	if !s.acquire() {
		return 0, errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var out C.uint64_t
	err := checkErr(C.tocolo_v2_stream_push(s.handle, strPtr(delta), C.size_t(len(delta)), &out))
	runtime.KeepAlive(delta)
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// PushBytes feeds raw bytes (including split multi-byte UTF-8 sequences) and returns cumulative output tokens.
func (s *StreamCounter) PushBytes(chunk []byte) (uint64, error) {
	if !s.acquire() {
		return 0, errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var out C.uint64_t
	err := checkErr(C.tocolo_v2_stream_push_bytes(s.handle, bytePtr(chunk), C.size_t(len(chunk)), &out))
	runtime.KeepAlive(chunk)
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Feed lazily buffers the next UTF-8 output delta without recounting an un-flushed tail.
func (s *StreamCounter) Feed(delta string) error {
	if !s.acquire() {
		return errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	err := checkErr(C.tocolo_v2_stream_feed(s.handle, strPtr(delta), C.size_t(len(delta))))
	runtime.KeepAlive(delta)
	runtime.KeepAlive(s)
	return err
}

// FeedBytes lazily buffers raw bytes (including split multi-byte UTF-8 sequences) without recounting an un-flushed tail.
func (s *StreamCounter) FeedBytes(chunk []byte) error {
	if !s.acquire() {
		return errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	err := checkErr(C.tocolo_v2_stream_feed_bytes(s.handle, bytePtr(chunk), C.size_t(len(chunk))))
	runtime.KeepAlive(chunk)
	runtime.KeepAlive(s)
	return err
}

// Reset clears accumulated streaming state so the handle can be reused.
func (s *StreamCounter) Reset() error {
	if !s.acquire() {
		return errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	err := checkErr(C.tocolo_v2_stream_reset(s.handle))
	runtime.KeepAlive(s)
	return err
}

// Tokens returns the current cumulative streamed output token count.
func (s *StreamCounter) Tokens() (uint64, error) {
	if !s.acquire() {
		return 0, errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var out C.uint64_t
	err := checkErr(C.tocolo_v2_stream_tokens(s.handle, &out))
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Counters reads streamed total bytes and chunk count in O(1) without flushing pending tail bytes.
func (s *StreamCounter) Counters() (StreamCounters, error) {
	if !s.acquire() {
		return StreamCounters{}, errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var tb, cc C.uint64_t
	err := checkErr(C.tocolo_v2_stream_counters(s.handle, &tb, &cc))
	runtime.KeepAlive(s)
	if err != nil {
		return StreamCounters{}, err
	}
	return StreamCounters{TotalBytes: uint64(tb), ChunkCount: uint64(cc)}, nil
}

// StatsJSON returns JSON streaming stats (`tokens`, `quality`, `unit`, `method`, `total_bytes`, `chunk_count`).
func (s *StreamCounter) StatsJSON() (string, error) {
	if !s.acquire() {
		return "", errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_stream_stats(s.handle))
	runtime.KeepAlive(s)
	return out, err
}

// CostJSON estimates accrued output cost as JSON. Pass pricesJSON == "" to use the bundled price sheet.
func (s *StreamCounter) CostJSON(pricesJSON string) (string, error) {
	if err := checkNul(pricesJSON, "pricesJSON"); err != nil {
		return "", err
	}
	if !s.acquire() {
		return "", errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var cprices *C.char
	if pricesJSON != "" {
		cprices = C.CString(pricesJSON)
		defer C.free(unsafe.Pointer(cprices))
	}
	out, err := takeJSON(C.tocolo_v2_stream_cost(s.handle, cprices))
	runtime.KeepAlive(s)
	return out, err
}

// CostWithInputJSON estimates combined input+streamed-output cost as JSON.
// Pass pricesJSON == "" to use the bundled price sheet.
func (s *StreamCounter) CostWithInputJSON(inputTokens uint64, pricesJSON string) (string, error) {
	if err := checkNul(pricesJSON, "pricesJSON"); err != nil {
		return "", err
	}
	if !s.acquire() {
		return "", errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	var cprices *C.char
	if pricesJSON != "" {
		cprices = C.CString(pricesJSON)
		defer C.free(unsafe.Pointer(cprices))
	}
	out, err := takeJSON(C.tocolo_v2_stream_cost_with_input(s.handle, C.uint64_t(inputTokens), cprices))
	runtime.KeepAlive(s)
	return out, err
}

// FinishJSON returns the final streaming Count JSON.
func (s *StreamCounter) FinishJSON() (string, error) {
	if !s.acquire() {
		return "", errors.New("closed stream")
	}
	defer s.mu.RUnlock()
	out, err := takeJSON(C.tocolo_v2_stream_finish(s.handle))
	runtime.KeepAlive(s)
	return out, err
}

// Close releases the native stream handle. Safe to call concurrently, multiple times, and on nil.
func (s *StreamCounter) Close() {
	if s != nil {
		s.nativeHandle.close()
	}
}

func (s *StreamCounter) acquire() bool {
	return s != nil && s.nativeHandle.acquire()
}

// CounterPool shares verified tokenizer engines across models loaded from a cache directory.
// Copies share the pool and close state.
type CounterPool struct{ *nativeHandle[*C.TocoloPool] }

// NewPool creates a new CounterPool backed by cache.
func NewPool(cache string) (*CounterPool, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if err := checkNul(cache, "cache"); err != nil {
		return nil, err
	}
	ccache := C.CString(cache)
	defer C.free(unsafe.Pointer(ccache))
	var raw *C.TocoloPool
	if err := checkErr(C.tocolo_v2_pool_new(ccache, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null pool")
	}
	return &CounterPool{newHandle(raw, func(h *C.TocoloPool) { C.tocolo_v2_pool_close(h) })}, nil
}

// Open opens a counter backed by the pool's shared tokenizer cache.
func (p *CounterPool) Open(model string, exactText bool) (*Counter, error) {
	if err := checkNul(model, "model"); err != nil {
		return nil, err
	}
	if !p.acquire() {
		return nil, errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	var raw *C.TocoloCounter
	err := checkErr(C.tocolo_v2_pool_open(p.handle, cmodel, exact, &raw))
	runtime.KeepAlive(p)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("tocolo returned null counter")
	}
	return newCounter(raw), nil
}

// Len returns the number of cached tokenizer entries currently loaded in the pool.
func (p *CounterPool) Len() (int, error) {
	if !p.acquire() {
		return 0, errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	var out C.size_t
	err := checkErr(C.tocolo_v2_pool_len(p.handle, &out))
	runtime.KeepAlive(p)
	if err != nil {
		return 0, err
	}
	return int(out), nil
}

// PreloadJSON preloads a JSON array of model IDs into the pool.
func (p *CounterPool) PreloadJSON(modelsJSON string, exactText bool) error {
	if err := checkNul(modelsJSON, "modelsJSON"); err != nil {
		return err
	}
	if !p.acquire() {
		return errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	cmodels := C.CString(modelsJSON)
	defer C.free(unsafe.Pointer(cmodels))
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	err := checkErr(C.tocolo_v2_pool_preload(p.handle, cmodels, exact))
	runtime.KeepAlive(p)
	return err
}

// Evict removes a model's cached tokenizer from the pool and reports whether an entry was removed.
func (p *CounterPool) Evict(model string) (bool, error) {
	if err := checkNul(model, "model"); err != nil {
		return false, err
	}
	if !p.acquire() {
		return false, errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var evicted C.uint8_t
	err := checkErr(C.tocolo_v2_pool_evict(p.handle, cmodel, &evicted))
	runtime.KeepAlive(p)
	if err != nil {
		return false, err
	}
	return evicted != 0, nil
}

// Clear removes all cached tokenizer entries from the pool.
func (p *CounterPool) Clear() error {
	if !p.acquire() {
		return errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	err := checkErr(C.tocolo_v2_pool_clear(p.handle))
	runtime.KeepAlive(p)
	return err
}

// CompareJSON compares text or a structured request across multiple models reusing pooled tokenizers.
func (p *CounterPool) CompareJSON(optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	if !p.acquire() {
		return "", errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.tocolo_v2_pool_compare(p.handle, copt))
	runtime.KeepAlive(p)
	return out, err
}

// CompareTextJSON compares a raw UTF-8 string across multiple models reusing pooled tokenizers without JSON-escaping text.
// optionsJSON must omit `text`, `request`, and `cache`.
func (p *CounterPool) CompareTextJSON(text, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	if !p.acquire() {
		return "", errors.New("closed pool")
	}
	defer p.mu.RUnlock()
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.tocolo_v2_pool_compare_text(p.handle, strPtr(text), C.size_t(len(text)), copt))
	runtime.KeepAlive(text)
	runtime.KeepAlive(p)
	return out, err
}

// Close releases the native pool handle. Safe to call concurrently, multiple times, and on nil.
func (p *CounterPool) Close() {
	if p != nil {
		p.nativeHandle.close()
	}
}

func (p *CounterPool) acquire() bool {
	return p != nil && p.nativeHandle.acquire()
}
