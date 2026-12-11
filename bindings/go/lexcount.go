// Package lexcount provides Go cgo bindings for the offline Lexcount C ABI (`lexcount_v2_*`).
package lexcount

/*
#cgo CFLAGS: -I.
#cgo LDFLAGS: -llexcount
#include <stdlib.h>
#include "lexcount.h"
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
		return "", errors.New("lexcount returned NULL")
	}
	defer C.lexcount_v2_free(raw)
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

func ensureABI() error {
	ver := uint32(C.lexcount_v2_abi_version())
	if ver != 2 {
		return fmt.Errorf("incompatible Lexcount native library ABI version %d (expected 2)", ver)
	}
	return nil
}

// ABIVersion returns the compiled C ABI major version (2).
func ABIVersion() uint32 { return uint32(C.lexcount_v2_abi_version()) }

// ModelsJSON returns the embedded model catalog as a JSON array string.
func ModelsJSON() (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	return takeJSON(C.lexcount_v2_models())
}

// ArtifactsJSON returns the pinned tokenizer artifact catalog as a JSON object string.
func ArtifactsJSON() (string, error) {
	if err := ensureABI(); err != nil {
		return "", err
	}
	return takeJSON(C.lexcount_v2_artifacts())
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
	return takeJSON(C.lexcount_v2_model_info(cid))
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
	return takeJSON(C.lexcount_v2_compare(copt))
}

// Counter wraps an opaque native `LexcountCounter` handle.
type Counter struct {
	mu     sync.RWMutex
	handle *C.LexcountCounter
}

func newCounter(raw *C.LexcountCounter) *Counter {
	c := &Counter{handle: raw}
	runtime.SetFinalizer(c, (*Counter).Close)
	return c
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
	var raw *C.LexcountCounter
	if err := checkErr(C.lexcount_v2_open(cmodel, ccache, exact, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null counter")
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
	var raw *C.LexcountCounter
	err := checkErr(C.lexcount_v2_open_artifact(cmodel, bytePtr(data), C.size_t(len(data)), exact, &raw))
	runtime.KeepAlive(data)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null counter")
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
	var raw *C.LexcountCounter
	err := checkErr(C.lexcount_v2_open_tokenizer_bytes(cname, cfmt, cpat, bytePtr(data), C.size_t(len(data)), &raw))
	runtime.KeepAlive(data)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null counter")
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
	var raw *C.LexcountCounter
	if err := checkErr(C.lexcount_v2_open_tokenizer_file(cname, cfmt, cpat, cpath, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null counter")
	}
	return newCounter(raw), nil
}

// Close releases the native handle. Safe to call concurrently and multiple times.
func (c *Counter) Close() {
	c.mu.Lock()
	h := c.handle
	c.handle = nil
	c.mu.Unlock()
	if h != nil {
		runtime.SetFinalizer(c, nil)
		C.lexcount_v2_close(h)
	}
}

// InfoJSON returns `{"model": ..., "quality": ..., "method": ...}`.
func (c *Counter) InfoJSON() (string, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	out, err := takeJSON(C.lexcount_v2_counter_info(c.handle))
	runtime.KeepAlive(c)
	return out, err
}

// TextTokens counts raw UTF-8 text tokens with zero JSON overhead.
func (c *Counter) TextTokens(text string) (uint64, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return 0, errors.New("closed counter")
	}
	var buf []byte
	if len(text) > 0 {
		buf = []byte(text)
	}
	var out C.uint64_t
	err := checkErr(C.lexcount_v2_text_tokens(c.handle, bytePtr(buf), C.size_t(len(buf)), &out))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(c)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// TextJSON returns JSON `{"tokens":..., "quality":..., "unit":..., "method":...}` for raw UTF-8 text.
func (c *Counter) TextJSON(text string) (string, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	var buf []byte
	if len(text) > 0 {
		buf = []byte(text)
	}
	out, err := takeJSON(C.lexcount_v2_text(c.handle, bytePtr(buf), C.size_t(len(buf))))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(c)
	return out, err
}

// EstimateSampledJSON runs stratified sampling directly on a UTF-8 string without JSON-encoding the text.
// Pass optionsJSON == "" for default SampleOptions.
func (c *Counter) EstimateSampledJSON(text, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	var buf []byte
	if len(text) > 0 {
		buf = []byte(text)
	}
	var copt *C.char
	if optionsJSON != "" {
		copt = C.CString(optionsJSON)
		defer C.free(unsafe.Pointer(copt))
	}
	out, err := takeJSON(C.lexcount_v2_estimate_sampled(c.handle, bytePtr(buf), C.size_t(len(buf)), copt))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(c)
	return out, err
}

// CheckContextSampledJSON runs sampled context-window checking directly on a UTF-8 string without JSON-encoding the text.
// Pass optionsJSON == "" for default limits and SampleOptions.
func (c *Counter) CheckContextSampledJSON(text string, reservedOutput uint64, provisional bool, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	var buf []byte
	if len(text) > 0 {
		buf = []byte(text)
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
	out, err := takeJSON(C.lexcount_v2_check_context_sampled(
		c.handle, bytePtr(buf), C.size_t(len(buf)), C.uint64_t(reservedOutput), prov, copt,
	))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(c)
	return out, err
}

// TextBatch counts a slice of UTF-8 strings in a single native FFI call.
func (c *Counter) TextBatch(texts []string) ([]uint64, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return nil, errors.New("closed counter")
	}
	if len(texts) == 0 {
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
	out := make([]C.uint64_t, len(texts))
	err := checkErr(C.lexcount_v2_text_batch(
		c.handle, bytePtr(buf), C.size_t(len(buf)), &ends[0], C.size_t(len(ends)), &out[0],
	))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(ends)
	runtime.KeepAlive(out)
	runtime.KeepAlive(c)
	if err != nil {
		return nil, err
	}
	res := make([]uint64, len(out))
	for i, v := range out {
		res[i] = uint64(v)
	}
	return res, nil
}

// CountJSON dispatches any structured `lexcount_v2_count` JSON request
// (`count_request`, `profile_request`, `trim_request`, `token_spans`, `fits`, `chunk_with`, `cost`, etc.).
func (c *Counter) CountJSON(requestJSON string) (string, error) {
	if err := checkNul(requestJSON, "requestJSON"); err != nil {
		return "", err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	creq := C.CString(requestJSON)
	defer C.free(unsafe.Pointer(creq))
	out, err := takeJSON(C.lexcount_v2_count(c.handle, creq))
	runtime.KeepAlive(c)
	return out, err
}

// MediaJSON counts raw encoded media bytes (image, wav, audio, pdf) using a JSON options object.
func (c *Counter) MediaJSON(data []byte, optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return "", errors.New("closed counter")
	}
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.lexcount_v2_media(c.handle, bytePtr(data), C.size_t(len(data)), copt))
	runtime.KeepAlive(data)
	runtime.KeepAlive(c)
	return out, err
}

// Fits checks whether valid UTF-8 text fits within budget tokens.
func (c *Counter) Fits(text string, budget uint64) (bool, error) {
	if !utf8.ValidString(text) {
		return false, errors.New("text must be valid UTF-8")
	}
	payload, err := json.Marshal(map[string]any{"op": "fits", "text": text, "budget": budget})
	if err != nil {
		return false, err
	}
	raw, err := c.CountJSON(string(payload))
	if err != nil {
		return false, err
	}
	var ok bool
	if err := json.Unmarshal([]byte(raw), &ok); err != nil {
		return false, fmt.Errorf("decode fits response: %w", err)
	}
	return ok, nil
}

// StreamCounter wraps an incremental O(N) `LexcountStream` handle.
type StreamCounter struct {
	mu     sync.Mutex
	handle *C.LexcountStream
}

func newStreamCounter(raw *C.LexcountStream) *StreamCounter {
	s := &StreamCounter{handle: raw}
	runtime.SetFinalizer(s, (*StreamCounter).Close)
	return s
}

// Stream opens a new incremental streaming token counter.
func (c *Counter) Stream() (*StreamCounter, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return nil, errors.New("closed counter")
	}
	var raw *C.LexcountStream
	err := checkErr(C.lexcount_v2_stream_new(c.handle, &raw))
	runtime.KeepAlive(c)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null stream")
	}
	return newStreamCounter(raw), nil
}

// Push feeds the next UTF-8 output delta and returns cumulative output tokens.
func (s *StreamCounter) Push(delta string) (uint64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return 0, errors.New("closed stream")
	}
	var buf []byte
	if len(delta) > 0 {
		buf = []byte(delta)
	}
	var out C.uint64_t
	err := checkErr(C.lexcount_v2_stream_push(s.handle, bytePtr(buf), C.size_t(len(buf)), &out))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// PushBytes feeds raw bytes (including split multi-byte UTF-8 sequences) and returns cumulative output tokens.
func (s *StreamCounter) PushBytes(chunk []byte) (uint64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return 0, errors.New("closed stream")
	}
	var out C.uint64_t
	err := checkErr(C.lexcount_v2_stream_push_bytes(s.handle, bytePtr(chunk), C.size_t(len(chunk)), &out))
	runtime.KeepAlive(chunk)
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Feed lazily buffers the next UTF-8 output delta without recounting an un-flushed tail.
func (s *StreamCounter) Feed(delta string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return errors.New("closed stream")
	}
	var buf []byte
	if len(delta) > 0 {
		buf = []byte(delta)
	}
	err := checkErr(C.lexcount_v2_stream_feed(s.handle, bytePtr(buf), C.size_t(len(buf))))
	runtime.KeepAlive(buf)
	runtime.KeepAlive(s)
	return err
}

// FeedBytes lazily buffers raw bytes (including split multi-byte UTF-8 sequences) without recounting an un-flushed tail.
func (s *StreamCounter) FeedBytes(chunk []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return errors.New("closed stream")
	}
	err := checkErr(C.lexcount_v2_stream_feed_bytes(s.handle, bytePtr(chunk), C.size_t(len(chunk))))
	runtime.KeepAlive(chunk)
	runtime.KeepAlive(s)
	return err
}

// Reset clears accumulated streaming state so the handle can be reused.
func (s *StreamCounter) Reset() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return errors.New("closed stream")
	}
	err := checkErr(C.lexcount_v2_stream_reset(s.handle))
	runtime.KeepAlive(s)
	return err
}

// Tokens returns the current cumulative streamed output token count.
func (s *StreamCounter) Tokens() (uint64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return 0, errors.New("closed stream")
	}
	var out C.uint64_t
	err := checkErr(C.lexcount_v2_stream_tokens(s.handle, &out))
	runtime.KeepAlive(s)
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// StatsJSON returns JSON streaming stats (`tokens`, `quality`, `method`, `total_bytes`, `chunk_count`).
func (s *StreamCounter) StatsJSON() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return "", errors.New("closed stream")
	}
	out, err := takeJSON(C.lexcount_v2_stream_stats(s.handle))
	runtime.KeepAlive(s)
	return out, err
}

// CostJSON estimates accrued output cost as JSON. Pass pricesJSON == "" to use the bundled price sheet.
func (s *StreamCounter) CostJSON(pricesJSON string) (string, error) {
	if err := checkNul(pricesJSON, "pricesJSON"); err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return "", errors.New("closed stream")
	}
	var cprices *C.char
	if pricesJSON != "" {
		cprices = C.CString(pricesJSON)
		defer C.free(unsafe.Pointer(cprices))
	}
	out, err := takeJSON(C.lexcount_v2_stream_cost(s.handle, cprices))
	runtime.KeepAlive(s)
	return out, err
}

// CostWithInputJSON estimates combined input+streamed-output cost as JSON.
// Pass pricesJSON == "" to use the bundled price sheet.
func (s *StreamCounter) CostWithInputJSON(inputTokens uint64, pricesJSON string) (string, error) {
	if err := checkNul(pricesJSON, "pricesJSON"); err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return "", errors.New("closed stream")
	}
	var cprices *C.char
	if pricesJSON != "" {
		cprices = C.CString(pricesJSON)
		defer C.free(unsafe.Pointer(cprices))
	}
	out, err := takeJSON(C.lexcount_v2_stream_cost_with_input(s.handle, C.uint64_t(inputTokens), cprices))
	runtime.KeepAlive(s)
	return out, err
}

// FinishJSON returns the final streaming Count JSON.
func (s *StreamCounter) FinishJSON() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return "", errors.New("closed stream")
	}
	out, err := takeJSON(C.lexcount_v2_stream_finish(s.handle))
	runtime.KeepAlive(s)
	return out, err
}

// Close releases the native stream handle. Safe to call concurrently and multiple times.
func (s *StreamCounter) Close() {
	s.mu.Lock()
	h := s.handle
	s.handle = nil
	s.mu.Unlock()
	if h != nil {
		runtime.SetFinalizer(s, nil)
		C.lexcount_v2_stream_close(h)
	}
}

// CounterPool shares verified tokenizer engines across models loaded from a cache directory.
type CounterPool struct {
	mu     sync.RWMutex
	handle *C.LexcountPool
}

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
	var raw *C.LexcountPool
	if err := checkErr(C.lexcount_v2_pool_new(ccache, &raw)); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null pool")
	}
	p := &CounterPool{handle: raw}
	runtime.SetFinalizer(p, (*CounterPool).Close)
	return p, nil
}

// Open opens a counter backed by the pool's shared tokenizer cache.
func (p *CounterPool) Open(model string, exactText bool) (*Counter, error) {
	if err := checkNul(model, "model"); err != nil {
		return nil, err
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return nil, errors.New("closed pool")
	}
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	var raw *C.LexcountCounter
	err := checkErr(C.lexcount_v2_pool_open(p.handle, cmodel, exact, &raw))
	runtime.KeepAlive(p)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, errors.New("lexcount returned null counter")
	}
	return newCounter(raw), nil
}

// Len returns the number of cached tokenizer entries currently loaded in the pool.
func (p *CounterPool) Len() (int, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return 0, errors.New("closed pool")
	}
	var out C.size_t
	err := checkErr(C.lexcount_v2_pool_len(p.handle, &out))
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
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return errors.New("closed pool")
	}
	cmodels := C.CString(modelsJSON)
	defer C.free(unsafe.Pointer(cmodels))
	var exact C.uint8_t
	if exactText {
		exact = 1
	}
	err := checkErr(C.lexcount_v2_pool_preload(p.handle, cmodels, exact))
	runtime.KeepAlive(p)
	return err
}

// Evict removes a model's cached tokenizer from the pool and reports whether an entry was removed.
func (p *CounterPool) Evict(model string) (bool, error) {
	if err := checkNul(model, "model"); err != nil {
		return false, err
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return false, errors.New("closed pool")
	}
	cmodel := C.CString(model)
	defer C.free(unsafe.Pointer(cmodel))
	var evicted C.uint8_t
	err := checkErr(C.lexcount_v2_pool_evict(p.handle, cmodel, &evicted))
	runtime.KeepAlive(p)
	if err != nil {
		return false, err
	}
	return evicted != 0, nil
}

// Clear removes all cached tokenizer entries from the pool.
func (p *CounterPool) Clear() error {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return errors.New("closed pool")
	}
	err := checkErr(C.lexcount_v2_pool_clear(p.handle))
	runtime.KeepAlive(p)
	return err
}

// CompareJSON compares text or a structured request across multiple models reusing pooled tokenizers.
func (p *CounterPool) CompareJSON(optionsJSON string) (string, error) {
	if err := checkNul(optionsJSON, "optionsJSON"); err != nil {
		return "", err
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.handle == nil {
		return "", errors.New("closed pool")
	}
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	out, err := takeJSON(C.lexcount_v2_pool_compare(p.handle, copt))
	runtime.KeepAlive(p)
	return out, err
}

// Close releases the native pool handle. Safe to call concurrently and multiple times.
func (p *CounterPool) Close() {
	p.mu.Lock()
	h := p.handle
	p.handle = nil
	p.mu.Unlock()
	if h != nil {
		runtime.SetFinalizer(p, nil)
		C.lexcount_v2_pool_close(h)
	}
}
