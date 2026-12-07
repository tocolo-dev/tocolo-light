// Package lexcount provides Go cgo bindings for the offline Lexcount C ABI (`lexcount_v2_*`).
package lexcount

/*
#cgo CFLAGS: -I../include
#cgo LDFLAGS: -llexcount
#include <stdlib.h>
#include "lexcount.h"
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unsafe"
)

func takeOwned(raw *C.char) (string, error) {
	if raw == nil {
		return "", errors.New("lexcount returned NULL")
	}
	defer C.lexcount_v2_free(raw)
	return C.GoString(raw), nil
}

func takeJSON(raw *C.char) (string, error) {
	out, err := takeOwned(raw)
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(out, `{"error":`) {
		return "", errors.New(out)
	}
	return out, nil
}

func checkErr(raw *C.char) error {
	if raw == nil {
		return nil
	}
	msg, _ := takeOwned(raw)
	return errors.New(msg)
}

// ABIVersion returns the compiled C ABI major version (2).
func ABIVersion() uint32 { return uint32(C.lexcount_v2_abi_version()) }

// ModelsJSON returns the embedded model catalog as a JSON array string.
func ModelsJSON() (string, error) { return takeJSON(C.lexcount_v2_models()) }

// ArtifactsJSON returns the pinned tokenizer artifact catalog as a JSON object string.
func ArtifactsJSON() (string, error) { return takeJSON(C.lexcount_v2_artifacts()) }

// ModelInfoJSON resolves a model ID (exact, provider-prefixed, or dated snapshot) as JSON.
func ModelInfoJSON(id string) (string, error) {
	cid := C.CString(id)
	defer C.free(unsafe.Pointer(cid))
	return takeJSON(C.lexcount_v2_model_info(cid))
}

// CompareJSON compares text or a structured request across multiple models and returns JSON.
func CompareJSON(optionsJSON string) (string, error) {
	copt := C.CString(optionsJSON)
	defer C.free(unsafe.Pointer(copt))
	return takeJSON(C.lexcount_v2_compare(copt))
}

// Counter wraps an opaque native `LexcountCounter` handle.
type Counter struct {
	handle *C.LexcountCounter
}

// Open opens a model counter. Pass cache == "" for no on-disk tokenizer cache.
func Open(model, cache string, exactText bool) (*Counter, error) {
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
	return &Counter{handle: raw}, nil
}

// Close releases the native handle. Safe to call multiple times.
func (c *Counter) Close() {
	if c.handle != nil {
		C.lexcount_v2_close(c.handle)
		c.handle = nil
	}
}

func (c *Counter) live() (*C.LexcountCounter, error) {
	if c.handle == nil {
		return nil, errors.New("closed counter")
	}
	return c.handle, nil
}

// InfoJSON returns `{"model": ..., "quality": ..., "method": ...}`.
func (c *Counter) InfoJSON() (string, error) {
	h, err := c.live()
	if err != nil {
		return "", err
	}
	return takeJSON(C.lexcount_v2_counter_info(h))
}

// TextTokens counts raw UTF-8 text tokens with zero JSON overhead.
func (c *Counter) TextTokens(text string) (uint64, error) {
	h, err := c.live()
	if err != nil {
		return 0, err
	}
	var ptr *C.uint8_t
	var buf []byte
	if len(text) > 0 {
		buf = []byte(text)
		ptr = (*C.uint8_t)(unsafe.Pointer(&buf[0]))
	}
	var out C.uint64_t
	if err := checkErr(C.lexcount_v2_text_tokens(h, ptr, C.size_t(len(buf)), &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// TextBatch counts a slice of UTF-8 strings in a single native FFI call.
func (c *Counter) TextBatch(texts []string) ([]uint64, error) {
	h, err := c.live()
	if err != nil {
		return nil, err
	}
	if len(texts) == 0 {
		return []uint64{}, nil
	}
	total := 0
	for _, s := range texts {
		total += len(s)
	}
	buf := make([]byte, 0, total)
	ends := make([]C.size_t, len(texts))
	for i, s := range texts {
		buf = append(buf, s...)
		ends[i] = C.size_t(len(buf))
	}
	out := make([]C.uint64_t, len(texts))
	var dataPtr *C.uint8_t
	if len(buf) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&buf[0]))
	}
	if err := checkErr(C.lexcount_v2_text_batch(
		h, dataPtr, C.size_t(len(buf)), &ends[0], C.size_t(len(ends)), &out[0],
	)); err != nil {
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
	h, err := c.live()
	if err != nil {
		return "", err
	}
	creq := C.CString(requestJSON)
	defer C.free(unsafe.Pointer(creq))
	return takeJSON(C.lexcount_v2_count(h, creq))
}

// Fits checks whether text fits within budget tokens.
func (c *Counter) Fits(text string, budget uint64) (bool, error) {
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
	handle *C.LexcountStream
}

// Stream opens a new incremental streaming token counter.
func (c *Counter) Stream() (*StreamCounter, error) {
	h, err := c.live()
	if err != nil {
		return nil, err
	}
	var raw *C.LexcountStream
	if err := checkErr(C.lexcount_v2_stream_new(h, &raw)); err != nil {
		return nil, err
	}
	return &StreamCounter{handle: raw}, nil
}

// Push feeds the next UTF-8 output delta and returns cumulative output tokens.
func (s *StreamCounter) Push(delta string) (uint64, error) {
	if s.handle == nil {
		return 0, errors.New("closed stream")
	}
	var ptr *C.uint8_t
	var buf []byte
	if len(delta) > 0 {
		buf = []byte(delta)
		ptr = (*C.uint8_t)(unsafe.Pointer(&buf[0]))
	}
	var out C.uint64_t
	if err := checkErr(C.lexcount_v2_stream_push(s.handle, ptr, C.size_t(len(buf)), &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Close releases the native stream handle.
func (s *StreamCounter) Close() {
	if s.handle != nil {
		C.lexcount_v2_stream_close(s.handle)
		s.handle = nil
	}
}
