// Package light estimates raw UTF-8 token counts using the Tocolo Light C ABI.
package light

/*
#cgo LDFLAGS: -ltocolo_light
#include "tocolo_light.h"
*/
import "C"
import (
	"errors"
	"runtime"
	"unsafe"
)

// Mode controls the number of UTF-8 bytes scored. Full is still approximate.
type Mode int32

const (
	Balanced Mode = C.TOCOLO_LIGHT_BALANCED
	Fast     Mode = C.TOCOLO_LIGHT_FAST
	Full     Mode = C.TOCOLO_LIGHT_FULL
	Tiny     Mode = C.TOCOLO_LIGHT_TINY
	Method        = "tocolo-light-v1"
)

// Estimate excludes request framing and media.
type Estimate struct {
	Tokens       uint64
	SampledBytes int
	TotalBytes   int
	Family       string
	Mode         Mode
	Quality      string
	Method       string
}

// Sampled reports whether any payload bytes were skipped.
func (e Estimate) Sampled() bool { return e.SampledBytes < e.TotalBytes }

// Estimator is safe for concurrent use. Its zero value uses o200k and Balanced.
type Estimator struct {
	id   C.int32_t
	mode Mode
}

func pointer(s string) *C.uint8_t {
	return (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(s)))
}

// New resolves a model or canonical family once.
func New(model string, mode Mode) (Estimator, error) {
	if mode < Balanced || mode > Tiny {
		return Estimator{}, errors.New("tocolo-light: invalid mode")
	}
	id := C.tocolo_light_v1_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return Estimator{}, errors.New("tocolo-light: invalid model or family")
	}
	return Estimator{id, mode}, nil
}

// Family returns the resolved canonical name.
func (e Estimator) Family() string {
	return C.GoString(C.tocolo_light_v1_family_name(e.id))
}

func (e Estimator) count(text string) (C.tocolo_light_result, error) {
	// Go strings can contain arbitrary bytes. Validate even outside the sample.
	var result C.tocolo_light_result
	status := C.tocolo_light_v1_estimate(e.id, C.int32_t(e.mode), pointer(text),
		C.size_t(len(text)), &result)
	runtime.KeepAlive(text)
	if status < 0 {
		return result, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return result, nil
}

// Tokens estimates the token count, returning an error on malformed UTF-8.
func (e Estimator) Tokens(text string) (uint64, error) {
	result, err := e.count(text)
	return uint64(result.tokens), err
}

// Estimate also reports how much text was scored.
func (e Estimator) Estimate(text string) (Estimate, error) {
	result, err := e.count(text)
	if err != nil {
		return Estimate{}, err
	}
	return Estimate{
		Tokens: uint64(result.tokens), SampledBytes: int(result.sampled_bytes),
		TotalBytes: len(text), Family: e.Family(), Mode: e.mode,
		Quality: "estimate", Method: Method,
	}, nil
}

// V3Mode selects the scoring policy for the unified all-26 v3 estimator.
type V3Mode int32

const (
	V3Balanced  V3Mode = C.TOCOLO_LIGHT_BALANCED
	V3Fast      V3Mode = C.TOCOLO_LIGHT_FAST
	V3Full      V3Mode = C.TOCOLO_LIGHT_FULL
	V3Tiny      V3Mode = C.TOCOLO_LIGHT_TINY
	V3Selective V3Mode = C.TOCOLO_LIGHT_SELECTIVE
	V3Method           = "tocolo-light-v3"
)

// V3Estimate reports a unified v3 token count and sampling metadata.
type V3Estimate struct {
	Tokens       uint64
	SampledBytes int
	TotalBytes   int
	Family       string
	Mode         V3Mode
	Quality      string
	Method       string
}

// Sampled reports whether any payload bytes were skipped.
func (e V3Estimate) Sampled() bool { return e.SampledBytes < e.TotalBytes }

// V3Estimator is safe for concurrent use across all 26 families.
// Its zero value uses o200k and V3Balanced; NewV3 recommends V3Selective.
type V3Estimator struct {
	id   C.int32_t
	mode V3Mode
}

// NewV3 resolves a model or canonical family once for the unified v3 engine.
func NewV3(model string, mode V3Mode) (V3Estimator, error) {
	if mode < V3Balanced || mode > V3Selective {
		return V3Estimator{}, errors.New("tocolo-light: invalid v3 mode")
	}
	id := C.tocolo_light_v1_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return V3Estimator{}, errors.New("tocolo-light: invalid model or family")
	}
	return V3Estimator{id, mode}, nil
}

// Family returns the resolved canonical family name.
func (e V3Estimator) Family() string {
	return C.GoString(C.tocolo_light_v1_family_name(e.id))
}

func (e V3Estimator) count(text string) (C.tocolo_light_result, error) {
	var result C.tocolo_light_result
	status := C.tocolo_light_v3_estimate(e.id, C.int32_t(e.mode), pointer(text),
		C.size_t(len(text)), &result)
	runtime.KeepAlive(text)
	if status < 0 {
		return result, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return result, nil
}

// Tokens estimates the v3 token count, returning an error on malformed UTF-8.
func (e V3Estimator) Tokens(text string) (uint64, error) {
	result, err := e.count(text)
	return uint64(result.tokens), err
}

// Estimate returns the v3 token estimate and sampling metadata.
func (e V3Estimator) Estimate(text string) (V3Estimate, error) {
	result, err := e.count(text)
	if err != nil {
		return V3Estimate{}, err
	}
	return V3Estimate{
		Tokens: uint64(result.tokens), SampledBytes: int(result.sampled_bytes),
		TotalBytes: len(text), Family: e.Family(), Mode: e.mode,
		Quality: "estimate", Method: V3Method,
	}, nil
}

// Fits reports whether text fits within maxTokens.
func (e V3Estimator) Fits(text string, maxTokens uint64) (bool, error) {
	n, err := e.Tokens(text)
	return n <= maxTokens, err
}

// PrefixWithinTokens returns the UTF-8 byte length of the longest v3 Full prefix
// fitting within maxTokens in a single O(result) pass.
func (e V3Estimator) PrefixWithinTokens(text string, maxTokens uint64) (int, error) {
	var cut C.uint64_t
	status := C.tocolo_light_v3_prefix_within_tokens(e.id, pointer(text),
		C.size_t(len(text)), C.uint64_t(maxTokens), &cut)
	runtime.KeepAlive(text)
	if status < 0 {
		return 0, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return int(cut), nil
}

// Truncate returns the longest valid UTF-8 prefix fitting within maxTokens.
func (e V3Estimator) Truncate(text string, maxTokens uint64) (string, error) {
	cut, err := e.PrefixWithinTokens(text, maxTokens)
	if err != nil {
		return "", err
	}
	return text[:cut], nil
}
