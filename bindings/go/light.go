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

// NewV3 resolves a model, shorthand, "universal", or "auto" once for the unified v3 engine.
func NewV3(model string, mode V3Mode) (V3Estimator, error) {
	if mode < V3Balanced || mode > V3Selective {
		return V3Estimator{}, errors.New("tocolo-light: invalid v3 mode")
	}
	id := C.tocolo_light_v3_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return V3Estimator{}, errors.New("tocolo-light: invalid model or family")
	}
	return V3Estimator{id, mode}, nil
}

// NewV3Universal returns the model-agnostic Universal v3 estimator.
func NewV3Universal(mode V3Mode) (V3Estimator, error) {
	if mode < V3Balanced || mode > V3Selective {
		return V3Estimator{}, errors.New("tocolo-light: invalid v3 mode")
	}
	return V3Estimator{C.TOCOLO_LIGHT_UNIVERSAL, mode}, nil
}

// NewV3Loose flexibly resolves any UTF-8 model string via exact match, prefix
// heuristics, and fallback to the model-agnostic Universal profile.
func NewV3Loose(model string, mode V3Mode) (V3Estimator, error) {
	if mode < V3Balanced || mode > V3Selective {
		return V3Estimator{}, errors.New("tocolo-light: invalid v3 mode")
	}
	id := C.tocolo_light_v3_resolve_loose(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return V3Estimator{}, errors.New("tocolo-light: invalid UTF-8 model name")
	}
	return V3Estimator{id, mode}, nil
}

// Family returns the resolved canonical profile name ("universal" or family name).
func (e V3Estimator) Family() string {
	return C.GoString(C.tocolo_light_v3_profile_name(e.id))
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

// V3Stream is a 40-byte stack-allocated append-only streaming counter matching
// V3Full bit-for-bit. Copying a V3Stream value creates an instant checkpoint.
type V3Stream struct {
	state C.tocolo_light_v3_stream
}

// Stream starts an append-only streaming counter for this estimator's family.
func (e V3Estimator) Stream() V3Stream {
	var s V3Stream
	C.tocolo_light_v3_stream_init(e.id, &s.state)
	return s
}

// Resume seeds a streaming counter in O(1) time from a known raw-prefix token count.
func (e V3Estimator) Resume(prefix string, knownTokens uint64) (V3Stream, error) {
	var s V3Stream
	status := C.tocolo_light_v3_stream_resume(e.id, pointer(prefix), C.size_t(len(prefix)),
		C.uint64_t(knownTokens), &s.state)
	runtime.KeepAlive(prefix)
	if status == C.TOCOLO_LIGHT_INVALID_UTF8 {
		return V3Stream{}, errors.New("tocolo-light: invalid UTF-8 prefix")
	}
	if status < 0 {
		return V3Stream{}, errors.New("tocolo-light: invalid prefix token count")
	}
	return s, nil
}

// Push appends a UTF-8 chunk to the stream and returns the updated token count.
func (s *V3Stream) Push(chunk string) (uint64, error) {
	var out C.uint64_t
	status := C.tocolo_light_v3_stream_push(&s.state, pointer(chunk), C.size_t(len(chunk)), &out)
	runtime.KeepAlive(chunk)
	if status < 0 {
		return 0, errors.New("tocolo-light: invalid UTF-8 chunk or stream state")
	}
	return uint64(out), nil
}

// Tokens returns the current V3Full token estimate in O(1) time.
func (s *V3Stream) Tokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_stream_tokens(&s.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt stream state")
	}
	return uint64(out), nil
}

// V3Fragment is a 64-byte stack-allocated O(1) associative fragment monoid.
type V3Fragment struct {
	state C.tocolo_light_v3_fragment
}

// Prepare pre-scores a static text fragment once for O(1) associative Join.
func (e V3Estimator) Prepare(text string) (V3Fragment, error) {
	var f V3Fragment
	status := C.tocolo_light_v3_fragment_prepare(e.id, pointer(text), C.size_t(len(text)), &f.state)
	runtime.KeepAlive(text)
	if status < 0 {
		return V3Fragment{}, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return f, nil
}

// Join combines two fragments from the same family in O(1) time.
func (f V3Fragment) Join(other V3Fragment) (V3Fragment, error) {
	var out V3Fragment
	status := C.tocolo_light_v3_fragment_join(&f.state, &other.state, &out.state)
	if status == -1 {
		return V3Fragment{}, errors.New("tocolo-light: cannot join fragments from different families")
	}
	if status < 0 {
		return V3Fragment{}, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return out, nil
}

// Tokens returns the exact V3Full token count for this fragment in O(1) time.
func (f V3Fragment) Tokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_fragment_tokens(&f.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return uint64(out), nil
}

// AveragedTokens returns the O(1) parity-averaged token count (eliminates odd-byte edit flicker).
func (f V3Fragment) AveragedTokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_fragment_averaged_tokens(&f.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return uint64(out), nil
}
