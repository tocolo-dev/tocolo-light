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

func pointer(s string) *C.uint8_t {
	return (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(s)))
}

// Mode selects the scoring policy for the unified all-26 (+ Universal) estimator.
type Mode int32

const (
	Balanced  Mode = C.TOCOLO_LIGHT_BALANCED
	Fast      Mode = C.TOCOLO_LIGHT_FAST
	Full      Mode = C.TOCOLO_LIGHT_FULL
	Tiny      Mode = C.TOCOLO_LIGHT_TINY
	Selective Mode = C.TOCOLO_LIGHT_SELECTIVE
	Method         = "tocolo-light-v3"
)

// Estimate reports a unified token count and sampling metadata.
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

// Estimator is safe for concurrent use across all 26 families and Universal.
// Its zero value uses o200k and Balanced; New and NewUniversal recommend Selective.
type Estimator struct {
	id   C.int32_t
	mode Mode
}

// New resolves a model, shorthand, "universal", or "auto" once for the unified engine.
func New(model string, mode Mode) (Estimator, error) {
	if mode < Balanced || mode > Selective {
		return Estimator{}, errors.New("tocolo-light: invalid mode")
	}
	id := C.tocolo_light_v3_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return Estimator{}, errors.New("tocolo-light: invalid model or family")
	}
	return Estimator{id, mode}, nil
}

// NewUniversal returns the model-agnostic Universal estimator.
func NewUniversal(mode Mode) (Estimator, error) {
	if mode < Balanced || mode > Selective {
		return Estimator{}, errors.New("tocolo-light: invalid mode")
	}
	return Estimator{C.TOCOLO_LIGHT_UNIVERSAL, mode}, nil
}

// NewLoose flexibly resolves any UTF-8 model string via exact match, prefix
// heuristics, and fallback to the model-agnostic Universal profile.
func NewLoose(model string, mode Mode) (Estimator, error) {
	if mode < Balanced || mode > Selective {
		return Estimator{}, errors.New("tocolo-light: invalid mode")
	}
	id := C.tocolo_light_v3_resolve_loose(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return Estimator{}, errors.New("tocolo-light: invalid UTF-8 model name")
	}
	return Estimator{id, mode}, nil
}

// Family returns the resolved canonical profile name ("universal" or family name).
func (e Estimator) Family() string {
	return C.GoString(C.tocolo_light_v3_profile_name(e.id))
}

func (e Estimator) count(text string) (C.tocolo_light_result, error) {
	var result C.tocolo_light_result
	status := C.tocolo_light_v3_estimate(e.id, C.int32_t(e.mode), pointer(text),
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

// Estimate returns the token estimate and sampling metadata.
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

// Fits reports whether text fits within maxTokens.
func (e Estimator) Fits(text string, maxTokens uint64) (bool, error) {
	n, err := e.Tokens(text)
	return n <= maxTokens, err
}

// PrefixWithinTokens returns the UTF-8 byte length of the longest Full prefix
// fitting within maxTokens in a single O(result) pass.
func (e Estimator) PrefixWithinTokens(text string, maxTokens uint64) (int, error) {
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
func (e Estimator) Truncate(text string, maxTokens uint64) (string, error) {
	cut, err := e.PrefixWithinTokens(text, maxTokens)
	if err != nil {
		return "", err
	}
	return text[:cut], nil
}

// Stream is a 40-byte stack-allocated append-only streaming counter matching
// Full mode bit-for-bit. Copying a Stream value creates an instant checkpoint.
type Stream struct {
	state C.tocolo_light_v3_stream
}

// Stream starts an append-only streaming counter for this estimator's family.
func (e Estimator) Stream() Stream {
	var s Stream
	C.tocolo_light_v3_stream_init(e.id, &s.state)
	return s
}

// Resume seeds a streaming counter in O(1) time from a known raw-prefix token count.
func (e Estimator) Resume(prefix string, knownTokens uint64) (Stream, error) {
	var s Stream
	status := C.tocolo_light_v3_stream_resume(e.id, pointer(prefix), C.size_t(len(prefix)),
		C.uint64_t(knownTokens), &s.state)
	runtime.KeepAlive(prefix)
	if status == C.TOCOLO_LIGHT_INVALID_UTF8 {
		return Stream{}, errors.New("tocolo-light: invalid UTF-8 prefix")
	}
	if status < 0 {
		return Stream{}, errors.New("tocolo-light: invalid prefix token count")
	}
	return s, nil
}

// Push appends a UTF-8 chunk to the stream and returns the updated token count.
func (s *Stream) Push(chunk string) (uint64, error) {
	var out C.uint64_t
	status := C.tocolo_light_v3_stream_push(&s.state, pointer(chunk), C.size_t(len(chunk)), &out)
	runtime.KeepAlive(chunk)
	if status < 0 {
		return 0, errors.New("tocolo-light: invalid UTF-8 chunk or stream state")
	}
	return uint64(out), nil
}

// Tokens returns the current Full token estimate in O(1) time.
func (s *Stream) Tokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_stream_tokens(&s.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt stream state")
	}
	return uint64(out), nil
}

// Fragment is a 64-byte stack-allocated O(1) associative fragment monoid.
type Fragment struct {
	state C.tocolo_light_v3_fragment
}

// Prepare pre-scores a static text fragment once for O(1) associative Join.
func (e Estimator) Prepare(text string) (Fragment, error) {
	var f Fragment
	status := C.tocolo_light_v3_fragment_prepare(e.id, pointer(text), C.size_t(len(text)), &f.state)
	runtime.KeepAlive(text)
	if status < 0 {
		return Fragment{}, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return f, nil
}

// Join combines two fragments from the same family in O(1) time.
func (f Fragment) Join(other Fragment) (Fragment, error) {
	var out Fragment
	status := C.tocolo_light_v3_fragment_join(&f.state, &other.state, &out.state)
	if status == -1 {
		return Fragment{}, errors.New("tocolo-light: cannot join fragments from different families")
	}
	if status < 0 {
		return Fragment{}, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return out, nil
}

// Tokens returns the exact Full token count for this fragment in O(1) time.
func (f Fragment) Tokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_fragment_tokens(&f.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return uint64(out), nil
}

// AveragedTokens returns the O(1) parity-averaged token count (eliminates odd-byte edit flicker).
func (f Fragment) AveragedTokens() (uint64, error) {
	var out C.uint64_t
	if C.tocolo_light_v3_fragment_averaged_tokens(&f.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return uint64(out), nil
}

// V1Mode controls the number of UTF-8 bytes scored in legacy v1.
type V1Mode int32

const (
	V1Balanced V1Mode = C.TOCOLO_LIGHT_BALANCED
	V1Fast     V1Mode = C.TOCOLO_LIGHT_FAST
	V1Full     V1Mode = C.TOCOLO_LIGHT_FULL
	V1Tiny     V1Mode = C.TOCOLO_LIGHT_TINY
	V1Method          = "tocolo-light-v1"
)

// V1Estimate reports a legacy first-generation token count.
type V1Estimate struct {
	Tokens       uint64
	SampledBytes int
	TotalBytes   int
	Family       string
	Mode         V1Mode
	Quality      string
	Method       string
}

// Sampled reports whether any payload bytes were skipped.
func (e V1Estimate) Sampled() bool { return e.SampledBytes < e.TotalBytes }

// V1Estimator is the legacy first-generation estimator. Its zero value uses o200k and V1Balanced.
type V1Estimator struct {
	id   C.int32_t
	mode V1Mode
}

// NewV1 resolves a model or canonical family once for the legacy v1 engine.
func NewV1(model string, mode V1Mode) (V1Estimator, error) {
	if mode < V1Balanced || mode > V1Tiny {
		return V1Estimator{}, errors.New("tocolo-light: invalid v1 mode")
	}
	id := C.tocolo_light_v1_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return V1Estimator{}, errors.New("tocolo-light: invalid model or family")
	}
	return V1Estimator{id, mode}, nil
}

// Family returns the resolved canonical name.
func (e V1Estimator) Family() string {
	return C.GoString(C.tocolo_light_v1_family_name(e.id))
}

func (e V1Estimator) count(text string) (C.tocolo_light_result, error) {
	var result C.tocolo_light_result
	status := C.tocolo_light_v1_estimate(e.id, C.int32_t(e.mode), pointer(text),
		C.size_t(len(text)), &result)
	runtime.KeepAlive(text)
	if status < 0 {
		return result, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return result, nil
}

// Tokens estimates the v1 token count, returning an error on malformed UTF-8.
func (e V1Estimator) Tokens(text string) (uint64, error) {
	result, err := e.count(text)
	return uint64(result.tokens), err
}

// Estimate returns the v1 token estimate and sampling metadata.
func (e V1Estimator) Estimate(text string) (V1Estimate, error) {
	result, err := e.count(text)
	if err != nil {
		return V1Estimate{}, err
	}
	return V1Estimate{
		Tokens: uint64(result.tokens), SampledBytes: int(result.sampled_bytes),
		TotalBytes: len(text), Family: e.Family(), Mode: e.mode,
		Quality: "estimate", Method: V1Method,
	}, nil
}
