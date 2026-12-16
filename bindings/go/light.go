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
