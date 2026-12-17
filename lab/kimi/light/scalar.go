// Private adapter experiment. The C helper keeps the output on its own stack.
package light

/*
#include "tocolo_light.h"

static inline int64_t scalar(int32_t id, int32_t mode,
                             const uint8_t *s, size_t n, int checked) {
    tocolo_light_result item;
    int32_t status = checked
        ? tocolo_light_v1_estimate(id, mode, s, n, &item)
        : tocolo_light_v1_estimate_valid_utf8(id, mode, s, n, &item);
    return status < 0 ? status : (int64_t)item.tokens;
}
*/
import "C"
import (
	"errors"
	"runtime"
	"unicode/utf8"
)

// Valid is immutable. Its zero value is the empty string.
type Valid struct{ text string }

func Validate(s string) (Valid, error) {
	if !utf8.ValidString(s) {
		return Valid{}, errors.New("invalid UTF-8")
	}
	return Valid{s}, nil
}

func (e Estimator) Checked(s string) (int, error) {
	n := int(C.scalar(e.id, C.int32_t(e.mode), pointer(s), C.size_t(len(s)), 1))
	runtime.KeepAlive(s)
	if n < 0 {
		return 0, errors.New("invalid input")
	}
	return n, nil
}

func (e Estimator) Reuse(v Valid) (int, error) {
	// A Valid can only be the empty string or the exact immutable value
	// accepted by Validate. No arbitrary Go string enters the trusted call.
	n := int(C.scalar(e.id, C.int32_t(e.mode), pointer(v.text), C.size_t(len(v.text)), 0))
	runtime.KeepAlive(v)
	if n < 0 {
		return 0, errors.New("invalid estimator")
	}
	return n, nil
}
