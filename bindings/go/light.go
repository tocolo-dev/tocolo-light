// Package light estimates raw UTF-8 token counts using the Tocolo Light C ABI.
// If the loaded library reports an incompatible ABI, fallible operations
// return ErrIncompatibleABI. Metadata accessors and Stream return zero values.
// A missing shared library or missing symbols can still prevent startup.
package light

/*
#cgo LDFLAGS: -ltocolo_light
#include "tocolo_light.h"
static inline int32_t tocolo_light_go_tokens_batch(
    int32_t id, int32_t mode, const uint8_t *buf,
    const size_t *lens, size_t count, uint64_t *out) {
    const uint8_t *ptrs[256];
    size_t off = 0;
    size_t pos = 0;
    while (pos < count) {
        size_t take = count - pos;
        if (take > 256) take = 256;
        for (size_t i = 0; i < take; i++) {
            ptrs[i] = buf ? buf + off : NULL;
            off += lens[pos + i];
        }
        int32_t status = tocolo_light_v3_tokens_batch(
            id, mode, ptrs, lens + pos, take, out + pos);
        if (status < 0) return status;
        pos += take;
    }
    return 0;
}
static inline int32_t tocolo_light_go_tokens_range_batch(
    int32_t mode, const uint8_t *buf,
    const size_t *lens, size_t count, tocolo_light_token_range *out) {
    const uint8_t *ptrs[256];
    size_t off = 0;
    size_t pos = 0;
    while (pos < count) {
        size_t take = count - pos;
        if (take > 256) take = 256;
        for (size_t i = 0; i < take; i++) {
            ptrs[i] = buf ? buf + off : NULL;
            off += lens[pos + i];
        }
        int32_t status = tocolo_light_v3_tokens_range_batch(
            mode, ptrs, lens + pos, take, out + pos);
        if (status < 0) return status;
        pos += take;
    }
    return 0;
}
*/
import "C"
import (
	"errors"
	"runtime"
	"unicode/utf8"
	"unsafe"
)

// ErrIncompatibleABI reports a loaded library with an unsupported ABI version.
// Callers may disable estimation without terminating the host application.
var ErrIncompatibleABI = errors.New("tocolo-light: incompatible native ABI")

// Explicit guards also protect zero-value estimators. Do not call other native
// functions, even for metadata, before establishing the record layouts.
var abiCompatible = C.tocolo_light_v1_abi_version() == 1

func satAdd(a, b uint64) uint64 {
	if b > ^uint64(0)-a {
		return ^uint64(0)
	}
	return a + b
}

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
	if !abiCompatible {
		return Estimator{}, ErrIncompatibleABI
	}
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
	if !abiCompatible {
		return Estimator{}, ErrIncompatibleABI
	}
	if mode < Balanced || mode > Selective {
		return Estimator{}, errors.New("tocolo-light: invalid mode")
	}
	return Estimator{C.TOCOLO_LIGHT_UNIVERSAL, mode}, nil
}

// NewLoose flexibly resolves any UTF-8 model string via exact match, prefix
// heuristics, and fallback to the model-agnostic Universal profile.
func NewLoose(model string, mode Mode) (Estimator, error) {
	if !abiCompatible {
		return Estimator{}, ErrIncompatibleABI
	}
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

// ForModel is an alias for NewLoose: flexibly resolves any UTF-8 model string
// with automatic fallback to Universal.
func ForModel(model string, mode Mode) (Estimator, error) {
	return NewLoose(model, mode)
}

// SplitBoundary controls where TruncateAt and Chunks snap split boundaries.
type SplitBoundary int32

const (
	SplitChar      SplitBoundary = C.TOCOLO_LIGHT_SPLIT_CHAR
	SplitWord      SplitBoundary = C.TOCOLO_LIGHT_SPLIT_WORD
	SplitLine      SplitBoundary = C.TOCOLO_LIGHT_SPLIT_LINE
	SplitParagraph SplitBoundary = C.TOCOLO_LIGHT_SPLIT_PARAGRAPH
)

// TokenRange reports the (Low, Median, High) token spread across 10 frontier families.
type TokenRange struct {
	Low    uint64
	Median uint64
	High   uint64
}

// TokensRange estimates the frontier (Low, Median, High) token range in a single pass.
func TokensRange(text string, mode Mode) (TokenRange, error) {
	if !abiCompatible {
		return TokenRange{}, ErrIncompatibleABI
	}
	if mode < Balanced || mode > Selective {
		return TokenRange{}, errors.New("tocolo-light: invalid mode")
	}
	var out C.tocolo_light_token_range
	status := C.tocolo_light_v3_tokens_range(C.int32_t(mode), pointer(text),
		C.size_t(len(text)), &out)
	runtime.KeepAlive(text)
	if status < 0 {
		return TokenRange{}, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return TokenRange{Low: uint64(out.low), Median: uint64(out.median), High: uint64(out.high)}, nil
}

// TokensRangeBatch estimates frontier (Low, Median, High) token ranges in L2-tiled
// cgo-safe batches, staying bit-exact with calling TokensRange on each item.
func TokensRangeBatch(texts []string, mode Mode) ([]TokenRange, error) {
	if !abiCompatible {
		return nil, ErrIncompatibleABI
	}
	if mode < Balanced || mode > Selective {
		return nil, errors.New("tocolo-light: invalid mode")
	}
	if len(texts) == 0 {
		return []TokenRange{}, nil
	}
	const tileCap = 256
	const maxCopy = 4096
	const maxBytes = 64 << 10
	out := make([]TokenRange, len(texts))
	buf := make([]byte, 0, 8192)
	var lens [tileCap]C.size_t
	var tileOut [tileCap]C.tocolo_light_token_range
	tileStart := 0
	tileCount := 0
	flush := func() error {
		if tileCount == 0 {
			return nil
		}
		var base *C.uint8_t
		if len(buf) > 0 {
			base = (*C.uint8_t)(unsafe.Pointer(&buf[0]))
		}
		status := C.tocolo_light_go_tokens_range_batch(
			C.int32_t(mode), base, &lens[0], C.size_t(tileCount), &tileOut[0])
		runtime.KeepAlive(buf)
		runtime.KeepAlive(&lens)
		buf = buf[:0]
		n := tileCount
		tileCount = 0
		if status < 0 {
			return errors.New("tocolo-light: invalid UTF-8 text")
		}
		for i := 0; i < n; i++ {
			out[tileStart+i] = TokenRange{
				Low:    uint64(tileOut[i].low),
				Median: uint64(tileOut[i].median),
				High:   uint64(tileOut[i].high),
			}
		}
		return nil
	}
	for i, s := range texts {
		if len(s) > maxCopy {
			if err := flush(); err != nil {
				return nil, err
			}
			r, err := TokensRange(s, mode)
			if err != nil {
				return nil, err
			}
			out[i] = r
			tileStart = i + 1
			continue
		}
		if tileCount == tileCap || (tileCount > 0 && len(buf)+len(s) > maxBytes) {
			if err := flush(); err != nil {
				return nil, err
			}
			tileStart = i
		}
		if tileCount == 0 {
			tileStart = i
		}
		lens[tileCount] = C.size_t(len(s))
		buf = append(buf, s...)
		tileCount++
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return out, nil
}

// Family returns the resolved canonical profile name ("universal" or family name).
func (e Estimator) Family() string {
	if !abiCompatible {
		return ""
	}
	return C.GoString(C.tocolo_light_v3_profile_name(e.id))
}

func (e Estimator) count(text string) (C.tocolo_light_result, error) {
	if !abiCompatible {
		return C.tocolo_light_result{}, ErrIncompatibleABI
	}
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

// Fits reports whether the estimate fits within maxTokens. It returns false on error.
func (e Estimator) Fits(text string, maxTokens uint64) (bool, error) {
	n, err := e.Tokens(text)
	return err == nil && n <= maxTokens, err
}

// PrefixWithinTokens returns the UTF-8 byte length of a Full prefix
// fitting within maxTokens in a single O(result) pass.
func (e Estimator) PrefixWithinTokens(text string, maxTokens uint64) (int, error) {
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	var cut C.uint64_t
	status := C.tocolo_light_v3_prefix_within_tokens(e.id, pointer(text),
		C.size_t(len(text)), C.uint64_t(maxTokens), &cut)
	runtime.KeepAlive(text)
	if status < 0 {
		return 0, errors.New("tocolo-light: invalid UTF-8 text")
	}
	return int(cut), nil
}

// Truncate returns a valid UTF-8 prefix fitting within maxTokens.
func (e Estimator) Truncate(text string, maxTokens uint64) (string, error) {
	cut, err := e.PrefixWithinTokens(text, maxTokens)
	if err != nil {
		return "", err
	}
	return text[:cut], nil
}

// TruncateAt returns a valid UTF-8 prefix within maxTokens snapped to boundary.
func (e Estimator) TruncateAt(text string, maxTokens uint64, boundary SplitBoundary) (string, error) {
	if !abiCompatible {
		return "", ErrIncompatibleABI
	}
	var cut C.uint64_t
	status := C.tocolo_light_v3_prefix_within_tokens_at(e.id, pointer(text),
		C.size_t(len(text)), C.uint64_t(maxTokens), C.int32_t(boundary), &cut)
	runtime.KeepAlive(text)
	if status < 0 {
		return "", errors.New("tocolo-light: invalid UTF-8 text or split boundary")
	}
	return text[:int(cut)], nil
}

// Chunks splits text into non-overlapping slices each fitting within maxTokens.
func (e Estimator) Chunks(text string, maxTokens uint64, boundary SplitBoundary) ([]string, error) {
	return e.ChunksWith(text, maxTokens, 0, boundary)
}

// ChunksWith splits text into boundary-aware slices with optional token overlap.
func (e Estimator) ChunksWith(text string, maxTokens, overlapTokens uint64, boundary SplitBoundary) ([]string, error) {
	if !abiCompatible {
		return nil, ErrIncompatibleABI
	}
	if boundary < SplitChar || boundary > SplitParagraph {
		return nil, errors.New("tocolo-light: invalid split boundary")
	}
	if !utf8.ValidString(text) {
		return nil, errors.New("tocolo-light: invalid UTF-8 text")
	}
	if maxTokens == 0 || len(text) == 0 {
		return nil, nil
	}
	effOverlap := overlapTokens
	if effOverlap >= maxTokens {
		effOverlap = maxTokens - 1
	}
	charLen := func(s string) int {
		lead := s[0]
		w := 4
		switch {
		case lead < 0x80:
			w = 1
		case lead < 0xe0:
			w = 2
		case lead < 0xf0:
			w = 3
		}
		if w > len(s) {
			return len(s)
		}
		return w
	}
	var out []string
	var rawCut C.uint64_t
	pos := 0
	for pos < len(text) {
		rem := text[pos:]
		status := C.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(e.id, pointer(rem),
			C.size_t(len(rem)), C.uint64_t(maxTokens), C.int32_t(boundary), &rawCut)
		if status < 0 {
			runtime.KeepAlive(text)
			return nil, errors.New("tocolo-light: invalid split boundary")
		}
		cut := int(rawCut)
		if cut == 0 {
			cut = charLen(rem)
		}
		piece := rem[:cut]
		out = append(out, piece)
		if pos+cut >= len(text) {
			break
		}
		step := cut
		if effOverlap > 0 {
			status = C.tocolo_light_v3_overlap_start_valid_utf8(e.id, pointer(piece),
				C.size_t(len(piece)), C.uint64_t(effOverlap), C.int32_t(boundary), &rawCut)
			if status < 0 {
				runtime.KeepAlive(text)
				return nil, errors.New("tocolo-light: invalid split boundary")
			}
			step = int(rawCut)
			if step == 0 {
				step = charLen(piece)
			}
			if step > cut {
				step = cut
			}
		}
		pos += step
	}
	runtime.KeepAlive(text)
	return out, nil
}

// A batch writes into the caller's result slice or accumulates a sum
// in a fixed amount of space. Each cgo call only borrows pointer-free data.
type tokenBatch struct {
	estimator Estimator
	lens      [256]C.size_t
	buf       []byte
	used      int
	out       []uint64
	sumOnly   bool
	total     uint64
}

func newTokenBatch(e Estimator, out []uint64) *tokenBatch {
	b := &tokenBatch{estimator: e, buf: make([]byte, 0, 8192), out: out, sumOnly: out == nil}
	if b.sumOnly {
		b.out = make([]uint64, len(b.lens))
	}
	return b
}

func (b *tokenBatch) consume(n int) {
	if b.sumOnly {
		for _, c := range b.out[:n] {
			b.total = satAdd(b.total, c)
		}
	} else {
		b.out = b.out[n:]
	}
}

func (b *tokenBatch) flush() error {
	if b.used == 0 {
		return nil
	}
	var bufPtr *C.uint8_t
	if len(b.buf) > 0 {
		bufPtr = (*C.uint8_t)(unsafe.Pointer(&b.buf[0]))
	}
	status := C.tocolo_light_go_tokens_batch(
		b.estimator.id, C.int32_t(b.estimator.mode),
		bufPtr, &b.lens[0], C.size_t(b.used),
		(*C.uint64_t)(unsafe.Pointer(&b.out[0])),
	)
	runtime.KeepAlive(b)
	if status < 0 {
		return errors.New("tocolo-light: invalid UTF-8 text")
	}
	b.consume(b.used)
	b.used = 0
	b.buf = b.buf[:0]
	return nil
}

func (b *tokenBatch) add(text string) error {
	const maxCopy = 4096
	const maxBuf = 64 << 10
	if b.used == len(b.lens) || len(text) > maxCopy || len(b.buf)+len(text) > maxBuf {
		if err := b.flush(); err != nil {
			return err
		}
	}
	if len(text) > maxCopy {
		n, err := b.estimator.Tokens(text)
		if err != nil {
			return err
		}
		b.out[0] = n
		b.consume(1)
		return nil
	}
	b.lens[b.used] = C.size_t(len(text))
	b.buf = append(b.buf, text...)
	b.used++
	return nil
}

// TokensBatch estimates token counts across a slice of UTF-8 strings using
// L2-tiled batch scheduling with a single C ABI crossing per tile.
func (e Estimator) TokensBatch(texts []string) ([]uint64, error) {
	if !abiCompatible {
		return nil, ErrIncompatibleABI
	}
	if len(texts) == 0 {
		return []uint64{}, nil
	}
	out := make([]uint64, len(texts))
	batch := newTokenBatch(e, out)
	for _, text := range texts {
		if err := batch.add(text); err != nil {
			return nil, err
		}
	}
	if err := batch.flush(); err != nil {
		return nil, err
	}
	return out, nil
}

// Stream is a 40-byte stack-allocated append-only streaming counter matching
// Full mode bit-for-bit. Copying a Stream value creates an instant checkpoint.
// As with bytes.Buffer, synchronize access to a shared Stream, including
// copying it while a Push is in progress. Independent copies need no locks.
type Stream struct {
	state C.tocolo_light_v3_stream
}

// Stream starts an append-only streaming counter for this estimator's family.
func (e Estimator) Stream() Stream {
	if !abiCompatible {
		return Stream{}
	}
	var s Stream
	C.tocolo_light_v3_stream_init(e.id, &s.state)
	return s
}

// Resume seeds a streaming counter in O(1) time from a known raw-prefix token count.
func (e Estimator) Resume(prefix string, knownTokens uint64) (Stream, error) {
	if !abiCompatible {
		return Stream{}, ErrIncompatibleABI
	}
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
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	if s == nil {
		return 0, errors.New("tocolo-light: nil stream")
	}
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
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	if s == nil {
		return 0, errors.New("tocolo-light: nil stream")
	}
	var out C.uint64_t
	if C.tocolo_light_v3_stream_tokens(&s.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt stream state")
	}
	return uint64(out), nil
}

// Fragment is a stack-allocated O(1) associative fragment monoid.
type Fragment struct {
	state C.tocolo_light_v3_fragment
	id    C.int32_t
}

// Prepare pre-scores a static text fragment once for O(1) associative Join.
func (e Estimator) Prepare(text string) (Fragment, error) {
	if !abiCompatible {
		return Fragment{}, ErrIncompatibleABI
	}
	var f Fragment
	status := C.tocolo_light_v3_fragment_prepare(e.id, pointer(text), C.size_t(len(text)), &f.state)
	runtime.KeepAlive(text)
	if status < 0 {
		return Fragment{}, errors.New("tocolo-light: invalid UTF-8 text")
	}
	f.id = e.id
	return f, nil
}

// ChatOverhead holds approximate per-message and reply-primer framing tokens.
type ChatOverhead struct {
	PerMessage  uint32
	PerName     uint32
	ReplyPrimer uint32
}

// Message represents a single chat turn (Name is optional).
type Message struct {
	Role    string
	Content string
	Name    string
}

// ChatOverhead returns the approximate chat template framing overhead for this profile.
func (e Estimator) ChatOverhead() ChatOverhead {
	if !abiCompatible {
		return ChatOverhead{}
	}
	var oh C.tocolo_light_chat_overhead
	C.tocolo_light_v3_chat_overhead(e.id, &oh)
	return ChatOverhead{
		PerMessage:  uint32(oh.per_message),
		PerName:     uint32(oh.per_name),
		ReplyPrimer: uint32(oh.reply_primer),
	}
}

// Cache common, short speaker labels. For a chat total, queue other labels
// with the content. FitMessages needs the cost immediately for each turn.
func (e Estimator) roleTokens(role string, cache map[string]uint64, batch *tokenBatch) (uint64, error) {
	if len(role) <= 32 {
		if n, ok := cache[role]; ok {
			return n, nil
		}
		if len(cache) < 32 {
			n, err := e.Tokens(role)
			if err == nil {
				cache[role] = n
			}
			return n, err
		}
	}
	if batch != nil {
		return 0, batch.add(role)
	}
	return e.Tokens(role)
}

// ChatTokens estimates total tokens for a slice of chat messages including framing overhead.
func (e Estimator) ChatTokens(messages []Message) (uint64, error) {
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	if len(messages) == 0 {
		return 0, nil
	}
	oh := e.ChatOverhead()
	roleCache := make(map[string]uint64, 4)
	batch := newTokenBatch(e, nil)
	total := uint64(oh.ReplyPrimer)
	for _, m := range messages {
		rt, err := e.roleTokens(m.Role, roleCache, batch)
		if err != nil {
			return 0, err
		}
		total = satAdd(total, satAdd(uint64(oh.PerMessage), rt))
		if err := batch.add(m.Content); err != nil {
			return 0, err
		}
		if m.Name != "" {
			total = satAdd(total, uint64(oh.PerName))
			if err := batch.add(m.Name); err != nil {
				return 0, err
			}
		}
	}
	if err := batch.flush(); err != nil {
		return 0, err
	}
	return satAdd(total, batch.total), nil
}

// ToolOverhead holds approximate tool-declaration framing tokens.
type ToolOverhead struct {
	Base    uint32
	PerTool uint32
}

// Tool represents a function / tool schema declaration passed to an LLM API.
type Tool struct {
	Name           string
	Description    string
	ParametersJSON string
}

// FitPlan describes which middle span of messages to evict to stay within a token budget.
type FitPlan struct {
	KeptLeading  int
	DropStart    int
	DropEnd      int
	DroppedCount int
	KeptCount    int
	TotalTokens  uint64
}

// ToolOverhead returns the approximate tool-declaration framing overhead for this profile.
func (e Estimator) ToolOverhead() ToolOverhead {
	if !abiCompatible {
		return ToolOverhead{}
	}
	var oh C.tocolo_light_tool_overhead
	C.tocolo_light_v3_tool_overhead(e.id, &oh)
	return ToolOverhead{
		Base:    uint32(oh.base),
		PerTool: uint32(oh.per_tool),
	}
}

// ToolsTokens estimates total tokens for a slice of tool declarations including framing overhead.
func (e Estimator) ToolsTokens(tools []Tool) (uint64, error) {
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	if len(tools) == 0 {
		return 0, nil
	}
	oh := e.ToolOverhead()
	batch := newTokenBatch(e, nil)
	total := uint64(oh.Base)
	for _, t := range tools {
		total = satAdd(total, uint64(oh.PerTool))
		for _, field := range [...]string{t.Name, t.Description, t.ParametersJSON} {
			if err := batch.add(field); err != nil {
				return 0, err
			}
		}
	}
	if err := batch.flush(); err != nil {
		return 0, err
	}
	return satAdd(total, batch.total), nil
}

// FitMessages computes an O(kept) sliding-window eviction plan keeping up to keepLeading
// leading messages and as many newest trailing messages as fit within maxTokens.
func (e Estimator) FitMessages(messages []Message, maxTokens uint64, keepLeading int) (FitPlan, error) {
	if !abiCompatible {
		return FitPlan{}, ErrIncompatibleABI
	}
	if keepLeading < 0 {
		return FitPlan{}, errors.New("tocolo-light: keepLeading must be non-negative")
	}
	n := len(messages)
	if n == 0 {
		return FitPlan{}, nil
	}
	oh := e.ChatOverhead()
	roleCache := make(map[string]uint64, 4)
	msgCost := func(m Message) (uint64, error) {
		rt, err := e.roleTokens(m.Role, roleCache, nil)
		if err != nil {
			return 0, err
		}
		ct, err := e.Tokens(m.Content)
		if err != nil {
			return 0, err
		}
		cost := satAdd(satAdd(uint64(oh.PerMessage), rt), ct)
		if m.Name != "" {
			nt, err := e.Tokens(m.Name)
			if err != nil {
				return 0, err
			}
			cost = satAdd(cost, satAdd(uint64(oh.PerName), nt))
		}
		return cost, nil
	}
	pinned := keepLeading
	if pinned > n {
		pinned = n
	}
	primer := uint64(oh.ReplyPrimer)
	var total uint64
	keptLeading := 0
	for i := 0; i < pinned; i++ {
		cost, err := msgCost(messages[i])
		if err != nil {
			return FitPlan{}, err
		}
		base := total
		if keptLeading == 0 {
			base = primer
		}
		if base > maxTokens || cost > maxTokens-base {
			break
		}
		total = base + cost
		keptLeading++
	}
	dropEnd := n
	if keptLeading == pinned {
		for idx := n - 1; idx >= pinned; idx-- {
			cost, err := msgCost(messages[idx])
			if err != nil {
				return FitPlan{}, err
			}
			base := total
			if total == 0 {
				base = primer
			}
			if base > maxTokens || cost > maxTokens-base {
				break
			}
			total = base + cost
			dropEnd = idx
		}
	}
	dropStart := keptLeading
	dropped := dropEnd - dropStart
	return FitPlan{
		KeptLeading:  keptLeading,
		DropStart:    dropStart,
		DropEnd:      dropEnd,
		DroppedCount: dropped,
		KeptCount:    n - dropped,
		TotalTokens:  total,
	}, nil
}

// Join combines two fragments from the same family in O(1) time.
func (f Fragment) Join(other Fragment) (Fragment, error) {
	if !abiCompatible {
		return Fragment{}, ErrIncompatibleABI
	}
	var out Fragment
	status := C.tocolo_light_v3_fragment_join(&f.state, &other.state, &out.state)
	if status == -1 {
		return Fragment{}, errors.New("tocolo-light: cannot join fragments from different families")
	}
	if status < 0 {
		return Fragment{}, errors.New("tocolo-light: fragment overflow, uninitialized, or corrupt state")
	}
	out.id = f.id
	return out, nil
}

// Splice scores insert between this fragment and suffix in O(len(insert)) time.
func (f Fragment) Splice(insert string, suffix Fragment) (uint64, error) {
	if _, err := f.Tokens(); err != nil {
		return 0, err
	}
	if _, err := suffix.Tokens(); err != nil {
		return 0, err
	}
	if f.id != suffix.id {
		return 0, errors.New("tocolo-light: cannot join fragments from different families")
	}
	var mid Fragment
	status := C.tocolo_light_v3_fragment_prepare(f.id, pointer(insert), C.size_t(len(insert)), &mid.state)
	runtime.KeepAlive(insert)
	if status < 0 {
		return 0, errors.New("tocolo-light: invalid UTF-8 text")
	}
	mid.id = f.id
	left, err := f.Join(mid)
	if err != nil {
		return 0, err
	}
	joined, err := left.Join(suffix)
	if err != nil {
		return 0, err
	}
	return joined.Tokens()
}

// Tokens returns the exact Full token count for this fragment in O(1) time.
func (f Fragment) Tokens() (uint64, error) {
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
	var out C.uint64_t
	if C.tocolo_light_v3_fragment_tokens(&f.state, &out) < 0 {
		return 0, errors.New("tocolo-light: uninitialized or corrupt fragment state")
	}
	return uint64(out), nil
}

// AveragedTokens returns the O(1) parity-averaged token count (eliminates odd-byte edit flicker).
func (f Fragment) AveragedTokens() (uint64, error) {
	if !abiCompatible {
		return 0, ErrIncompatibleABI
	}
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
	if !abiCompatible {
		return V1Estimator{}, ErrIncompatibleABI
	}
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
	if !abiCompatible {
		return ""
	}
	return C.GoString(C.tocolo_light_v1_family_name(e.id))
}

func (e V1Estimator) count(text string) (C.tocolo_light_result, error) {
	if !abiCompatible {
		return C.tocolo_light_result{}, ErrIncompatibleABI
	}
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

// Detail controls multimodal image/video detail mode.
type Detail int32

const (
	DetailAuto     Detail = C.TOCOLO_LIGHT_DETAIL_AUTO
	DetailLow      Detail = C.TOCOLO_LIGHT_DETAIL_LOW
	DetailMedium   Detail = C.TOCOLO_LIGHT_DETAIL_MEDIUM
	DetailHigh     Detail = C.TOCOLO_LIGHT_DETAIL_HIGH
	DetailOriginal Detail = C.TOCOLO_LIGHT_DETAIL_ORIGINAL
)

// MediaCounts reports metadata-only multimodal token totals.
type MediaCounts struct {
	Image        uint64
	Audio        uint64
	Video        uint64
	ClippedAudio bool
}

// Total returns the saturating sum of image, audio, and video tokens.
func (c MediaCounts) Total() uint64 { return satAdd(satAdd(c.Image, c.Audio), c.Video) }

// MediaEstimator computes zero-allocation metadata-only media token counts.
type MediaEstimator struct {
	id C.int32_t
}

// NewMedia resolves a specific multimodal model ID (never a text family name).
func NewMedia(model string) (MediaEstimator, error) {
	if !abiCompatible {
		return MediaEstimator{}, ErrIncompatibleABI
	}
	id := C.tocolo_light_media_resolve(pointer(model), C.size_t(len(model)))
	runtime.KeepAlive(model)
	if id < 0 {
		return MediaEstimator{}, errors.New("tocolo-light: unsupported media model")
	}
	return MediaEstimator{id: id}, nil
}

// Profile returns the canonical media profile name.
func (m MediaEstimator) Profile() string {
	if !abiCompatible {
		return ""
	}
	return C.GoString(C.tocolo_light_media_profile_name(m.id))
}

func checkMedia(status C.int32_t, out C.tocolo_light_media_counts) (MediaCounts, error) {
	if status == C.TOCOLO_LIGHT_MEDIA_OVERFLOW {
		return MediaCounts{}, errors.New("tocolo-light: media token count overflow")
	}
	if status < 0 {
		return MediaCounts{}, errors.New("tocolo-light: unsupported or invalid media request")
	}
	return MediaCounts{
		Image:        uint64(out.image),
		Audio:        uint64(out.audio),
		Video:        uint64(out.video),
		ClippedAudio: out.clipped_audio != 0,
	}, nil
}

// Image counts tokens for a still image from pixel dimensions and detail level.
func (m MediaEstimator) Image(width, height uint32, detail Detail) (MediaCounts, error) {
	if !abiCompatible {
		return MediaCounts{}, ErrIncompatibleABI
	}
	var out C.tocolo_light_media_counts
	status := C.tocolo_light_media_image(m.id, C.uint32_t(width), C.uint32_t(height), C.int32_t(detail), &out)
	return checkMedia(status, out)
}

// Audio counts tokens for an audio clip from PCM frame count and sample rate in Hz.
func (m MediaEstimator) Audio(frames uint64, rate uint32) (MediaCounts, error) {
	if !abiCompatible {
		return MediaCounts{}, ErrIncompatibleABI
	}
	var out C.tocolo_light_media_counts
	status := C.tocolo_light_media_audio(m.id, C.uint64_t(frames), C.uint32_t(rate), &out)
	return checkMedia(status, out)
}

// Video counts tokens for a video clip from dimensions, duration in ms, detail, and soundtrack flag.
func (m MediaEstimator) Video(width, height uint32, millis uint64, detail Detail, soundtrack bool) (MediaCounts, error) {
	if !abiCompatible {
		return MediaCounts{}, ErrIncompatibleABI
	}
	var out C.tocolo_light_media_counts
	var sound C.uint8_t
	if soundtrack {
		sound = 1
	}
	status := C.tocolo_light_media_video(m.id, C.uint32_t(width), C.uint32_t(height),
		C.int32_t(detail), C.uint64_t(millis), sound, &out)
	return checkMedia(status, out)
}
