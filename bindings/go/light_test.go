package light

import (
	"encoding/hex"
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestContract(t *testing.T) {
	data, err := os.ReadFile("../../tests/contract.tsv")
	if err != nil {
		t.Fatal(err)
	}
	rows := 0
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		var model, spelling, input, family string
		var repeats, sampled, total int
		var tokens uint64
		if _, err := fmt.Sscan(line, &model, &spelling, &input, &repeats, &family,
			&tokens, &sampled, &total); err != nil {
			t.Fatal(err)
		}
		if input == "-" {
			input = ""
		}
		bytes, err := hex.DecodeString(input)
		if err != nil {
			t.Fatal(err)
		}
		text := strings.Repeat(string(bytes), repeats)
		mode := map[string]Mode{"fast": Fast, "full": Full, "balanced": Balanced, "tiny": Tiny}[spelling]
		e, err := New(model, mode)
		if err != nil {
			t.Fatal(err)
		}
		got, err := e.Estimate(text)
		if err != nil || got != (Estimate{tokens, sampled, total, family, mode, "estimate", "tocolo-light-v1"}) ||
			got.Sampled() != (sampled < total) {
			t.Fatalf("row %d: %+v, %v", rows, got, err)
		}
		if n, err := e.Tokens(text); err != nil || n != tokens {
			t.Fatalf("tokens row %d", rows)
		}
		rows++
	}
	if rows < 64 {
		t.Fatal("missing fixtures")
	}
	t.Logf("Go OK · %d vectors", rows)
}

func TestInvalid(t *testing.T) {
	if _, err := New("unknown", Balanced); err == nil {
		t.Fatal("unknown model")
	}
	if _, err := New("gpt-4o", 4); err == nil {
		t.Fatal("invalid mode")
	}
	if _, err := (Estimator{}).Estimate("\xff"); err == nil {
		t.Fatal("invalid UTF-8")
	}
	if n, err := (Estimator{}).Tokens("hello world"); err != nil || n != 2 {
		t.Fatal("default")
	}
}

func TestV3(t *testing.T) {
	for _, mode := range []V3Mode{V3Selective, V3Balanced, V3Fast, V3Full, V3Tiny} {
		e, err := NewV3("claude-modern", mode)
		if err != nil {
			t.Fatal(err)
		}
		got, err := e.Estimate("hello world from Go v3!")
		if err != nil || got.Family != "claude-modern" || got.Method != V3Method ||
			got.Mode != mode || got.Tokens == 0 || got.Sampled() {
			t.Fatalf("unexpected v3 estimate: %+v %v", got, err)
		}
	}
	e, err := NewV3("gpt-4o", V3Selective)
	if err != nil {
		t.Fatal(err)
	}
	doc := strings.Repeat("The quick brown fox jumps over 123 lazy dogs! 中文🚀\n", 20)
	trunc, err := e.Truncate(doc, 32)
	if err != nil || len(trunc) == 0 || len(trunc) >= len(doc) {
		t.Fatalf("unexpected truncate: len=%d err=%v", len(trunc), err)
	}
	ok, err := e.Fits("hello world", 2)
	if err != nil || !ok {
		t.Fatalf("expected fits=true, got %v %v", ok, err)
	}
	if _, err := NewV3("gpt-4o", 5); err == nil {
		t.Fatal("expected invalid v3 mode error")
	}
	if _, err := e.Truncate("\xff", 5); err == nil {
		t.Fatal("expected invalid UTF-8 error")
	}
	fullEst, err := NewV3("gpt-4o", V3Full)
	if err != nil {
		t.Fatal(err)
	}
	want, err := fullEst.Tokens(doc)
	if err != nil {
		t.Fatal(err)
	}
	st := e.Stream()
	prefixTok, err := st.Push(doc[:100])
	if err != nil {
		t.Fatal(err)
	}
	cp := st
	got, err := st.Push(doc[100:])
	if err != nil || got != want {
		t.Fatalf("stream mismatch: got=%d want=%d err=%v", got, want, err)
	}
	if got2, err := cp.Push(doc[100:]); err != nil || got2 != want {
		t.Fatalf("checkpoint mismatch: got=%d want=%d err=%v", got2, want, err)
	}
	rst, err := e.Resume(doc[:100], prefixTok)
	if err != nil {
		t.Fatal(err)
	}
	if rgot, err := rst.Push(doc[100:]); err != nil || rgot+1 < want || want+1 < rgot {
		t.Fatalf("resume mismatch: got=%d want=%d err=%v", rgot, want, err)
	}
	if _, err := e.Resume("hello", 0); err == nil {
		t.Fatal("expected invalid prefix count error")
	}
	fa, err := e.Prepare(doc[:120])
	if err != nil {
		t.Fatal(err)
	}
	fb, err := e.Prepare(doc[120:])
	if err != nil {
		t.Fatal(err)
	}
	joined, err := fa.Join(fb)
	if err != nil {
		t.Fatal(err)
	}
	if jt, err := joined.Tokens(); err != nil || jt != want {
		t.Fatalf("fragment mismatch: got=%d want=%d err=%v", jt, want, err)
	}
	if avg, err := joined.AveragedTokens(); err != nil || avg+2 < want || want+2 < avg {
		t.Fatalf("fragment averaged mismatch: got=%d want=%d err=%v", avg, want, err)
	}
	otherEst, _ := NewV3("claude-modern", V3Full)
	otherFrag, _ := otherEst.Prepare("hi")
	if _, err := fa.Join(otherFrag); err == nil {
		t.Fatal("expected cross-family join error")
	}
	u, err := NewV3Universal(V3Selective)
	if err != nil || u.Family() != "universal" {
		t.Fatalf("unexpected universal: %v %v", u.Family(), err)
	}
	if n, err := u.Tokens("hello world"); err != nil || n < 2 {
		t.Fatalf("universal tokens: %d %v", n, err)
	}
	if loose1, err := NewV3Loose("gpt-6-2027", V3Selective); err != nil || loose1.Family() != "o200k" {
		t.Fatalf("loose gpt: %v %v", loose1.Family(), err)
	}
	if loose2, err := NewV3Loose("unknown-2028", V3Selective); err != nil || loose2.Family() != "universal" {
		t.Fatalf("loose fallback: %v %v", loose2.Family(), err)
	}
	if sh, err := NewV3("gemini", V3Selective); err != nil || sh.Family() != "gemini4" {
		t.Fatalf("shorthand gemini: %v %v", sh.Family(), err)
	}
}
