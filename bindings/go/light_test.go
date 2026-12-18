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
}
