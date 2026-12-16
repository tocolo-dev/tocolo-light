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
