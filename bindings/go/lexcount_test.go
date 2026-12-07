package lexcount

import (
	"encoding/json"
	"testing"
)

func TestCounterAndStream(t *testing.T) {
	if ABIVersion() != 2 {
		t.Fatalf("expected ABI version 2, got %d", ABIVersion())
	}
	c, err := Open("gpt-4o", "", true)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer c.Close()

	n, err := c.TextTokens("hello world")
	if err != nil || n != 2 {
		t.Fatalf("expected 2 tokens, got %d (err=%v)", n, err)
	}
	batch, err := c.TextBatch([]string{"", "hello world", "こんにちは"})
	if err != nil || len(batch) != 3 || batch[0] != 0 || batch[1] != 2 || batch[2] == 0 {
		t.Fatalf("unexpected batch: %v (err=%v)", batch, err)
	}
	ok, err := c.Fits("hello world", 2)
	if err != nil || !ok {
		t.Fatalf("expected Fits=true, got %v (err=%v)", ok, err)
	}
	spansRaw, err := c.CountJSON(`{"op":"token_spans","text":"hello world"}`)
	if err != nil {
		t.Fatalf("token_spans failed: %v", err)
	}
	var spans [][2]int
	if err := json.Unmarshal([]byte(spansRaw), &spans); err != nil || len(spans) != 2 {
		t.Fatalf("unexpected spans: %s", spansRaw)
	}

	s, err := c.Stream()
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}
	defer s.Close()
	if _, err := s.Push("hello"); err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	total, err := s.Push(" world")
	if err != nil || total != 2 {
		t.Fatalf("expected 2 stream tokens, got %d (err=%v)", total, err)
	}
}
