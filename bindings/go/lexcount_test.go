package lexcount

import (
	"encoding/json"
	"strings"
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
	if _, err := c.Fits(string([]byte{0xff, 0xfe}), 10); err == nil {
		t.Fatalf("expected Fits to reject invalid UTF-8")
	}
	spansRaw, err := c.CountJSON(`{"op":"token_spans","text":"hello world"}`)
	if err != nil {
		t.Fatalf("token_spans failed: %v", err)
	}
	var spans [][2]int
	if err := json.Unmarshal([]byte(spansRaw), &spans); err != nil || len(spans) != 2 {
		t.Fatalf("unexpected spans: %s", spansRaw)
	}

	custom, err := OpenTokenizerBytes("custom-go", "tiktoken", `\s*\S+`, []byte("aGVsbG8= 0\nIHdvcmxk 1\n"))
	if err != nil {
		t.Fatalf("OpenTokenizerBytes failed: %v", err)
	}
	defer custom.Close()
	if cn, err := custom.TextTokens("hello world"); err != nil || cn != 2 {
		t.Fatalf("expected 2 custom tokens, got %d (err=%v)", cn, err)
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
	if tok, err := s.Tokens(); err != nil || tok != 2 {
		t.Fatalf("expected Tokens()=2, got %d (err=%v)", tok, err)
	}
	if stats, err := s.StatsJSON(); err != nil || !strings.Contains(stats, `"chunk_count":2`) {
		t.Fatalf("unexpected StatsJSON: %s (err=%v)", stats, err)
	}
	if cost, err := s.CostJSON(""); err != nil || !strings.Contains(cost, `"total_usd"`) {
		t.Fatalf("unexpected CostJSON: %s (err=%v)", cost, err)
	}
	if fin, err := s.FinishJSON(); err != nil || !strings.Contains(fin, `"tokens":2`) {
		t.Fatalf("unexpected FinishJSON: %s (err=%v)", fin, err)
	}

	pool, err := NewPool(".")
	if err != nil {
		t.Fatalf("NewPool failed: %v", err)
	}
	defer pool.Close()
	pc, err := pool.Open("gpt-4o", true)
	if err != nil {
		t.Fatalf("pool.Open failed: %v", err)
	}
	defer pc.Close()
	if pn, err := pc.TextTokens("hello world"); err != nil || pn != 2 {
		t.Fatalf("expected 2 pooled tokens, got %d (err=%v)", pn, err)
	}
	if cmp, err := pool.CompareJSON(`{"models":["gpt-4o","claude-opus-5-5"],"text":"hello"}`); err != nil || !strings.Contains(cmp, "gpt-4o") {
		t.Fatalf("pool.CompareJSON failed: %s (err=%v)", cmp, err)
	}
}
