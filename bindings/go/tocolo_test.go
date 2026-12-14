package tocolo

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestRerankPair(t *testing.T) {
	cache := os.Getenv("TOCOLO_TEST_CACHE")
	if cache == "" {
		t.Skip("requires verified tokenizer cache")
	}
	c, err := Open("nlpai-lab/KURE-Reranker-nano", cache, true)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := c.RerankPairJSON("한글[SEP]", "<s>\t</s>\x00<mask>")
	if err != nil || !strings.Contains(got, `"tokens":15`) {
		t.Fatalf("unexpected pair: %s (err=%v)", got, err)
	}
	if _, err := c.RerankPairJSON("\xff", ""); err == nil {
		t.Fatal("accepted invalid query")
	}
}

func TestCounterAndStream(t *testing.T) {
	if ABIVersion() != 2 {
		t.Fatalf("expected ABI version 2, got %d", ABIVersion())
	}
	c, err := Open("gpt-4o", "", true)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer c.Close()

	for _, edit := range []string{"hi", "hi\x00😀", "hi\x00👋", "", "reset"} {
		want, err := c.TextJSON(edit)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := c.RecountJSON(edit); err != nil || got != want {
			t.Fatal(got, want, err)
		}
	}
	if _, err := c.RecountJSON("\xff"); err == nil {
		t.Fatal("accepted invalid UTF-8")
	}
	n, err := c.TextTokens("hello world")
	if err != nil || n != 2 {
		t.Fatalf("expected 2 tokens, got %d (err=%v)", n, err)
	}
	if tj, err := c.TextJSON("hello world"); err != nil || !strings.Contains(tj, `"tokens":2`) {
		t.Fatalf("unexpected TextJSON: %s (err=%v)", tj, err)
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
	if costIn, err := s.CostWithInputJSON(1000, ""); err != nil || !strings.Contains(costIn, `"total_usd"`) {
		t.Fatalf("unexpected CostWithInputJSON: %s (err=%v)", costIn, err)
	}
	if fin, err := s.FinishJSON(); err != nil || !strings.Contains(fin, `"tokens":2`) {
		t.Fatalf("unexpected FinishJSON: %s (err=%v)", fin, err)
	}
	if err := s.Reset(); err != nil {
		t.Fatalf("Reset failed: %v", err)
	}
	if tok, err := s.Tokens(); err != nil || tok != 0 {
		t.Fatalf("expected Tokens()=0 after Reset, got %d (err=%v)", tok, err)
	}
	if _, err := s.PushBytes([]byte{0xf0, 0x9f}); err != nil {
		t.Fatalf("PushBytes first half failed: %v", err)
	}
	if tok, err := s.PushBytes([]byte{0x9a, 0x80}); err != nil || tok == 0 {
		t.Fatalf("PushBytes second half failed: %d (err=%v)", tok, err)
	}

	pool, err := NewPool(".")
	if err != nil {
		t.Fatalf("NewPool failed: %v", err)
	}
	defer pool.Close()
	if err := pool.PreloadJSON(`["gpt-4o"]`, true); err != nil {
		t.Fatalf("pool.PreloadJSON failed: %v", err)
	}
	if plen, err := pool.Len(); err != nil || plen != 0 {
		t.Fatalf("expected pool.Len()=0, got %d (err=%v)", plen, err)
	}
	if ev, err := pool.Evict("gpt-4o"); err != nil || ev {
		t.Fatalf("expected pool.Evict=false, got %v (err=%v)", ev, err)
	}
	if err := pool.Clear(); err != nil {
		t.Fatalf("pool.Clear failed: %v", err)
	}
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

func TestWave4BinaryFFI(t *testing.T) {
	c, err := Open("gpt-4o", "", true)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer c.Close()

	if ok, err := c.Fits("hello world", 2); err != nil || !ok {
		t.Fatalf("Fits(2) = %v, %v", ok, err)
	}
	if ok, err := c.Fits("hello world", 1); err != nil || ok {
		t.Fatalf("Fits(1) = %v, %v", ok, err)
	}
	if tr, err := c.Truncate("hello world", 1); err != nil || tr != "hello" {
		t.Fatalf("Truncate(1) = %q, %v", tr, err)
	}
	if tr, err := c.Truncate("hello world", 100); err != nil || tr != "hello world" {
		t.Fatalf("Truncate(100) = %q, %v", tr, err)
	}
	if tr, err := c.Truncate("", 5); err != nil || tr != "" {
		t.Fatalf("Truncate('') = %q, %v", tr, err)
	}
	if _, err := c.Truncate(string([]byte{0xff, 0xfe}), 5); err == nil {
		t.Fatalf("expected Truncate to reject invalid UTF-8")
	}
	if n, err := c.TextTokensWithSpecial("hello <|endoftext|> world", SpecialAllowAll); err != nil || n != 4 {
		t.Fatalf("TextTokensWithSpecial(AllowAll) = %d, %v", n, err)
	}
	if n, err := c.TextTokensWithSpecial("hello <|endoftext|> world", SpecialOrdinaryOnly); err != nil || n <= 4 {
		t.Fatalf("TextTokensWithSpecial(OrdinaryOnly) = %d, %v", n, err)
	}
	spans, err := c.TokenSpans("hello world")
	if err != nil || len(spans) != 2 || spans[0] != (TokenSpan{Start: 0, End: 5}) || spans[1] != (TokenSpan{Start: 5, End: 11}) {
		t.Fatalf("TokenSpans = %+v, %v", spans, err)
	}
	if emptySpans, err := c.TokenSpans(""); err != nil || len(emptySpans) != 0 {
		t.Fatalf("TokenSpans('') = %+v, %v", emptySpans, err)
	}
	chunks, err := c.Chunks("hello world", 1)
	if err != nil || len(chunks) != 2 || chunks[0] != "hello" || chunks[1] != " world" {
		t.Fatalf("Chunks = %#v, %v", chunks, err)
	}
	meta, err := c.ChunkWith("one two three four five six", 3, 1, BoundarySentence)
	if err != nil || len(meta) < 2 || meta[0].Tokens > 3 || meta[0].StartByte != 0 {
		t.Fatalf("ChunkWith = %+v, %v", meta, err)
	}
	s, err := c.Stream()
	if err != nil {
		t.Fatalf("Stream failed: %v", err)
	}
	defer s.Close()
	if ctr, err := s.Counters(); err != nil || ctr.TotalBytes != 0 || ctr.ChunkCount != 0 {
		t.Fatalf("initial Counters = %+v, %v", ctr, err)
	}
	if err := s.Feed("hello"); err != nil {
		t.Fatalf("Feed 1 failed: %v", err)
	}
	if err := s.Feed(" 世界"); err != nil {
		t.Fatalf("Feed 2 failed: %v", err)
	}
	if ctr, err := s.Counters(); err != nil || ctr.TotalBytes != uint64(len("hello 世界")) || ctr.ChunkCount != 2 {
		t.Fatalf("Counters = %+v, %v", ctr, err)
	}
	if cmp, err := CompareTextJSON("hello 世界", `{"models":["gpt-4o","claude-opus-5-5"],"sort_by_cost":true}`); err != nil || !strings.Contains(cmp, "gpt-4o") {
		t.Fatalf("CompareTextJSON failed: %s, %v", cmp, err)
	}
	pool, err := NewPool(".")
	if err != nil {
		t.Fatalf("NewPool failed: %v", err)
	}
	defer pool.Close()
	if pcmp, err := pool.CompareTextJSON("hello 世界", `{"models":["gpt-4o","claude-opus-5-5"],"sort_by_cost":true}`); err != nil || !strings.Contains(pcmp, "gpt-4o") {
		t.Fatalf("pool.CompareTextJSON failed: %s, %v", pcmp, err)
	}
}

// Copying wrappers aliases the owner and must never copy locks or finalizers.
func TestAliasedHandlesShareLifetime(t *testing.T) {
	pool, err := NewPool(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	copyPool := *pool
	counter, err := copyPool.Open("gpt-4o", true)
	if err != nil {
		t.Fatal(err)
	}
	copyCounter := *counter
	stream, err := copyCounter.Stream()
	if err != nil {
		t.Fatal(err)
	}
	copyStream := *stream
	copyPool.Close()
	if _, err := pool.Len(); err == nil {
		t.Fatal("pool alias remains open")
	}
	pool.Close()
	if n, err := copyCounter.TextTokens("hello world"); n != 2 || err != nil {
		t.Fatal(n, err)
	}
	counter.Close()
	if _, err := copyCounter.TextBatch(nil); err == nil {
		t.Fatal("counter alias remains open")
	}
	copyCounter.Close()
	if err := copyStream.Feed("hello"); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() { copyStream.Close(); close(done) }()
	stream.Close()
	<-done
	if _, err := stream.Tokens(); err == nil {
		t.Fatal("stream alias remains open")
	}
}

func TestZeroValueHandles(t *testing.T) {
	var c Counter
	var p CounterPool
	var s StreamCounter
	c.Close()
	p.Close()
	s.Close()
	if _, err := c.TextTokens("x"); err == nil {
		t.Fatal("uninitialized counter")
	}
	if _, err := p.Len(); err == nil {
		t.Fatal("uninitialized pool")
	}
	if _, err := s.Tokens(); err == nil {
		t.Fatal("uninitialized stream")
	}

	var nilC *Counter
	var nilP *CounterPool
	var nilS *StreamCounter
	nilC.Close()
	nilP.Close()
	nilS.Close()
	if _, err := nilC.TextTokens("x"); err == nil {
		t.Fatal("nil counter")
	}
	if _, err := nilP.Len(); err == nil {
		t.Fatal("nil pool")
	}
	if _, err := nilS.Tokens(); err == nil {
		t.Fatal("nil stream")
	}
}
