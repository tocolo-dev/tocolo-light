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
		mode := map[string]V1Mode{"fast": V1Fast, "full": V1Full, "balanced": V1Balanced, "tiny": V1Tiny}[spelling]
		e, err := NewV1(model, mode)
		if err != nil {
			t.Fatal(err)
		}
		got, err := e.Estimate(text)
		if err != nil || got != (V1Estimate{tokens, sampled, total, family, mode, "estimate", "tocolo-light-v1"}) ||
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
	t.Logf("Go OK · %d v1 vectors", rows)
}

func TestV3Contract(t *testing.T) {
	data, err := os.ReadFile("../../tests/contract-v3.tsv")
	if err != nil {
		t.Fatal(err)
	}
	modes := map[string]Mode{"selective": Selective, "balanced": Balanced, "full": Full, "fast": Fast, "tiny": Tiny}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 100 {
		t.Fatalf("expected 100 v3 rows, got %d", len(lines))
	}
	for i, line := range lines {
		var model, spelling, input, family string
		var repeats, sampled, total, cut int
		var tokens, full, limit, chat uint64
		var spread TokenRange
		if _, err := fmt.Sscan(line, &model, &spelling, &input, &repeats, &family, &tokens, &sampled, &total,
			&full, &spread.Low, &spread.Median, &spread.High, &limit, &cut, &chat); err != nil {
			t.Fatal(err)
		}
		part, err := hex.DecodeString(strings.TrimPrefix(input, "-"))
		if err != nil {
			t.Fatal(err)
		}
		text := strings.Repeat(string(part), repeats)
		mode, ok := modes[spelling]
		if !ok {
			t.Fatalf("invalid mode %s", spelling)
		}
		est, err := New(model, mode)
		if err != nil {
			t.Fatal(err)
		}
		got, err := est.Estimate(text)
		if err != nil || got != (Estimate{tokens, sampled, total, family, mode, "estimate", "tocolo-light-v3"}) {
			t.Fatalf("estimate row %d: %+v, %v", i, got, err)
		}
		if batch, err := est.TokensBatch([]string{text}); err != nil || len(batch) != 1 || batch[0] != tokens {
			t.Fatalf("batch row %d: %v", i, err)
		}
		stream := est.Stream()
		if n, err := stream.Push(text); err != nil || n != full {
			t.Fatalf("stream row %d: %d, %v", i, n, err)
		}
		if r, err := TokensRange(text, mode); err != nil || r != spread {
			t.Fatalf("range row %d: %+v, %v", i, r, err)
		}
		if n, err := est.PrefixWithinTokens(text, limit); err != nil || n != cut {
			t.Fatalf("prefix row %d: %d, %v", i, n, err)
		}
		if n, err := est.ChatTokens([]Message{{Role: "user", Content: text}}); err != nil || n != chat {
			t.Fatalf("chat row %d: %d, %v", i, n, err)
		}
	}
}

func TestInvalid(t *testing.T) {
	if _, err := NewV1("unknown", V1Balanced); err == nil {
		t.Fatal("unknown v1 model")
	}
	if _, err := NewV1("gpt-4o", 4); err == nil {
		t.Fatal("invalid v1 mode")
	}
	if _, err := (V1Estimator{}).Estimate("\xff"); err == nil {
		t.Fatal("invalid UTF-8")
	}
	if n, err := (V1Estimator{}).Tokens("hello world"); err != nil || n != 2 {
		t.Fatal("default v1")
	}
	if _, err := New("unknown", Selective); err == nil {
		t.Fatal("unknown model")
	}
	if _, err := New("gpt-4o", 5); err == nil {
		t.Fatal("invalid mode")
	}
	if _, err := (Estimator{}).Estimate("\xff"); err == nil {
		t.Fatal("invalid UTF-8 unified")
	}
	if ok, err := (Estimator{}).Fits("\xff", 0); ok || err == nil {
		t.Fatalf("invalid input accepted by Fits: %v, %v", ok, err)
	}
}

func TestIncompatibleABI(t *testing.T) {
	// Simulate the version probe at package initialization, before any
	// constructors have run. Zero values must also reject native calls.
	original := abiCompatible
	abiCompatible = false
	defer func() { abiCompatible = original }()
	check := func(_ any, err error) {
		t.Helper()
		if err != ErrIncompatibleABI {
			t.Fatalf("expected ErrIncompatibleABI, got %v", err)
		}
	}
	check(New("gpt-4o", Selective))
	check(NewLoose("other", Full))
	check(NewUniversal(Full))
	check(NewV1("gpt-4o", V1Balanced))
	check(NewMedia("gpt-6-astra"))
	check(TokensRange("a", Full))
	check(TokensRangeBatch(nil, Full))
	e, v1, media := Estimator{}, V1Estimator{}, MediaEstimator{}
	if e.Family() != "" || v1.Family() != "" || media.Profile() != "" ||
		e.ChatOverhead() != (ChatOverhead{}) || e.ToolOverhead() != (ToolOverhead{}) {
		t.Fatal("unexpected metadata for incompatible ABI")
	}
	if ok, err := e.Fits("a", 100); ok || err != ErrIncompatibleABI {
		t.Fatalf("incompatible ABI accepted by Fits: %v, %v", ok, err)
	}
	check(v1.Tokens("a"))
	check(e.TokensBatch(nil))
	check(e.Truncate("a", 1))
	check(e.TruncateAt("a", 1, SplitWord))
	check(e.Chunks("a", 1, SplitWord))
	check(e.ChatTokens(nil))
	check(e.ToolsTokens(nil))
	check(e.FitMessages(nil, 1, 0))
	check(e.Resume("a", 1))
	s := e.Stream()
	check(s.Tokens())
	check(s.Push("b"))
	check(e.Prepare("a"))
	f := Fragment{}
	check(f.Join(f))
	check(f.Splice("a", f))
	check(f.AveragedTokens())
	check(media.Image(1, 1, DetailHigh))
	check(media.Audio(1, 1))
	check(media.Video(1, 1, 1, DetailHigh, false))
}

func TestRequestBatchBoundaries(t *testing.T) {
	e, err := New("gpt", Selective)
	if err != nil {
		t.Fatal(err)
	}
	count := func(s string) uint64 {
		n, err := e.Tokens(s)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	chat, tool := e.ChatOverhead(), e.ToolOverhead()
	wantChat, wantTools := uint64(chat.ReplyPrimer), uint64(tool.Base)
	fields := []string{"", "x", "短\x00段落", strings.Repeat("a", 4096), strings.Repeat("b", 4097)}
	var messages []Message
	var tools []Tool
	var texts []string
	for i := 0; i < 773; i++ {
		role, text := fmt.Sprint(i), fields[i%len(fields)]
		if i%25 == 0 {
			role = strings.Repeat("β", 40)
		}
		name := "alice"
		messages = append(messages, Message{Role: role, Content: text, Name: name})
		tools = append(tools, Tool{Name: name, Description: text, ParametersJSON: "{}"})
		texts = append(texts, text)
		wantChat += uint64(chat.PerMessage+chat.PerName) + count(role) + count(text) + count(name)
		wantTools += uint64(tool.PerTool) + count(name) + count(text) + count("{}")
	}
	// Force multiple count-limited and byte-limited tiles between scalar calls.
	for i := 0; i < 520; i++ {
		texts = append(texts, fields[3])
	}
	got, err := e.TokensBatch(texts)
	if err != nil || len(got) != len(texts) {
		t.Fatalf("batch: %v", err)
	}
	for i, n := range got {
		if n != count(texts[i]) {
			t.Fatalf("wrong result at index %d", i)
		}
	}
	if n, err := e.ChatTokens(messages); err != nil || n != wantChat {
		t.Fatalf("chat: got %d want %d, %v", n, wantChat, err)
	}
	if plan, err := e.FitMessages(messages, wantChat, 1); err != nil || plan.TotalTokens != wantChat || plan.DroppedCount != 0 {
		t.Fatalf("fit: %+v, %v", plan, err)
	}
	if n, err := e.ToolsTokens(tools); err != nil || n != wantTools {
		t.Fatalf("tools: got %d want %d, %v", n, wantTools, err)
	}
	messages[len(messages)-1].Role = "\xff"
	tools[len(tools)-1].ParametersJSON = "\xff"
	if n, err := e.ChatTokens(messages); err == nil || n != 0 {
		t.Fatalf("returned partial chat count %d, %v", n, err)
	}
	if n, err := e.ToolsTokens(tools); err == nil || n != 0 {
		t.Fatalf("returned partial tool count %d, %v", n, err)
	}
}

func TestUnified(t *testing.T) {
	for _, mode := range []Mode{Selective, Balanced, Fast, Full, Tiny} {
		e, err := New("claude-modern", mode)
		if err != nil {
			t.Fatal(err)
		}
		got, err := e.Estimate("hello world from Go unified!")
		if err != nil || got.Family != "claude-modern" || got.Method != Method ||
			got.Mode != mode || got.Tokens == 0 || got.Sampled() {
			t.Fatalf("unexpected unified estimate: %+v %v", got, err)
		}
	}
	e, err := New("gpt-4o", Selective)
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
	if _, err := e.Truncate("\xff", 5); err == nil {
		t.Fatal("expected invalid UTF-8 error")
	}
	fullEst, err := New("gpt-4o", Full)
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
	otherEst, _ := New("claude-modern", Full)
	otherFrag, _ := otherEst.Prepare("hi")
	if _, err := fa.Join(otherFrag); err == nil {
		t.Fatal("expected cross-family join error")
	}
	u, err := NewUniversal(Selective)
	if err != nil || u.Family() != "universal" {
		t.Fatalf("unexpected universal: %v %v", u.Family(), err)
	}
	if n, err := u.Tokens("hello world"); err != nil || n < 2 {
		t.Fatalf("universal tokens: %d %v", n, err)
	}
	if loose1, err := NewLoose("gpt-6-2027", Selective); err != nil || loose1.Family() != "o200k" {
		t.Fatalf("loose gpt: %v %v", loose1.Family(), err)
	}
	if loose2, err := NewLoose("unknown-2028", Selective); err != nil || loose2.Family() != "universal" {
		t.Fatalf("loose fallback: %v %v", loose2.Family(), err)
	}
	if sh, err := New("gemini", Selective); err != nil || sh.Family() != "gemini4" {
		t.Fatalf("shorthand gemini: %v %v", sh.Family(), err)
	}
	chatTok, err := e.ChatTokens([]Message{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "hello world", Name: "alice"},
	})
	if err != nil || chatTok <= 10 {
		t.Fatalf("chat tokens: %d %v", chatTok, err)
	}
	if zero, err := e.ChatTokens(nil); err != nil || zero != 0 {
		t.Fatalf("empty chat: %d %v", zero, err)
	}
	mgpt, err := NewMedia("gpt-6-astra")
	if err != nil || mgpt.Profile() != "gpt-6" {
		t.Fatalf("media gpt-6: %v %v", mgpt.Profile(), err)
	}
	img, err := mgpt.Image(2048, 2048, DetailHigh)
	if err != nil || img.Image != 3000 || img.Total() != 3000 {
		t.Fatalf("media image: %+v %v", img, err)
	}
	if _, err := NewMedia("o200k"); err == nil {
		t.Fatal("expected unsupported media model error")
	}
	if fm, err := ForModel("gpt-6-2027", Selective); err != nil || fm.Family() != "o200k" {
		t.Fatalf("ForModel gpt: %v %v", fm, err)
	}
	if fm2, err := ForModel("unknown-2028", Selective); err != nil || fm2.Family() != "universal" {
		t.Fatalf("ForModel fallback: %v %v", fm2, err)
	}
	rng, err := TokensRange("hello world 中文🚀", Selective)
	if err != nil || rng.Low == 0 || rng.Low > rng.Median || rng.Median > rng.High {
		t.Fatalf("TokensRange: %+v %v", rng, err)
	}
	wt, err := e.TruncateAt("alpha beta gamma delta epsilon", 3, SplitWord)
	if err != nil || len(wt) == 0 {
		t.Fatalf("TruncateAt: %q %v", wt, err)
	}
	cks, err := e.Chunks("one two three four five six seven eight nine ten eleven twelve", 4, SplitWord)
	if err != nil || len(cks) < 2 {
		t.Fatalf("Chunks: %v %v", cks, err)
	}
	ovCks, err := e.ChunksWith("one two three four five six seven eight nine ten eleven twelve", 4, 2, SplitWord)
	if err != nil || len(ovCks) <= len(cks) {
		t.Fatalf("ChunksWith overlap: %v %v", ovCks, err)
	}
	if emptyBatch, err := e.TokensBatch(nil); err != nil || len(emptyBatch) != 0 {
		t.Fatalf("empty TokensBatch: %v %v", emptyBatch, err)
	}
	batch, err := e.TokensBatch([]string{"hello", "world", ""})
	if err != nil || len(batch) != 3 || batch[0] == 0 || batch[1] == 0 || batch[2] != 0 {
		t.Fatalf("TokensBatch: %v %v", batch, err)
	}
	many := make([]string, 300)
	for i := range many {
		if i%3 == 0 {
			many[i] = fmt.Sprintf("short #%d", i)
		} else if i%3 == 1 {
			many[i] = strings.Repeat("中文🚀 ", 20) + fmt.Sprintf("%d", i)
		} else {
			many[i] = strings.Repeat("word ", 140) + fmt.Sprintf("%d", i)
		}
	}
	manyOut, err := e.TokensBatch(many)
	if err != nil || len(manyOut) != len(many) {
		t.Fatalf("multi-tile TokensBatch: len=%d err=%v", len(manyOut), err)
	}
	for i, s := range many {
		wantTok, err := e.Tokens(s)
		if err != nil || manyOut[i] != wantTok {
			t.Fatalf("TokensBatch[%d]: got=%d want=%d err=%v", i, manyOut[i], wantTok, err)
		}
	}
	if _, err := e.TokensBatch([]string{"ok", "\xff"}); err == nil {
		t.Fatal("expected invalid UTF-8 error in TokensBatch")
	}
	if emptyRng, err := TokensRangeBatch(nil, Selective); err != nil || len(emptyRng) != 0 {
		t.Fatalf("empty TokensRangeBatch: %v %v", emptyRng, err)
	}
	rngBatch, err := TokensRangeBatch(many, Selective)
	if err != nil || len(rngBatch) != len(many) {
		t.Fatalf("multi-tile TokensRangeBatch: len=%d err=%v", len(rngBatch), err)
	}
	for i, s := range many {
		wantRng, err := TokensRange(s, Selective)
		if err != nil || rngBatch[i] != wantRng {
			t.Fatalf("TokensRangeBatch[%d]: got=%+v want=%+v err=%v", i, rngBatch[i], wantRng, err)
		}
	}
	if _, err := TokensRangeBatch([]string{"ok", "\xff"}, Selective); err == nil {
		t.Fatal("expected invalid UTF-8 error in TokensRangeBatch")
	}
	if _, err := TokensRangeBatch([]string{"ok"}, 5); err == nil {
		t.Fatal("expected invalid mode error in TokensRangeBatch")
	}
	toh := e.ToolOverhead()
	if toh.Base != 12 || toh.PerTool != 8 {
		t.Fatalf("unexpected ToolOverhead: %+v", toh)
	}
	tt, err := e.ToolsTokens([]Tool{{Name: "get_weather", Description: "Get weather", ParametersJSON: `{"type":"object"}`}})
	if err != nil || tt <= 20 {
		t.Fatalf("ToolsTokens: %d %v", tt, err)
	}
	if emptyTT, err := e.ToolsTokens(nil); err != nil || emptyTT != 0 {
		t.Fatalf("empty ToolsTokens: %d %v", emptyTT, err)
	}
	fitMsgs := []Message{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "Old message one with extra words."},
		{Role: "assistant", Content: "Old reply one with extra words."},
		{Role: "user", Content: "Latest question."},
	}
	pairTok, err := e.ChatTokens([]Message{fitMsgs[0], fitMsgs[3]})
	if err != nil {
		t.Fatalf("ChatTokens pair: %v", err)
	}
	fp, err := e.FitMessages(fitMsgs, pairTok+1, 1)
	if err != nil || fp.KeptLeading != 1 || fp.DroppedCount != 2 || fp.KeptCount != 2 {
		t.Fatalf("FitMessages: %+v %v", fp, err)
	}
	m4o, err := NewMedia("gpt-4o")
	if err != nil || m4o.Profile() != "gpt-4o" {
		t.Fatalf("NewMedia gpt-4o: %v", err)
	}
	c4o, err := m4o.Image(1024, 1024, DetailHigh)
	if err != nil || c4o.Image != 765 {
		t.Fatalf("gpt-4o 1024x1024 high: %+v %v", c4o, err)
	}
	if _, err := e.ChunksWith("\xff", 0, 0, SplitChar); err == nil {
		t.Fatal("expected invalid UTF-8 error for zero-budget ChunksWith")
	}
	if _, err := e.ChunksWith("hello", 0, 0, SplitBoundary(99)); err == nil {
		t.Fatal("expected invalid split boundary error for zero-budget ChunksWith")
	}
	mgem, err := NewMedia("google/gemini-3-flash-preview")
	if err != nil {
		t.Fatalf("NewMedia gemini: %v", err)
	}
	if _, err := mgem.Audio(^uint64(0), 1); err == nil || !strings.Contains(err.Error(), "overflow") {
		t.Fatalf("expected overflow error, got: %v", err)
	}
	// Wave 12: zero-value safety & concurrent goroutines under -race.
	var zeroEst Estimator
	if zeroEst.Family() != "o200k" {
		t.Fatalf("zero Estimator family = %q", zeroEst.Family())
	}
	if n, err := zeroEst.Tokens("hello world"); err != nil || n != 2 {
		t.Fatalf("zero Estimator.Tokens: %d %v", n, err)
	}
	var absent *Stream
	if _, err := absent.Push("ignored"); err == nil {
		t.Fatal("nil stream accepted push")
	}
	if _, err := absent.Tokens(); err == nil {
		t.Fatal("nil stream accepted read")
	}
	var zeroStream Stream
	if _, err := zeroStream.Tokens(); err == nil {
		t.Fatal("expected error on uninitialized zero Stream.Tokens")
	}
	if _, err := zeroStream.Push("hi"); err == nil {
		t.Fatal("expected error on uninitialized zero Stream.Push")
	}
	var zeroFrag Fragment
	if n, err := zeroFrag.Tokens(); err != nil || n != 0 {
		t.Fatalf("zero Fragment.Tokens: %d %v", n, err)
	}
	if n, err := zeroFrag.Splice("hello world", zeroFrag); err != nil || n != 2 {
		t.Fatalf("zero Fragment.Splice: %d %v", n, err)
	}
	if n, err := fa.Splice("", fb); err != nil || n != want {
		t.Fatalf("Fragment.Splice empty insert: %d vs %d (%v)", n, want, err)
	}
	if _, err := fa.Splice("\xff", fb); err == nil {
		t.Fatal("expected invalid UTF-8 error for Fragment.Splice")
	}
	if _, err := fa.Splice("mid", otherFrag); err == nil {
		t.Fatal("expected cross-family error for Fragment.Splice")
	}
	done := make(chan error, 8)
	big := strings.Repeat("The quick brown fox jumps over 123 lazy dogs! 中文🚀\n", 100)
	wantBig, _ := e.Tokens(big)
	for g := 0; g < 8; g++ {
		go func() {
			for i := 0; i < 20; i++ {
				if got, err := e.Tokens(big); err != nil || got != wantBig {
					done <- fmt.Errorf("Tokens mismatch: %d vs %d (%v)", got, wantBig, err)
					return
				}
				if got, err := e.TokensBatch([]string{big, "short", ""}); err != nil || len(got) != 3 || got[0] != wantBig {
					done <- fmt.Errorf("TokensBatch mismatch: %v (%v)", got, err)
					return
				}
				if _, err := TokensRangeBatch([]string{big, "short"}, Selective); err != nil {
					done <- err
					return
				}
				if _, err := e.ChunksWith(big, 64, 8, SplitWord); err != nil {
					done <- err
					return
				}
			}
			done <- nil
		}()
	}
	for g := 0; g < 8; g++ {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	// Wave 23: saturating MediaCounts.Total, Fragment.Join overflow, and Splice cross-family check.
	maxMC := MediaCounts{Image: ^uint64(0) - 5, Audio: 100, Video: 50}
	if maxMC.Total() != ^uint64(0) {
		t.Fatalf("MediaCounts.Total did not saturate: %d", maxMC.Total())
	}
	bigF, err := e.Prepare("a ")
	if err != nil {
		t.Fatal(err)
	}
	overflowed := false
	for i := 0; i < 70; i++ {
		next, err := bigF.Join(bigF)
		if err != nil {
			overflowed = true
			break
		}
		bigF = next
	}
	if !overflowed {
		t.Fatal("expected Fragment.Join length overflow error")
	}
}
