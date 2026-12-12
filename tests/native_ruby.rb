# frozen_string_literal: true

installed = ARGV.delete("--installed")
unless installed
  $LOAD_PATH.unshift(File.expand_path("../bindings/ruby/lib", __dir__))
end
require "tocolo"

def assert(cond, msg = "assertion failed")
  raise msg unless cond
end

def assert_bad_argument(name)
  yield
  raise "accepted invalid #{name}"
rescue Tocolo::Error => error
  assert(error.message.include?(name), error.message)
end

def assert_unique_handle(owner)
  [:dup, :clone].each do |method|
    begin
      owner.public_send(method)
      raise "accepted #{method} for a native handle"
    rescue TypeError
      # Rejected copies must never take ownership of the original handle.
    end
  end
end

class FramedString < String
  def bytesize
    raise "unexpected size callback"
  end
end

if (cache = ENV["TOCOLO_TEST_CACHE"]) && !cache.empty?
  pair = Tocolo::Counter.new("nlpai-lab/KURE-Reranker-nano", cache: cache, exact_text: true)
  begin
    query = FramedString.new("한글[SEP]")
    document = FramedString.new("<s>\t</s>\0<mask>")
    count = pair.rerank_pair(query, document)
    assert(count["tokens"] == 15 && count["quality"] == "exact")
    assert(count == pair.count(op: "rerank_pair", query: String.new(query), document: String.new(document)))
    assert_bad_argument("document") { pair.rerank_pair("", "\xff".dup.force_encoding("UTF-8")) }
  ensure
    pair.close
  end
  assert_bad_argument("closed") { pair.rerank_pair("", "") }
end

models = Tocolo.models
assert(models.any? { |m| m["id"] == "gpt-4o" }, "missing gpt-4o")
assert(Tocolo.model_info("gpt-4o")["limits"]["context_window"] == 128_000)

Tocolo::Counter.open("gpt-4o", exact_text: true) do |c|
  assert_unique_handle(c)
  assert_bad_argument("rerank pair") { c.rerank_pair("query", "doc") }
  GC.start
  ["hi", "hi\0👋", "東京\0", ""].each do |doc|
    assert(c.recount(doc) == c.text(doc))
  end
  framed = FramedString.new("hello world")
  assert(c.text_tokens(framed) == 2)
  assert(c.text_batch([framed, "", framed]) == [2, 0, 2])
  assert(c.text("hello")["method"].frozen?)
  assert(c.text("hello world")["tokens"] == 2)
  assert(c.text("")["tokens"] == 0)
  assert(c.text_batch(["", "hello world", "こんにちは"])[0, 2] == [0, 2])
  assert(c.fits("hello world", 2) == true)
  assert(c.fits("hello world", 1) == false)
  assert(c.truncate("hello world", 1) == "hello")
  assert(c.token_spans("hello world") == [[0, 5], [5, 11]])
  assert(c.text_with_special("hello <|endoftext|> world", "allow_all")["tokens"] == 4)
  assert(c.text_with_special("hello <|endoftext|> world", "ordinary_only")["tokens"] > 4)
  samp = c.estimate_sampled("hello world")
  assert(samp["tokens"] == 2 && samp["lower_bound_95"] == 2 && samp["upper_bound_95"] == 2 && samp["exact_fallback"] == true)
  f_samp = c.estimate_file_sampled(File.expand_path("../README.md", __dir__))
  assert(f_samp["tokens"] > 100 && f_samp["lower_bound_95"] <= f_samp["tokens"] && f_samp["tokens"] <= f_samp["upper_bound_95"])
  ctx_s = c.check_context_sampled("hello world", 100)
  assert(ctx_s["estimate"]["tokens"] == 2 && ctx_s["context"]["fits"] == true)
  assert_bad_argument("provisional") { c.check_context_sampled("hello", provisional: "false") }
  assert_bad_argument("provisional") { c.check_context_sampled("hello", provisional: 0) }
  assert_bad_argument("texts") { c.text_batch(nil) }
  assert_bad_argument("requests") { c.count_requests_batch(nil) }
  assert(c.text_batch([].each) == [])

  prof = c.profile_request({
    system: [{ type: "text", text: "Be brief." }],
    messages: [{ role: "user", content: [{ type: "text", text: "Hello Ruby!" }] }]
  })
  assert(prof["total"] > 0 && prof["sections"].length >= 2 && prof["estimated_cost"])

  c.stream do |s|
    assert_unique_handle(s)
    assert(s.push("hello") == 1)
    assert(s.push(" world") == 2)
    assert(s.tokens == 2)
    assert(s.cost_with_input(1000)["total_usd"].start_with?("0."))
    overflow_err = false
    begin
      s.cost_with_input(1 << 64)
    rescue Tocolo::Error
      overflow_err = true
    end
    assert(overflow_err, "cost_with_input accepted >= 2^64")
    assert(s.finish["tokens"] == 2)
    double_finish_err = false
    begin
      s.finish
    rescue Tocolo::Error => e
      double_finish_err = e.message.include?("already finished")
    end
    assert(double_finish_err, "stream accepted double finish")
    s.reset
    assert(s.tokens == 0)
    emoji = "🚀".b
    s.push_bytes(emoji.byteslice(0, 2))
    assert(s.push_bytes(emoji.byteslice(2, 2)) >= 1)
  end
end

cmp = Tocolo.compare_text(["gpt-4o", "claude-opus-5-5"], "hello world", cache_read_tokens: 1, batch_pricing: true, sort_by_cost: true)
assert(cmp.length == 2 && cmp.all? { |r| r["tokens"] > 0 })

Tocolo::Counter.from_tokenizer_bytes("custom-rb", "tiktoken", "aGVsbG8= 0\nIHdvcmxk 1\n", pattern: '\s*\S+') do |custom|
  assert(custom.text("hello world")["tokens"] == 2)
end

png = File.binread(File.expand_path("fixtures/square.png", __dir__))
Tocolo::Counter.open("gpt-4o", exact_text: true) do |c|
  assert(c.image_bytes(png, detail: "low")["tokens"] == 85)
end

pool = Tocolo::CounterPool.new(".")
assert_unique_handle(pool)
assert_bad_argument("exact_text") { Tocolo::Counter.open("gpt-4o", exact_text: "false") { } }
assert_bad_argument("exact_text") { pool.open("gpt-4o", exact_text: "false") { } }
assert_bad_argument("exact_text") { pool.preload(["gpt-4o"], exact_text: "false") }
pool.preload(["gpt-4o"], exact_text: true)
assert(pool.len == 0)
assert(pool.evict("gpt-4o") == false)
pool.clear
pc = pool.open("gpt-4o", exact_text: true)
assert(pc.text("hello world")["tokens"] == 2)
assert(pc.text_batch([]) == [])
pc.close
pool.close

# Repeated Native.load calls must reuse the cached Fiddle handle.
assert(Tocolo::Native.load.equal?(Tocolo::Native.load), "Native.load did not cache handle")

# Closed counter must reject even empty text_batch calls.
closed_err = false
begin
  pc.text_batch([])
rescue Tocolo::Error
  closed_err = true
end
assert(closed_err, "closed counter accepted empty text_batch")

# Embedded NUL bytes in metadata parameters must be rejected.
nul_err = false
begin
  Tocolo.model_info("gpt-4o\0extra")
rescue Tocolo::Error
  nul_err = true
end
assert(nul_err, "NUL byte in model ID was not rejected")

# Wave A Marathon Audit regressions: GC.compact safety, invalid UTF-8 rejection, calibration, block pool.open.
GC.compact if GC.respond_to?(:compact)
Tocolo::Counter.open("gpt-4o", exact_text: true) do |c|
  50.times do |i|
    s = "short #{i}"
    GC.compact if (i % 10).zero? && GC.respond_to?(:compact)
    assert(c.text(s)["tokens"] >= 2)
  end
  bad_utf8 = "\xFF\xFE".dup.force_encoding(Encoding::UTF_8)
  utf8_err = false
  begin
    c.text(bad_utf8)
  rescue Tocolo::Error
    utf8_err = true
  end
  assert(utf8_err, "invalid UTF-8 string was not rejected")
end

Tocolo::Counter.open("claude-opus-5-5") do |claude|
  cal = { model: "claude-opus-5-5", method: claude.text("")["method"], observed_tokens: 5, proxy_tokens: 2 }
  assert(claude.text("a", calibration: cal)["tokens"] == 3)
end

Tocolo::CounterPool.open(".") do |p2|
  res = p2.open("gpt-4o", exact_text: true) { |c| c.text("hello world")["tokens"] }
  assert(res == 2)
end

# Deep Audit Wave 4 regressions: full 39/39 Counter parity (*_file, chat, responses, batch, plan), Pathname, UTF-8 guards, RW concurrency.
require "pathname"
fixtures_dir = Pathname.new(File.expand_path("fixtures", __dir__))
Tocolo::Counter.open("gpt-4o", exact_text: true) do |c|
  assert(c.image(1024, 1024, detail: "high")["tokens"] == 765)
  assert(c.image_file(fixtures_dir.join("square.png"), detail: "low") == c.image_bytes(png, detail: "low"))
  assert(c.pdf_file(fixtures_dir.join("two-pages.pdf"))["pages"] == 2)
  assert(c.video(2000, fps: 1.0, width: 1024, height: 1024, detail: "high")["tokens"] == 1530)
  assert(c.plan_batch([3, 1], max_tokens: 4, max_items: 2) == [{ "items" => [0, 1], "tokens" => 4 }])
  pb_cost = c.plan_batch_with_costs([10, 10, 10], [600, 600, 400], 1000, max_tokens: 100, max_items: 10)
  assert(pb_cost.length == 2 && pb_cost[0]["cost_trillionths_usd"] == "600")
  reqs = [
    { messages: [{ role: "user", content: [{ type: "text", text: "hello " * 15 }] }] },
    { messages: [{ role: "user", content: [{ type: "text", text: "world " * 15 }] }] }
  ]
  assert(c.count_requests_batch(reqs).length == 2)
  assert(c.trim_requests_batch(reqs, max_tokens: 12, truncate_last: true).all? { |r| r["count"]["total"] <= 12 })
  assert(c.chat({ messages: [{ role: "user", content: "hello" }] })["tokens"] > 0)
  assert(c.chat_detailed({ messages: [{ role: "user", content: "hello" }] })["total"] > 0)
  assert(c.openai_responses({ instructions: "Terse", input: "hello world" })["total"] > 2)

  bad_str = "\xFF\xFE".dup.force_encoding(Encoding::UTF_8)
  %i[fits truncate chunks token_spans].each do |m|
    raised = false
    begin
      m == :token_spans ? c.token_spans(bad_str) : c.public_send(m, bad_str, 5)
    rescue Tocolo::Error
      raised = true
    end
    assert(raised, "#{m} accepted invalid UTF-8")
  end
  bare_str_err = false
  begin
    c.plan_batch("1234", max_tokens: 10, max_items: 4)
  rescue Tocolo::Error
    bare_str_err = true
  end
  assert(bare_str_err, "plan_batch accepted bare String")

  threads = 4.times.map do
    Thread.new { 25.times { assert(c.text("hello world")["tokens"] == 2) } }
  end
  threads.each(&:join)
end

Tocolo::Counter.open("gpt-realtime-2.1") do |rt|
  wav_path = fixtures_dir.join("silence.wav")
  assert(rt.audio(24_000, 24_000, "output")["tokens"] == 20)
  assert(rt.wav_file(wav_path, "input")["tokens"] == 1)
  assert(rt.audio_file(wav_path, "input") == rt.audio_bytes(File.binread(wav_path), "input"))
end

Tocolo::Counter.open("gemini-embedding-2") do |embedding|
  payload = { content: { parts: [
    { text: "hello" }, { inlineData: { mimeType: "image/png", data: [png].pack("m0") } }
  ] } }
  detailed = embedding.gemini_request_detailed(payload)
  assert(detailed["breakdown"]["images"] == 258 && detailed["breakdown"]["framing"] == 0)
  assert(embedding.gemini_request(payload)["tokens"] == embedding.text("hello")["tokens"] + 258)
end

Tocolo::Counter.open("claude-haiku-4-5-20251001") do |anth|
  req = { messages: [{ role: "user", content: "hello" }], max_tokens: 64 }
  assert(anth.anthropic_messages(req)["tokens"] > 0)
  assert(anth.anthropic_messages_detailed(req)["total"] > 0)
  assert(anth.user_message("hello")["tokens"] > 0)
end

# Shared cross-binding contract fixture (`tests/fixtures/binding_contract.json`).
contract = JSON.parse(File.read(fixtures_dir.join("binding_contract.json")))
contract["text_cases"].each do |tc|
  Tocolo::Counter.open(tc["model"], exact_text: true) do |cc|
    r = cc.text(tc["text"])
    assert(r["tokens"] == tc["tokens"] && r["quality"] == tc["quality"] && r["unit"] == tc["unit"])
    assert(r == cc.count({ op: "text", text: tc["text"] }))
    assert(cc.estimate_sampled(tc["text"])["tokens"] == tc["tokens"])
  end
end
contract["vision_cases"].each do |vc|
  Tocolo::Counter.open(vc["model"]) do |cc|
    r = cc.image(vc["width"], vc["height"], detail: vc["detail"])
    assert(r["tokens"] == vc["tokens"] && r["unit"] == vc["unit"])
  end
end
contract["audio_cases"].each do |ac|
  Tocolo::Counter.open(ac["model"]) do |cc|
    r = cc.audio(ac["frames"], ac["sample_rate"], ac["direction"])
    assert(r["tokens"] == ac["tokens"] && r["unit"] == ac["unit"])
  end
end
contract["capabilities_cases"].each do |cap|
  cobj = Tocolo.model_info(cap["model"])["capabilities"]
  assert(cobj["raw_text"]["quality_with_cache"] == cap["quality_with_cache"]) if cap.key?("quality_with_cache")
  assert(cobj["raw_text"]["quality_without_cache"] == cap["quality_without_cache"]) if cap.key?("quality_without_cache")
  assert(cobj["bundled_pricing"] == cap["bundled_pricing"]) if cap.key?("bundled_pricing")
  assert(cobj["has_limits"] == cap["has_limits"]) if cap.key?("has_limits")
  assert(cobj["vision"]["processor_revision"] == cap["vision_revision"]) if cap.key?("vision_revision")
  assert(cobj["audio"]["input"]["unit"] == cap["audio_input_unit"]) if cap.key?("audio_input_unit")
end
contract["stream_feed_cases"].each do |sc|
  Tocolo::Counter.open(sc["model"], exact_text: true) do |cc|
    cc.stream do |st|
      sc["chunks"].each { |ch| st.feed(ch) }
      assert(st.tokens == sc["expected_tokens"])
      assert(st.stats["unit"] == "tokens")
      assert(st.finish["tokens"] == sc["expected_tokens"])
    end
    cc.stream do |stb|
      sc["chunks"].each { |ch| stb.feed_bytes(ch.b) }
      assert(stb.finish["tokens"] == sc["expected_tokens"])
    end
  end
end
contract["remote_context_cases"].each do |rc|
  Tocolo::Counter.open(rc["model"], exact_text: true) do |cc|
    err = false
    begin
      cc.openai_responses(rc["request"])
    rescue Tocolo::Error
      err = true
    end
    assert(err, "expected remote context rejection without prior_tokens")
    res = cc.openai_responses(rc["request"], prior_tokens: rc["prior_tokens"])
    assert(res["total"] >= rc["min_total"])
  end
end

# Wave 4 binary FFI fast-path parity & edge-case tests.
Tocolo::Counter.open("gpt-4o", exact_text: true) do |w4|
  ["", "hello world", "hello 世界 🚀\nsecond line.\n\nthird paragraph.", "a\0b"].each do |sample|
    assert(w4.fits(sample, 100) == w4.count({ op: "fits", text: sample, budget: 100 }))
    assert(w4.fits(sample, 1) == w4.count({ op: "fits", text: sample, budget: 1 }))
    assert(w4.truncate(sample, 3) == w4.count({ op: "truncate", text: sample, budget: 3 }))
    assert(w4.token_spans(sample) == w4.count({ op: "token_spans", text: sample }))
    assert(w4.chunks(sample, 3) == w4.count({ op: "chunks", text: sample, budget: 3 }))
    assert(w4.chunks(sample, 1000) == w4.count({ op: "chunks", text: sample, budget: 1000 }))
    %w[token line paragraph sentence].each do |bnd|
      assert(
        w4.chunk_with(sample, max_tokens: 4, overlap_tokens: 1, boundary: bnd) ==
          w4.count({ op: "chunk_with", text: sample, options: { max_tokens: 4, overlap_tokens: 1, boundary: bnd } })
      )
    end
  end
  sp_text = "hello <|endoftext|> world"
  %w[default ordinary_only allow_all].each do |mode|
    assert(w4.text_with_special(sp_text, mode) == w4.count({ op: "text_with_special", text: sp_text, special: mode }))
  end
  w4.stream do |ws|
    assert(ws.counters == { "total_bytes" => 0, "chunk_count" => 0 })
    ws.feed("hello")
    ws.feed(" 世界")
    assert(ws.counters == { "total_bytes" => "hello 世界".bytesize, "chunk_count" => 2 })
    assert(ws.finish["tokens"] == w4.text("hello 世界")["tokens"])
  end
end
assert(Tocolo.compare_text(%w[gpt-4o claude-opus-5-5], "hello 世界", sort_by_cost: true).length == 2)
Tocolo::CounterPool.open(".") do |wp|
  pcmp = wp.compare_text(%w[gpt-4o claude-opus-5-5], "hello 世界", sort_by_cost: true)
  assert(pcmp.length == 2 && pcmp.all? { |r| r["tokens"] > 0 })
end

saved = ENV.to_h.slice("TOCOLO_LIBRARY", "TOCOLO_LIB", "LEXCOUNT_LIBRARY")
begin
  ENV.delete("TOCOLO_LIBRARY")
  ENV.delete("TOCOLO_LIB")
  ENV["LEXCOUNT_LIBRARY"] = "obsolete"
  Tocolo::Native.load
  raise "legacy native override ignored"
rescue ArgumentError => error
  assert(error.message.include?("TOCOLO_LIBRARY"))
ensure
  ENV.delete("LEXCOUNT_LIBRARY")
  ENV.update(saved)
end

if installed
  # The installed gem has no native library of its own. Never search the
  # process working directory or the system loader's implicit default path.
  begin
    Tocolo::Native.default_library_path
    raise "expected an explicit library path for an installed gem"
  rescue Tocolo::Error => error
    assert(error.message.include?("TOCOLO_LIBRARY"))
  end
end

puts "Ruby native binding passed"
