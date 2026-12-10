# frozen_string_literal: true

$LOAD_PATH.unshift(File.expand_path("../bindings/ruby/lib", __dir__))
require "lexcount"

def assert(cond, msg = "assertion failed")
  raise msg unless cond
end

models = Lexcount.models
assert(models.any? { |m| m["id"] == "gpt-4o" }, "missing gpt-4o")
assert(Lexcount.model_info("gpt-4o")["limits"]["context_window"] == 128_000)

Lexcount::Counter.open("gpt-4o", exact_text: true) do |c|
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

  prof = c.profile_request({
    system: [{ type: "text", text: "Be brief." }],
    messages: [{ role: "user", content: [{ type: "text", text: "Hello Ruby!" }] }]
  })
  assert(prof["total"] > 0 && prof["sections"].length >= 2 && prof["estimated_cost"])

  c.stream do |s|
    assert(s.push("hello") == 1)
    assert(s.push(" world") == 2)
    assert(s.tokens == 2)
    assert(s.cost_with_input(1000)["total_usd"].start_with?("0."))
    overflow_err = false
    begin
      s.cost_with_input(1 << 64)
    rescue Lexcount::Error
      overflow_err = true
    end
    assert(overflow_err, "cost_with_input accepted >= 2^64")
    assert(s.finish["tokens"] == 2)
    double_finish_err = false
    begin
      s.finish
    rescue Lexcount::Error => e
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

cmp = Lexcount.compare_text(["gpt-4o", "claude-opus-5-5"], "hello world", cache_read_tokens: 1, batch_pricing: true, sort_by_cost: true)
assert(cmp.length == 2 && cmp.all? { |r| r["tokens"] > 0 })

Lexcount::Counter.from_tokenizer_bytes("custom-rb", "tiktoken", "aGVsbG8= 0\nIHdvcmxk 1\n", pattern: '\s*\S+') do |custom|
  assert(custom.text("hello world")["tokens"] == 2)
end

png = File.binread(File.expand_path("fixtures/square.png", __dir__))
Lexcount::Counter.open("gpt-4o", exact_text: true) do |c|
  assert(c.image_bytes(png, detail: "low")["tokens"] == 85)
end

pool = Lexcount::CounterPool.new(".")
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
assert(Lexcount::Native.load.equal?(Lexcount::Native.load), "Native.load did not cache handle")

# Closed counter must reject even empty text_batch calls.
closed_err = false
begin
  pc.text_batch([])
rescue Lexcount::Error
  closed_err = true
end
assert(closed_err, "closed counter accepted empty text_batch")

# Embedded NUL bytes in metadata parameters must be rejected.
nul_err = false
begin
  Lexcount.model_info("gpt-4o\0extra")
rescue Lexcount::Error
  nul_err = true
end
assert(nul_err, "NUL byte in model ID was not rejected")

# Wave A Marathon Audit regressions: GC.compact safety, invalid UTF-8 rejection, calibration, block pool.open.
GC.compact if GC.respond_to?(:compact)
Lexcount::Counter.open("gpt-4o", exact_text: true) do |c|
  50.times do |i|
    s = "short #{i}"
    GC.compact if (i % 10).zero? && GC.respond_to?(:compact)
    assert(c.text(s)["tokens"] >= 2)
  end
  bad_utf8 = "\xFF\xFE".dup.force_encoding(Encoding::UTF_8)
  utf8_err = false
  begin
    c.text(bad_utf8)
  rescue Lexcount::Error
    utf8_err = true
  end
  assert(utf8_err, "invalid UTF-8 string was not rejected")
end

Lexcount::Counter.open("claude-opus-5-5") do |claude|
  cal = { model: "claude-opus-5-5", method: claude.text("")["method"], observed_tokens: 5, proxy_tokens: 2 }
  assert(claude.text("a", calibration: cal)["tokens"] == 3)
end

Lexcount::CounterPool.open(".") do |p2|
  res = p2.open("gpt-4o", exact_text: true) { |c| c.text("hello world")["tokens"] }
  assert(res == 2)
end

puts "Ruby native binding passed"
