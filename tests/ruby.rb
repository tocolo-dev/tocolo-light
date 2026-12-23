# frozen_string_literal: true

require "tocolo_light"

File.foreach(File.join(__dir__, "chat.tsv")) do |line|
  model, mode, chat, tools, raw = line.chomp.split("\t")
  payload = JSON.parse(raw)
  counter = TocoloLight::Estimator.new(model, mode: mode.to_sym)
  raise "multipart chat mismatch" unless counter.chat_tokens(payload["messages"]) == chat.to_i
  raise "tool schema mismatch" unless counter.tools_tokens(payload.fetch("tools", [])) == tools.to_i
end

rows = 0
File.foreach(File.join(__dir__, "contract.tsv")) do |line|
  model, mode, hex, repeat, family, tokens, sampled, total = line.chomp.split("\t")
  text = (hex == "-" ? "" : [hex].pack("H*")) * repeat.to_i
  estimator = TocoloLight::V1Estimator.new(model, mode: mode.to_sym)
  value = estimator.estimate(text)
  raise line unless value.family == family && value.mode == mode.to_sym &&
                    value.tokens == tokens.to_i && estimator.tokens(text) == value.tokens &&
                    value.total_bytes == total.to_i && value.sampled_bytes == sampled.to_i &&
                    value.sampled? == (sampled.to_i < total.to_i) &&
                    value.quality == "estimate" && value.method == "tocolo-light-v1"
  rows += 1
end
raise "missing fixtures" unless rows >= 64

current = File.readlines(File.join(__dir__, "contract-v3.tsv"))
raise "missing v3 fixtures" unless current.length == 100
current.each do |line|
  model, mode, hex, n, family, *values = line.chomp.split("\t")
  tokens, scored, total, full, low, median, high, limit, cut, chat = values.map(&:to_i)
  text = (hex == "-" ? "" : [hex].pack("H*")) * n.to_i
  estimator = TocoloLight::Estimator.new(model, mode: mode.to_sym)
  result = estimator.estimate(text)
  raise line unless result.family == family && result.mode == mode.to_sym &&
                    result.quality == "estimate" && result.method == "tocolo-light-v3" &&
                    result.tokens == tokens && result.sampled_bytes == scored && result.total_bytes == total
  raise line unless estimator.tokens_batch([text]) == [tokens]
  raise line unless estimator.stream.push(text) == full && estimator.prepare(text).tokens == full
  spread = TocoloLight.tokens_range(text, mode: mode.to_sym)
  raise line unless [spread.low, spread.median, spread.high] == [low, median, high]
  raise line unless estimator.prefix_within_tokens(text, limit) == cut
  raise line unless estimator.chat_tokens([{ role: "user", content: text }]) == chat
end

def invalid
  yield
  raise "expected ArgumentError"
rescue ArgumentError
  nil
end

invalid { TocoloLight::V1Estimator.new("unknown") }
invalid { TocoloLight::V1Estimator.new("o200k", mode: :other) }
invalid { TocoloLight::V1Estimator.new.estimate("\xff") }

TocoloLight::MODES.each do |mode|
  v3 = TocoloLight::Estimator.new("claude-modern", mode: mode)
  res = v3.estimate("hello world from Ruby!")
  raise "unified mismatch" unless res.family == "claude-modern" && res.mode == mode &&
                                  res.method == "tocolo-light-v3" && res.tokens > 0 && !res.sampled?
end
o = TocoloLight::Estimator.new("gpt-4o")
doc = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n" * 20
trunc = o.truncate(doc, 32)
raise "truncate failed" unless trunc.bytesize > 0 && trunc.bytesize < doc.bytesize && trunc.valid_encoding?
raise "fits failed" unless o.fits?("hello world", 2) && !o.fits?("hello world", 1)
full_tokens = TocoloLight::Estimator.new("gpt-4o", mode: :full).tokens(doc)
shared = o.stream
shared_chunk = doc * 40
4.times.map do
  Thread.new do
    8.times do
      shared.push(shared_chunk)
      raise "invalid checkpoint" unless shared.copy.tokens.positive?
    end
  end
end.each(&:value)
shared_expected = TocoloLight::Estimator.new("gpt-4o", mode: :full).tokens(shared_chunk * 32)
raise "lost a shared update" unless shared.tokens == shared_expected
[shared.dup, shared.clone, shared.copy].each do |branch|
  branch.push(shared_chunk)
  raise "checkpoint shared storage" unless shared.tokens == shared_expected
end
st = o.stream
prefix_tok = st.push(doc[0, 100])
cp = st.copy
raise "stream failed" unless st.push(doc[100..]) == full_tokens && cp.push(doc[100..]) == full_tokens
rst = o.resume(doc[0, 100], prefix_tok)
raise "resume failed" unless (rst.push(doc[100..]) - full_tokens).abs <= 1
invalid { o.resume("hello", 0) }
invalid { o.resume("", 1) }
fa = o.prepare(doc[0, 100])
fb = o.prepare(doc[100, 200])
fc = TocoloLight::Fragment.new(doc[300..], "gpt-4o")
joined = fa.join(fb).join(fc)
raise "fragment failed" unless joined.tokens == full_tokens && fa.splice(doc[100, 200], fc) == full_tokens
raise "averaged failed" unless (joined.averaged_tokens - full_tokens).abs <= 2
invalid { fa.join(TocoloLight::Fragment.new("hi", "claude-modern")) }
invalid { st.push("\xff") }
invalid { TocoloLight::Estimator.new("unknown") }
invalid { TocoloLight::Estimator.new("o200k", mode: :other) }
invalid { o.truncate("\xff", 5) }
u = TocoloLight::Estimator.new
raise "universal default failed" unless u.family == "universal" && u.tokens("hello world") >= 2
raise "shorthand failed" unless TocoloLight::Estimator.new("gpt").family == "o200k"
raise "loose gpt failed" unless TocoloLight::Estimator.for_model("gpt-6-2027").family == "o200k"
raise "loose fallback failed" unless TocoloLight::Estimator.for_model("future-unknown").family == "universal"
chat_tok = o.chat_tokens([{ role: "system", content: "Be concise." }, { role: "user", content: "hello world", name: "alice" }])
raise "chat failed" unless chat_tok > 10 && o.chat_tokens([]).zero?
mgpt = TocoloLight::MediaEstimator.new("gpt-6-astra")
raise "media image failed" unless mgpt.profile == "gpt-6" && mgpt.image(2048, 2048, detail: :high).image == 3000
m4o = TocoloLight::MediaEstimator.new("gpt-4o")
raise "media gpt-4o failed" unless m4o.profile == "gpt-4o" && m4o.image(1024, 1024, detail: :high).image == 765
raise "tool overhead failed" unless o.tool_overhead == [12, 8]
tt = o.tools_tokens([{ type: "function", function: { name: "get_weather", description: "Get weather", parameters: { type: "object" } } }])
raise "tools_tokens failed" unless tt > 20 && o.tools_tokens([]).zero?
fit_msgs = [
  { role: "system", content: "Be concise." },
  { role: "user", content: "Old message one with extra words." },
  { role: "assistant", content: "Old reply one with extra words." },
  { role: "user", content: "Latest question." }
]
fp = o.fit_messages(fit_msgs, o.chat_tokens([fit_msgs[0], fit_msgs[3]]) + 1)
raise "fit_messages default keep_leading failed" unless fp[:kept_leading] == 1 && fp[:dropped_count] == 2 && fp[:kept_count] == 2
# OpenAI/Anthropic nil content & multimodal content arrays in Ruby
raise "nil content failed" unless o.chat_tokens([{ role: "assistant", content: nil }]) == o.chat_tokens([{ role: "assistant", content: "" }])
mm_msgs = [{ role: "user", content: [{ type: "text", text: "hello world" }, { type: "image_url", image_url: { url: "https://example.com/a.png" } }] }]
raise "multimodal chat failed" unless o.chat_tokens(mm_msgs) == o.chat_tokens([{ role: "user", content: "hello world" }])
raise "multimodal fit failed" unless o.fit_messages(mm_msgs, 100, keep_leading: 0)[:total_tokens] == o.chat_tokens(mm_msgs)
# Ruby huge Bignum budgets (>2^64) must clamp instead of wrapping mod 2^64, and Symbol roles work
raise "huge prefix failed" unless o.prefix_within_tokens("hello", 1 << 100) == 5
raise "huge truncate failed" unless o.truncate("hello", 1 << 64) == "hello"
raise "huge chunks failed" unless o.chunks("hello world", 1 << 64, overlap_tokens: 1 << 64) == ["hello world"]
invalid { o.resume("hello", (1 << 64) + 2) }
raise "symbol role failed" unless o.chat_tokens([{ role: :user, content: "hello world" }]) == o.chat_tokens([{ role: "user", content: "hello world" }])
mgem = TocoloLight::MediaEstimator.new("google/gemini-3-flash-preview")
vid = mgem.video(320, 176, 10_000, detail: :auto, soundtrack: true)
raise "media video failed" unless vid.video == 660 && vid.audio == 250 && vid.total == 910
invalid { TocoloLight::MediaEstimator.new("o200k") }
invalid { mgpt.image(-1, 64) }
invalid { mgem.audio(-1, 16_000) }
invalid { mgem.video(320, 176, -1) }
begin
  o.chunks(123, 0)
  raise "non-string chunks should fail"
rescue TypeError
  # expected
end
tr = TocoloLight.tokens_range("hello world 中文🚀")
raise "tokens_range failed" unless tr.low > 0 && tr.low <= tr.median && tr.median <= tr.high
cks = o.chunks("one two three four five six seven eight nine ten", 4, boundary: :word)
raise "chunks failed" unless cks.length >= 2 && cks.join == "one two three four five six seven eight nine ten"
ov_cks = o.chunks("one two three four five six seven eight nine ten", 4, overlap_tokens: 2, boundary: :word)
raise "overlap chunks failed" unless ov_cks.length > cks.length
raise "empty batch failed" unless o.tokens_batch([]).empty?
raise "batch failed" unless o.tokens_batch(["hello world", "fn main() {}", ""]) == [2, o.tokens("fn main() {}"), 0]
many = Array.new(300) { |i| (i % 3).zero? ? "short ##{i}" : (i % 3 == 1 ? "中文🚀 #{i} " * 10 : "word " * 140 + i.to_s) }
raise "multi-tile batch failed" unless o.tokens_batch(many) == many.map { |s| o.tokens(s) }
invalid { o.tokens_batch(["ok", "\xff"]) }
raise "empty range batch failed" unless TocoloLight.tokens_range_batch([]).empty?
raise "multi-tile range batch failed" unless TocoloLight.tokens_range_batch(many) == many.map { |s| TocoloLight.tokens_range(s) }
invalid { TocoloLight.tokens_range_batch(["ok", "\xff"]) }
invalid { TocoloLight.tokens_range_batch(["ok"], mode: :other) }
# Wave 4 regressions: invalid UTF-8 on zero-budget chunks, non-Hash messages/tools, scalar JSON params
invalid { o.chunks("\xff", 0) }
begin
  o.chat_tokens([nil])
  raise "nil message should raise TypeError"
rescue TypeError
  # expected
end
begin
  o.tools_tokens([nil])
  raise "nil tool should raise TypeError"
rescue TypeError
  # expected
end
begin
  o.fit_messages([nil], 100)
  raise "nil fit message should raise TypeError"
rescue TypeError
  # expected
end
raise "scalar tool params failed" unless o.tools_tokens([{ name: "ping", parameters: true }]) > 0
# Wave 23 regressions: false/numeric role & tool name/desc rejected with TypeError,
# Fragment#join overflow raises RangeError, Fragment#splice validates suffix upfront,
# content block type: nil included and non-string/symbol type skipped.
[
  -> { o.chat_tokens([{ role: false, content: "hi" }]) },
  -> { o.chat_tokens([{ role: 123, content: "hi" }]) },
  -> { o.fit_messages([{ role: false, content: "hi" }], 100) },
  -> { o.tools_tokens([{ name: 123, description: "desc" }]) },
  -> { o.tools_tokens([{ name: "ok", description: [1, 2] }]) },
  -> { TocoloLight::Estimator.new("typo", strict: nil) },
  -> { TocoloLight::Estimator.new("gpt-4o", strict: "false") },
  -> { mgem.video(320, 176, 10_000, soundtrack: "false") },
  -> { mgem.video(320, 176, 10_000, soundtrack: 0) },
  -> { fa.splice("mid", "not a fragment") }
].each do |fn|
  begin
    fn.call
    raise "expected TypeError"
  rescue TypeError
    # expected
  end
end
invalid { fa.splice("mid", TocoloLight::Fragment.new("hi", "claude-modern")) }
raise "nil block type failed" unless o.chat_tokens([{ role: "user", content: [{ type: nil, text: "hello world" }] }]) == o.chat_tokens([{ role: "user", content: "hello world" }])
raise "array block type failed" unless o.chat_tokens([{ role: "user", content: [{ type: ["text"], text: "skip" }, { type: :text, text: "hello world" }] }]) == o.chat_tokens([{ role: "user", content: "hello world" }])
raise "symbol tool name failed" unless o.tools_tokens([{ name: :ping, description: :ok }]) == o.tools_tokens([{ name: "ping", description: "ok" }])
begin
  big_f = o.prepare("a ")
  70.times { big_f = big_f.join(big_f) }
  raise "expected RangeError on Fragment#join overflow"
rescue RangeError
  # expected
end
raise "empty batch failed" unless o.tokens_batch(["", "", ""]) == [0, 0, 0]
raise "empty range batch failed" unless TocoloLight.tokens_range_batch(["", ""]).all? { |r| r.median == 0 }
# Enumerators may yield a single reusable input buffer.
values = ["a" * 96, "0" * 96, "", "word " * 220_000, "漢字"]
refills = lambda do
  Enumerator.new do |y|
    buffer = String.new
    values.each { |value| y << buffer.replace(value) }
    buffer.replace("\xff")
  end
end
raise "reused batch buffer" unless o.tokens_batch(refills.call) == values.map { |v| o.tokens(v) }
raise "reused range buffer" unless TocoloLight.tokens_range_batch(refills.call) ==
                                    values.map { |v| TocoloLight.tokens_range(v) }
messages = lambda do
  Enumerator.new do |y|
    msg = { role: :user, content: [{}] }
    refills.call.each do |v|
      msg[:content].first[:text] = v
      y << msg
    end
  end
end
saved = values.map { |value| { role: :user, content: value } }
raise "reused chat buffer" unless o.chat_tokens(messages.call) == o.chat_tokens(saved)
raise "reused fit buffer" unless o.fit_messages(messages.call, 1_000_000) == o.fit_messages(saved, 1_000_000)
# Invalid input in a full tile must surface before a long generator is exhausted.
%i[chat_tokens tools_tokens].each do |operation|
  key = operation == :chat_tokens ? :content : :description
  fields = Enumerator.new do |rows|
    rows << { key => "\xff" }
    18.times { rows << { key => "x" * 65_536 } }
    raise "consumed a generator past an invalid tile"
  end
  invalid { o.public_send(operation, fields) }
end
tools = Array.new(257) { |i| {name: "q#{i}", description: "query"} }
base = o.tool_overhead.first
raise "multi-tile tools" unless o.tools_tokens(tools.each) == base + tools.sum { |t| o.tools_tokens([t]) - base }
blocks = Array.new(513) { |i| {text: "x𝛀#{i}"} }
multi = [{role: "user", content: blocks}]
expected = o.chat_tokens([{role: "user"}]) + blocks.sum { |b| o.tokens(b[:text]) }
raise "multi-tile chat" unless o.chat_tokens(multi) == expected
raise "multi-tile fit" unless o.fit_messages(multi, expected)[:total_tokens] == expected
# Short embedded strings (<= 23 bytes) with chunks, overlap, NULs, and aligned batch slabs.
GC.compact if GC.respond_to?(:compact)
["a b c d e", "ab\x00cd ef", "中文🚀テスト"].each do |short_str|
  c0 = o.chunks(short_str, 2, boundary: :char)
  raise "short chunks reassembly" unless c0.join == short_str
  c1 = o.chunks(short_str, 2, overlap_tokens: 1, boundary: :word)
  raise "short overlap chunks empty" if c1.empty?
end
small_batch = ["a", "", "ab\x00cd", "中文🚀"]
raise "aligned batch parity" unless o.tokens_batch(small_batch) == small_batch.map { |s| o.tokens(s) }
raise "aligned range batch parity" unless TocoloLight.tokens_range_batch(small_batch) == small_batch.map { |s| TocoloLight.tokens_range(s) }
puts "Ruby OK · #{rows} v1 and #{current.length} v3 vectors + unified/chat/media checks"
