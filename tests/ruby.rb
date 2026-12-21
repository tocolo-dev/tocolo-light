# frozen_string_literal: true

require "tocolo_light"

rows = 0
File.foreach(File.join(__dir__, "contract.tsv")) do |line|
  model, mode, hex, repeat, family, tokens, sampled, total = line.chomp.split("\t")
  text = (hex == "-" ? "" : [hex].pack("H*")) * repeat.to_i
  estimator = TocoloLight::Estimator.new(model, mode: mode.to_sym)
  value = estimator.estimate(text)
  raise line unless value.family == family && value.mode == mode.to_sym &&
                    value.tokens == tokens.to_i && estimator.tokens(text) == value.tokens &&
                    value.total_bytes == total.to_i && value.sampled_bytes == sampled.to_i &&
                    value.sampled? == (sampled.to_i < total.to_i) &&
                    value.quality == "estimate" && value.method == "tocolo-light-v1"
  rows += 1
end
raise "missing fixtures" unless rows >= 64

def invalid
  yield
  raise "expected ArgumentError"
rescue ArgumentError
  nil
end

invalid { TocoloLight::Estimator.new("unknown") }
invalid { TocoloLight::Estimator.new("o200k", mode: :other) }
invalid { TocoloLight::Estimator.new.estimate("\xff") }

TocoloLight::V3_MODES.each do |mode|
  v3 = TocoloLight::V3Estimator.new("claude-modern", mode: mode)
  res = v3.estimate("hello world from Ruby v3!")
  raise "v3 mismatch" unless res.family == "claude-modern" && res.mode == mode &&
                             res.method == "tocolo-light-v3" && res.tokens > 0 && !res.sampled?
end
o = TocoloLight::V3Estimator.new("gpt-4o")
doc = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n" * 20
trunc = o.truncate(doc, 32)
raise "truncate failed" unless trunc.bytesize > 0 && trunc.bytesize < doc.bytesize && trunc.valid_encoding?
raise "fits failed" unless o.fits?("hello world", 2) && !o.fits?("hello world", 1)
full_tokens = TocoloLight::V3Estimator.new("gpt-4o", mode: :full).tokens(doc)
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
fc = TocoloLight::V3Fragment.new(doc[300..], "gpt-4o")
joined = fa.join(fb).join(fc)
raise "fragment failed" unless joined.tokens == full_tokens && fa.splice(doc[100, 200], fc) == full_tokens
raise "averaged failed" unless (joined.averaged_tokens - full_tokens).abs <= 2
invalid { fa.join(TocoloLight::V3Fragment.new("hi", "claude-modern")) }
invalid { st.push("\xff") }
invalid { TocoloLight::V3Estimator.new("unknown") }
invalid { TocoloLight::V3Estimator.new("o200k", mode: :other) }
invalid { o.truncate("\xff", 5) }
u = TocoloLight::V3Estimator.new
raise "universal default failed" unless u.family == "universal" && u.tokens("hello world") >= 2
raise "shorthand failed" unless TocoloLight::V3Estimator.new("gpt").family == "o200k"
raise "loose gpt failed" unless TocoloLight::V3Estimator.for_model("gpt-6-2027").family == "o200k"
raise "loose fallback failed" unless TocoloLight::V3Estimator.for_model("future-unknown").family == "universal"
puts "Ruby OK · #{rows} v1 vectors + v3 checks"
