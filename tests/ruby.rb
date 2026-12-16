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
puts "Ruby OK · #{rows} vectors"
