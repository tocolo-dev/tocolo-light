require "json"
require "lexcount"

begin
  Lexcount::Counter.open(ARGV[0], cache: ARGV[1]) do |counter|
    payload = JSON.parse(ARGV[2])
    value = counter.count(payload)
    text = payload["text"]
    case payload["op"]
    when "fits", "truncate", "chunks"
      raise "budget operation disagrees" unless counter.public_send(payload["op"], text, payload["budget"]) == value
    when "token_spans"
      raise "token offsets disagree" unless counter.token_spans(text) == value
    when "video"
      options = payload.slice("fps", "width", "height", "detail").transform_keys(&:to_sym)
      raise "video counts disagree" unless counter.video(payload["duration_ms"], **options) == value
    when "image"
      image = counter.image(payload["width"], payload["height"], detail: payload.fetch("detail", "auto"))
      raise "image counts disagree" unless image == value
    when "audio"
      audio = counter.audio(payload["frames"], payload["sample_rate"], payload["direction"],
                            allow_resample: payload.fetch("allow_resample", false))
      raise "audio counts disagree" unless audio == value
    when "text"
      raise "batch counts disagree" unless counter.text_batch(["", text]) == [0, value["tokens"]]
    end
    puts JSON.generate(value)
  end
rescue Lexcount::Error => error
  warn error.message
  exit 42
end
