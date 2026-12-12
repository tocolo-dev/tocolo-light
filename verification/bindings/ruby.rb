require "json"
require "tocolo"

def observe
  [:ok, yield]
rescue Tocolo::Error => error
  [:error, error.message]
end

def public_method(c, p)
  case p[:op]
  when "recount" then c.recount(p[:text])
  when "rerank_pair" then c.rerank_pair(p[:query], p[:document])
  when "text"
    result = c.text(p[:text])
    raise "batch counts disagree" unless c.text_batch(["", p[:text]]) == [0, result["tokens"]]
    result
  when "text_with_special" then c.text_with_special(p[:text], p[:special])
  when "user_message" then c.user_message(p[:text], **p.slice(:calibration))
  when "speech_request" then c.speech_request(p[:text], p[:voice])
  when "chunk_with" then c.chunk_with(p[:text], **p[:options])
  when "fits", "truncate", "chunks" then c.public_send(p[:op], p[:text], p[:budget])
  when "token_spans" then c.token_spans(p[:text])
  when "video" then c.video(p[:duration_ms], **p.slice(:fps, :width, :height, :detail))
  when "image" then c.image(p[:width], p[:height], **p.slice(:detail))
  when "audio" then c.audio(p[:frames], p[:sample_rate], p[:direction], **p.slice(:allow_resample))
  when "image_file" then c.image_file(p[:path], **p.slice(:detail))
  when "audio_file" then c.audio_file(p[:path], p[:direction], **p.slice(:allow_resample))
  when "wav_file" then c.wav_file(p[:path], p[:direction])
  when "pdf_file" then c.pdf_file(p[:path])
  when "estimate_sampled" then c.estimate_sampled(p[:text], **p.fetch(:options, {}))
  when "estimate_file_sampled" then c.estimate_file_sampled(p[:path], **p.fetch(:options, {}))
  when "check_context_sampled"
    c.check_context_sampled(p[:text], p.fetch(:reserved_output, 0),
                            **p.slice(:limits, :provisional), **p.fetch(:options, {}))
  when "check_context" then c.check_context(p[:input_tokens], p.fetch(:reserved_output, 0), limits: p[:limits])
  when "chat", "chat_detailed", "anthropic_messages", "anthropic_messages_detailed", "count_request"
    c.public_send(p[:op], p[:request])
  when "trim_request" then c.trim_request(p[:request], **p[:options])
  when "count_requests_batch" then c.count_requests_batch(p[:requests])
  when "trim_requests_batch" then c.trim_requests_batch(p[:requests], **p[:options])
  when "profile_request" then c.profile_request(p[:request], prices: p[:prices])
  when "openai_responses" then c.openai_responses(p[:request], prior_tokens: p[:prior_tokens])
  when "gemini_request", "gemini_request_detailed"
    c.public_send(p[:op], p[:request], cached_tokens: p[:cached_tokens])
  when "cost" then c.cost(p[:usage], prices: p[:prices])
  when "currency_cost" then c.currency_cost(p[:usage], p[:pricing])
  when "plan_batch" then c.plan_batch(p[:tokens], **p[:planner], **p.slice(:order))
  when "plan_batch_with_costs"
    c.plan_batch_with_costs(p[:tokens], p[:costs_trillionths], p[:max_cost_trillionths],
                            **p[:planner], **p.slice(:order))
  else raise "unimplemented verification operation #{p[:op]}"
  end
end

Tocolo::Counter.open(ARGV[0], cache: ARGV[1]) do |counter|
  payload = JSON.parse(ARGV[2], symbolize_names: true)
  typed = observe { public_method(counter, payload) }
  generic = observe { counter.count(payload) }
  raise "generic and typed results differ: #{generic.inspect}, #{typed.inspect}" unless typed == generic
  if typed.first == :error
    warn typed.last
    exit 42
  end
  puts JSON.generate(typed.last)
end
