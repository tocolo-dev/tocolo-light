require "json"
require "lexcount"

def observe
  [:ok, yield]
rescue Lexcount::Error => error
  [:error, error.message]
end

def public_method(c, p)
  case p[:op]
  when "text"
    result = c.text(p[:text])
    raise "batch counts disagree" unless c.text_batch(["", p[:text]]) == [0, result["tokens"]]
    result
  when "text_with_special" then c.text_with_special(p[:text], p[:special])
  when "fits", "truncate", "chunks" then c.public_send(p[:op], p[:text], p[:budget])
  when "token_spans" then c.token_spans(p[:text])
  when "video" then c.video(p[:duration_ms], **p.slice(:fps, :width, :height, :detail))
  when "image" then c.image(p[:width], p[:height], **p.slice(:detail))
  when "audio" then c.audio(p[:frames], p[:sample_rate], p[:direction], **p.slice(:allow_resample))
  when "pdf_file" then c.pdf_file(p[:path])
  when "check_context" then c.check_context(p[:input_tokens], p.fetch(:reserved_output, 0), limits: p[:limits])
  when "profile_request" then c.profile_request(p[:request], prices: p[:prices])
  when "openai_responses" then c.openai_responses(p[:request], prior_tokens: p[:prior_tokens])
  when "gemini_request" then c.gemini_request(p[:request], cached_tokens: p[:cached_tokens])
  when "plan_batch_with_costs"
    c.plan_batch_with_costs(p[:tokens], p[:costs_trillionths], p[:max_cost_trillionths],
                            **p[:planner], **p.slice(:order))
  else raise "unimplemented verification operation #{p[:op]}"
  end
end

Lexcount::Counter.open(ARGV[0], cache: ARGV[1]) do |counter|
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
