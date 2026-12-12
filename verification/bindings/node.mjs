import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const require = createRequire(resolve('package.json'));
const { Counter } = await import(pathToFileURL(require.resolve('tocolo-native')));
const [model, cache, request] = process.argv.slice(2);

function observe(call) {
  try {
    return { value: call() };
  } catch (error) {
    if (error.constructor !== Error) throw error;
    return { error: error.message };
  }
}

// Only the options object uses camelCase. Nested provider and limit keys stay on the wire.
function options(values = {}) {
  return Object.fromEntries(Object.entries(values).map(([key, value]) =>
    [key.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase()), value]));
}

function publicMethod(c, p) {
  switch (p.op) {
    case 'recount': return c.recount(p.text);
    case 'rerank_pair': return c.rerankPair(p.query, p.document);
    case 'text': {
      const value = c.text(p.text);
      assert.deepEqual(c.textBatch(['', p.text]), [0, value.tokens]);
      return value;
    }
    case 'text_with_special': return c.textWithSpecial(p.text, p.special);
    case 'user_message': return c.userMessage(p.text, p.calibration);
    case 'speech_request': return c.speechRequest(p.text, p.voice);
    case 'chunk_with': return c.chunkWith(p.text, options(p.options));
    case 'fits': case 'truncate': case 'chunks': return c[p.op](p.text, p.budget);
    case 'token_spans': return c.tokenSpans(p.text);
    case 'image': return c.image(p.width, p.height, p.detail);
    case 'audio': return c.audio(p.frames, p.sample_rate, p.direction, { allowResample: p.allow_resample });
    case 'video': return c.video(p.duration_ms, p);
    case 'image_file': return c.imageFile(p.path, p.detail);
    case 'audio_file': return c.audioFile(p.path, p.direction, { allowResample: p.allow_resample });
    case 'wav_file': return c.wavFile(p.path, p.direction);
    case 'pdf_file': return c.pdfFile(p.path);
    case 'estimate_sampled': return c.estimateSampled(p.text, options(p.options));
    case 'estimate_file_sampled': return c.estimateFileSampled(p.path, options(p.options));
    case 'check_context_sampled':
      return c.checkContextSampled(p.text, p.reserved_output, {
        limits: p.limits, provisional: p.provisional, ...options(p.options),
      });
    case 'check_context': return c.checkContext(p.input_tokens, p.reserved_output, p.limits);
    case 'chat': return c.chat(p.request);
    case 'chat_detailed': return c.chatDetailed(p.request);
    case 'anthropic_messages': return c.anthropicMessages(p.request);
    case 'anthropic_messages_detailed': return c.anthropicMessagesDetailed(p.request);
    case 'count_request': return c.countRequest(p.request);
    case 'trim_request': return c.trimRequest(p.request, options(p.options));
    case 'count_requests_batch': return c.countRequestsBatch(p.requests);
    case 'trim_requests_batch': return c.trimRequestsBatch(p.requests, options(p.options));
    case 'profile_request': return c.profileRequest(p.request, p.prices);
    case 'openai_responses': return c.openaiResponses(p.request, { priorTokens: p.prior_tokens });
    case 'gemini_request': return c.geminiRequest(p.request, { cachedTokens: p.cached_tokens });
    case 'gemini_request_detailed': return c.geminiRequestDetailed(p.request, { cachedTokens: p.cached_tokens });
    case 'cost': return c.cost(p.usage, p.prices);
    case 'currency_cost': return c.currencyCost(p.usage, p.pricing);
    case 'plan_batch': return c.planBatch(p.tokens, p.planner, p.order);
    case 'plan_batch_with_costs':
      return c.planBatchWithCosts(p.tokens, p.costs_trillionths, p.max_cost_trillionths, p.planner, p.order);
    default: assert.fail('unimplemented verification operation ' + p.op);
  }
}

const counter = new Counter(model, { cache });
try {
  const p = JSON.parse(request);
  const typed = observe(() => publicMethod(counter, p));
  assert.deepEqual(typed, observe(() => counter.count(p)));
  if ('error' in typed) {
    console.error(typed.error);
    process.exitCode = 42;
  } else {
    console.log(JSON.stringify(typed.value));
  }
} finally {
  counter.close();
}
