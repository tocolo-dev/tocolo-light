import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';
const [packageName, model, cache, request, digest] = process.argv.slice(2);
const dir = resolve('node_modules', packageName);
const {initSync, Counter} = await import(pathToFileURL(join(dir, 'tocolo.js')));
initSync({module: readFileSync(join(dir, 'tocolo_bg.wasm'))});
const p = JSON.parse(request);
const optionalJson = v => v == null ? undefined : JSON.stringify(v);
let c;
try {
  c = digest ? Counter.fromArtifact(model, readFileSync(join(cache, digest)), false) : new Counter(model, false);
  let value;
  switch (p.op) {
    case 'recount': value = JSON.parse(c.recountJson(p.text)); break;
    case 'text':
      value = JSON.parse(c.textJson(p.text));
      assert.deepEqual(Array.from(c.textBatchPacked(p.text, Uint32Array.of(0, Buffer.byteLength(p.text)))),
                       [0n, BigInt(value.tokens)]);
      break;
    case 'token_spans':
      value = JSON.parse(c.tokenSpansJson(p.text));
      assert.deepEqual(Array.from(c.tokenSpansU32(p.text)), value.flat());
      break;
    case 'fits': value = c.fits(p.text, p.budget); break;
    case 'truncate':
      value = c.truncate(p.text, p.budget);
      assert.equal(c.truncateByteLen(p.text, p.budget), Buffer.byteLength(value));
      break;
    case 'chunks': {
      value = JSON.parse(c.chunksJson(p.text, p.budget));
      let end = 0;
      const ends = value.map(chunk => end += Buffer.byteLength(chunk));
      assert.deepEqual(Array.from(c.chunksEndsU32(p.text, p.budget)), ends);
      break;
    }
    case 'user_message': value = JSON.parse(c.userMessageJson(p.text, optionalJson(p.calibration))); break;
    case 'rerank_pair': value = JSON.parse(c.rerankPairJson(p.query, p.document)); break;
    case 'speech_request': value = JSON.parse(c.speechRequestJson(p.text, p.voice)); break;
    case 'chunk_with': value = JSON.parse(c.chunkWithJson(p.text, JSON.stringify(p.options))); break;
    case 'estimate_sampled': value = JSON.parse(c.estimateSampledJson(p.text, optionalJson(p.options))); break;
    case 'estimate_file_sampled': value = { estimate_file_sampled_available: 'estimateFileSampledJson' in c }; break;
    case 'check_context_sampled':
      value = JSON.parse(c.checkContextSampledJson(p.text, p.reserved_output, optionalJson(p.limits),
        optionalJson(p.options), p.provisional));
      break;
    case 'check_context': value = JSON.parse(c.checkContextJson(p.input_tokens, p.reserved_output, optionalJson(p.limits))); break;
    case 'image': value = JSON.parse(c.imageJson(p.width, p.height, p.detail)); break;
    case 'video': value = JSON.parse(c.videoJson(p.duration_ms, p.fps, p.width, p.height, p.detail)); break;
    case 'audio': value = JSON.parse(c.audioJson(p.frames, p.sample_rate, p.direction, p.allow_resample)); break;
    case 'image_file': value = JSON.parse(c.imageBytesJson(readFileSync(p.path), p.detail)); break;
    case 'audio_file': value = JSON.parse(c.audioBytesJson(readFileSync(p.path), p.direction, p.allow_resample)); break;
    case 'wav_file': value = JSON.parse(c.wavBytesJson(readFileSync(p.path), p.direction)); break;
    case 'pdf_file': value = { pdf_bytes_available: 'pdfBytesJson' in c }; break;
    case 'text_with_special': value = JSON.parse(c.textWithSpecialJson(p.text, p.special)); break;
    case 'cost': value = JSON.parse(c.costJson(JSON.stringify(p.usage), optionalJson(p.prices))); break;
    case 'currency_cost': value = JSON.parse(c.currencyCostJson(JSON.stringify(p.usage), JSON.stringify(p.pricing))); break;
    case 'plan_batch': value = JSON.parse(c.planBatchJson(JSON.stringify(p.tokens), JSON.stringify(p.planner), p.order)); break;
    case 'plan_batch_with_costs':
      value = JSON.parse(c.planBatchWithCostsJson(JSON.stringify(p.tokens),
        JSON.stringify(p.costs_trillionths), p.max_cost_trillionths, JSON.stringify(p.planner), p.order));
      break;
    case 'chat': value = JSON.parse(c.chatJson(JSON.stringify(p.request))); break;
    case 'chat_detailed': value = JSON.parse(c.chatDetailedJson(JSON.stringify(p.request))); break;
    case 'anthropic_messages': value = JSON.parse(c.anthropicMessagesJson(JSON.stringify(p.request))); break;
    case 'anthropic_messages_detailed': value = JSON.parse(c.anthropicMessagesDetailedJson(JSON.stringify(p.request))); break;
    case 'trim_request': value = JSON.parse(c.trimRequestJson(JSON.stringify(p.request), JSON.stringify(p.options))); break;
    case 'count_requests_batch': value = JSON.parse(c.countRequestsBatchJson(JSON.stringify(p.requests))); break;
    case 'trim_requests_batch': value = JSON.parse(c.trimRequestsBatchJson(JSON.stringify(p.requests), JSON.stringify(p.options))); break;
    case 'profile_request': value = JSON.parse(c.profileRequestJson(JSON.stringify(p.request), optionalJson(p.prices))); break;
    case 'openai_responses': value = JSON.parse(c.openaiResponsesJson(JSON.stringify(p.request), p.prior_tokens)); break;
    case 'gemini_request': value = JSON.parse(c.geminiRequestJson(JSON.stringify(p.request), p.cached_tokens)); break;
    case 'gemini_request_detailed': value = JSON.parse(c.geminiRequestDetailedJson(JSON.stringify(p.request), p.cached_tokens)); break;
    case 'count_request': value = JSON.parse(c.requestJson(JSON.stringify(p.request))); break;
    default: throw new Error('unimplemented verification operation ' + p.op);
  }
  console.log(JSON.stringify(value));
} catch (error) {
  if (error.constructor !== Error) throw error;
  console.error(error.message);
  process.exitCode = 42;
} finally {
  c?.free();
}
