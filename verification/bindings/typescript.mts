// Compile and run against both entry points in the installed package.
import {
  Counter, type Count, type Rates, type RequestCount, type BilledBatch, type CurrencyCost, type ChatRequest,
} from 'tocolo-native';
import { pruneCache, type CachePruneReport } from 'tocolo-native/cache';

const report: CachePruneReport = pruneCache('cache', { dryRun: true });
using counter = new Counter('gpt-4o', { exactText: true });
const quote: string = counter.currencyCost({input: 10}, {
  kind: 'convert_usd', currency: 'EUR', rate: { numerator: 92, denominator: 100, source: 'fixture' },
}).total;
const converted: CurrencyCost = counter.count({
  op: 'currency_cost', usage: {input: 10},
  pricing: {kind: 'convert_usd', currency: 'EUR', prices: null,
    rate: { numerator: 92, denominator: 100, source: 'fixture' }},
});
const exactAmount: string = converted.total_trillionths;
const numeric: number = counter.textTokens('hello world');
const changed: Count = counter.recount('hello world');
const single: Count = counter.count({ op: 'text', text: '東京' });
const request: RequestCount = counter.openaiResponses({ input: 'a' }, { priorTokens: 1 });
const history: ChatRequest = {
  messages: [
    { role: 'user', content: 'Read the record.' },
    { role: 'assistant', tool_calls: [{ id: 'a', type: 'function', function: { name: 'read', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'a', content: 'Restricted' },
    { role: 'assistant', refusal: 'Cannot do that.' },
  ],
};
const chat = counter.chatDetailed(history);
const trimmed: RequestCount = counter.trimRequest({
  messages: [{ role: 'user', content: [{ type: 'text', text: 'a' }] }],
}, { maxTokens: 12 }).count;
const video: Count = counter.video(2000, { fps: 2, width: 640, height: 480 });
using stream = counter.stream();
stream.feedBytes(new Uint8Array([0]));
const completed: Count = stream.finish();

const planner = { max_tokens: 8, max_items: 2 };
const limit = 2n ** 64n;
const batches: BilledBatch[] = counter.planBatchWithCosts([1], [limit], limit, planner);
const wire: BilledBatch[] = counter.count({
  op: 'plan_batch_with_costs', tokens: [1], planner,
  costs_trillionths: [limit.toString()], max_cost_trillionths: limit.toString(),
});
const exactCost: string = wire[0].cost_trillionths_usd;

if (!report.dry_run || numeric !== 2 || changed.tokens !== numeric || single.quality !== 'exact' ||
    request.total <= 1 || trimmed.breakdown.text !== 1 || video.tokens <= 0 || completed.tokens !== 1 ||
    quote !== converted.total || !exactAmount || exactCost !== limit.toString() ||
    batches[0].cost_trillionths_usd !== exactCost || chat.total !== counter.chat(history).tokens ||
    chat.breakdown.text <= 5 || chat.breakdown.tools <= 0) {
  throw new Error('The installed TypeScript consumer returned inconsistent results');
}

function invalidInputs(counter: Counter) {
  const pair: Count = counter.rerankPair('query', 'document');
  // @ts-expect-error Both texts are required.
  counter.rerankPair('query');
  // @ts-expect-error Only the convenience method converts bigint to decimal text.
  counter.count({ op: 'plan_batch_with_costs', tokens: [1], costs_trillionths: [limit], max_cost_trillionths: limit, planner });
  // @ts-expect-error An omitted tiers field is allowed. An explicit null fails decoding.
  const badRates: Rates = { tiers: null };
  // @ts-expect-error Media dimensions must be numeric.
  counter.video(1000, { width: '640' });
}
