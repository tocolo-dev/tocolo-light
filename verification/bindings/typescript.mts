// Compile against the installed package. Check both entry points and overload resolution.
import {
  Counter, type Count, type Rates, type RequestCount, type Batch,
} from 'lexcount-native';
import { pruneCache, type CachePruneReport } from 'lexcount-native/cache';

const report: CachePruneReport = pruneCache('cache', { dryRun: true });
using counter = new Counter('gpt-4o', { exactText: true });
const quote: string = counter.currencyCost({input: 10}, {
  kind: 'convert_usd', currency: 'EUR', rate: { numerator: 92, denominator: 100, source: 'fixture' },
}).total;
const numeric: number = counter.textTokens('hello world');
const changed: Count = counter.recount('hello world');
const single: Count = counter.count({ op: 'text', text: '東京' });
const request: RequestCount = counter.openaiResponses({ input: 'a' }, { priorTokens: 1 });
const trimmed: RequestCount = counter.trimRequest({ input: 'a' }, { maxTokens: 12 }).count;
const video: Count = counter.video(2000, { fps: 2, width: 640, height: 480 });
using stream = counter.stream();
stream.feedBytes(new Uint8Array([0]));
const completed: Count = stream.finish();

const planner = { max_tokens: 8, max_items: 2 };
const limit = 2n ** 64n;
const batches: Batch[] = counter.planBatchWithCosts([1], [limit], limit, planner);
const wire: Batch[] = counter.count({
  op: 'plan_batch_with_costs', tokens: [1], planner,
  costs_trillionths: [limit.toString()], max_cost_trillionths: limit.toString(),
});

// @ts-expect-error Only the convenience method converts bigint to decimal text.
counter.count({ op: 'plan_batch_with_costs', tokens: [1], costs_trillionths: [limit], max_cost_trillionths: limit, planner });
// @ts-expect-error An omitted tiers field is allowed. An explicit null fails decoding.
const badRates: Rates = { tiers: null };
// @ts-expect-error Media dimensions must be numeric.
counter.video(1000, { width: '640' });
