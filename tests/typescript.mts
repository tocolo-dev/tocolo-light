import {
  Estimator,
  Fragment,
  MediaEstimator,
  Stream,
  V1Estimator,
  estimate,
  estimateV1,
  families,
  tokens,
  tokensBatch,
  tokensRange,
  tokensRangeBatch,
  type ChatEstimate,
  type ChunkOptions,
  type Estimate,
  type FitPlan,
  type MediaCounts,
  type Mode,
  type SplitBoundary,
  type TokenRange,
  type ToolDefinition,
  type ToolOverhead,
  type V1Mode,
} from "tocolo-light";
import {
  Estimator as UniversalEstimator,
  Fragment as UniversalFragment,
  MediaEstimator as UniversalMediaEstimator,
  Stream as UniversalStream,
  estimate as universalEstimate,
  families as universalFamilies,
  tokens as universalTokens,
  tokensBatch as universalTokensBatch,
} from "tocolo-light/universal";
const v1Mode: V1Mode = "balanced";
const legacy = new V1Estimator("gpt-4o", v1Mode);
const v1Res: Estimate = legacy.estimate(new TextEncoder().encode("hello world"));
if (v1Res.tokens !== 2 || estimateV1("hi").quality !== "estimate" || families().length !== 26)
  throw new Error("Invalid TypeScript v1 result");
const mode: Mode = "selective";
const counter = new Estimator("claude-modern", mode);
const res: Estimate = estimate("hello world", "claude-modern", mode);
const quick: number = tokens("hello world");
const st: Stream = counter.stream();
const ptok: number = st.push("hello ");
const cp: Stream = st.copy();
const rst: Stream = counter.resume("hello ", ptok);
const frag: Fragment = counter.prepare("hello ").join(counter.prepare("world"));
const avg: number = frag.averagedTokens();
if (res.method !== "tocolo-light-v3" || quick < 2 || cp.push("world") !== frag.tokens() || Math.abs(rst.push("world") - frag.tokens()) > 1 || avg < 2)
  throw new Error("Invalid TypeScript unified result");
const chat: ChatEstimate = counter.chatEstimate([
  { role: "user", content: [{ type: null, text: "hello" }] },
]);
const media: MediaCounts = new MediaEstimator("gpt-6-astra").image(2048, 2048, "high");
const batch: number[] = tokensBatch(["hello", "world"]);
const rng: TokenRange = tokensRange("hello world 中文🚀");
const rngBatch: TokenRange[] = tokensRangeBatch(["hello world 中文🚀", ""]);
if (rngBatch.length !== 2 || rngBatch[0].median !== rng.median || rngBatch[1].high !== 0)
  throw new Error("Invalid TypeScript tokensRangeBatch result");
const bstream: Stream = counter.stream();
bstream.pushBytes(new TextEncoder().encode("🚀").subarray(0, 2));
bstream.pushBytes(new TextEncoder().encode("🚀").subarray(2));
const bound: SplitBoundary = "word";
const opts: ChunkOptions = { overlapTokens: 1, boundary: bound };
const chks: string[] = [...counter.chunks("one two three four five six seven eight nine ten", 4, opts)];
const ov: ToolOverhead = counter.toolOverhead();
const tools: ToolDefinition[] = [{ name: "search", description: "Search docs", parameters: { q: "string" } }];
const ttok: number = counter.toolsTokens(tools);
const fitMsgs = [
  { role: "system", content: "Be concise." },
  { role: "user", content: "Old turn ".repeat(20) },
  { role: "user", content: "Latest question." },
];
const plan: FitPlan = counter.fitMessages(
  fitMsgs,
  counter.chatTokens([fitMsgs[0], fitMsgs[2]]) + 1,
  1,
);
if (chat.method !== "tocolo-light-chat-v1" || media.total !== 3000 || batch.length !== 2 || rng.low > rng.median || rng.median > rng.high || bstream.finish() < 1 || chks.length < 2 || ov.base < 1 || ttok < 5 || plan.keptCount < 2 || plan.droppedCount !== 1)
  throw new Error("Invalid TypeScript chat/media/range/stream/chunk/tools/fit result");
const unionInput: string | Uint8Array = Math.random() > 2 ? new Uint8Array([97, 98]) : "hello world";
const unionTrunc: string | Uint8Array = counter.truncate(unionInput, 4, "word");
if (!unionTrunc) throw new Error("Invalid TypeScript union truncate");
const uEst = new UniversalEstimator("universal", "selective", null);
const uStream: UniversalStream = uEst.stream();
const uFrag: UniversalFragment = uEst.prepare("hello world");
const uMedia = new UniversalMediaEstimator("gpt-6-astra").image(2048, 2048, "high");
if (
  universalTokens("hello world") !== quick ||
  universalEstimate("hello world").method !== "tocolo-light-v3" ||
  universalTokensBatch(["hello world"])[0] !== quick ||
  universalFamilies().length !== 1 ||
  uStream.push("hello world") !== uFrag.tokens() ||
  uEst.chatTokens([{ role: "user", content: "hi" }]) < 4 ||
  uEst.toolsTokens(tools) < 5 ||
  uEst.fitMessages(fitMsgs, 1000).keptCount !== 3 ||
  uMedia.total !== 3000
)
  throw new Error("Invalid TypeScript universal subpath result");
// @ts-expect-error Unknown modes are not supported.
if (false) new V1Estimator("gpt-4o", "exact");
// @ts-expect-error Unknown modes are not supported.
if (false) new Estimator("gpt-4o", "exact");
console.log("TypeScript OK");
