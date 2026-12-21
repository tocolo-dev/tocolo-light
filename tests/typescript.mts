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
  type ChatEstimate,
  type Estimate,
  type MediaCounts,
  type Mode,
  type TokenRange,
  type V1Mode,
} from "tocolo-light";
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
const chat: ChatEstimate = counter.chatEstimate([{ role: "user", content: "hello" }]);
const media: MediaCounts = new MediaEstimator("gpt-6-astra").image(2048, 2048, "high");
const batch: number[] = tokensBatch(["hello", "world"]);
const rng: TokenRange = tokensRange("hello world 中文🚀");
const bstream: Stream = counter.stream();
bstream.pushBytes(new TextEncoder().encode("🚀").subarray(0, 2));
bstream.pushBytes(new TextEncoder().encode("🚀").subarray(2));
if (chat.method !== "tocolo-light-chat-v1" || media.total !== 3000 || batch.length !== 2 || rng.low > rng.median || rng.median > rng.high || bstream.finish() < 1)
  throw new Error("Invalid TypeScript chat/media/range/stream result");
// @ts-expect-error Unknown modes are not supported.
if (false) new V1Estimator("gpt-4o", "exact");
// @ts-expect-error Unknown modes are not supported.
if (false) new Estimator("gpt-4o", "exact");
console.log("TypeScript OK");
