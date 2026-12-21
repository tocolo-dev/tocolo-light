import {
  Estimator,
  Fragment,
  Stream,
  V1Estimator,
  estimate,
  estimateV1,
  families,
  tokens,
  type Estimate,
  type Mode,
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
// @ts-expect-error Unknown modes are not supported.
if (false) new V1Estimator("gpt-4o", "exact");
// @ts-expect-error Unknown modes are not supported.
if (false) new Estimator("gpt-4o", "exact");
console.log("TypeScript OK");
