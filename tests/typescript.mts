import {
  Estimator,
  V3Estimator,
  V3Fragment,
  V3Stream,
  estimate,
  estimateV3,
  families,
  type Estimate,
  type Mode,
  type V3Mode,
} from "tocolo-light";
const mode: Mode = "balanced";
const counter = new Estimator("gpt-4o", mode);
const result: Estimate = counter.estimate(new TextEncoder().encode("hello world"));
if (result.tokens !== 2 || estimate("hi").quality !== "estimate" || families().length !== 26)
  throw new Error("Invalid TypeScript result");
const v3Mode: V3Mode = "selective";
const v3 = new V3Estimator("claude-modern", v3Mode);
const v3Res: Estimate = estimateV3("hello world", "claude-modern", v3Mode);
const st: V3Stream = v3.stream();
const ptok: number = st.push("hello ");
const cp: V3Stream = st.copy();
const rst: V3Stream = v3.resume("hello ", ptok);
const frag: V3Fragment = v3.prepare("hello ").join(v3.prepare("world"));
const avg: number = frag.averagedTokens();
if (v3Res.method !== "tocolo-light-v3" || cp.push("world") !== frag.tokens() || Math.abs(rst.push("world") - frag.tokens()) > 1 || avg < 2)
  throw new Error("Invalid TypeScript v3 result");
// @ts-expect-error Unknown modes are not supported.
if (false) new Estimator("gpt-4o", "exact");
// @ts-expect-error Unknown v3 modes are not supported.
if (false) new V3Estimator("gpt-4o", "exact");
console.log("TypeScript OK");
