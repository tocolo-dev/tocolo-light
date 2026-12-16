import { Estimator, estimate, families, type Estimate, type Mode } from "tocolo-light";
const mode: Mode = "balanced";
const counter = new Estimator("gpt-4o", mode);
const result: Estimate = counter.estimate(new TextEncoder().encode("hello world"));
if (result.tokens !== 2 || estimate("hi").quality !== "estimate" || families().length !== 26)
  throw new Error("Invalid TypeScript result");
// @ts-expect-error Unknown modes are not supported.
if (false) new Estimator("gpt-4o", "exact");
console.log("TypeScript OK");
