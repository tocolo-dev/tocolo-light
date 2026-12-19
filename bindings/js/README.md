# Tocolo Light for JavaScript and TypeScript

A synchronous, offline WebAssembly estimator for browsers and Node 18+.
The package includes WebAssembly and makes no network requests.

```js
import { Estimator, V3Estimator, estimate, estimateV3, tokensV3, families } from "tocolo-light";

// No-arg drop-in replacement for Math.ceil(text.length / 4) (Node, model-agnostic universal):
console.log(tokensV3("hello world"));
console.log(estimateV3("hello world"));

// Unified v3 engine with 1-word shorthands ("gpt", "claude", "gemini", ...) or loose fallback:
const v3 = new V3Estimator("claude", "selective");
const dyn = V3Estimator.forModel("gpt-6-mini-2027"); // never crashes; falls back to "universal"
console.log(v3.tokensBatch(["hello world", "fn main() {}", "中文🚀"]));
console.log(v3.fits("hello world", 10), v3.truncate("The quick brown fox...", 4));
const stream = v3.stream();
stream.push("hello ");
stream.push("world");
const frag = v3.prepare("system prompt\n").join(v3.prepare("user query"));
console.log(stream.tokens(), frag.tokens());

// Existing v1 API (works in both Node and the slim browser bundle):
const counter = new Estimator("gpt-4o", "balanced");
console.log(counter.tokens("hello world"), families());
```

CommonJS can use `require("tocolo-light")`. For an unbundled browser app,
serve the packaged `index.js` as an ES module. The `tocolo-light/browser` export
provides this self-contained module for bundlers. Node reads the packaged
`core.wasm` file once at initialization. Keep it beside the installed Node module. Content security policy must
allow WebAssembly compilation. Pass a string or valid UTF-8 `Uint8Array`.
Invalid byte sequences and unpaired surrogates throw.

Modes are `tiny` (32 bytes), `fast` (256 bytes), `balanced` (1,024 bytes) and `full` (every byte).
Converting and copying the input into WebAssembly takes linear time in all modes.
Only the Rust scoring step is bounded. All results are raw-text estimates.
Use an exact tokenizer for strict limits. Framing, tools and media are excluded.

Build the package locally with `python3 scripts/package.py --only js` from the repository.
