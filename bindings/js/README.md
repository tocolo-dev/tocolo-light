# Tocolo Light for JavaScript and TypeScript

A synchronous, offline WebAssembly estimator for browsers and Node 18+.
The package includes WebAssembly and makes no network requests.

```js
import { Estimator, estimate, families } from "tocolo-light";

const counter = new Estimator("gpt-4o", "balanced");
console.log(counter.tokens("hello world"));
console.log(counter.estimate("こんにちは"));
console.log(estimate("123456", "qwen3"));
console.log(families());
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
