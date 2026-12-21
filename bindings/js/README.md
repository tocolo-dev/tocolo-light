# Tocolo Light for JavaScript and TypeScript

A synchronous, offline WebAssembly token estimator for browsers and Node 18+.
Ships the full all-26 (+ `universal`) unified engine in a **7.21 MiB** WASM
module (under V8's 8 MiB sync-compile limit) with zero network requests and
zero runtime dependencies.

```js
import { Estimator, MediaEstimator, V1Estimator, estimate, families, tokens } from "tocolo-light";

// Zero-arg drop-in replacement for Math.ceil(text.length / 4) (Node & browsers):
console.log(tokens("hello world"));
console.log(estimate("hello world"));

// Model-aware estimation with full IDs, 1-word shorthands, or loose fallback:
const est = new Estimator("claude", "selective");
const dyn = Estimator.forModel("gpt-6-mini-2027"); // never throws; falls back to "universal"
console.log(est.tokensBatch(["hello world", "fn main() {}", "中文🚀"]));
console.log(est.fits("hello world", 10), est.truncate("The quick brown fox...", 4));

// Zero-alloc streaming + O(1) resume & associative Fragment splicing:
const stream = est.resume("You are helpful.\n", 4);
stream.push("Explain Rust lifetimes.");
const frag = est.prepare("system prompt\n").join(est.prepare("user query"));
console.log(stream.tokens(), frag.tokens(), frag.averagedTokens());

// Chat message lists & 5-10 ns metadata-only multimodal accounting:
console.log(est.chatTokens([{ role: "user", content: "Hello!" }]));
console.log(new MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", true));

// Legacy v1 API remains available under V1Estimator:
const legacy = new V1Estimator("gpt-4o", "balanced");
console.log(legacy.tokens("hello world"), families());
```

CommonJS uses `require("tocolo-light")`. For browsers and bundlers,
`tocolo-light/browser` exports a self-contained ES module with embedded
WebAssembly. Pass strings or valid UTF-8 `Uint8Array`s; invalid UTF-8 and
unpaired UTF-16 surrogates throw `TypeError`.

Modes are `selective` (default), `balanced`, `fast`, `tiny`, and `full`
(matches `Stream` and `Fragment` bit-for-bit). All modes estimate; use an exact
tokenizer for strict limits or billing.

Build locally with `python3 scripts/package.py --only js`.
