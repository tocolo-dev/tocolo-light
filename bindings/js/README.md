# Tocolo Light for JavaScript and TypeScript

A synchronous, offline WebAssembly token estimator for browsers and Node 18+ with zero network requests and zero runtime dependencies.

Two entrypoints ship inside the single package:

- `tocolo-light` includes all 26 model families, `universal`, `tokensRange`,
  `MediaEstimator`, and legacy `v1`. Its WASM module is `7.10 MiB` raw and
  `4.52 MiB` with gzip level 9.
- `tocolo-light/universal` (**`317.0 KiB` raw / `195.2 KiB` gz9**):
  edge-optimized `universal` text + chat + tools + smart chunking + streaming +
  `MediaEstimator` (`192 KiB` L2 core across every length, 100% bit-exact with
  full `Profile::Universal`).

Both npm loaders compile WASM from bytes. A host that disables synchronous
WASM compilation needs a separate precompiled integration. The sizes above
measure the WASM modules. The npm package includes both modules and their
JavaScript loaders.

```js
import { Estimator, MediaEstimator, V1Estimator, estimate, families, tokens, tokensBatch, tokensRange } from "tocolo-light";
// For smaller bundles without family selection use this import instead.
// import { Estimator, MediaEstimator, tokens } from "tocolo-light/universal";

// Estimate raw text with the model-agnostic Universal profile.
console.log(tokens("hello world"));
console.log(tokensRange("hello world 中文🚀"));             // 10 model profiles plus Universal
console.log(tokensBatch(["hello world", "fn main() {}"]));  // ~0.37 ms per 1,000 docs

// Model-aware estimation, boundary-aware truncation, and overlapping RAG chunks:
const est = new Estimator("claude", "selective");
const dyn = Estimator.forModel("gpt-6-mini-2027");          // loose resolution for a valid model string
console.log(est.fits("hello world", 10), est.truncate("The quick brown fox...", 4, "word"));
const markdownDoc = "# Guide\n\n" + "A paragraph of text. ".repeat(100);
const chunks = [...est.chunks(markdownDoc, 256, { overlapTokens: 32, boundary: "word" })];

// Stream text or UTF-8 bytes and resume from a known prefix count.
const prefix = "You are helpful.\n";
const stream = est.resume(prefix, est.prepare(prefix).tokens());
stream.pushBytes(new TextEncoder().encode("Explain Rust lifetimes."));
stream.finish();
const frag = est.prepare("system prompt\n").join(est.prepare("user query"));
console.log(stream.tokens(), frag.tokens(), frag.averagedTokens());

// Chat, tools, window fitting and media metadata.
const messages = [{ role: "user", content: "Hello!" }];
console.log(est.chatTokens(messages));
console.log(est.toolsTokens([{ name: "search", description: "Search docs", parameters: { q: "string" } }]));
const plan = est.fitMessages(messages, 8192, 1);
console.log(new MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", true));

// Legacy v1 API remains available under V1Estimator:
const legacy = new V1Estimator("gpt-4o", "balanced");
console.log(legacy.tokens("hello world"), families());
```

CommonJS uses `require("tocolo-light")` or `require("tocolo-light/universal")`
(zero duplicated WASM). For browsers and bundlers, `tocolo-light/browser`
exports a self-contained ES module with embedded WebAssembly, and
`tocolo-light/universal` exports the sub-1 MiB edge bundle with dedicated
TypeScript declarations (`universal.d.ts` / `universal.d.cts`). Pass strings or
valid UTF-8 `Uint8Array`s; invalid UTF-8 and unpaired UTF-16 surrogates throw
`TypeError`.

Modes are `selective` (default), `balanced`, `fast`, `tiny`, and `full`
(matches `Stream` and `Fragment` bit-for-bit). All modes estimate. Use an exact
tokenizer and matching request template for strict limits. Use the provider's reported usage for billing.

Check `plan.keptLeading` and `plan.dropEnd` before sending a history.
A tight budget can drop a required instruction or the newest question.
Budget separately for tools, media and output. Truncation uses the `full`
estimate and can stop before the last fitting prefix. A positive chunk
budget smaller than one Unicode scalar still emits that scalar.
Use `resume` with a count for the same raw prefix. Use `stream.copy()`
for an identical continuation.

Build locally with `python3 scripts/package.py --only js`.
