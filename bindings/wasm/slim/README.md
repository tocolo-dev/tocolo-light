# Tocolo for WebAssembly · slim

Estimate token counts in a browser or worker without shipping OpenAI's
tokenizer tables. For exact GPT-4o counts out of the box, use `tocolo-wasm`.

Pass the bytes of `tocolo-wasm-slim/tocolo_bg.wasm` as a `Uint8Array` named
`wasmBytes`. If you serve that file beside the JavaScript module,
`await init()` can load it for you instead.

```js
import init, { Counter } from "tocolo-wasm-slim";

await init({ module_or_path: wasmBytes });
const counter = new Counter("claude-opus-5-5", false);
try {
  const result = JSON.parse(counter.textJson("hello world"));
  console.log(result.tokens, result.quality); // 3 estimate
} finally {
  counter.free();
}
```

Initialize once and reuse the counter across calls. The second argument
allows estimates. Check `result.method` to see how the estimate was made.
For a supported model with a pinned tokenizer, pass its bytes to
`Counter.fromArtifact(model, bytes, true)` to require exact raw text counts.
