# Tocolo for WebAssembly

Count text in a browser or worker. This package includes the OpenAI
`o200k_base` and `cl100k_base` tables. The smaller `tocolo-wasm-slim` package
leaves them out.

Pass the bytes of `tocolo-wasm/tocolo_bg.wasm` as a `Uint8Array` named
`wasmBytes`. If you serve that file beside the JavaScript module,
`await init()` can load it for you instead.

```js
import init, { Counter } from "tocolo-wasm";

await init({ module_or_path: wasmBytes });
const counter = new Counter("gpt-4o", true);
try {
  console.log(counter.textTokens("hello world")); // 2n
} finally {
  counter.free();
}
```

Initialize once and reuse the counter across calls. The second argument
requires exact raw text counts. `textTokens` returns a JavaScript `bigint`.
Use `JSON.parse(counter.textJson(text))` for the count, quality and method.
Chat formatting, tools and media can add tokens to a provider's total.
