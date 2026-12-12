# Using Lexcount from a checkout

Run the shell commands from the repository root. The Rust example assumes a sibling project. For the smallest working program, see the [quickstart](../README.md).

## Rust Quickstart

```toml
[dependencies]
lexcount = { path = "../lexcount" }
# Optional features: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Minimal text-only / no-fs build: default-features = false, features = ["bundled-openai", "portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);

    // Batch counting, context checks, and deterministic bin-packing
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // Overlapped, paragraph-aware chunking & incremental streaming delta counting
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // User-overridable exact-precision cost estimation
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

Use `CounterPool` to share loaded verified tokenizers across models and threads, `Counter::from_artifact_bytes` for in-memory pinned artifacts, or `Counter::from_tokenizer_bytes` for private/unlisted tokenizers. Setting `exact_text: true` rejects any proxy or snapshot fallback.

## Multi-Language Bindings

All native language bindings link against the same versioned C ABI (`lexcount_v2_*`, defined in [bindings/include/lexcount.h](../bindings/include/lexcount.h)). Build the shared library once with `cargo build --release --locked --features ffi,parallel --lib`.

For use outside the build tree, run `python3 scripts/package_native.py --only library`. The `dist/native` directory includes the runtime, C header and license notices. On macOS, link against that copy with `-Ldist/native -llexcount -Wl,-rpath,@loader_path` and place the dylib beside the executable. A direct Cargo build can refer to an absolute path inside `target/` that disappears after cleanup.

### Python & Node.js / TypeScript

Build the native packages from the checkout using Rust, Python 3.11+, Node 22+ and npm.

```sh
python3 scripts/package_native.py
python3 -m pip install --no-index --find-links dist lexcount-native==2.1.0
npm install ./dist/lexcount-native-2.1.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    assert model.text_tokens("hello world") == 2
    counts = model.text_batch(["hello world", "こんにちは"])
    spans = model.token_spans("hello world")  # [(0, 5), (5, 11)]
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hello world"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "こんにちは"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hello world"));
  const stream = counter.stream();
  try {
    stream.push("Hello ");
    console.log(stream.push("world"), stream.finish());
  } finally {
    stream.close();
  }
} finally {
  counter.close();
}
// Supports Explicit Resource Management (`using counter = ...`) on TypeScript 5.2+ / Node 24+.
```

For Python, reuse a counter for the lifetime of a worker. Use `text()` when you need quality, method or unit, `text_tokens()` for a single raw integer, and `text_batch()` for many strings. A numeric result can still be an estimate. Use `exact_text=True` to require exact raw tokenization. Counters can be shared by threads. Close waits for calls in flight. Create a new counter for each process because native handles cannot be copied or pickled.

The default Python build on macOS and Linux uses PyO3 on standard CPython. The same package name also has a ctypes wheel for Windows, free-threaded Python and other supported runtimes. Use `python3 scripts/package_native.py --only wheel` to skip the Node build. The package and build script both require Python 3.11 or newer. The `cp310-abi3` wheel tag describes the extension’s binary interface. Pip checks the package’s separate `Requires-Python` field. Use a fresh virtual environment when comparing variants.

```python
from lexcount import Counter

with Counter("gpt-4o", exact_text=True) as counter:
    print(counter.accelerated)
    draft = "First draft. " * 2000
    counter.recount(draft)
    revised = draft.replace("draft", "revision", 1)
    assert counter.recount(revised) == counter.text(revised)
    counter.recount("")  # Release the previous document
```

PyO3 accelerates `text_tokens`, `text`, `text_batch`, `fits` and `truncate`. Recount uses the same native handle as JSON calls. An explicit library path or `LEXCOUNT_ACCELERATOR=0` selects ctypes. To build a standalone ctypes wheel, run `python3 scripts/package_native.py --only ctypes` and install the wheel in `dist/ctypes`. CPython may keep a UTF-8 copy of non-ASCII strings for their lifetime. Use bounded batches for large iterators. See [runtime requirements](bindings.md).

Python and Node can download tokenizer files during setup. The packages include type definitions. [Python `.pyi`](../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

For local tokenizers, use `Counter.from_tokenizer_file` in Python and `Counter.fromTokenizerFile` in Node.

### C, C++17, Swift, Ruby & Go

| Language | Entry Point | Example |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../bindings/include/lexcount.h) | Release owned JSON strings with `lexcount_v2_free` and library-allocated `uint64_t` arrays with `lexcount_v2_free_u64_array`. Call `lexcount_v2_close` once per counter after all calls finish. |
| **C++17** | [bindings/cpp/lexcount.hpp](../bindings/cpp/lexcount.hpp) | Header-only RAII (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../bindings/swift/Package.swift) | SwiftPM package (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../bindings/ruby/lib/lexcount.rb) | `Fiddle` gem wrapper (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../bindings/go/lexcount.go) | Idiomatic cgo wrapper (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

```cpp
// C++17 (header-only: -Ibindings/include -Ibindings/cpp -llexcount)
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift (SwiftPM package at bindings/swift)
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby (bindings/ruby, requires the fiddle gem)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (cgo module in bindings/go)
package main

import (
    "fmt"
    "log"

    lexcount "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
    c, err := lexcount.Open("gpt-4o", "", true)
    if err != nil {
        log.Print(err)
        return
    }
    defer c.Close()
    tokens, err := c.TextTokens("hello world")
    if err != nil {
        log.Print(err)
        return
    }
    fmt.Println(tokens) // 2
}
```

### Java, Kotlin and C#

Build the same native library once with `cargo build --release --locked --features ffi,parallel --lib`. Keep it next to the application or point to its absolute path. The managed packages require the matching native ABI v2 for the destination OS and CPU.

For Java and Kotlin on 64-bit JDK 17 or 21, use the [JNA build](../bindings/jvm/README.md#build-and-run). On 64-bit JDK 22+ run `python3 bindings/jvm/build.py` from the checkout, add the resulting JAR from `target/jvm` to the classpath, and run the JVM with `--enable-native-access=ALL-UNNAMED` for a classpath application. Named modules can grant access to `io.lexcount` alone. [JVM build and examples](../bindings/jvm/README.md)

```java
var library = io.lexcount.Lexcount.load(java.nio.file.Path.of(System.getenv("LEXCOUNT_LIBRARY")));
try (var counter = library.open("gpt-4o", true)) {
    System.out.println(counter.tokens("hello world"));
}
```

```kotlin
val library = io.lexcount.Lexcount.load(java.nio.file.Path.of(System.getenv("LEXCOUNT_LIBRARY")))
library.open("gpt-4o", true).use { counter ->
    check(counter.tokens("hello world") == 2L)
}
```

For .NET 10 or 11 applications, use the .NET 10 SDK to pack the [C# binding](../bindings/dotnet/README.md) using `dotnet pack bindings/dotnet/Lexcount/Lexcount.csproj -c Release -o dist`. Add the package to your project from the local feed and set `LEXCOUNT_LIBRARY` to the native library.

```csharp
using Lexcount;

using var counter = new Counter("gpt-4o", exactText: true);
Console.WriteLine(counter.TextTokens("hello world"));
```

For local provider pricing and cost conversion, see [tariffs and exchange rates](application.md#local-tariffs-and-currency-conversion).

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # emits dist/lexcount-wasm-2.1.0.tgz
python3 scripts/package_wasm.py --slim  # emits dist/lexcount-wasm-slim-2.1.0.tgz (no bundled OpenAI tables)
```

WASM exposes bundled tokenizers, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, batching, chunking, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, context/cost checks, `imageBytesJson` and `audioBytesJson` for encoded media, `videoJson` for video metadata, and all structured request adapters. See [docs/application.md#webassembly](application.md#webassembly). The packaged `wasm` and `wasm-slim` builds omit PDF parsing.

## CLI & Offline Tokenizer Cache

```sh
cargo install --path . --locked --features cli,parallel

# Provision, verify, prune, or bundle verified artifacts (uses --cache, LEXCOUNT_CACHE, or OS default cache dir)
lexcount cache install Qwen/Qwen3-8B                               # uses HF_TOKEN if set for gated repos
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Inspect models, count text/codebases, budget/chunk, estimate, profile, price, and compare
lexcount info gpt-4o                                               # model limits, capabilities, and pricing
lexcount -q text gpt-4o "hello world"                              # bare count (`2`) for shell scripts
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # auto-detects canonical, OpenAI, Anthropic, or Gemini JSON
lexcount token-spans gpt-4o "hello world"                          # exact UTF-8 byte spans per token
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # direct flag pricing (or JSON on stdin)
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount dimensions gpt-4o 1024 768 --detail low
lexcount pdf claude-sonnet-4-6 tests/fixtures/two-pages.pdf
lexcount audio-file gpt-realtime-2.1 tests/fixtures/silence.wav input --allow-resample
lexcount video gpt-6.3-astra 2000 --fps 2 --width 768 --height 432 --detail original
lexcount audio gpt-6.3-astra 96000 48000 input
lexcount video amazon.nova-lite-v1:0 30000
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

The Astra examples describe one two-second read before video compression. The frames use an estimated 1,616 context tokens and the audio uses 20. The audio corresponds to 40 billable input units. See [Astra video reads](application.md#gpt-63-astra-video-reads) for pricing.

Use `lexcount cache prune --dry-run` to preview removal of corrupt or orphaned SHA-256 files and stale staging files. Omit `--dry-run` to apply the cleanup. Other files and nonempty directories are preserved.
