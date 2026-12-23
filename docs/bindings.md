# Bindings and local builds

The native and WebAssembly adapters use the same `no_std` Rust counting
code. The C ABI accepts caller-owned buffers. Higher-level bindings may
allocate memory to encode inputs, store results or track message costs.

The default engine (`tocolo-light-v3`) supports 26 families plus `universal`.
The high-level adapters default to `selective`. They expose streams,
fragments, chat and tool counts, history fitting and media estimates.
In C, select a mode explicitly and combine the text counts with the
chat and tool overhead functions. The C header has no message-list
API. See the [chat and media rules](media.md).

The legacy first-generation (`tocolo-light-v1`) engine remains available in
every binding under `V1Estimator` (or `Estimator.V1` in Java/Kotlin) and C ABI
`tocolo_light_v1_*` with frozen results in `tests/contract.tsv`.
The default engine has its own [100-case contract](../tests/contract-v3.tsv),
including expected sampling metadata, Full streaming totals, token ranges,
prefix byte offsets and single-message chat counts.

Resolve a [model or family](models.md) once, then reuse the estimator. Empty
strings return zero. Embedded NULs are ordinary text. All modes are estimates;
use an exact tokenizer when exceeding a hard context limit is unacceptable.

Share an estimator across workers. Use a separate stream for each ordered
conversation. Python, Java/Kotlin, .NET and Ruby serialize individual
operations on one stream. Concurrent producers can still arrive in any
order. Use the stream's copy method for an independent checkpoint. In Go,
C and C++, protect reads and copies of a stream while another thread
appends to it. Keep C input storage immutable throughout each call.

Check fit-plan indices before sending a request. Leading messages get
priority but can be dropped, and the retained suffix can be empty.
See the [integration guide](integrations.md) for a checked example. Treat
`resume` as a seed for the corresponding raw prefix. For an identical
continuation, copy the original stream.

Building distribution files uses Python 3.11+ and Rust 1.91+. The combined
build also needs npm and the `wasm32-unknown-unknown` Rust target:

```sh
export CARGO_NET_OFFLINE=true
cargo build --release --locked -p tocolo-light -p tocolo-light-native
python3 scripts/package.py --abi3
```

Use `--only native`, `--only python` or `--only js` with `package.py` to build
a subset. Generated files go into `dist/`. See [releasing.md](releasing.md) for
the full verification matrix.

## Python

Python 3.10+ with an embedded native library. Pass `--abi3` on macOS, Linux or Windows MSVC
(with a C compiler and Python headers) to build the CPython 3.10+ stable-ABI
accelerator wheel alongside the portable `ctypes` wheel. The `abi3` extension accelerates `tokens`, `tokens_batch`, `tokens_range_batch`,
`prefix_within_tokens`, `overlap_start`, `Stream`, and `Fragment` directly via
`METH_FASTCALL`, while the portable `ctypes` fallback also batches `tokens_batch`
through `tocolo_light_v3_tokens_batch` (`2.16×` faster than per-item calls):

```sh
python3 scripts/package.py --only python --abi3
python3 -m pip install --no-index --find-links=dist --no-deps tocolo-light==0.1.0
```

```python
import tocolo_light as tl

# Zero-arg drop-in replacement for len(text) // 4:
print(tl.tokens("hello world"))

# Model-aware estimation, streaming resume, chat messages, and media:
est = tl.Estimator("claude", mode="selective")
dyn = tl.Estimator.for_model("gpt-6-mini-2027")  # heuristic match or Universal
prefix = "You are helpful.\n"
st = est.resume(prefix, known_tokens=est.prepare(prefix).tokens())
print(st.push("Explain Rust lifetimes."))
print(est.chat_tokens([{"role": "user", "content": "今日は良い天気です"}]))
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)  # 3000
```

See [bindings/python/README.md](../bindings/python/README.md).

## JavaScript, TypeScript and WebAssembly

Synchronous, zero-network WebAssembly for Node 18+ and browsers.
Two entrypoints ship inside the single `tocolo-light` npm package:

- `tocolo-light`: full all-26 + `universal` + `v1` + `media` WASM (**`7.10 MiB`**
  raw / `4.52 MiB` gz9).
- `tocolo-light/universal`: sub-200 KiB gzipped edge-optimized `universal`-only
  WASM (**`317.0 KiB` raw / `195.2 KiB` gz9** — unified `192 KiB` L2 `Pair2 + Four64`
  core, 100% bit-exact with full `Profile::Universal`).

```sh
npm install --offline /path/to/dist/tocolo-light-0.1.0.tgz
```

Both npm loaders compile WASM from bytes. A host that disables synchronous
WASM compilation needs a separate precompiled integration. The sizes above
measure the WASM modules. The npm package includes both modules and their
JavaScript loaders.

```js
import { Estimator, MediaEstimator, families, tokens, tokensRange } from "tocolo-light";
// For smaller bundles without family selection use this import instead.
// import { Estimator, tokens } from "tocolo-light/universal";

console.log(tokens("hello world"));
console.log(tokensRange("hello world"));
const est = new Estimator("gpt-4o", "selective");
console.log(est.truncate("The quick brown fox jumps over the lazy dog.", 4, "word"));
const longDoc = "One sentence. ".repeat(400);
console.log([...est.chunks(longDoc, 256, { overlapTokens: 32, boundary: "word" })]);
console.log(est.chatTokens([{ role: "user", content: "こんにちは" }]));
console.log(new MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", true));
console.log(families());
```

Open `dist/tocolo-light.html` directly for the self-contained 5-tab offline
full-`v3` browser playground (Estimate & Truncate, Compare Models, Chunking Lab,
Chat Messages, and Media Calculator). See [bindings/js/README.md](../bindings/js/README.md).

## C, C++, pkg-config, CMake and Homebrew

Headers live under `bindings/include/tocolo_light.h` and
`bindings/cpp/tocolo_light.hpp` (and `include/` in the native release ZIP).
The native ZIP also bundles relocatable `lib/pkgconfig/tocolo-light.pc` and
`lib/cmake/TocoloLight/TocoloLightConfig.cmake`, and a Homebrew formula template
lives in `packaging/homebrew/tocolo-light.rb`. Link `-ltocolo_light`, or use
`pkg-config --cflags --libs tocolo-light` / `find_package(TocoloLight REQUIRED)`.

Plan for stack space on constrained native threads. A release build on
macOS arm64 used about 3 KiB for one text estimate, 8 KiB for a text batch,
10 KiB for one range and 23 KiB for a range batch in a C test. These are
measurements for one workload. Other inputs can use more space. Allow room
for callers, wrappers and debug builds. For a small thread stack,
use a separate worker or test the actual binary and stack configuration.

The C checked entry points validate all input bytes. Only use a
`_valid_utf8` entry point if you can guarantee that **all** bytes remain valid
UTF-8 and unchanged for the call. Keep batch arrays aligned and separate from
the output. The C++ `truncate` and `chunks` methods return views, and `Message`
and `Tool` borrow their fields. Keep the backing strings alive and unchanged
until you finish using those views. Store an owning string in a variable before
passing it to a view-returning method.

```c
#include "tocolo_light.h"
int main(void) {
    int32_t id = tocolo_light_v3_resolve((const uint8_t *)"claude", 6);
    if (id < 0) return 1;
    tocolo_light_result result;
    int status = tocolo_light_v3_estimate(id, TOCOLO_LIGHT_SELECTIVE,
        (const uint8_t *)"hello world", 11, &result);
    return status == 0 && result.tokens >= 2 ? 0 : 1;
}
```

```cpp
#include "tocolo_light.hpp"
using namespace tocolo_light;

int main() {
    Estimator est("claude");
    auto res = est.estimate("hello world");
    MediaEstimator media("gpt-6-astra");
    return res.tokens >= 2 && media.image(2048, 2048, Detail::high).image == 3000 ? 0 : 1;
}
```

The C ABI preserves every `tocolo_light_v1_*` symbol untouched alongside
`tocolo_light_v3_*` (estimation, `tokens_batch`, `tokens_range[_batch]`,
`prefix_within_tokens`, `overlap_start`, `stream_*`, `fragment_*`,
`chat_overhead`, `tool_overhead`) and `tocolo_light_media_*`.

## Go

Use the Go 1.20+ module under `bindings/go` via cgo (`CGO_ENABLED=1`,
`CGO_LDFLAGS=-L/abs/path/to/lib`). Ship the matching native library.
A missing library or symbol can prevent the process from starting. If the
loaded library reports an incompatible ABI, constructors and operations
that return errors report `light.ErrIncompatibleABI`. Always check the error
before using the result, including when calling `Fits`.

```go
import light "github.com/tocolo-dev/tocolo-light/bindings/go"

func chatEstimate(text string) (uint64, error) {
    est, err := light.New("gpt-4o", light.Selective)
    if err != nil {
        return 0, err
    }
    return est.ChatTokens([]light.Message{{Role: "user", Content: text}})
}
```

## Swift

Swift 5.9+ SwiftPM package under `bindings/swift`:

```swift
import TocoloLight

let est = try Estimator(model: "gpt-4o", mode: .selective)
let res = try est.estimate("hello world")
let chat = try est.chatTokens([Message(role: "user", content: "Hi")])
let img = try MediaEstimator(model: "gpt-6-astra").image(width: 2048, height: 2048, detail: .high)
```

## Ruby

Fiddle-based binding under `bindings/ruby` (`python3 scripts/package_extra.py --only ruby`):

```ruby
require "tocolo_light"

est = TocoloLight::Estimator.new("gpt-4o")
puts est.tokens("hello world")
puts est.chat_tokens([{ role: "user", content: "Hello!" }])
puts TocoloLight::MediaEstimator.new("gpt-6-astra").image(2048, 2048, detail: :high).total
```

## Java and Kotlin

Java 17+ JNA binding under `bindings/jvm` (`python3 scripts/package_extra.py --only jvm`):

```java
import tocolo.light.Estimator;

var est = new Estimator("gpt-4o", Estimator.Mode.SELECTIVE);
long n = est.tokens("hello world");
long chat = est.chatTokens(java.util.List.of(new Estimator.Message("user", "Hello!")));
long img = new Estimator.Media("gpt-6-astra").image(2048, 2048, Estimator.Detail.HIGH).total();
```

```kotlin
import tocolo.light.Estimator

val est = Estimator("gpt-4o")
println(est.tokens("hello world"))
println(Estimator.Media("gpt-6-astra").image(2048, 2048, Estimator.Detail.HIGH).total())
```

## C# and .NET

.NET 10 binding under `bindings/dotnet` (`python3 scripts/package_extra.py --only dotnet`):

```csharp
using Tocolo.Light;

var est = new Estimator("gpt-4o", Mode.Selective);
Console.WriteLine(est.Tokens("hello world"));
Console.WriteLine(est.ChatTokens(new[] { new Message("user", "Hello!") }));
var media = new MediaEstimator("gpt-6-astra");
Console.WriteLine(media.Image(2048, 2048, Detail.High).Total);
```

See [media.md](media.md) for multimodal and chat framing rules, and
[integrations.md](integrations.md) for OpenAI, Anthropic, Vercel AI SDK, and
RAG recipes.
