# Bindings and local builds

Every adapter uses the same Rust scorer. Results describe **raw text** with
`quality = "estimate"` and `method = "tocolo-light-v1"`. Resolve a
[model or family](models.md) once, then reuse the estimator. Choose `tiny`,
`fast`, `balanced` or `full`. Empty strings return zero. Embedded NULs are
ordinary text. Use a real tokenizer when exceeding a limit is unacceptable.

These packages are local prototypes. The commands below run from a source
checkout. The runtime needs no credentials, external data or network.
Building distribution files uses Python 3.11+ and Rust 1.91+. The combined
build also needs npm and the `wasm32-unknown-unknown` Rust target.

```sh
export CARGO_NET_OFFLINE=true
cargo build --release --locked -p tocolo-light -p tocolo-light-native
python3 scripts/package.py
```

Use `--only native`, `--only python` or `--only js` with `package.py` to
build a subset. Install any missing build tools first. Generated files go
in `dist/`. The archive and wheel contain binaries for the build host.
See the [Rust example](../README.md#rust) and [release checks](releasing.md).

## Python

Use a Python 3.10+ virtual environment. For the faster CPython path, add
`--abi3` when building on macOS or Linux with a C compiler and Python
development headers. This builds both the accelerated wheel and the portable
`ctypes` wheel. Pip selects the compatible build from the local directory.

```sh
python3 scripts/package.py --only python --abi3
python3 -m pip install --no-index --find-links=dist --no-deps tocolo-light==0.1.0
```

```python
from tocolo_light import Estimator

counter = Estimator("gpt-4o", mode="balanced")
assert counter.tokens("hello world") == 2
print(counter.estimate("今日は良い天気です"))
```

Both wheels include the native library. The `cp310-abi3` build uses the
[limited API](https://docs.python.org/3/c-api/stable.html) to pass an
immutable string directly to Rust. Free-threaded builds can use the portable
wheel. For direct source imports through `ctypes`, add
`bindings/python` to `PYTHONPATH` and set `TOCOLO_LIGHT_LIBRARY` to the
absolute library path. CPython reuses an immutable string's cached UTF-8
view. Bytes are checked in full. [Python details](../bindings/python/README.md)

## JavaScript, TypeScript and WebAssembly

Install the tarball in your own Node 18+ project with
`npm install --offline /path/to/dist/tocolo-light-0.1.0.tgz`.

```js
import { Estimator, families } from "tocolo-light";

const counter = new Estimator("gpt-4o", "fast");
console.log(counter.tokens("hello world"), counter.estimate("こんにちは"));
console.log(families());
```

Node supports ESM, CommonJS and both sets of TypeScript declarations.
The Node entry reads `core.wasm` once, on demand. The `tocolo-light/browser`
export is a self-contained ES module with embedded WebAssembly. The browser
must allow WebAssembly compilation. Strings are encoded before scoring.
Invalid UTF-8 arrays and unpaired UTF-16 surrogates throw. See [JavaScript
details](../bindings/js/README.md).

Open `dist/tocolo-light.html` directly for the self-contained playground.
It works offline and keeps input on the device. Exact reference counts are
precomputed for the offered examples and available only for unedited text
and matching reference families.

For a custom Wasm host, `dist/tocolo-light-0.1.0.wasm` exports the v1 C
functions, memory and `__heap_base`. The [JavaScript adapter](../bindings/js/engine.js)
shows how to reserve scratch space and refresh views after memory growth.
Addresses and `size_t` are 32-bit. The output is two little-endian 64-bit
integers. Keep input and output separate.

## C and C++

The native ZIP includes `bin/`, `lib/`, `include/` and source adapters.
In a source checkout, the headers are under `bindings/include` and
`bindings/cpp`. Link `-ltocolo_light` with the library directory on the
linker and runtime loader search paths. For example, from the repository

```sh
cc -std=c11 -Ibindings/include tests/native.c -Ltarget/release \
   -ltocolo_light -Wl,-rpath,"$PWD/target/release" -o target/native-test
target/native-test
```

```c
#include "tocolo_light.h"
int main(void) {
    int32_t id = tocolo_light_v1_resolve((const uint8_t *)"gpt-4o", 6);
    if (id < 0) return 1;
    tocolo_light_result result;
    int status = tocolo_light_v1_estimate(id, TOCOLO_LIGHT_BALANCED,
        (const uint8_t *)"hello world", 11, &result);
    return status == 0 && result.tokens == 2 ? 0 : 1;
}
```

The [C header](../bindings/include/tocolo_light.h) defines the error codes.
Pass byte lengths excluding any terminator. An error leaves the output
untouched. The checked entry validates the entire input. The trusted
`_estimate_valid_utf8` entry is only for adapters that already guarantee
valid UTF-8 in one immutable buffer for the entire call. Violating that
contract is undefined behavior. There are no handles to destroy.

```cpp
#include "tocolo_light.hpp"
int main() {
    tocolo_light::Estimator counter("gpt-4o", tocolo_light::Mode::balanced);
    return counter.estimate("hello world").tokens == 2 ? 0 : 1;
}
```

The C++17 wrapper throws `std::invalid_argument` on an unknown model,
unsupported mode or invalid input.

## Go

The local module in `bindings/go` uses Go 1.20+ and cgo. A consuming module
can use `require tocolo-light v0.1.0` and
`replace tocolo-light => ../tocolo-light/bindings/go`. Supply
`CGO_ENABLED=1` and `CGO_LDFLAGS=-L/absolute/path/to/lib`. Make the same
library available to the loader, for example via `DYLD_LIBRARY_PATH` on
macOS or `LD_LIBRARY_PATH` on Linux during development.

```go
import light "tocolo-light"

func count(text string) (uint64, error) {
    counter, err := light.New("gpt-4o", light.Balanced)
    if err != nil { return 0, err }
    return counter.Tokens(text)
}
```

Go strings may contain arbitrary bytes, so the adapter checks UTF-8.
`counter.Estimate(text)` also reports the family and sampling details.

## Swift

The Swift 5.9+ package under `bindings/swift` exposes the `TocoloLight`
library through a system module. Add it as a local SwiftPM dependency.
Set the library search path and runpath to the built native directory.
The [Swift test command](../scripts/test_bindings.py) shows the linker flags.

```swift
import TocoloLight

let counter = try Estimator(model: "gpt-4o", mode: .balanced)
let result = try counter.estimate("hello world")
print(result.tokens, result.sampled)
```

## Ruby

`python3 scripts/package_extra.py --only ruby` builds and tests the host
gem. Install using `gem install --local dist/tocolo-light-*.gem`. The
adapter uses Fiddle and supports a source override via an absolute
`TOCOLO_LIGHT_LIBRARY` path.

```ruby
require "tocolo_light"

counter = TocoloLight::Estimator.new("gpt-4o", mode: :balanced)
puts counter.estimate("hello world").tokens
```

## Java and Kotlin

`python3 scripts/package_extra.py --only jvm` builds a host-specific JAR
with a Java 17 API. Put this JAR and `net.java.dev.jna:jna-jpms:5.19.1`
on the classpath. JNA can load the embedded native library. For a separate
library, set `-Djna.library.path=/absolute/path/to/lib`.

```java
import tocolo.light.Estimator;

class Example {
    public static void main(String[] args) {
        var counter = new Estimator("gpt-4o", Estimator.Mode.BALANCED);
        System.out.println(counter.estimate("hello world").tokens());
    }
}
```

```kotlin
import tocolo.light.Estimator

fun main() {
    val counter = Estimator("gpt-4o", Estimator.Mode.BALANCED)
    println(counter.tokens("hello world"))
}
```

## C# and .NET

`python3 scripts/package_extra.py --only dotnet` creates a .NET 10
package with the host's runtime-specific native library. Add the local
`dist/` directory as a NuGet source and reference `Tocolo.Light` version
`0.1.0` in a matching project.

```csharp
using Tocolo.Light;

var counter = new Estimator("gpt-4o", Mode.Balanced);
Console.WriteLine(counter.Estimate("hello world").Tokens);
```

The Java, Kotlin and .NET bindings check UTF-16 and convert it to UTF-8
before calling the native library. The [CPU measurements](benchmarks.md)
distinguish the bounded Rust scorer from work in the host runtime.
