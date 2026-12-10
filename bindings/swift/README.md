# Lexcount Swift Bindings

Swift Package Manager (`Package.swift`) bindings to the compiled Lexcount Rust core (`liblexcount`) via the versioned C ABI (`lexcount_v2_*`), with `Sendable` concurrency safety and reader-writer locking.

## Build & Link

Build the Rust shared library from the repository root:

```bash
cargo build --release --locked --features ffi,parallel --lib
```

Then build the Swift package pointing the linker at `target/release`:

```bash
cd bindings/swift
swift build \
  -Xlinker -L"$PWD/../../target/release" \
  -Xlinker -rpath -Xlinker "$PWD/../../target/release"
```

## Quickstart

```swift
import Lexcount

let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
let stream = try counter.stream()
_ = try stream.push("hello")
let total = try stream.push(" world")              // 2
```

## License

MIT — see [LICENSE](LICENSE).
