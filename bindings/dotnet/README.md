# Lexcount for .NET

Count text locally from C#. Reuse a `Counter` across calls and threads. Counting and catalog queries run in the current process with no network calls.

The **Lexcount** NuGet package contains one `net10.0` assembly for both .NET 10 and .NET 11 applications. Deploy the Rust shared library for the same release, OS and architecture separately. The binding checks for ABI v2 on first use.

## Build from a checkout

From the repository root, build the native library, pack the managed assembly, then add it to your app from the local feed. Replace the sample project path with yours.

```sh
cargo build --release --locked --lib --features ffi,parallel
dotnet pack bindings/dotnet/Lexcount/Lexcount.csproj -c Release --artifacts-path target/dotnet -o target/dotnet/feed
dotnet add MyApp/MyApp.csproj package Lexcount --version 2.1.0 --source "$PWD/target/dotnet/feed"
```

Set `LEXCOUNT_LIBRARY` to the absolute path of the trusted native library **before your first call**, or place that library next to `Lexcount.Managed.dll` in the application output. The managed and native files have distinct names on Windows.

| Platform | Native build output |
| --- | --- |
| Linux | `target/release/liblexcount.so` |
| macOS | `target/release/liblexcount.dylib` |
| Windows | `target\release\lexcount.dll` |

## Count text

```csharp
using Lexcount;

using var counter = new Counter("gpt-4o", exactText: true);
TextCount result = counter.Text("hello world");
Console.WriteLine($"{result.Tokens} {result.Unit} ({result.Quality}, {result.Method})");

ulong tokens = counter.TextTokens("hello world");
ulong fromUtf8 = counter.TextTokensUtf8("hello world"u8);
ulong[] batch = counter.TextBatch(["", "hello world", "a\0b"]); // [0, 2, 3]
```

`TextTokens`, `TextTokensUtf8` and `TextBatch` use the binary ABI. Check `counter.Info` for their quality and method. A batch counts each string independently, preserving order, empty strings and embedded NULs. Invalid UTF-16 or UTF-8 fails. Keep input buffers stable until the call returns.

`exactText: true` rejects missing exact tokenizers, proxy routes and unknown dated snapshots. This setting applies to raw text. Requests and media have their own quality and units. Without strict mode a missing artifact can yield an estimate. Corrupt installed artifacts always fail.

## Catalog and tokenizers

- `Catalog.Models()`, `Catalog.ModelInfo(id)` and `Catalog.Artifacts()` return `JsonElement` metadata without loading a tokenizer. For aliases, read the requested ID's `capabilities` alongside the resolved model ID.
- Use `new Counter("Qwen/Qwen3-8B", cache: directory, exactText: true)` with a provisioned Lexcount cache. Alternatively use `Counter.FromArtifact("Qwen/Qwen3-8B", bytes, exactText: true)`. Both verify the registry size and SHA-256.
- For your own tokenizer, use `Counter.FromTokenizerFile(name, format, path)` or `Counter.FromTokenizerBytes(name, format, bytes)`. Formats include `hf_json`, `sentencepiece`, `tekken` and `tiktoken`. Pass the tokenizer's regex as `pattern` for `tiktoken`.

## Requests and media

`Count` accepts any JSON operation supported by `lexcount_v2_count`. `Media` takes encoded bytes plus options for `image`, `pdf`, `wav` or `audio`. These methods return independent `JsonElement` values that remain valid after disposal.

```csharp
using Lexcount;
using System.Text.Json;

using var counter = new Counter("gpt-4o");
var request = JsonSerializer.Serialize(new { op = "fits", text = "hello", budget = 1 });
bool fits = counter.Count(request).GetBoolean();
var image = counter.Media(File.ReadAllBytes("tests/fixtures/square.png"), """{"op":"image","detail":"high"}""");
```

Build requests from trusted operations. Some operations read local paths, so forwarding arbitrary client JSON can expose files. Use JSON escaping for NULs inside text fields. Model IDs, paths, patterns and raw JSON strings cannot contain literal NULs.

Catch `LexcountException` for native operation failures. Invalid managed inputs raise argument or encoding exceptions. Dispose every counter with `using`. Releasing a counter is safe while a native call is running. Later calls throw `ObjectDisposedException`.

## Check the package locally

With the .NET 10 SDK on PATH and `LEXCOUNT_LIBRARY` set, run this from the checkout root in a fresh work directory.

```sh
python3 bindings/dotnet/verify.py --library "$LEXCOUNT_LIBRARY" --work-dir target/dotnet-check
dotnet target/dotnet-check/app/Lexcount.Consumer.dll gpt-4o "" '{"op":"text","text":"hello"}'
```

The verifier builds a NuGet archive, restores a clean consumer from only that local feed, checks the installed assembly and runs native integration tests. To check the same archive with the .NET 11 SDK, rerun the command in a fresh work directory with `--framework net11.0 --package path/to/Lexcount.2.1.0.nupkg`. Append `--cache /path/to/cache` to the Python command to verify the pinned Qwen3-8B tokenizer. The consumer accepts model, cache and operation JSON arguments. It writes a result to standard output on success or a native error to standard error with exit status 42.
