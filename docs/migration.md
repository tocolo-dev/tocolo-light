# Moving from Lexcount to Tocolo

**Tocolo** is pronounced **toko-lo**, short for **Token Counting Locally**. This is a pre-publication rename. Update packages and their native library together. The model IDs, counting rules, result units and tokenizer digests do not change with the name.

## Application checklist

| Interface | What to change |
|---|---|
| Rust and CLI | Use `tocolo` for the Cargo dependency, Rust import and executable. For a local checkout, use its actual path in Cargo.toml. |
| Python | Install the `tocolo-native` distribution and import `tocolo`. Use `python -m tocolo.cache` for cache setup. |
| Node and WebAssembly | Import `tocolo-native`, `tocolo-wasm` or `tocolo-wasm-slim`. Update asset URLs and invalidate any old service-worker cache when deploying. |
| C and C++ | Recompile with `tocolo.h` or `tocolo.hpp`. Link `libtocolo` (`tocolo.dll` on Windows). The symbol prefix is `tocolo_v2_` and the C++ namespace is `tocolo`. |
| Java and Kotlin | Select [one JVM package](../bindings/jvm/README.md), import `io.tocolo` classes and update module access flags. |
| C# | Reference the `Tocolo` NuGet package and namespace. See the [.NET example](../bindings/dotnet/README.md). |
| Go | Update the [v2 module import](../bindings/go/README.md), package name and linker flags. |
| Swift and Ruby | Update SwiftPM imports to `Tocolo`. Install the `tocolo` gem, require `tocolo` and use the `Tocolo` module. |

The new native binaries use the same v2 layouts with new symbol names. Old bindings cannot load them. Use an isolated environment if you need to compare both generations. Avoid copying old compiled artifacts into the renamed package.

## Existing files and settings

- The CLI resolves an explicit `--cache` first, then `TOCOLO_CACHE`, then `LEXCOUNT_CACHE`. The Python cache helper also accepts the old variable. Set the new variable to your existing cache to keep using it without copying data.
- Without an explicit setting, the CLI counts from the OS cache directory named `tocolo`. If that directory does not exist, it checks the old `lexcount` directory. It never mixes two caches. Management commands such as `cache prune` default to the new directory. Pass an explicit directory to manage an older cache.
- Cache bundles retain their format. Verified tokenizer files retain their SHA-256 filenames. Keep the old directory until `tocolo cache verify` succeeds against the intended location.
- In each directory, `count-dir` reads `.gitignore`, `.lexcountignore`, then `.tocoloignore`. Later matching rules win. You can rename the old ignore file when all clients use Tocolo. Check the effect of negated rules if you keep both.
- Set `TOCOLO_LIBRARY` to the matching Tocolo binary or remove the old override to use a packaged library. A stale `LEXCOUNT_LIBRARY` alone raises an error in Python, Node, Ruby and .NET. Ruby also recognizes `TOCOLO_LIB`. Python respects `LEXCOUNT_ACCELERATOR` until you set `TOCOLO_ACCELERATOR`.
- Contributor scripts and CI now use the `TOCOLO_` prefix, including `TOCOLO_TEST_CACHE`. Historical results retain the name and revision that produced them.

After upgrading, `tocolo -q text gpt-4o "hello world"` should print `2`. Check your own artifact-backed model with the intended cache and strict text mode before relying on it.
