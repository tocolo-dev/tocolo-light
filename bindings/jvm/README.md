# Lexcount for Java and Kotlin

Java and Kotlin/JVM share the same API and [C ABI](../include/lexcount.h). Choose **one** JAR for a 64-bit JVM. Both export the module `io.lexcount` and use the same native Lexcount library.

| Runtime | Application classpath | Native calls |
|---|---|---|
| JDK 22+ | `lexcount-<version>.jar` | The JDK's stable [Foreign Function & Memory API](https://openjdk.org/jeps/454) |
| JDK 17 or 21 | `lexcount-jna-<version>.jar` and `net.java.dev.jna:jna-jpms:5.19.1` | [JNA](https://github.com/java-native-access/jna) with its bundled native dispatcher |

Use the first row on newer JDKs. The second row targets Java 17 bytecode and needs no incubator or preview flags. Never place both Lexcount JARs on the same classpath. The JARs include neither the Rust library nor tokenizer files. No code downloads dependencies at runtime.

## Build and run

From the checkout, use Python 3.11+, a JDK with `javac`, and Rust. Build the native library once.

```sh
cargo build --release --locked --features ffi,parallel --lib
```

For JDK 22+ run `python3 bindings/jvm/build.py`. The JAR and matching sources are in `target/jvm`. Use `--enable-native-access=ALL-UNNAMED` on the classpath. For a named module, use `requires io.lexcount;` and `--enable-native-access=io.lexcount`.

For JDK 17 or 21, provision the pinned JNA JAR once, then build offline.

```sh
python3 bindings/jvm/fetch_jna.py target/jvm/tools
python3 bindings/jvm/build.py --jna target/jvm/tools --out target/jvm-jna
```

Put the compatibility JAR from `target/jvm-jna` and the verified `jna-jpms-5.19.1.jar` from `target/jvm/tools` on the classpath or module path. Use `-Djna.nosys=true` to prefer the packaged dispatcher over a system installation. Use a private, executable temporary directory for JNA extraction. For named modules add `requires io.lexcount;`. If testing this variant on a JDK that restricts native access, grant access to `com.sun.jna` on the module path or `ALL-UNNAMED` on the classpath.

Always load a trusted matching `target/release/liblexcount.so`, `target/release/liblexcount.dylib` or `target/release/lexcount.dll`. Load once, then open one counter per active model and reuse it. Close it at shutdown. For many short strings use `textBatch` to cross the native boundary once.

### Java

```java
import io.lexcount.Lexcount;
import java.nio.file.Path;
import java.util.List;

class Example {
    public static void main(String[] args) {
        var lib = Lexcount.load(Path.of(args[0]));
        try (var counter = lib.open("gpt-4o", true)) {
            System.out.println(counter.textJson("hello world"));
            long count = counter.tokens("hello world");  // 2
            long[] rows = counter.textBatch(List.of("a\0b", "東京", ""));  // 3, 1, 0
            String image = counter.countJson("""
                {"op":"image","width":1024,"height":1024,"detail":"high"}
                """);
        }
    }
}
```

### Kotlin/JVM

```kotlin
import io.lexcount.Lexcount
import java.nio.file.Path

fun main(args: Array<String>) {
    val lib = Lexcount.load(Path.of(args.single()))
    lib.open("text-embedding-3-small", true).use { counter ->
        val counts: LongArray = counter.textBatch(listOf("hello world", ""))
        check(counts.contentEquals(longArrayOf(2, 0)))
    }
}
```

## Quality, errors and ownership

- `open(model)` allows estimates. `open(model, true)` requires exact raw text tokenization. Strict mode does not extend that guarantee to message templates, media or billing. Check `counter.infoJson()` for the active method and quality, and `textJson(text)` for the full count. Numeric fast paths omit metadata.
- `tokensUtf8(bytes)` and `textBatchUtf8(bytes, ends)` accept UTF-8, including NUL. Ends are cumulative byte offsets, not JVM string indices. Repeated offsets represent empty rows. Malformed UTF-8 and split characters fail. Java strings with unpaired UTF-16 surrogates fail before calling Rust.
- `countJson(request)` accepts the [counter operation schema](../../docs/architecture.md) for structured requests, costs, budgets and files. Encode user values with your JSON serializer. An embedded NUL in a JSON string must be escaped as `\u0000`. For raw files in memory, call e.g. `mediaJson(png, "{\"op\":\"image\",\"detail\":\"low\"}")`. Keep large decimal costs as strings.
- Discover models with `lib.modelsJson()`, `lib.modelInfoJson(id)` and `lib.artifactsJson()`. After provisioning a local cache, use `lib.open(id, cacheDirectory, true)`. Alternatively `lib.openArtifact(id, bytes, true)` verifies the pinned length and SHA-256 in memory. For a private tokenizer use `lib.openTokenizer(name, format, pattern, bytes)`. Supply a split pattern for `tiktoken` and null for other formats.
- Share a counter between threads. `close()` waits for ongoing calls and is idempotent. A closed handle throws `IllegalStateException`. Use try-with-resources or Kotlin `use` even though a cleaner is provided. The binding copies inputs during calls and releases native results before returning. Native rejections raise `LexcountException` whose message preserves the JSON error. Invalid JVM strings raise `IllegalArgumentException`.

## Verify the packaged JAR

Set `LEXCOUNT_LIBRARY` to the built native library. Only the fetch scripts need network access. The build verifies the SHA-256 of each dependency before use, including the optional [Kotlin compiler](https://github.com/JetBrains/kotlin/releases/tag/v2.2.21). Omit the fetch step and `--kotlin` for Java-only tests. Add `--cache target/verification/assets` to exercise the pinned MiniLM tokenizer on disk and in memory.

```sh
python3 bindings/jvm/fetch_kotlin.py target/jvm/tools
python3 bindings/jvm/build.py --test --library "$LEXCOUNT_LIBRARY" --kotlin target/jvm/tools
```

For the compatibility build, add `--jna target/jvm/tools --out target/jvm-jna` to the test command after provisioning JNA. Tests compile consumers against the packaged JAR in a fresh directory and run Java on both the classpath and module path. Use `--test --prebuilt target/managed` with the same test options to exercise an existing JAR compiled on another JDK. The test-only bridge accepts model, cache path and request, emits JSON on success and exits 42 on native rejection. For example on Unix, with the version matching the built JAR:

```sh
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')
export LEXCOUNT_LIBRARY
java --enable-native-access=ALL-UNNAMED -cp "target/jvm/lexcount-$version.jar:target/jvm/test-classes" \
    JvmBridge gpt-4o "" '{"op":"text","text":"hello world"}'
```
