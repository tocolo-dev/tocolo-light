# Lexcount for Java and Kotlin

A small Java module for 64-bit JDK 22+ uses the [Foreign Function & Memory API](https://docs.oracle.com/en/java/javase/22/docs/api/java.base/java/lang/foreign/package-summary.html)
and the [Lexcount C ABI](../include/lexcount.h). Kotlin/JVM callers use the same classes. There is no JNI shim, dependency resolver or tokenizer download at runtime. Bring a matching native library built with the Rust `ffi` feature. The JAR contains no native binaries or model data.

## Build and run

From the repository root, use Python 3.11+, a JDK with `javac`, and Rust for the native library.

```sh
cargo build --release --locked --features ffi,parallel --lib
python3 bindings/jvm/build.py
```

Take `target/jvm/lexcount-<version>.jar` from the build output and put it on the application classpath, for example with Gradle `implementation(files("libs/lexcount-<version>.jar"))`. The build reads the version from Cargo.toml. A matching sources JAR is also produced.

Use `--enable-native-access=ALL-UNNAMED` on the JVM command line for classpath applications. On the module path, add `requires io.lexcount;` to your application module and grant native access only to `io.lexcount` with `--enable-native-access=io.lexcount`. Always load a trusted local library, e.g. `target/release/liblexcount.so`, `target/release/liblexcount.dylib`, or `target/release/lexcount.dll`. The library is checked for ABI major 2 and stays loaded for the JVM lifetime.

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

Set `LEXCOUNT_LIBRARY` to the built native library. The optional [Kotlin compiler](https://github.com/JetBrains/kotlin/releases/tag/v2.2.21) acquisition uses `curl` and is the only network step. The build checks its SHA-256 before use. Omit the fetch step and `--kotlin` for Java-only tests. Add `--cache target/verification/assets` to exercise the pinned MiniLM tokenizer on disk and in memory.

```sh
python3 bindings/jvm/fetch_kotlin.py target/jvm/tools
python3 bindings/jvm/build.py --test --library "$LEXCOUNT_LIBRARY" --kotlin target/jvm/tools
```

Tests compile consumers against the packaged JAR in a fresh directory. The test-only bridge accepts model, cache path and request, emits JSON on success and exits 42 on native rejection. For example on Unix, with the version matching the built JAR:

```sh
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')
export LEXCOUNT_LIBRARY
java --enable-native-access=ALL-UNNAMED -cp "target/jvm/lexcount-$version.jar:target/jvm/test-classes" \
    JvmBridge gpt-4o "" '{"op":"text","text":"hello world"}'
```
