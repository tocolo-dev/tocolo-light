package io.tocolo;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.util.List;

import static java.lang.foreign.MemorySegment.NULL;

import static java.lang.foreign.ValueLayout.*;
import static java.nio.charset.StandardCharsets.UTF_8;

/** The subset of bindings/include/tocolo.h used by this binding, for 64-bit hosts. */
@SuppressWarnings("restricted") // Confine the required FFM operations to this class.
final class Native {
    private final Linker linker = Linker.nativeLinker();
    private final SymbolLookup library;
    private final MethodHandle free, close;
    private final MethodHandle open, openArtifact, openTokenizer, count, text, recount, tokens, batch, media;
    private final MethodHandle models, artifacts, modelInfo, counterInfo, rerankPair;

    Native(Path path) {
        if (ADDRESS.byteSize() != Long.BYTES) {
            throw new UnsupportedOperationException("Tocolo requires a 64-bit JVM");
        }
        // A tokenizer may use worker threads. Keep its shared library loaded for the JVM lifetime.
        library = SymbolLookup.libraryLookup(path.toAbsolutePath(), Arena.global());
        MethodHandle version = bind("abi_version", FunctionDescriptor.of(JAVA_INT));
        int abi;
        try {
            abi = (int) version.invokeExact();
        } catch (Throwable e) {
            throw failure(e);
        }
        if (abi != 2) throw new UnsatisfiedLinkError("Expected Tocolo ABI 2, found " + abi);

        free = bind("free", FunctionDescriptor.ofVoid(ADDRESS));
        close = bind("close", FunctionDescriptor.ofVoid(ADDRESS));
        open = pointer("open", ADDRESS, ADDRESS, JAVA_BYTE, ADDRESS);
        openArtifact = pointer("open_artifact", ADDRESS, ADDRESS, JAVA_LONG, JAVA_BYTE, ADDRESS);
        openTokenizer = pointer("open_tokenizer_bytes", ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        count = pointer("count", ADDRESS, ADDRESS);
        text = pointer("text", ADDRESS, ADDRESS, JAVA_LONG);
        recount = optionalPointer("recount", ADDRESS, ADDRESS, JAVA_LONG);
        rerankPair = optionalPointer("rerank_pair", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG);
        tokens = pointer("text_tokens", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        batch = pointer("text_batch", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS);
        media = pointer("media", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        models = pointer("models");
        artifacts = pointer("artifacts");
        modelInfo = pointer("model_info", ADDRESS);
        counterInfo = pointer("counter_info", ADDRESS);
    }

    private MethodHandle bind(String name, FunctionDescriptor descriptor) {
        String symbol = "tocolo_v2_" + name;
        return linker.downcallHandle(library.find(symbol).orElseThrow(
            () -> new UnsatisfiedLinkError("Missing " + symbol)), descriptor);
    }

    // Additive ABI 2 operations may be absent when loading an older library.
    private MethodHandle optionalPointer(String name, MemoryLayout... arguments) {
        return library.find("tocolo_v2_" + name)
            .map(address -> linker.downcallHandle(address, FunctionDescriptor.of(ADDRESS, arguments)))
            .orElse(null);
    }

    private MethodHandle pointer(String name, MemoryLayout... arguments) {
        return bind(name, FunctionDescriptor.of(ADDRESS, arguments));
    }

    // MethodHandle.invokeExact declares Throwable. Downcalls declare no checked exceptions.
    private static RuntimeException failure(Throwable cause) {
        if (cause instanceof Error error) throw error;
        if (cause instanceof RuntimeException error) return error;
        return new IllegalStateException("Tocolo foreign call failed", cause);
    }

    @FunctionalInterface
    private interface Call {
        MemorySegment invoke() throws Throwable;
    }

    private static MemorySegment invoke(Call call) {
        try {
            return call.invoke();
        } catch (Throwable e) {
            throw failure(e);
        }
    }

    private static void release(MethodHandle disposer, MemorySegment pointer) {
        try {
            disposer.invokeExact(pointer);
        } catch (Throwable e) {
            throw failure(e);
        }
    }

    record Handle(MemorySegment pointer) {}

    void close(Handle handle) {
        release(close, handle.pointer());
    }

    private String take(MemorySegment pointer) {
        try {
            // The ABI transfers a NUL-terminated UTF-8 string, without a byte count.
            return pointer.reinterpret(Integer.MAX_VALUE).getString(0, UTF_8);
        } finally {
            release(free, pointer);
        }
    }

    private void check(Call call) {
        MemorySegment error = invoke(call);
        if (error.address() != 0) throw new TocoloException(take(error));
    }

    private String json(Call call) {
        MemorySegment result = invoke(call);
        if (result.address() == 0) throw new IllegalStateException("Missing Tocolo response");
        String json = take(result);
        if (json.startsWith("{\"error\":")) throw new TocoloException(json);
        return json;
    }

    static MemorySegment encode(String value) {
        return MemorySegment.ofArray(Utf8.encode(value));
    }

    static MemorySegment utf8(Arena arena, String value) {
        MemorySegment bytes = encode(value);
        return arena.allocate(bytes.byteSize()).copyFrom(bytes);
    }

    static MemorySegment cString(Arena arena, String value) {
        if (value.indexOf('\0') >= 0) throw new IllegalArgumentException("NUL in C string");
        MemorySegment bytes = encode(value);
        // Arena allocations are zero-filled.
        return arena.allocate(bytes.byteSize() + 1).copyFrom(bytes);
    }

    Handle open(String model, Path cache, boolean exactText) {
        try (var arena = Arena.ofConfined()) {
            var id = cString(arena, model);
            var dir = cache == null ? NULL : cString(arena, cache.toString());
            var out = arena.allocate(ADDRESS);
            check(() -> (MemorySegment) open.invokeExact(id, dir, flag(exactText), out));
            return handle(out);
        }
    }

    Handle openArtifact(String model, byte[] data, boolean exactText) {
        try (var arena = Arena.ofConfined()) {
            var id = cString(arena, model);
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var out = arena.allocate(ADDRESS);
            check(() -> (MemorySegment) openArtifact.invokeExact(
                id, bytes, bytes.byteSize(), flag(exactText), out));
            return handle(out);
        }
    }

    Handle openTokenizer(String name, String format, String pattern, byte[] data) {
        try (var arena = Arena.ofConfined()) {
            var id = cString(arena, name);
            var kind = cString(arena, format);
            var regex = pattern == null ? NULL : cString(arena, pattern);
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var out = arena.allocate(ADDRESS);
            check(() -> (MemorySegment) openTokenizer.invokeExact(
                id, kind, regex, bytes, bytes.byteSize(), out));
            return handle(out);
        }
    }

    private static byte flag(boolean value) {
        return (byte) (value ? 1 : 0);
    }

    private static Handle handle(MemorySegment out) {
        var pointer = out.get(ADDRESS, 0);
        if (pointer.address() == 0) throw new IllegalStateException("Missing counter handle");
        return new Handle(pointer);
    }

    String modelsJson() {
        return json(() -> (MemorySegment) models.invokeExact());
    }

    String artifactsJson() {
        return json(() -> (MemorySegment) artifacts.invokeExact());
    }

    String modelInfoJson(String model) {
        try (var arena = Arena.ofConfined()) {
            var id = cString(arena, model);
            return json(() -> (MemorySegment) modelInfo.invokeExact(id));
        }
    }

    String infoJson(Handle c) {
        return json(() -> (MemorySegment) counterInfo.invokeExact(c.pointer()));
    }

    String countJson(Handle c, String request) {
        try (var arena = Arena.ofConfined()) {
            var data = cString(arena, request);
            return json(() -> (MemorySegment) count.invokeExact(c.pointer(), data));
        }
    }

    String textJson(Handle c, String input, boolean edited) {
        try (var arena = Arena.ofConfined()) {
            var bytes = utf8(arena, input);
            var function = edited && recount != null ? recount : text;
            return json(() -> (MemorySegment) function.invokeExact(c.pointer(), bytes, bytes.byteSize()));
        }
    }

    String rerankPairJson(Handle c, String query, String document) {
        if (rerankPair == null)
            throw new UnsupportedOperationException("rerankPairJson requires a newer Tocolo native library");
        try (var arena = Arena.ofConfined()) {
            var q = utf8(arena, query);
            var d = utf8(arena, document);
            return json(() -> (MemorySegment) rerankPair.invokeExact(c.pointer(), q, q.byteSize(), d, d.byteSize()));
        }
    }

    long tokens(Handle c, String input) {
        try (var arena = Arena.ofConfined()) {
            return tokens(c.pointer(), arena, utf8(arena, input));
        }
    }

    long tokensUtf8(Handle c, byte[] bytes) {
        try (var arena = Arena.ofConfined()) {
            return tokens(c.pointer(), arena, arena.allocateFrom(JAVA_BYTE, bytes));
        }
    }

    private long tokens(MemorySegment c, Arena arena, MemorySegment bytes) {
        var out = arena.allocate(JAVA_LONG);
        check(() -> (MemorySegment) tokens.invokeExact(c, bytes, bytes.byteSize(), out));
        return out.get(JAVA_LONG, 0);
    }

    long[] textBatch(Handle c, List<String> rows) {
        try (var arena = Arena.ofConfined()) {
            var encoded = new MemorySegment[rows.size()];
            var ends = arena.allocate(JAVA_LONG, rows.size());
            long total = 0;
            for (int i = 0; i < rows.size(); ++i) {
                encoded[i] = encode(rows.get(i));
                total += encoded[i].byteSize();
                ends.setAtIndex(JAVA_LONG, i, total);
            }
            var bytes = arena.allocate(total);
            long offset = 0;
            for (var row : encoded) {
                bytes.asSlice(offset, row.byteSize()).copyFrom(row);
                offset += row.byteSize();
            }
            return batch(c.pointer(), arena, bytes, ends, rows.size());
        }
    }

    long[] textBatchUtf8(Handle c, byte[] utf8, long[] ends) {
        try (var arena = Arena.ofConfined()) {
            return batch(c.pointer(), arena, arena.allocateFrom(JAVA_BYTE, utf8),
                arena.allocateFrom(JAVA_LONG, ends), ends.length);
        }
    }

    private long[] batch(MemorySegment c, Arena arena, MemorySegment bytes, MemorySegment ends, long n) {
        var out = arena.allocate(JAVA_LONG, n);
        check(() -> (MemorySegment) batch.invokeExact(c, bytes, bytes.byteSize(), ends, n, out));
        return out.toArray(JAVA_LONG);
    }

    String mediaJson(Handle c, byte[] data, String options) {
        try (var arena = Arena.ofConfined()) {
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var request = cString(arena, options);
            return json(() -> (MemorySegment) media.invokeExact(c.pointer(), bytes, bytes.byteSize(), request));
        }
    }
}
