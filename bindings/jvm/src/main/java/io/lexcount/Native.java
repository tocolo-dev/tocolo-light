package io.lexcount;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

import static java.lang.foreign.ValueLayout.*;
import static java.nio.charset.StandardCharsets.UTF_8;

/** The subset of bindings/include/lexcount.h used by this binding, for 64-bit hosts. */
@SuppressWarnings("restricted") // Confine the required FFM operations to this class.
final class Native {
    private final Linker linker = Linker.nativeLinker();
    private final SymbolLookup library;
    private final MethodHandle free, close;
    final MethodHandle open, openArtifact, openTokenizer, count, text, recount, tokens, batch, media;
    final MethodHandle models, artifacts, modelInfo, counterInfo;

    Native(Path path) {
        if (ADDRESS.byteSize() != Long.BYTES) {
            throw new UnsupportedOperationException("Lexcount requires a 64-bit JVM");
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
        if (abi != 2) throw new UnsatisfiedLinkError("Expected Lexcount ABI 2, found " + abi);

        free = bind("free", FunctionDescriptor.ofVoid(ADDRESS));
        close = bind("close", FunctionDescriptor.ofVoid(ADDRESS));
        open = pointer("open", ADDRESS, ADDRESS, JAVA_BYTE, ADDRESS);
        openArtifact = pointer("open_artifact", ADDRESS, ADDRESS, JAVA_LONG, JAVA_BYTE, ADDRESS);
        openTokenizer = pointer("open_tokenizer_bytes", ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        count = pointer("count", ADDRESS, ADDRESS);
        text = pointer("text", ADDRESS, ADDRESS, JAVA_LONG);
        recount = pointer("recount", ADDRESS, ADDRESS, JAVA_LONG);
        tokens = pointer("text_tokens", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        batch = pointer("text_batch", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS);
        media = pointer("media", ADDRESS, ADDRESS, JAVA_LONG, ADDRESS);
        models = pointer("models");
        artifacts = pointer("artifacts");
        modelInfo = pointer("model_info", ADDRESS);
        counterInfo = pointer("counter_info", ADDRESS);
    }

    private MethodHandle bind(String name, FunctionDescriptor descriptor) {
        String symbol = "lexcount_v2_" + name;
        return linker.downcallHandle(library.find(symbol).orElseThrow(
            () -> new UnsatisfiedLinkError("Missing " + symbol)), descriptor);
    }

    private MethodHandle pointer(String name, MemoryLayout... arguments) {
        return bind(name, FunctionDescriptor.of(ADDRESS, arguments));
    }

    // MethodHandle.invokeExact declares Throwable. Downcalls declare no checked exceptions.
    private static RuntimeException failure(Throwable cause) {
        if (cause instanceof Error error) throw error;
        if (cause instanceof RuntimeException error) return error;
        return new IllegalStateException("Lexcount foreign call failed", cause);
    }

    @FunctionalInterface
    interface Call {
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

    void close(MemorySegment handle) {
        release(close, handle);
    }

    private String take(MemorySegment pointer) {
        try {
            // The ABI transfers a NUL-terminated UTF-8 string, without a byte count.
            return pointer.reinterpret(Integer.MAX_VALUE).getString(0, UTF_8);
        } finally {
            release(free, pointer);
        }
    }

    void check(Call call) {
        MemorySegment error = invoke(call);
        if (error.address() != 0) throw new LexcountException(take(error));
    }

    String json(Call call) {
        MemorySegment result = invoke(call);
        if (result.address() == 0) throw new IllegalStateException("Missing Lexcount response");
        String json = take(result);
        if (json.startsWith("{\"error\":")) throw new LexcountException(json);
        return json;
    }

    static MemorySegment encode(String value) {
        // String.getBytes silently replaces unpaired surrogates.
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            if (!Character.isSurrogate(ch)) continue;
            if (i + 1 == value.length() || !Character.isSurrogatePair(ch, value.charAt(i + 1))) {
                throw new IllegalArgumentException("Unpaired UTF-16 surrogate");
            }
            ++i;
        }
        return MemorySegment.ofArray(value.getBytes(UTF_8));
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
}
