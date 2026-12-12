package io.lexcount;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;

import static java.lang.foreign.MemorySegment.NULL;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;

/** A reusable, thread-safe entry point for one trusted local Lexcount library. */
public final class Lexcount {
    private final Native api;

    private Lexcount(Path path) {
        api = new Native(path);
    }

    /** Load a native library explicitly. The JVM keeps it loaded until process exit. */
    public static Lexcount load(Path library) {
        return new Lexcount(library);
    }

    /** Open a model without a cache, allowing estimates. */
    public Counter open(String model) {
        return open(model, null, false);
    }

    /** Open a model without a cache. Strict mode requires exact raw text tokenization. */
    public Counter open(String model, boolean exactText) {
        return open(model, null, exactText);
    }

    /** Use a pre-provisioned cache directory, or null to use no cache. Never downloads files. */
    public Counter open(String model, Path cache, boolean exactText) {
        try (var arena = Arena.ofConfined()) {
            var id = Native.cString(arena, model);
            var dir = cache == null ? NULL : Native.cString(arena, cache.toString());
            var out = arena.allocate(ADDRESS);
            api.check(() -> (MemorySegment) api.open.invokeExact(id, dir, flag(exactText), out));
            return counter(out);
        }
    }

    /** Open a catalog model using bytes verified against its pinned length and SHA-256. */
    public Counter openArtifact(String model, byte[] data, boolean exactText) {
        try (var arena = Arena.ofConfined()) {
            var id = Native.cString(arena, model);
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var out = arena.allocate(ADDRESS);
            api.check(() -> (MemorySegment) api.openArtifact.invokeExact(
                id, bytes, bytes.byteSize(), flag(exactText), out));
            return counter(out);
        }
    }

    /**
     * Supply a private tokenizer (hf_json, tiktoken, tekken, sentencepiece).
     * Pass null for pattern except for tiktoken, which needs its split pattern.
     */
    public Counter openTokenizer(String name, String format, String pattern, byte[] data) {
        try (var arena = Arena.ofConfined()) {
            var id = Native.cString(arena, name);
            var kind = Native.cString(arena, format);
            var regex = pattern == null ? NULL : Native.cString(arena, pattern);
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var out = arena.allocate(ADDRESS);
            api.check(() -> (MemorySegment) api.openTokenizer.invokeExact(
                id, kind, regex, bytes, bytes.byteSize(), out));
            return counter(out);
        }
    }

    private static byte flag(boolean value) {
        return (byte) (value ? 1 : 0);
    }

    private Counter counter(MemorySegment out) {
        MemorySegment handle = out.get(ADDRESS, 0);
        if (handle.address() == 0) throw new IllegalStateException("Missing counter handle");
        try {
            return new Counter(api, handle);
        } catch (RuntimeException | Error e) {
            api.close(handle);
            throw e;
        }
    }

    /** All catalog models as JSON. */
    public String modelsJson() {
        return api.json(() -> (MemorySegment) api.models.invokeExact());
    }

    /** Pinned artifact metadata as JSON. */
    public String artifactsJson() {
        return api.json(() -> (MemorySegment) api.artifacts.invokeExact());
    }

    /** Model metadata, including quality with and without a cache. */
    public String modelInfoJson(String model) {
        try (var arena = Arena.ofConfined()) {
            var id = Native.cString(arena, model);
            return api.json(() -> (MemorySegment) api.modelInfo.invokeExact(id));
        }
    }
}
