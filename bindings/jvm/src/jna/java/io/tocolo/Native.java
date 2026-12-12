package io.tocolo;

import com.sun.jna.Library;
import com.sun.jna.Pointer;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

import static java.nio.charset.StandardCharsets.UTF_8;

/** 64-bit JNA adapter. Public types, validation and handle ownership are shared with FFM. */
final class Native {
    // Rust workers may survive the last Java handle. Retain the library, not the counters.
    private static final ConcurrentHashMap<Path, Api> LOADED = new ConcurrentHashMap<>();
    private final Api api;

    public interface Api extends Library {
        int tocolo_v2_abi_version();
        void tocolo_v2_free(Pointer result);
        void tocolo_v2_close(Pointer counter);
        Pointer tocolo_v2_open(byte[] model, byte[] cache, byte strict, Pointer[] out);
        Pointer tocolo_v2_open_artifact(byte[] model, byte[] data, long length, byte strict, Pointer[] out);
        Pointer tocolo_v2_open_tokenizer_bytes(byte[] name, byte[] format, byte[] pattern, byte[] data,
                                                 long length, Pointer[] out);
        Pointer tocolo_v2_models();
        Pointer tocolo_v2_artifacts();
        Pointer tocolo_v2_model_info(byte[] model);
        Pointer tocolo_v2_counter_info(Pointer counter);
        Pointer tocolo_v2_count(Pointer counter, byte[] request);
        Pointer tocolo_v2_text(Pointer counter, byte[] input, long length);
        Pointer tocolo_v2_recount(Pointer counter, byte[] input, long length);
        Pointer tocolo_v2_rerank_pair(Pointer counter, byte[] query, long queryLength,
                                      byte[] document, long documentLength);
        Pointer tocolo_v2_text_tokens(Pointer counter, byte[] input, long length, long[] out);
        Pointer tocolo_v2_text_batch(Pointer counter, byte[] input, long length, long[] ends, long rows, long[] out);
        Pointer tocolo_v2_media(Pointer counter, byte[] data, long length, byte[] options);
    }

    Native(Path path) {
        if (com.sun.jna.Native.POINTER_SIZE != Long.BYTES || com.sun.jna.Native.SIZE_T_SIZE != Long.BYTES) {
            throw new UnsupportedOperationException("Tocolo requires a 64-bit JVM");
        }
        try {
            var file = path.toRealPath();
            if (!Files.isRegularFile(file)) throw new IllegalArgumentException("Expected a native library file");
            api = LOADED.computeIfAbsent(file, Native::load);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Api load(Path path) {
        var api = com.sun.jna.Native.load(path.toString(), Api.class);
        int abi = api.tocolo_v2_abi_version();
        if (abi != 2) throw new UnsatisfiedLinkError("Expected Tocolo ABI 2, found " + abi);
        return api;
    }

    record Handle(Pointer pointer) {}

    void close(Handle c) {
        api.tocolo_v2_close(c.pointer());
    }

    private String take(Pointer p) {
        if (p == null) throw new IllegalStateException("Missing Tocolo response");
        try {
            return p.getString(0, UTF_8.name());
        } finally {
            api.tocolo_v2_free(p);
        }
    }

    private String json(Pointer p) {
        String result = take(p);
        if (result.startsWith("{\"error\":")) throw new TocoloException(result);
        return result;
    }

    private void check(Pointer error) {
        if (error != null) throw new TocoloException(take(error));
    }

    private static byte[] cString(String text) {
        if (text.indexOf('\0') >= 0) throw new IllegalArgumentException("NUL in C string");
        var bytes = Utf8.encode(text);
        return Arrays.copyOf(bytes, Math.addExact(bytes.length, 1));
    }

    private static Handle handle(Pointer[] out) {
        if (out[0] == null) throw new IllegalStateException("Missing counter handle");
        return new Handle(out[0]);
    }

    Handle open(String model, Path cache, boolean strict) {
        var out = new Pointer[1];
        check(api.tocolo_v2_open(cString(model), cache == null ? null : cString(cache.toString()),
            (byte) (strict ? 1 : 0), out));
        return handle(out);
    }

    Handle openArtifact(String model, byte[] data, boolean strict) {
        var out = new Pointer[1];
        check(api.tocolo_v2_open_artifact(cString(model), data.clone(), data.length, (byte) (strict ? 1 : 0), out));
        return handle(out);
    }

    Handle openTokenizer(String name, String format, String pattern, byte[] data) {
        var out = new Pointer[1];
        check(api.tocolo_v2_open_tokenizer_bytes(cString(name), cString(format),
            pattern == null ? null : cString(pattern), data.clone(), data.length, out));
        return handle(out);
    }

    String modelsJson() { return json(api.tocolo_v2_models()); }
    String artifactsJson() { return json(api.tocolo_v2_artifacts()); }
    String modelInfoJson(String model) { return json(api.tocolo_v2_model_info(cString(model))); }
    String infoJson(Handle c) { return json(api.tocolo_v2_counter_info(c.pointer())); }
    String countJson(Handle c, String request) { return json(api.tocolo_v2_count(c.pointer(), cString(request))); }

    String textJson(Handle c, String input, boolean edited) {
        var bytes = Utf8.encode(input);
        if (edited) {
            try {
                return json(api.tocolo_v2_recount(c.pointer(), bytes, bytes.length));
            } catch (UnsatisfiedLinkError missing) {
                // Older ABI 2 libraries can still count the entire document.
            }
        }
        return json(api.tocolo_v2_text(c.pointer(), bytes, bytes.length));
    }

    String rerankPairJson(Handle c, String query, String document) {
        var q = Utf8.encode(query);
        var d = Utf8.encode(document);
        try {
            return json(api.tocolo_v2_rerank_pair(c.pointer(), q, q.length, d, d.length));
        } catch (UnsatisfiedLinkError missing) {
            throw new UnsupportedOperationException("rerankPairJson requires a newer Tocolo native library", missing);
        }
    }

    long tokens(Handle c, String text) { return scalar(c, Utf8.encode(text)); }
    long tokensUtf8(Handle c, byte[] bytes) { return scalar(c, bytes.clone()); }

    private long scalar(Handle c, byte[] bytes) {
        var out = new long[1];
        check(api.tocolo_v2_text_tokens(c.pointer(), bytes, bytes.length, out));
        return out[0];
    }

    long[] textBatch(Handle c, List<String> rows) {
        byte[][] parts = new byte[rows.size()][];
        long[] ends = new long[rows.size()];
        int total = 0;
        for (int i = 0; i < parts.length; i++) {
            parts[i] = Utf8.encode(rows.get(i));
            total = Math.addExact(total, parts[i].length);
            ends[i] = total;
        }
        byte[] bytes = new byte[total];
        int offset = 0;
        for (var part : parts) {
            System.arraycopy(part, 0, bytes, offset, part.length);
            offset += part.length;
        }
        return batch(c, bytes, ends);
    }

    long[] textBatchUtf8(Handle c, byte[] bytes, long[] ends) {
        return batch(c, bytes.clone(), ends.clone());
    }

    private long[] batch(Handle c, byte[] bytes, long[] ends) {
        var out = new long[ends.length];
        check(api.tocolo_v2_text_batch(c.pointer(), bytes, bytes.length, ends, ends.length, out));
        return out;
    }

    String mediaJson(Handle c, byte[] bytes, String options) {
        return json(api.tocolo_v2_media(c.pointer(), bytes.clone(), bytes.length, cString(options)));
    }
}
