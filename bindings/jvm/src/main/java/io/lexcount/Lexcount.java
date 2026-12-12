package io.lexcount;

import java.nio.file.Path;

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
        return counter(api.open(model, cache, exactText));
    }

    /** Open a catalog model using bytes verified against its pinned length and SHA-256. */
    public Counter openArtifact(String model, byte[] data, boolean exactText) {
        return counter(api.openArtifact(model, data, exactText));
    }

    /**
     * Supply a private tokenizer (hf_json, tiktoken, tekken, sentencepiece).
     * Pass null for pattern except for tiktoken, which needs its split pattern.
     */
    public Counter openTokenizer(String name, String format, String pattern, byte[] data) {
        return counter(api.openTokenizer(name, format, pattern, data));
    }

    private Counter counter(Native.Handle handle) {
        try {
            return new Counter(api, handle);
        } catch (RuntimeException | Error e) {
            api.close(handle);
            throw e;
        }
    }

    /** All catalog models as JSON. */
    public String modelsJson() {
        return api.modelsJson();
    }

    /** Pinned artifact metadata as JSON. */
    public String artifactsJson() {
        return api.artifactsJson();
    }

    /** Model metadata, including quality with and without a cache. */
    public String modelInfoJson(String model) {
        return api.modelInfoJson(model);
    }
}
