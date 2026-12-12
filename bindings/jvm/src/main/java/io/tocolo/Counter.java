package io.tocolo;

import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.util.List;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/** A model handle. Counts may run concurrently. Use with try-with-resources or Kotlin use. */
public final class Counter implements AutoCloseable {
    private static final Cleaner CLEANER = Cleaner.create();
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    private final Native api;
    private final Cleaner.Cleanable cleanable;
    private Native.Handle handle;

    Counter(Native api, Native.Handle handle) {
        this.api = api;
        this.handle = handle;
        // Capture only constructor arguments. Retaining this would prevent cleanup.
        cleanable = CLEANER.register(this, () -> api.close(handle));
    }

    /** Wait for active calls and close exactly once. Subsequent operations throw IllegalStateException. */
    @Override
    public void close() {
        lock.writeLock().lock();
        try {
            handle = null;
            cleanable.clean();
        } finally {
            lock.writeLock().unlock();
        }
    }

    @FunctionalInterface
    private interface Operation<T> {
        T run(Native.Handle counter);
    }

    private <T> T use(Operation<T> operation) {
        lock.readLock().lock();
        try {
            if (handle == null) throw new IllegalStateException("Counter is closed");
            return operation.run(handle);
        } finally {
            lock.readLock().unlock();
            Reference.reachabilityFence(this);
        }
    }

    /** Resolved model, quality, unit and method for the active raw text tokenizer. */
    public String infoJson() {
        return use(api::infoJson);
    }

    /** Run any operation in the versioned counter JSON protocol. */
    public String countJson(String request) {
        return use(c -> api.countJson(c, request));
    }

    /** Inspect the count, quality, unit and method for text, including embedded NUL. */
    public String textJson(String text) {
        return use(c -> api.textJson(c, text, false));
    }

    /** Reuse work across edits. Pass an empty string to clear the bounded document cache. */
    public String recountJson(String text) {
        return use(c -> api.textJson(c, text, true));
    }

    /** Count a query and one document with the default reranker formatting before truncation. */
    public String rerankPairJson(String query, String document) {
        return use(c -> api.rerankPairJson(c, query, document));
    }

    /** Scalar raw count without JSON. Use infoJson to check the tokenizer quality. */
    public long tokens(String text) {
        return use(c -> api.tokens(c, text));
    }

    /** Scalar raw count of a UTF-8 byte buffer. Invalid UTF-8 is rejected. */
    public long tokensUtf8(byte[] utf8) {
        return use(c -> api.tokensUtf8(c, utf8));
    }

    /** Count each string independently in input order with one native call. */
    public long[] textBatch(List<String> texts) {
        // Snapshot before taking the lock so user-defined List methods cannot reenter close().
        var rows = List.copyOf(texts);
        return use(c -> api.textBatch(c, rows));
    }

    /**
     * Count packed UTF-8. Each entry in ends is a cumulative byte offset at a code-point
     * boundary. Repeated offsets denote empty strings. The final offset must equal utf8.length.
     */
    public long[] textBatchUtf8(byte[] utf8, long[] ends) {
        return use(c -> api.textBatchUtf8(c, utf8, ends));
    }

    /** Count encoded image, WAV, audio or PDF bytes using the C ABI media JSON options. */
    public String mediaJson(byte[] data, String options) {
        return use(c -> api.mediaJson(c, data, options));
    }
}
