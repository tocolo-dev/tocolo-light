package io.lexcount;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.util.List;
import java.util.concurrent.locks.ReentrantReadWriteLock;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/** A model handle. Counts may run concurrently. Use with try-with-resources or Kotlin use. */
public final class Counter implements AutoCloseable {
    private static final Cleaner CLEANER = Cleaner.create();
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    private final Native api;
    private final Cleaner.Cleanable cleanable;
    private MemorySegment handle;

    Counter(Native api, MemorySegment handle) {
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
        T run(MemorySegment counter, Arena arena);
    }

    private <T> T use(Operation<T> operation) {
        lock.readLock().lock();
        try (var arena = Arena.ofConfined()) {
            if (handle == null) throw new IllegalStateException("Counter is closed");
            return operation.run(handle, arena);
        } finally {
            lock.readLock().unlock();
            Reference.reachabilityFence(this);
        }
    }

    /** Resolved model, quality, unit and method for the active raw text tokenizer. */
    public String infoJson() {
        return use((c, arena) -> api.json(() -> (MemorySegment) api.counterInfo.invokeExact(c)));
    }

    /** Run any operation in the versioned counter JSON protocol. */
    public String countJson(String request) {
        return use((c, arena) -> {
            var json = Native.cString(arena, request);
            return api.json(() -> (MemorySegment) api.count.invokeExact(c, json));
        });
    }

    /** Inspect the count, quality, unit and method for text, including embedded NUL. */
    public String textJson(String text) {
        return use((c, arena) -> {
            var bytes = Native.utf8(arena, text);
            return api.json(() -> (MemorySegment) api.text.invokeExact(c, bytes, bytes.byteSize()));
        });
    }

    /** Reuse work across edits. Pass an empty string to clear the bounded document cache. */
    public String recountJson(String text) {
        return use((c, arena) -> {
            var bytes = Native.utf8(arena, text);
            return api.json(() -> (MemorySegment) api.recount.invokeExact(c, bytes, bytes.byteSize()));
        });
    }

    /** Scalar raw count without JSON. Use infoJson to check the tokenizer quality. */
    public long tokens(String text) {
        return use((c, arena) -> tokens(c, arena, Native.utf8(arena, text)));
    }

    /** Scalar raw count of a UTF-8 byte buffer. Invalid UTF-8 is rejected. */
    public long tokensUtf8(byte[] utf8) {
        return use((c, arena) -> tokens(c, arena, arena.allocateFrom(JAVA_BYTE, utf8)));
    }

    private long tokens(MemorySegment c, Arena arena, MemorySegment bytes) {
        var out = arena.allocate(JAVA_LONG);
        api.check(() -> (MemorySegment) api.tokens.invokeExact(c, bytes, bytes.byteSize(), out));
        return out.get(JAVA_LONG, 0);
    }

    /** Count each string independently in input order with one native call. */
    public long[] textBatch(List<String> texts) {
        // Snapshot before taking the lock so user-defined List methods cannot reenter close().
        var rows = List.copyOf(texts);
        return use((c, arena) -> {
            var encoded = new MemorySegment[rows.size()];
            var ends = arena.allocate(JAVA_LONG, rows.size());
            long total = 0;
            for (int i = 0; i < rows.size(); ++i) {
                encoded[i] = Native.encode(rows.get(i));
                total += encoded[i].byteSize();
                ends.setAtIndex(JAVA_LONG, i, total);
            }
            var bytes = arena.allocate(total);
            long offset = 0;
            for (var row : encoded) {
                bytes.asSlice(offset, row.byteSize()).copyFrom(row);
                offset += row.byteSize();
            }
            return batch(c, arena, bytes, ends, rows.size());
        });
    }

    /**
     * Count packed UTF-8. Each entry in ends is a cumulative byte offset at a code-point
     * boundary. Repeated offsets denote empty strings. The final offset must equal utf8.length.
     */
    public long[] textBatchUtf8(byte[] utf8, long[] ends) {
        return use((c, arena) -> batch(c, arena, arena.allocateFrom(JAVA_BYTE, utf8),
            arena.allocateFrom(JAVA_LONG, ends), ends.length));
    }

    private long[] batch(MemorySegment c, Arena arena, MemorySegment bytes, MemorySegment ends, long n) {
        var out = arena.allocate(JAVA_LONG, n);
        api.check(() -> (MemorySegment) api.batch.invokeExact(c, bytes, bytes.byteSize(), ends, n, out));
        return out.toArray(JAVA_LONG);
    }

    /** Count encoded image, WAV, audio or PDF bytes using the C ABI media JSON options. */
    public String mediaJson(byte[] data, String options) {
        return use((c, arena) -> {
            var bytes = arena.allocateFrom(JAVA_BYTE, data);
            var json = Native.cString(arena, options);
            return api.json(() -> (MemorySegment) api.media.invokeExact(c, bytes, bytes.byteSize(), json));
        });
    }
}
