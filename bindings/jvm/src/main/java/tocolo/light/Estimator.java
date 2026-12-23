package tocolo.light;

import com.sun.jna.IntegerType;
import com.sun.jna.Library;
import com.sun.jna.Memory;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Reusable, thread-safe Java and Kotlin binding for raw text estimates (defaults to universal + SELECTIVE). */
public final class Estimator {
    public enum Mode {
        BALANCED(0), FAST(1), FULL(2), TINY(3), SELECTIVE(4);
        private final int code;
        Mode(int code) { this.code = code; }
    }

    /** Counts UTF-8 bytes. All modes, including FULL, are estimates. */
    public record Estimate(long tokens, long sampledBytes, long totalBytes, String family, Mode mode) {
        public boolean sampled() { return sampledBytes < totalBytes; }
        public String method() { return "tocolo-light-v3"; }
        public String quality() { return "estimate"; }
    }

    /** Native integer width follows the platform's size_t, including Win64. */
    public static final class SizeT extends IntegerType {
        private static final long serialVersionUID = 1L;
        public SizeT() { this(0); }
        SizeT(int n) { super(Native.SIZE_T_SIZE, n, true); }
    }

    private interface Abi extends Library {
        int tocolo_light_v1_abi_version();
        int tocolo_light_v1_resolve(byte[] name, SizeT length);
        Pointer tocolo_light_v1_family_name(int id);
        int tocolo_light_v1_estimate_valid_utf8(int id, int mode, byte[] text, SizeT length, long[] out);
        int tocolo_light_v3_resolve(byte[] name, SizeT length);
        int tocolo_light_v3_resolve_loose(byte[] name, SizeT length);
        Pointer tocolo_light_v3_profile_name(int id);
        int tocolo_light_v3_estimate_valid_utf8(int id, int mode, byte[] text, SizeT length, long[] out);
        int tocolo_light_v3_tokens_batch_valid_utf8(int id, int mode, Pointer data, Pointer lens, SizeT count, long[] out);
        int tocolo_light_v3_prefix_within_tokens_valid_utf8(int id, byte[] text, SizeT length, long maxTokens, long[] outBytes);
        int tocolo_light_v3_prefix_within_tokens_at_valid_utf8(int id, byte[] text, SizeT length, long maxTokens, int boundary, long[] outBytes);
        int tocolo_light_v3_prefix_within_tokens_at_valid_utf8(int id, Pointer text, SizeT length, long maxTokens, int boundary, long[] outBytes);
        int tocolo_light_v3_overlap_start_valid_utf8(int id, Pointer text, SizeT length, long overlapTokens, int boundary, long[] outBytes);
        int tocolo_light_v3_tokens_range_valid_utf8(int mode, byte[] text, SizeT length, long[] outRange);
        int tocolo_light_v3_tokens_range_batch_valid_utf8(int mode, Pointer data, Pointer lens, SizeT count, long[] outRanges);
        int tocolo_light_v3_stream_init(int id, byte[] state);
        int tocolo_light_v3_stream_resume_valid_utf8(int id, byte[] prefix, SizeT length, long knownTokens, byte[] outState);
        int tocolo_light_v3_stream_push_valid_utf8(byte[] state, byte[] text, SizeT length, long[] outTokens);
        int tocolo_light_v3_stream_tokens(byte[] state, long[] outTokens);
        int tocolo_light_v3_fragment_prepare_valid_utf8(int id, byte[] text, SizeT length, byte[] outState);
        int tocolo_light_v3_fragment_join(byte[] left, byte[] right, byte[] outState);
        int tocolo_light_v3_fragment_tokens(byte[] state, long[] outTokens);
        int tocolo_light_v3_fragment_averaged_tokens(byte[] state, long[] outTokens);
        int tocolo_light_v3_chat_overhead(int id, int[] outOverhead);
        int tocolo_light_v3_tool_overhead(int id, int[] outOverhead);
        int tocolo_light_media_resolve(byte[] name, SizeT length);
        Pointer tocolo_light_media_profile_name(int id);
        int tocolo_light_media_image(int id, int width, int height, int detail, long[] outCounts);
        int tocolo_light_media_audio(int id, long frames, int rate, long[] outCounts);
        int tocolo_light_media_video(int id, int width, int height, int detail, long millis, byte soundtrack, long[] outCounts);
    }

    private static final Abi LIBRARY = Native.load("tocolo_light", Abi.class);
    static {
        if (LIBRARY.tocolo_light_v1_abi_version() != 1)
            throw new UnsatisfiedLinkError("Incompatible Tocolo Light ABI");
    }

    private static long satAdd(long a, long b) {
        if (a >= 0 && b > Long.MAX_VALUE - a) return Long.MAX_VALUE;
        if (a < 0 && b < Long.MIN_VALUE - a) return Long.MIN_VALUE;
        return a + b;
    }

    private static long satMul(long a, long b) {
        if (a == 0 || b == 0) return 0;
        if (b > Long.MAX_VALUE / a) return Long.MAX_VALUE;
        return a * b;
    }

    private record Utf8(byte[] data, int length) {}

    private static Utf8 encode(String text) {
        Objects.requireNonNull(text);
        try {
            ByteBuffer b = StandardCharsets.UTF_8.newEncoder().encode(CharBuffer.wrap(text));
            int length = b.remaining();
            if (length == 0) return new Utf8(new byte[1], 0);
            if (b.hasArray() && b.arrayOffset() + b.position() == 0)
                return new Utf8(b.array(), length);
            byte[] copy = new byte[length];
            b.get(copy);
            return new Utf8(copy, length);
        } catch (CharacterCodingException e) {
            throw new IllegalArgumentException("Unpaired UTF-16 surrogate", e);
        }
    }

    private final int id;
    private final String family;
    private final Mode mode;

    private Estimator(int id, Mode mode) {
        this.id = id;
        this.mode = mode;
        this.family = LIBRARY.tocolo_light_v3_profile_name(id).getString(0, "US-ASCII");
    }

    public Estimator() { this("universal", Mode.SELECTIVE); }
    public Estimator(String model) { this(model, Mode.SELECTIVE); }
    public Estimator(String model, Mode mode) {
        this.mode = Objects.requireNonNull(mode);
        Utf8 input = encode(model);
        id = LIBRARY.tocolo_light_v3_resolve(input.data(), new SizeT(input.length()));
        if (id < 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
        family = LIBRARY.tocolo_light_v3_profile_name(id).getString(0, "US-ASCII");
    }

    public static Estimator forModel(String model) { return forModel(model, Mode.SELECTIVE); }
    public static Estimator forModel(String model, Mode mode) {
        Objects.requireNonNull(mode);
        Utf8 input = encode(model);
        int resolved = LIBRARY.tocolo_light_v3_resolve_loose(input.data(), new SizeT(input.length()));
        if (resolved < 0) throw new IllegalArgumentException("Invalid UTF-8 model name");
        return new Estimator(resolved, mode);
    }

    public String family() { return family; }
    public Mode mode() { return mode; }

    public Estimate estimate(String text) {
        Utf8 input = encode(text);
        long[] output = new long[2];
        int status = LIBRARY.tocolo_light_v3_estimate_valid_utf8(id, mode.code, input.data(),
            new SizeT(input.length()), output);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return new Estimate(output[0], output[1], input.length(), family, mode);
    }

    public long tokens(String text) { return estimate(text).tokens(); }

    public boolean fits(String text, long maxTokens) {
        if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
        return tokens(text) <= maxTokens;
    }

    public int prefixWithinTokens(String text, long maxTokens) {
        return prefixWithinTokens(text, maxTokens, SplitBoundary.CHAR);
    }

    public int prefixWithinTokens(String text, long maxTokens, SplitBoundary boundary) {
        Objects.requireNonNull(boundary);
        if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
        Utf8 input = encode(text);
        long[] cut = new long[1];
        int status = boundary == SplitBoundary.CHAR
            ? LIBRARY.tocolo_light_v3_prefix_within_tokens_valid_utf8(id, input.data(),
                new SizeT(input.length()), maxTokens, cut)
            : LIBRARY.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(id, input.data(),
                new SizeT(input.length()), maxTokens, boundary.code, cut);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return Math.toIntExact(cut[0]);
    }

    public enum SplitBoundary {
        CHAR(0), WORD(1), LINE(2), PARAGRAPH(3);
        private final int code;
        SplitBoundary(int code) { this.code = code; }
    }

    public record TokenRange(long low, long median, long high) {}

    public static TokenRange tokensRange(String text) { return tokensRange(text, Mode.SELECTIVE); }
    public static TokenRange tokensRange(String text, Mode mode) {
        Objects.requireNonNull(mode);
        Utf8 input = encode(text);
        long[] out = new long[3];
        int status = LIBRARY.tocolo_light_v3_tokens_range_valid_utf8(mode.code, input.data(),
            new SizeT(input.length()), out);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return new TokenRange(out[0], out[1], out[2]);
    }

    public static TokenRange[] tokensRangeBatch(List<String> texts) {
        return tokensRangeBatch(texts, Mode.SELECTIVE);
    }

    public static TokenRange[] tokensRangeBatch(List<String> texts, Mode mode) {
        Objects.requireNonNull(texts);
        Objects.requireNonNull(mode);
        int total = texts.size();
        TokenRange[] out = new TokenRange[total];
        if (total == 0) return out;
        final int tileCap = 256;
        final int maxPayload = 1 << 20;
        final int ptrSize = Native.POINTER_SIZE;
        final int lenSize = Native.SIZE_T_SIZE;
        Utf8[] tile = new Utf8[tileCap];
        int tileStart = 0;
        int tileCount = 0;
        int tileBytes = 0;
        int i = 0;
        for (String text : texts) {
            Utf8 u = encode(text);
            if (u.length() > maxPayload) {
                if (tileCount > 0) {
                    flushRangeBatchTile(mode, tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
                    tileCount = 0;
                    tileBytes = 0;
                }
                long[] single = new long[3];
                int st = LIBRARY.tocolo_light_v3_tokens_range_valid_utf8(
                    mode.code, u.data(), new SizeT(u.length()), single);
                if (st != 0) throw new IllegalStateException("Tocolo Light returned " + st);
                out[i] = new TokenRange(single[0], single[1], single[2]);
                tileStart = i + 1;
                i++;
                continue;
            }
            if (tileCount == tileCap || (tileCount > 0 && tileBytes + u.length() > maxPayload)) {
                flushRangeBatchTile(mode, tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
                tileCount = 0;
                tileBytes = 0;
                tileStart = i;
            }
            if (tileCount == 0) tileStart = i;
            tile[tileCount++] = u;
            tileBytes += u.length();
            i++;
        }
        if (tileCount > 0) {
            flushRangeBatchTile(mode, tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
        }
        return out;
    }

    private static void flushRangeBatchTile(
            Mode mode, Utf8[] tile, int count, int payloadBytes, int ptrSize, int lenSize,
            TokenRange[] out, int outOffset) {
        long ptrsBytes = (long) count * ptrSize;
        long lensBytes = (long) count * lenSize;
        long dataOff = ptrsBytes + lensBytes;
        try (Memory mem = new Memory(Math.max(1L, dataOff + payloadBytes))) {
            long pos = dataOff;
            for (int i = 0; i < count; i++) {
                Utf8 u = tile[i];
                int len = u.length();
                if (len > 0) {
                    mem.write(pos, u.data(), 0, len);
                    mem.setPointer((long) i * ptrSize, mem.share(pos, len));
                    pos += len;
                } else {
                    mem.setPointer((long) i * ptrSize, Pointer.NULL);
                }
                if (lenSize == 8) {
                    mem.setLong(ptrsBytes + (long) i * 8, len);
                } else {
                    mem.setInt(ptrsBytes + (long) i * 4, len);
                }
            }
            long[] raw = new long[count * 3];
            int status = LIBRARY.tocolo_light_v3_tokens_range_batch_valid_utf8(
                mode.code, mem, mem.share(ptrsBytes, lensBytes), new SizeT(count), raw);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            for (int i = 0; i < count; i++) {
                out[outOffset + i] = new TokenRange(raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]);
            }
        }
    }

    public long[] tokensBatch(List<String> texts) {
        Objects.requireNonNull(texts);
        int total = texts.size();
        long[] out = new long[total];
        if (total == 0) return out;
        final int tileCap = 256;
        final int maxPayload = 1 << 20;
        final int ptrSize = Native.POINTER_SIZE;
        final int lenSize = Native.SIZE_T_SIZE;
        Utf8[] tile = new Utf8[tileCap];
        int tileStart = 0;
        int tileCount = 0;
        int tileBytes = 0;
        int i = 0;
        for (String text : texts) {
            Utf8 u = encode(text);
            if (u.length() > maxPayload) {
                if (tileCount > 0) {
                    flushBatchTile(tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
                    tileCount = 0;
                    tileBytes = 0;
                }
                long[] single = new long[2];
                int st = LIBRARY.tocolo_light_v3_estimate_valid_utf8(
                    id, mode.code, u.data(), new SizeT(u.length()), single);
                if (st != 0) throw new IllegalStateException("Tocolo Light returned " + st);
                out[i] = single[0];
                tileStart = i + 1;
                i++;
                continue;
            }
            if (tileCount == tileCap || (tileCount > 0 && tileBytes + u.length() > maxPayload)) {
                flushBatchTile(tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
                tileCount = 0;
                tileBytes = 0;
                tileStart = i;
            }
            if (tileCount == 0) tileStart = i;
            tile[tileCount++] = u;
            tileBytes += u.length();
            i++;
        }
        if (tileCount > 0) {
            flushBatchTile(tile, tileCount, tileBytes, ptrSize, lenSize, out, tileStart);
        }
        return out;
    }

    private void flushBatchTile(
            Utf8[] tile, int count, int payloadBytes, int ptrSize, int lenSize, long[] out, int outOffset) {
        long ptrsBytes = (long) count * ptrSize;
        long lensBytes = (long) count * lenSize;
        long dataOff = ptrsBytes + lensBytes;
        try (Memory mem = new Memory(Math.max(1L, dataOff + payloadBytes))) {
            long pos = dataOff;
            for (int i = 0; i < count; i++) {
                Utf8 u = tile[i];
                int len = u.length();
                if (len > 0) {
                    mem.write(pos, u.data(), 0, len);
                    mem.setPointer((long) i * ptrSize, mem.share(pos, len));
                    pos += len;
                } else {
                    mem.setPointer((long) i * ptrSize, Pointer.NULL);
                }
                if (lenSize == 8) {
                    mem.setLong(ptrsBytes + (long) i * 8, len);
                } else {
                    mem.setInt(ptrsBytes + (long) i * 4, len);
                }
            }
            long[] tileOut = new long[count];
            int status = LIBRARY.tocolo_light_v3_tokens_batch_valid_utf8(
                id, mode.code, mem, mem.share(ptrsBytes, lensBytes), new SizeT(count), tileOut);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            System.arraycopy(tileOut, 0, out, outOffset, count);
        }
    }

    public String truncate(String text, long maxTokens) {
        return truncate(text, maxTokens, SplitBoundary.CHAR);
    }

    public String truncate(String text, long maxTokens, SplitBoundary boundary) {
        Objects.requireNonNull(boundary);
        if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
        Utf8 input = encode(text);
        long[] cut = new long[1];
        int status = LIBRARY.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(id, input.data(),
            new SizeT(input.length()), maxTokens, boundary.code, cut);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        int n = Math.toIntExact(cut[0]);
        return n >= input.length() ? text : new String(input.data(), 0, n, StandardCharsets.UTF_8);
    }

    public List<String> chunks(String text, long maxTokens) {
        return chunks(text, maxTokens, 0L, SplitBoundary.CHAR);
    }

    public List<String> chunks(String text, long maxTokens, SplitBoundary boundary) {
        return chunks(text, maxTokens, 0L, boundary);
    }

    public List<String> chunks(String text, long maxTokens, long overlapTokens, SplitBoundary boundary) {
        Objects.requireNonNull(boundary);
        Objects.requireNonNull(text);
        if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
        if (overlapTokens < 0) throw new IllegalArgumentException("overlapTokens must be non-negative");
        List<String> out = new ArrayList<>();
        if (text.isEmpty()) return out;
        Utf8 full = encode(text);
        if (maxTokens == 0) return out;
        long effOverlap = Math.min(overlapTokens, maxTokens - 1);
        int total = full.length();
        byte[] raw = full.data();
        long[] cut = new long[1];
        try (Memory mem = new Memory(Math.max(1L, total))) {
            mem.write(0, raw, 0, total);
            int pos = 0;
            while (pos < total) {
                int remLen = total - pos;
                Pointer slicePtr = pos == 0 ? mem : mem.share(pos, remLen);
                int status = LIBRARY.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                    id, slicePtr, new SizeT(remLen), maxTokens, boundary.code, cut);
                if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
                int n = Math.toIntExact(cut[0]);
                if (n == 0) {
                    int lead = raw[pos] & 0xff;
                    n = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                    if (n > remLen) n = remLen;
                }
                out.add(new String(raw, pos, n, StandardCharsets.UTF_8));
                if (pos + n >= total) break;
                int step = n;
                if (effOverlap > 0) {
                    Pointer piecePtr = mem.share(pos, n);
                    status = LIBRARY.tocolo_light_v3_overlap_start_valid_utf8(
                        id, piecePtr, new SizeT(n), effOverlap, boundary.code, cut);
                    if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
                    step = Math.toIntExact(cut[0]);
                    if (step == 0) {
                        int lead = raw[pos] & 0xff;
                        step = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                    }
                    if (step > n) step = n;
                }
                pos += step;
            }
        }
        return out;
    }

    public Stream stream() { return Stream.fromId(id, family); }
    public Stream resume(String prefix, long knownTokens) { return Stream.resumeId(id, family, prefix, knownTokens); }
    public Fragment prepare(String text) { return Fragment.prepare(id, family, text); }

    public record Message(String role, String content, String name) {
        public Message(String role, String content) { this(role, content, null); }
    }

    public record ChatOverhead(int perMessage, int perName, int replyPrimer) {}

    public ChatOverhead chatOverhead() {
        int[] out = new int[3];
        int status = LIBRARY.tocolo_light_v3_chat_overhead(id, out);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return new ChatOverhead(out[0], out[1], out[2]);
    }

    // A lazy message source may create each field on demand. Limit both
    // references and UTF-16 storage retained while collecting a batch.
    private final class FieldSum {
        private static final int MAX_UNITS = 1 << 19;
        private final List<String> fields = new ArrayList<>();
        private int units;
        private long total;

        void add(String text) {
            if (text == null || text.isEmpty()) return;
            if (text.length() > MAX_UNITS) {
                total = satAdd(total, tokens(text));
                return;
            }
            if (text.length() > MAX_UNITS - units) flush();
            fields.add(text);
            units += text.length();
            if (fields.size() == 256 || units == MAX_UNITS) flush();
        }

        long flush() {
            if (!fields.isEmpty()) {
                for (long count : tokensBatch(fields)) total = satAdd(total, count);
                fields.clear();
                units = 0;
            }
            return total;
        }
    }

    private long roleTokens(String role, java.util.HashMap<String, Long> cache) {
        if (role == null || role.isEmpty()) return 0;
        if (role.length() > 32) return tokens(role);
        Long known = cache.get(role);
        if (known != null) return known;
        long value = tokens(role);
        if (cache.size() < 32) cache.put(role, value);
        return value;
    }

    public long chatTokens(Iterable<Message> messages) {
        Objects.requireNonNull(messages);
        ChatOverhead oh = chatOverhead();
        java.util.HashMap<String, Long> roleCache = new java.util.HashMap<>(4);
        FieldSum parts = new FieldSum();
        long total = 0;
        long count = 0;
        for (Message msg : messages) {
            Objects.requireNonNull(msg);
            count++;
            long rt = roleTokens(msg.role(), roleCache);
            total = satAdd(total, satAdd(oh.perMessage(), rt));
            parts.add(msg.content());
            if (msg.name() != null) {
                total = satAdd(total, oh.perName());
                parts.add(msg.name());
            }
        }
        if (count == 0) return 0;
        total = satAdd(total, oh.replyPrimer());
        return satAdd(total, parts.flush());
    }

    public record ToolOverhead(int base, int perTool) {}

    public record Tool(String name, String description, String parametersJson) {
        public Tool(String name, String description) { this(name, description, ""); }
    }

    public record FitPlan(
            int keptLeading, int dropStart, int dropEnd, int droppedCount, int keptCount, long totalTokens) {}

    public ToolOverhead toolOverhead() {
        int[] out = new int[2];
        int status = LIBRARY.tocolo_light_v3_tool_overhead(id, out);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return new ToolOverhead(out[0], out[1]);
    }

    public long toolsTokens(Iterable<Tool> tools) {
        Objects.requireNonNull(tools);
        ToolOverhead oh = toolOverhead();
        FieldSum parts = new FieldSum();
        long count = 0;
        for (Tool tool : tools) {
            Objects.requireNonNull(tool);
            count++;
            parts.add(tool.name());
            parts.add(tool.description());
            parts.add(tool.parametersJson());
        }
        if (count == 0) return 0;
        long total = satAdd(oh.base(), satMul(count, oh.perTool()));
        return satAdd(total, parts.flush());
    }

    public FitPlan fitMessages(List<Message> messages, long maxTokens, int keepLeading) {
        Objects.requireNonNull(messages);
        if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
        if (keepLeading < 0) throw new IllegalArgumentException("keepLeading must be non-negative");
        int n = messages.size();
        if (n == 0) return new FitPlan(0, 0, 0, 0, 0, 0);
        ChatOverhead oh = chatOverhead();
        java.util.HashMap<String, Long> roleCache = new java.util.HashMap<>(4);
        int pinned = Math.min(keepLeading, n);
        long primer = oh.replyPrimer();
        long total = 0;
        int keptLeading = 0;
        // Walk each end once, including when the caller supplied a linked list.
        var front = messages.listIterator();
        for (int i = 0; i < pinned; i++) {
            long cost = messageCost(front.next(), oh, roleCache);
            long base = keptLeading == 0 ? primer : total;
            if (base > maxTokens || cost > maxTokens - base) break;
            total = base + cost;
            keptLeading++;
        }
        int dropEnd = n;
        if (keptLeading == pinned) {
            var back = messages.listIterator(n);
            for (int idx = n - 1; idx >= pinned; idx--) {
                long cost = messageCost(back.previous(), oh, roleCache);
                long base = total == 0 ? primer : total;
                if (base > maxTokens || cost > maxTokens - base) break;
                total = base + cost;
                dropEnd = idx;
            }
        }
        int dropStart = keptLeading;
        int dropped = dropEnd - dropStart;
        return new FitPlan(keptLeading, dropStart, dropEnd, dropped, n - dropped, total);
    }

    private long messageCost(Message msg, ChatOverhead oh, java.util.HashMap<String, Long> roleCache) {
        Objects.requireNonNull(msg);
        long rt = roleTokens(msg.role(), roleCache);
        long c = satAdd(satAdd(oh.perMessage(), rt), tokens(msg.content() == null ? "" : msg.content()));
        if (msg.name() != null) c = satAdd(c, satAdd(oh.perName(), tokens(msg.name())));
        return c;
    }

    public enum Detail {
        AUTO(0), LOW(1), MEDIUM(2), HIGH(3), ORIGINAL(4);
        private final int code;
        Detail(int code) { this.code = code; }
    }

    public record MediaCounts(long image, long audio, long video, boolean clippedAudio) {
        public long total() { return satAdd(satAdd(image, audio), video); }
    }

    /** Metadata-only multimodal token estimator (requires specific model ID). */
    public static final class Media {
        private final int id;
        private final String profile;

        public Media(String model) {
            Utf8 input = encode(model);
            id = LIBRARY.tocolo_light_media_resolve(input.data(), new SizeT(input.length()));
            if (id < 0) throw new IllegalArgumentException("Unsupported media model");
            profile = LIBRARY.tocolo_light_media_profile_name(id).getString(0, "US-ASCII");
        }

        public String profile() { return profile; }

        private static MediaCounts check(int status, long[] raw) {
            if (status == -7) throw new ArithmeticException("Media token count overflow");
            if (status != 0) throw new IllegalArgumentException("Unsupported or invalid media request");
            if (raw[0] < 0 || raw[1] < 0 || raw[2] < 0)
                throw new ArithmeticException("Media token count overflow");
            Math.addExact(Math.addExact(raw[0], raw[1]), raw[2]);
            return new MediaCounts(raw[0], raw[1], raw[2], raw[3] != 0);
        }

        public MediaCounts image(int width, int height) { return image(width, height, Detail.AUTO); }
        public MediaCounts image(int width, int height, Detail detail) {
            Objects.requireNonNull(detail);
            if (width < 0 || height < 0)
                throw new IllegalArgumentException("width and height must be non-negative");
            long[] out = new long[4];
            return check(LIBRARY.tocolo_light_media_image(id, width, height, detail.code, out), out);
        }

        public MediaCounts audio(long frames, int rate) {
            if (frames < 0 || rate < 0)
                throw new IllegalArgumentException("frames and rate must be non-negative");
            long[] out = new long[4];
            return check(LIBRARY.tocolo_light_media_audio(id, frames, rate, out), out);
        }

        public MediaCounts video(int width, int height, long millis, Detail detail, boolean soundtrack) {
            Objects.requireNonNull(detail);
            if (width < 0 || height < 0 || millis < 0)
                throw new IllegalArgumentException("width, height, and millis must be non-negative");
            long[] out = new long[4];
            return check(LIBRARY.tocolo_light_media_video(
                id, width, height, detail.code, millis, (byte) (soundtrack ? 1 : 0), out), out);
        }
    }

    /** Append-only streaming counter (40-byte state, matches Mode.FULL bit-for-bit). */
    public static final class Stream {
        private final byte[] state;
        private final String family;

        private Stream(byte[] state, String family) {
            this.state = state;
            this.family = family;
        }

        static Stream fromId(int id, String family) {
            byte[] state = new byte[40];
            int status = LIBRARY.tocolo_light_v3_stream_init(id, state);
            if (status != 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
            return new Stream(state, family);
        }

        static Stream resumeId(int id, String family, String prefix, long knownTokens) {
            if (knownTokens < 0) throw new IllegalArgumentException("knownTokens must be non-negative");
            Utf8 input = encode(prefix);
            byte[] state = new byte[40];
            int status = LIBRARY.tocolo_light_v3_stream_resume_valid_utf8(
                id, input.data(), new SizeT(input.length()), knownTokens, state);
            if (status != 0) throw new IllegalArgumentException("Invalid prefix token count");
            return new Stream(state, family);
        }

        public static Stream resume(String prefix, long knownTokens) {
            return resume(prefix, knownTokens, "universal");
        }

        public static Stream resume(String prefix, long knownTokens, String model) {
            return new Estimator(model, Mode.FULL).resume(prefix, knownTokens);
        }

        public Stream() { this("universal"); }
        public Stream(String model) {
            Estimator est = new Estimator(model, Mode.FULL);
            Stream s = est.stream();
            this.state = s.state;
            this.family = s.family;
        }

        public String family() { return family; }
        public synchronized Stream copy() { return new Stream(state.clone(), family); }

        public synchronized long push(String chunk) {
            Utf8 input = encode(chunk);
            byte[] next = state.clone();
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_stream_push_valid_utf8(
                next, input.data(), new SizeT(input.length()), out);
            if (status == -4) throw new ArithmeticException("Stream length overflow");
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            if (out[0] < 0) throw new ArithmeticException("Token count overflow");
            System.arraycopy(next, 0, state, 0, state.length);
            return out[0];
        }

        public synchronized long tokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_stream_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            if (out[0] < 0) throw new ArithmeticException("Token count overflow");
            return out[0];
        }
    }

    /** Immutable O(1) associative fragment monoid (64-byte state). */
    public static final class Fragment {
        private final byte[] state;
        private final int id;
        private final String family;

        private Fragment(byte[] state, int id, String family) {
            this.state = state;
            this.id = id;
            this.family = family;
        }

        static Fragment prepare(int id, String family, String text) {
            Utf8 input = encode(text);
            byte[] state = new byte[64];
            int status = LIBRARY.tocolo_light_v3_fragment_prepare_valid_utf8(
                id, input.data(), new SizeT(input.length()), state);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new Fragment(state, id, family);
        }

        public Fragment(String text) { this(text, "universal"); }
        public Fragment(String text, String model) {
            Estimator est = new Estimator(model, Mode.FULL);
            Fragment f = est.prepare(text);
            this.state = f.state;
            this.id = f.id;
            this.family = f.family;
        }

        public String family() { return family; }

        public Fragment join(Fragment other) {
            Objects.requireNonNull(other);
            byte[] out = new byte[64];
            int status = LIBRARY.tocolo_light_v3_fragment_join(state, other.state, out);
            if (status == -1) throw new IllegalArgumentException("Cannot join fragments from different families");
            if (status == -4) throw new ArithmeticException("Fragment length overflow");
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new Fragment(out, id, family);
        }

        public long splice(String insert, Fragment suffix) {
            Objects.requireNonNull(suffix);
            if (id != suffix.id) throw new IllegalArgumentException("Cannot join fragments from different families");
            return join(prepare(id, family, insert)).join(suffix).tokens();
        }

        public long tokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_fragment_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            if (out[0] < 0) throw new ArithmeticException("Token count overflow");
            return out[0];
        }

        public long averagedTokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_fragment_averaged_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            if (out[0] < 0) throw new ArithmeticException("Token count overflow");
            return out[0];
        }
    }

    public enum V1Mode {
        BALANCED(0), FAST(1), FULL(2), TINY(3);
        private final int code;
        V1Mode(int code) { this.code = code; }
    }

    public record V1Estimate(long tokens, long sampledBytes, long totalBytes, String family, V1Mode mode) {
        public boolean sampled() { return sampledBytes < totalBytes; }
        public String method() { return "tocolo-light-v1"; }
        public String quality() { return "estimate"; }
    }

    /** Legacy first-generation (tocolo-light-v1) estimator. */
    public static final class V1 {
        private final int id;
        private final String family;
        private final V1Mode mode;

        public V1() { this("o200k", V1Mode.BALANCED); }
        public V1(String model) { this(model, V1Mode.BALANCED); }
        public V1(String model, V1Mode mode) {
            this.mode = Objects.requireNonNull(mode);
            Utf8 input = encode(model);
            id = LIBRARY.tocolo_light_v1_resolve(input.data(), new SizeT(input.length()));
            if (id < 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
            family = LIBRARY.tocolo_light_v1_family_name(id).getString(0, "US-ASCII");
        }

        public String family() { return family; }
        public V1Mode mode() { return mode; }

        public V1Estimate estimate(String text) {
            Utf8 input = encode(text);
            long[] output = new long[2];
            int status = LIBRARY.tocolo_light_v1_estimate_valid_utf8(id, mode.code, input.data(),
                new SizeT(input.length()), output);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new V1Estimate(output[0], output[1], input.length(), family, mode);
        }

        public long tokens(String text) { return estimate(text).tokens(); }
    }
}
