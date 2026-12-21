package tocolo.light;

import com.sun.jna.IntegerType;
import com.sun.jna.Library;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/** Reusable, thread-safe Java and Kotlin binding for raw text estimates. */
public final class Estimator {
    public enum Mode {
        BALANCED(0), FAST(1), FULL(2), TINY(3);
        private final int code;
        Mode(int code) { this.code = code; }
    }

    /** Counts UTF-8 bytes. All modes, including FULL, are estimates. */
    public record Estimate(long tokens, long sampledBytes, long totalBytes, String family, Mode mode) {
        public boolean sampled() { return sampledBytes < totalBytes; }
        public String method() { return "tocolo-light-v1"; }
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
        int tocolo_light_v3_prefix_within_tokens_valid_utf8(int id, byte[] text, SizeT length, long maxTokens, long[] outBytes);
        int tocolo_light_v3_stream_init(int id, byte[] state);
        int tocolo_light_v3_stream_resume_valid_utf8(int id, byte[] prefix, SizeT length, long knownTokens, byte[] outState);
        int tocolo_light_v3_stream_push_valid_utf8(byte[] state, byte[] text, SizeT length, long[] outTokens);
        int tocolo_light_v3_stream_tokens(byte[] state, long[] outTokens);
        int tocolo_light_v3_fragment_prepare_valid_utf8(int id, byte[] text, SizeT length, byte[] outState);
        int tocolo_light_v3_fragment_join(byte[] left, byte[] right, byte[] outState);
        int tocolo_light_v3_fragment_tokens(byte[] state, long[] outTokens);
        int tocolo_light_v3_fragment_averaged_tokens(byte[] state, long[] outTokens);
    }

    private static final Abi LIBRARY = Native.load("tocolo_light", Abi.class);
    static {
        if (LIBRARY.tocolo_light_v1_abi_version() != 1)
            throw new UnsatisfiedLinkError("Incompatible Tocolo Light ABI");
    }

    private final int id;
    private final String family;
    private final Mode mode;

    public Estimator() { this("o200k", Mode.BALANCED); }
    public Estimator(String model) { this(model, Mode.BALANCED); }
    public Estimator(String model, Mode mode) {
        this.mode = Objects.requireNonNull(mode);
        Utf8 input = encode(model);
        id = LIBRARY.tocolo_light_v1_resolve(input.data(), new SizeT(input.length()));
        if (id < 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
        family = LIBRARY.tocolo_light_v1_family_name(id).getString(0, "US-ASCII");
    }

    private record Utf8(byte[] data, int length) {}

    private static Utf8 encode(String text) {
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

    public String family() { return family; }
    public Mode mode() { return mode; }

    public Estimate estimate(String text) {
        Utf8 input = encode(text);
        long[] output = new long[2];
        int status = LIBRARY.tocolo_light_v1_estimate_valid_utf8(id, mode.code, input.data(),
            new SizeT(input.length()), output);
        if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
        return new Estimate(output[0], output[1], input.length(), family, mode);
    }

    public long tokens(String text) { return estimate(text).tokens(); }

    public enum V3Mode {
        BALANCED(0), FAST(1), FULL(2), TINY(3), SELECTIVE(4);
        private final int code;
        V3Mode(int code) { this.code = code; }
    }

    public record V3Estimate(long tokens, long sampledBytes, long totalBytes, String family, V3Mode mode) {
        public boolean sampled() { return sampledBytes < totalBytes; }
        public String method() { return "tocolo-light-v3"; }
        public String quality() { return "estimate"; }
    }

    /** Unified all-26 (+ universal) v3 estimator (defaults to universal and SELECTIVE). */
    public static final class V3 {
        private final int id;
        private final String family;
        private final V3Mode mode;

        private V3(int id, V3Mode mode) {
            this.id = id;
            this.mode = mode;
            this.family = LIBRARY.tocolo_light_v3_profile_name(id).getString(0, "US-ASCII");
        }

        public V3() { this("universal", V3Mode.SELECTIVE); }
        public V3(String model) { this(model, V3Mode.SELECTIVE); }
        public V3(String model, V3Mode mode) {
            this.mode = Objects.requireNonNull(mode);
            Utf8 input = encode(model);
            id = LIBRARY.tocolo_light_v3_resolve(input.data(), new SizeT(input.length()));
            if (id < 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
            family = LIBRARY.tocolo_light_v3_profile_name(id).getString(0, "US-ASCII");
        }

        public static V3 forModel(String model) { return forModel(model, V3Mode.SELECTIVE); }
        public static V3 forModel(String model, V3Mode mode) {
            Objects.requireNonNull(mode);
            Utf8 input = encode(model);
            int id = LIBRARY.tocolo_light_v3_resolve_loose(input.data(), new SizeT(input.length()));
            if (id < 0) throw new IllegalArgumentException("Invalid UTF-8 model name");
            return new V3(id, mode);
        }

        public String family() { return family; }
        public V3Mode mode() { return mode; }

        public V3Estimate estimate(String text) {
            Utf8 input = encode(text);
            long[] output = new long[2];
            int status = LIBRARY.tocolo_light_v3_estimate_valid_utf8(id, mode.code, input.data(),
                new SizeT(input.length()), output);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new V3Estimate(output[0], output[1], input.length(), family, mode);
        }

        public long tokens(String text) { return estimate(text).tokens(); }

        public boolean fits(String text, long maxTokens) {
            if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
            return tokens(text) <= maxTokens;
        }

        public int prefixWithinTokens(String text, long maxTokens) {
            if (maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non-negative");
            Utf8 input = encode(text);
            long[] cut = new long[1];
            int status = LIBRARY.tocolo_light_v3_prefix_within_tokens_valid_utf8(id, input.data(),
                new SizeT(input.length()), maxTokens, cut);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return Math.toIntExact(cut[0]);
        }

        public String truncate(String text, long maxTokens) {
            Utf8 input = encode(text);
            long[] cut = new long[1];
            int status = LIBRARY.tocolo_light_v3_prefix_within_tokens_valid_utf8(id, input.data(),
                new SizeT(input.length()), maxTokens, cut);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            int n = Math.toIntExact(cut[0]);
            return n >= input.length() ? text : new String(input.data(), 0, n, StandardCharsets.UTF_8);
        }

        public V3Stream stream() { return V3Stream.fromId(id, family); }
        public V3Stream resume(String prefix, long knownTokens) { return V3Stream.resumeId(id, family, prefix, knownTokens); }
        public V3Fragment prepare(String text) { return V3Fragment.prepare(id, family, text); }
    }

    /** Append-only streaming v3 counter (40-byte state, matches V3Mode.FULL bit-for-bit). */
    public static final class V3Stream {
        private final byte[] state;
        private final String family;

        private V3Stream(byte[] state, String family) {
            this.state = state;
            this.family = family;
        }

        static V3Stream fromId(int id, String family) {
            byte[] state = new byte[40];
            int status = LIBRARY.tocolo_light_v3_stream_init(id, state);
            if (status != 0) throw new IllegalArgumentException("Unknown Tocolo Light model or family");
            return new V3Stream(state, family);
        }

        static V3Stream resumeId(int id, String family, String prefix, long knownTokens) {
            if (knownTokens < 0) throw new IllegalArgumentException("knownTokens must be non-negative");
            Utf8 input = encode(prefix);
            byte[] state = new byte[40];
            int status = LIBRARY.tocolo_light_v3_stream_resume_valid_utf8(
                id, input.data(), new SizeT(input.length()), knownTokens, state);
            if (status != 0) throw new IllegalArgumentException("Invalid prefix token count");
            return new V3Stream(state, family);
        }

        public static V3Stream resume(String prefix, long knownTokens) {
            return resume(prefix, knownTokens, "universal");
        }

        public static V3Stream resume(String prefix, long knownTokens, String model) {
            return new V3(model, V3Mode.FULL).resume(prefix, knownTokens);
        }

        public V3Stream() { this("universal"); }
        public V3Stream(String model) {
            V3 est = new V3(model, V3Mode.FULL);
            V3Stream s = est.stream();
            this.state = s.state;
            this.family = s.family;
        }

        public String family() { return family; }
        public V3Stream copy() { return new V3Stream(state.clone(), family); }

        public long push(String chunk) {
            Utf8 input = encode(chunk);
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_stream_push_valid_utf8(
                state, input.data(), new SizeT(input.length()), out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return out[0];
        }

        public long tokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_stream_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return out[0];
        }
    }

    /** Immutable O(1) associative v3 fragment monoid (64-byte state). */
    public static final class V3Fragment {
        private final byte[] state;
        private final int id;
        private final String family;

        private V3Fragment(byte[] state, int id, String family) {
            this.state = state;
            this.id = id;
            this.family = family;
        }

        static V3Fragment prepare(int id, String family, String text) {
            Utf8 input = encode(text);
            byte[] state = new byte[64];
            int status = LIBRARY.tocolo_light_v3_fragment_prepare_valid_utf8(
                id, input.data(), new SizeT(input.length()), state);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new V3Fragment(state, id, family);
        }

        public V3Fragment(String text) { this(text, "universal"); }
        public V3Fragment(String text, String model) {
            V3 est = new V3(model, V3Mode.FULL);
            V3Fragment f = est.prepare(text);
            this.state = f.state;
            this.id = f.id;
            this.family = f.family;
        }

        public String family() { return family; }

        public V3Fragment join(V3Fragment other) {
            Objects.requireNonNull(other);
            byte[] out = new byte[64];
            int status = LIBRARY.tocolo_light_v3_fragment_join(state, other.state, out);
            if (status == -1) throw new IllegalArgumentException("Cannot join fragments from different families");
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return new V3Fragment(out, id, family);
        }

        public long splice(String insert, V3Fragment suffix) {
            return join(prepare(id, family, insert)).join(suffix).tokens();
        }

        public long tokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_fragment_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return out[0];
        }

        public long averagedTokens() {
            long[] out = new long[1];
            int status = LIBRARY.tocolo_light_v3_fragment_averaged_tokens(state, out);
            if (status != 0) throw new IllegalStateException("Tocolo Light returned " + status);
            return out[0];
        }
    }
}
