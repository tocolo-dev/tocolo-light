package io.lexcount;

import static java.nio.charset.StandardCharsets.UTF_8;

/** Shared validation for the foreign-memory and JNA adapters. */
final class Utf8 {
    private Utf8() {}

    static byte[] encode(String value) {
        // String.getBytes silently replaces unpaired surrogates.
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            if (!Character.isSurrogate(ch)) continue;
            if (i + 1 == value.length() || !Character.isSurrogatePair(ch, value.charAt(i + 1))) {
                throw new IllegalArgumentException("Unpaired UTF-16 surrogate");
            }
            ++i;
        }
        return value.getBytes(UTF_8);
    }
}
