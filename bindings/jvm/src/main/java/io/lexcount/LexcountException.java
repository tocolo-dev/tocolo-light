package io.lexcount;

/** A rejected native operation. The message preserves the full UTF-8 JSON error object. */
public final class LexcountException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    LexcountException(String errorJson) {
        super(errorJson);
    }
}
