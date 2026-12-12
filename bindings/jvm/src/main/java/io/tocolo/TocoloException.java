package io.tocolo;

/** A rejected native operation. The message preserves the full UTF-8 JSON error object. */
public final class TocoloException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    TocoloException(String errorJson) {
        super(errorJson);
    }
}
