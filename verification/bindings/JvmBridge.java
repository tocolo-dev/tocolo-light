import io.lexcount.Lexcount;
import io.lexcount.LexcountException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;

/** Protocol shared with c.c. Unexpected VM and binding failures must never count as rejections. */
public final class JvmBridge {
    public static void main(String[] args) {
        if (args.length != 3) throw new IllegalArgumentException("Expected model, cache, request");
        var library = Lexcount.load(Path.of(System.getenv("LEXCOUNT_LIBRARY")));
        try (var counter = library.open(args[0], Path.of(args[1]), false)) {
            System.out.writeBytes(counter.countJson(args[2]).getBytes(StandardCharsets.UTF_8));
        } catch (LexcountException error) {
            System.err.writeBytes(error.getMessage().getBytes(StandardCharsets.UTF_8));
            System.exit(42);
        }
    }
}
