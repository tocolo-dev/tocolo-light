import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.charset.StandardCharsets;
import java.util.HexFormat;
import java.util.Locale;
import tocolo.light.Estimator;

public final class JavaContract {
    private static void check(boolean condition) {
        if (!condition) throw new AssertionError();
    }

    private static void invalid(Runnable test) {
        try {
            test.run();
            throw new AssertionError("Invalid input accepted");
        } catch (IllegalArgumentException expected) {
            // Expected error.
        }
    }

    public static void main(String[] args) throws Exception {
        var rows = Files.readAllLines(Path.of(args[0]));
        check(rows.size() >= 64);
        for (String row : rows) {
            String[] f = row.split("\t");
            var mode = Estimator.Mode.valueOf(f[1].toUpperCase(Locale.ROOT));
            var counter = new Estimator(f[0], mode);
            byte[] bytes = HexFormat.of().parseHex(f[2].equals("-") ? "" : f[2]);
            String text = new String(bytes, StandardCharsets.UTF_8).repeat(Integer.parseInt(f[3]));
            var value = counter.estimate(text);
            check(counter.family().equals(f[4]) && value.family().equals(f[4]));
            check(counter.mode() == mode && value.mode() == mode);
            check(value.tokens() == Long.parseLong(f[5]) && counter.tokens(text) == value.tokens());
            check(value.sampledBytes() == Long.parseLong(f[6]) && value.totalBytes() == Long.parseLong(f[7]));
            check(value.sampled() == (value.sampledBytes() < value.totalBytes()));
            check(value.quality().equals("estimate") && value.method().equals("tocolo-light-v1"));
        }
        invalid(() -> new Estimator("unknown"));
        invalid(() -> new Estimator().tokens("\ud800"));
        check(new Estimator().tokens("hello world") == 2);
        System.out.println("Java OK · " + rows.size() + " vectors");
    }
}
