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
        var v3 = new Estimator.V3("gpt-4o", Estimator.V3Mode.SELECTIVE);
        var v3Full = new Estimator.V3("gpt-4o", Estimator.V3Mode.FULL);
        String doc = "The quick brown fox jumps over 123 lazy dogs! 中文\n".repeat(12);
        long fullTokens = v3Full.tokens(doc);
        var st = v3.stream();
        long prefixTok = st.push(doc.substring(0, 80));
        var cp = st.copy();
        check(st.push(doc.substring(80)) == fullTokens && cp.push(doc.substring(80)) == fullTokens);
        var rst = v3.resume(doc.substring(0, 80), prefixTok);
        check(Math.abs(rst.push(doc.substring(80)) - fullTokens) <= 1);
        invalid(() -> v3.resume("hello", 0));
        var fa = v3.prepare(doc.substring(0, 80));
        var fb = v3.prepare(doc.substring(80, 160));
        var fc = v3.prepare(doc.substring(160));
        var joined = fa.join(fb).join(fc);
        check(joined.tokens() == fullTokens && fa.splice(doc.substring(80, 160), fc) == fullTokens);
        check(Math.abs(joined.averagedTokens() - fullTokens) <= 2);
        check(v3.fits("hello world", 2) && !v3.fits("hello world", 1));
        check(v3.truncate(doc, 24).length() < doc.length());
        invalid(() -> fa.join(new Estimator.V3Fragment("hi", "claude-modern")));
        System.out.println("Java OK · " + rows.size() + " v1 vectors + v3 checks");
    }
}
