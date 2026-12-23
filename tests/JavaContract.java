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
            var mode = Estimator.V1Mode.valueOf(f[1].toUpperCase(Locale.ROOT));
            var counter = new Estimator.V1(f[0], mode);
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
        var current = Files.readAllLines(Path.of(args[0]).resolveSibling("contract-v3.tsv"));
        check(current.size() == 100);
        for (String row : current) {
            String[] f = row.split("\t");
            var mode = Estimator.Mode.valueOf(f[1].toUpperCase(Locale.ROOT));
            var counter = new Estimator(f[0], mode);
            byte[] bytes = HexFormat.of().parseHex(f[2].equals("-") ? "" : f[2]);
            String text = new String(bytes, StandardCharsets.UTF_8).repeat(Integer.parseInt(f[3]));
            var value = counter.estimate(text);
            check(value.family().equals(f[4]) && value.mode() == mode);
            check(value.method().equals("tocolo-light-v3") && value.quality().equals("estimate"));
            check(value.tokens() == Long.parseLong(f[5]));
            check(value.sampledBytes() == Long.parseLong(f[6]) && value.totalBytes() == Long.parseLong(f[7]));
            check(counter.tokensBatch(java.util.List.of(text))[0] == value.tokens());
            check(counter.stream().push(text) == Long.parseLong(f[8]));
            check(Estimator.tokensRange(text, mode).equals(new Estimator.TokenRange(
                Long.parseLong(f[9]), Long.parseLong(f[10]), Long.parseLong(f[11]))));
            check(counter.prefixWithinTokens(text, Long.parseLong(f[12])) == Integer.parseInt(f[13]));
            check(counter.chatTokens(java.util.List.of(new Estimator.Message("user", text))) == Long.parseLong(f[14]));
        }
        invalid(() -> new Estimator.V1("unknown"));
        invalid(() -> new Estimator.V1().tokens("\ud800"));
        check(new Estimator.V1().tokens("hello world") == 2);

        invalid(() -> new Estimator("unknown"));
        invalid(() -> new Estimator().tokens("\ud800"));
        var univ = new Estimator();
        check(univ.family().equals("universal") && univ.mode() == Estimator.Mode.SELECTIVE);
        check(univ.tokens("hello world") >= 2);
        check(Estimator.forModel("gpt-6-2027").family().equals("o200k"));
        check(Estimator.forModel("unknown-2027").family().equals("universal"));

        var est = new Estimator("gpt-4o", Estimator.Mode.SELECTIVE);
        var full = new Estimator("gpt-4o", Estimator.Mode.FULL);
        String doc = "The quick brown fox jumps over 123 lazy dogs! 中文\n".repeat(12);
        long fullTokens = full.tokens(doc);
        var shared = est.stream();
        String chunk = doc.repeat(40);
        var pool = java.util.concurrent.Executors.newFixedThreadPool(4);
        try {
            var futures = new java.util.ArrayList<java.util.concurrent.Future<?>>();
            for (int i = 0; i < 4; i++) {
                futures.add(pool.submit(() -> {
                    for (int step = 0; step < 8; step++) {
                        shared.push(chunk);
                        check(shared.copy().tokens() > 0);
                    }
                }));
            }
            for (var pending : futures) pending.get();
        } finally {
            pool.shutdownNow();
        }
        check(shared.tokens() == full.tokens(chunk.repeat(32)));
        var st = est.stream();
        long prefixTok = st.push(doc.substring(0, 80));
        var cp = st.copy();
        check(st.push(doc.substring(80)) == fullTokens && cp.push(doc.substring(80)) == fullTokens);
        var rst = est.resume(doc.substring(0, 80), prefixTok);
        check(Math.abs(rst.push(doc.substring(80)) - fullTokens) <= 1);
        invalid(() -> est.resume("hello", 0));
        var fa = est.prepare(doc.substring(0, 80));
        var fb = est.prepare(doc.substring(80, 160));
        var fc = est.prepare(doc.substring(160));
        var joined = fa.join(fb).join(fc);
        check(joined.tokens() == fullTokens && fa.splice(doc.substring(80, 160), fc) == fullTokens);
        check(Math.abs(joined.averagedTokens() - fullTokens) <= 2);
        check(est.fits("hello world", 2) && !est.fits("hello world", 1));
        check(est.truncate(doc, 24).length() < doc.length());
        invalid(() -> fa.join(new Estimator.Fragment("hi", "claude-modern")));
        long chatTok = est.chatTokens(java.util.List.of(
            new Estimator.Message("system", "Be concise."),
            new Estimator.Message("user", "hello world", "alice")
        ));
        check(chatTok > 10 && est.chatTokens(java.util.List.of()) == 0);
        var mGpt = new Estimator.Media("gpt-6-astra");
        check(mGpt.profile().equals("gpt-6") && mGpt.image(2048, 2048, Estimator.Detail.HIGH).image() == 3000);
        var m4o = new Estimator.Media("gpt-4o");
        check(m4o.profile().equals("gpt-4o") && m4o.image(1024, 1024, Estimator.Detail.HIGH).image() == 765);
        var toh = est.toolOverhead();
        check(toh.base() == 12 && toh.perTool() == 8);
        check(est.toolsTokens(java.util.List.of()) == 0);
        check(est.toolsTokens(java.util.List.of(
            new Estimator.Tool("get_weather", "Get weather", "{\"type\":\"object\"}"))) > 20);
        // Exercise both the item and UTF-16 limits without materializing the source.
        var overhead = est.chatOverhead();
        for (String field : java.util.List.of("small", "a".repeat(1 << 17), "b".repeat(524289))) {
            int copies = field.length() < 10 ? 321 : 7;
            long body = est.tokens(field);
            long chat = overhead.perMessage() + est.tokens("user") + body + overhead.perName() + est.tokens("x");
            long tool = toh.perTool() + est.tokens("x") + body + est.tokens("{}");
            check(est.chatTokens(() -> java.util.stream.IntStream.range(0, copies)
                .mapToObj(i -> new Estimator.Message("user", field, "x")).iterator())
                == overhead.replyPrimer() + chat * copies);
            check(est.toolsTokens(() -> java.util.stream.IntStream.range(0, copies)
                .mapToObj(i -> new Estimator.Tool("x", field, "{}")).iterator())
                == toh.base() + tool * copies);
        }
        String badField = "\ud800" + "x".repeat((1 << 19) - 1);
        invalid(() -> est.chatTokens(() -> java.util.stream.IntStream.range(0, 2).mapToObj(i -> {
            if (i != 0) throw new AssertionError("Read past an invalid full batch");
            return new Estimator.Message("user", badField);
        }).iterator()));
        invalid(() -> est.toolsTokens(() -> java.util.stream.IntStream.range(0, 2).mapToObj(i -> {
            if (i != 0) throw new AssertionError("Read past an invalid full batch");
            return new Estimator.Tool("", badField);
        }).iterator()));
        var fitMsgs = java.util.List.of(
            new Estimator.Message("system", "Be concise."),
            new Estimator.Message("user", "Old message one with extra words."),
            new Estimator.Message("assistant", "Old reply one with extra words."),
            new Estimator.Message("user", "Latest question.")
        );
        long pairBudget = est.chatTokens(java.util.List.of(fitMsgs.get(0), fitMsgs.get(3))) + 1;
        var fp = est.fitMessages(fitMsgs, pairBudget, 1);
        check(fp.keptLeading() == 1 && fp.droppedCount() == 2 && fp.keptCount() == 2);
        check(fp.equals(est.fitMessages(new java.util.LinkedList<>(fitMsgs), pairBudget, 1)));
        // Null role / null content (OpenAI tool-call assistant messages) must not NPE
        var nullMsg = java.util.List.of(new Estimator.Message("assistant", null));
        check(est.chatTokens(nullMsg) == est.chatTokens(java.util.List.of(new Estimator.Message("assistant", ""))));
        check(est.fitMessages(nullMsg, Long.MAX_VALUE, 1).totalTokens() == est.chatTokens(nullMsg));
        var mGem = new Estimator.Media("google/gemini-3-flash-preview");
        check(mGem.video(320, 176, 10000, Estimator.Detail.AUTO, true).total() == 910);
        invalid(() -> new Estimator.Media("o200k"));
        var tr = Estimator.tokensRange("hello world 中文🚀");
        check(tr.low() > 0 && tr.low() <= tr.median() && tr.median() <= tr.high());
        var cks = est.chunks("one two three four five six seven eight nine ten", 4, Estimator.SplitBoundary.WORD);
        check(cks.size() >= 2 && String.join("", cks).equals("one two three four five six seven eight nine ten"));
        var ovCks = est.chunks("one two three four five six seven eight nine ten", 4, 2, Estimator.SplitBoundary.WORD);
        check(ovCks.size() > cks.size());
        check(est.tokensBatch(java.util.List.of()).length == 0);
        long[] b = est.tokensBatch(java.util.List.of("hello world", "fn main() {}", ""));
        check(b.length == 3 && b[0] == 2 && b[2] == 0);
        var many = new java.util.ArrayList<String>(300);
        for (int i = 0; i < 300; i++) {
            many.add(i % 3 == 0 ? "short #" + i : (i % 3 == 1 ? "中文🚀 ".repeat(12) + i : "word ".repeat(140) + i));
        }
        long[] manyOut = est.tokensBatch(many);
        check(manyOut.length == many.size());
        for (int i = 0; i < many.size(); i++) check(manyOut[i] == est.tokens(many.get(i)));
        invalid(() -> est.tokensBatch(java.util.List.of("ok", "\ud800")));
        check(Estimator.tokensRangeBatch(java.util.List.of()).length == 0);
        Estimator.TokenRange[] rngMany = Estimator.tokensRangeBatch(many);
        check(rngMany.length == many.size());
        for (int i = 0; i < many.size(); i++) check(rngMany[i].equals(Estimator.tokensRange(many.get(i))));
        invalid(() -> Estimator.tokensRangeBatch(java.util.List.of("ok", "\ud800")));
        invalid(() -> est.chunks("\ud800", 0));
        try {
            est.chatTokens(null);
            throw new AssertionError("null chatTokens should throw NPE");
        } catch (NullPointerException expected) {}
        try {
            new Estimator.Media("google/gemini-3-flash-preview").audio(Long.MAX_VALUE, 1);
            throw new AssertionError("media overflow should throw ArithmeticException");
        } catch (ArithmeticException expected) {}
        int pfxWord = est.prefixWithinTokens("alpha beta gamma delta", 3, Estimator.SplitBoundary.WORD);
        check(pfxWord > 0 && pfxWord == est.truncate("alpha beta gamma delta", 3, Estimator.SplitBoundary.WORD).getBytes(java.nio.charset.StandardCharsets.UTF_8).length);
        // Wave 12: unpaired UTF-16 surrogates rejected across chat, tools, fit, resume, splice, and media
        invalid(() -> est.chatTokens(java.util.List.of(new Estimator.Message("user", "\ud800"))));
        invalid(() -> est.toolsTokens(java.util.List.of(new Estimator.Tool("f", "\ud800", ""))));
        invalid(() -> est.fitMessages(java.util.List.of(new Estimator.Message("user", "\ud800")), 100, 1));
        invalid(() -> est.resume("\ud800", 1));
        invalid(() -> est.prepare("a").splice("\ud800", est.prepare("b")));
        invalid(() -> new Estimator.Media("\ud800"));
        // Wave 24: LinkedList O(N) batch, Fragment.join overflow ArithmeticException, cross-family splice, saturating MediaCounts.total
        var ll = new java.util.LinkedList<String>(java.util.List.of("hello world", "fn main() {}", ""));
        long[] llOut = est.tokensBatch(ll);
        check(llOut.length == 3 && llOut[0] == 2 && llOut[2] == 0);
        check(Estimator.tokensRangeBatch(ll).length == 3);
        check(new Estimator.MediaCounts(Long.MAX_VALUE - 5, 100, 50, false).total() == Long.MAX_VALUE);
        check(new Estimator.MediaCounts(-1, Long.MAX_VALUE, 0, false).total() == Long.MAX_VALUE - 1);
        invalid(() -> fa.splice("mid", new Estimator.Fragment("hi", "claude-modern")));
        try {
            var big = est.prepare("a ");
            for (int i = 0; i < 70; i++) big = big.join(big);
            throw new AssertionError("Fragment.join overflow should throw ArithmeticException");
        } catch (ArithmeticException expected) {}
        System.out.println("Java OK · " + rows.size() + " v1 and " + current.size() + " v3 vectors + unified/chat/media checks");
    }
}
