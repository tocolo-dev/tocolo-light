import io.tocolo.Counter;
import io.tocolo.Tocolo;
import io.tocolo.TocoloException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static java.nio.charset.StandardCharsets.UTF_8;

public final class JavaConsumer {
    private static final String EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2";

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static void rejects(Class<? extends RuntimeException> kind, Runnable test) {
        try {
            test.run();
        } catch (RuntimeException error) {
            if (!kind.isInstance(error)) throw error;
            if (error instanceof TocoloException) {
                check(error.getMessage().startsWith("{\"error\":"), error.toString());
            }
            return;
        }
        throw new AssertionError("Expected " + kind.getName());
    }

    private static void text(Counter c) {
        check(c.infoJson().contains("\"quality\":\"exact\""), "wrong tokenizer quality");
        rejects(TocoloException.class, () -> c.rerankPairJson("query", "doc"));
        check(c.textJson("a\0b").contains("\"tokens\":3"), "embedded NUL");
        check(c.countJson("{\"op\":\"text\",\"text\":\"a\\u0000b\"}").equals(c.textJson("a\0b")),
              "JSON and buffer counts differ");
        var rows = List.of("hello world", "", "é", "\0", "東京", "🧪 فارسی");
        var batch = c.textBatch(rows);
        check(batch.length == rows.size() && batch[0] == 2, "bad batch");
        for (int i = 0; i < batch.length; i++) {
            check(c.recountJson(rows.get(i)).equals(c.textJson(rows.get(i))), "edit vs scalar");
            check(c.tokens(rows.get(i)) == batch[i], "batch vs scalar");
            check(c.tokensUtf8(rows.get(i).getBytes(UTF_8)) == batch[i], "UTF-8 mismatch");
        }
        check(c.textBatch(List.of()).length == 0, "empty list");
        check(c.textBatchUtf8(new byte[0], new long[0]).length == 0, "empty packed input");
        check(Arrays.equals(c.textBatch(List.of("", "")), new long[]{0, 0}), "empty rows");
        byte[] data = "é\0東京".getBytes(UTF_8);
        check(Arrays.equals(c.textBatchUtf8(data, new long[]{2, 2, 3, 9}),
            new long[]{1, 0, 1, 1}), "packed UTF-8");
        rejects(TocoloException.class, () -> c.textBatchUtf8(data, new long[]{1, 9}));
        rejects(TocoloException.class, () -> c.textBatchUtf8(data, new long[]{-1, 9}));
        rejects(TocoloException.class, () -> c.tokensUtf8(new byte[]{(byte) 0x80}));
        for (String bad : List.of("\udc00", "a\ud800x", "\udc00\ud800", "🧪\ud800", "\ud800\ud800")) {
            rejects(IllegalArgumentException.class, () -> c.recountJson(bad));
        }
        check(c.tokens("🧪👋") == c.tokensUtf8("🧪👋".getBytes(UTF_8)), "adjacent pairs");
        rejects(IllegalArgumentException.class, () -> c.tokens("\ud800"));
        rejects(IllegalArgumentException.class, () -> c.textBatch(List.of("a", "\udfff")));
        rejects(IllegalArgumentException.class, () -> c.countJson("{}\0"));
        rejects(TocoloException.class, () -> c.countJson("{bad json"));
        check(c.tokens("hello") == 1, "recovery after error");
    }

    private static void lifecycle(Tocolo api) throws Exception {
        Counter c = api.open("gpt-4o", true);
        var started = new CountDownLatch(4);
        var pool = Executors.newFixedThreadPool(4);
        try {
            var workers = new Future<?>[4];
            for (int i = 0; i < workers.length; i++) {
                workers[i] = pool.submit(() -> {
                    try {
                        check(c.tokens("hello") == 1, "concurrent count");
                    } finally {
                        started.countDown();
                    }
                    for (int j = 0; j < 500; j++) {
                        try {
                            check(c.tokens("hello world") == 2, "racing count");
                        } catch (IllegalStateException closed) {
                            check(closed.getMessage().contains("closed"), closed.toString());
                            break;
                        }
                    }
                });
            }
            started.await();
            c.close();
            for (Future<?> worker : workers) worker.get();
        } finally {
            pool.shutdownNow();
            c.close();
        }
        rejects(IllegalStateException.class, () -> c.tokens(""));
        rejects(IllegalStateException.class, () -> c.rerankPairJson("", ""));
        rejects(IllegalStateException.class, () -> c.textBatch(List.of()));
        rejects(IllegalStateException.class, c::infoJson);
    }

    public static void main(String[] args) throws Exception {
        Tocolo api = Tocolo.load(Path.of(args[0]));
        check(api.modelsJson().contains("\"gpt-4o\""), "missing model");
        check(api.artifactsJson().contains(EMBEDDING), "missing artifact");
        check(api.modelInfoJson("openai/gpt-4o").contains("\"capabilities\":"), "metadata");
        rejects(TocoloException.class, () -> api.modelInfoJson("no-such-model"));
        rejects(TocoloException.class, () -> api.open("gpt-4o-20990101", true));
        rejects(IllegalArgumentException.class, () -> api.open("gpt-4o\0ignored"));
        rejects(TocoloException.class, () -> api.openArtifact(EMBEDDING, new byte[]{1}, false));
        try (var c = api.open("gpt-4o", true)) {
            text(c);
            var png = Files.readAllBytes(Path.of(args[1], "square.png"));
            check(c.mediaJson(png, "{\"op\":\"image\",\"detail\":\"low\"}").contains("\"tokens\":85"),
                "image bytes");
        }
        var ranks = "aGVsbG8= 0\nIHdvcmxk 1\n".getBytes(UTF_8);
        try (var custom = api.openTokenizer("custom", "tiktoken", "\\s*\\S+", ranks)) {
            check(custom.tokens("hello world") == 2, "custom tokenizer");
        }
        if (args.length > 2) {
            try (var pair = api.open("nlpai-lab/KURE-Reranker-nano", Path.of(args[2]), true)) {
                String result = pair.rerankPairJson("한글[SEP]", "<s>\t</s>\0<mask>");
                check(result.contains("\"tokens\":15") && result.contains("kure_nano"), "NUL in document");
                check(pair.rerankPairJson("", "").contains("\"tokens\":3"), "empty pair");
                rejects(IllegalArgumentException.class, () -> pair.rerankPairJson("valid", "\ud800"));
            }
            var data = Files.readAllBytes(Path.of(args[2], args[3]));
            try (var disk = api.open(EMBEDDING, Path.of(args[2]), true);
                 var bytes = api.openArtifact(EMBEDDING, data, true)) {
                data[0] ^= 1;
                rejects(TocoloException.class, () -> api.openArtifact(EMBEDDING, data, false));
                check(bytes.tokens("hello world") == 2 && disk.infoJson().equals(bytes.infoJson()),
                    "pinned tokenizer");
            }
        }
        lifecycle(api);
        System.out.println("Java consumer passed");
    }
}
