using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Lexcount;

internal static class Smoke
{
    private static void Check(bool condition, [CallerArgumentExpression(nameof(condition))] string? expression = null)
    {
        if (!condition) throw new InvalidOperationException($"Failed: {expression}");
    }

    private static void Throws<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}");
    }

    public static void Run(string fixtures, string scratch, string cache)
    {
        var contract = JsonElement.Parse(File.ReadAllBytes(Path.Combine(fixtures, "binding_contract.json")));
        Check(Catalog.Models().EnumerateArray().Any(m => m.GetProperty("id").GetString() == "gpt-4o"));
        foreach (var row in contract.GetProperty("capabilities_cases").EnumerateArray())
        {
            var caps = Catalog.ModelInfo(row.GetProperty("model").GetString()!).GetProperty("capabilities");
            foreach (var field in row.EnumerateObject())
            {
                if (field.Name == "model") continue;
                var actual = field.Name switch
                {
                    "quality_with_cache" or "quality_without_cache" => caps.GetProperty("raw_text").GetProperty(field.Name),
                    "vision_revision" => caps.GetProperty("vision").GetProperty("processor_revision"),
                    "audio_input_unit" => caps.GetProperty("audio").GetProperty("input").GetProperty("unit"),
                    _ => caps.GetProperty(field.Name),
                };
                Check(JsonElement.DeepEquals(field.Value, actual));
            }
        }
        foreach (var row in contract.GetProperty("text_cases").EnumerateArray())
        {
            using var model = new Counter(row.GetProperty("model").GetString()!, exactText: true);
            string text = row.GetProperty("text").GetString()!;
            var result = model.Text(text);
            Check(result.Tokens == row.GetProperty("tokens").GetUInt64());
            Check(result.Quality == row.GetProperty("quality").GetString());
            Check(result.Unit == row.GetProperty("unit").GetString());
            Check(result.Method == model.Info.Method);
            Check(result.Tokens == model.TextTokens(text));
            Check(result.Tokens == model.TextTokensUtf8(Encoding.UTF8.GetBytes(text)));
        }

        using var counter = new Counter("openai/gpt-4o", exactText: true);
        Check(counter.Info == new CounterInfo("gpt-4o", "exact", "tokens", "o200k_base"));
        Check(counter.TextBatch([]).Length == 0);
        Check(counter.TextBatch(["", "", ""]).SequenceEqual(new ulong[] { 0, 0, 0 }));
        string[] samples = ["", "a\0b", "🧪 فارسی", "e\u0301", "東京", "", new string('界', 1025)];
        Check(counter.TextBatch(samples).SequenceEqual(samples.Select(counter.TextTokens)));
        Check(counter.TextBatch(Enumerable.Repeat("a\0b", 1000).ToArray()).All(n => n == 3));
        foreach (var text in samples)
        {
            Check(counter.Recount(text) == counter.Text(text));
            var full = counter.Count(JsonSerializer.Serialize(new { op = "text", text }));
            Check(full.GetProperty("tokens").GetUInt64() == counter.TextTokens(text));
        }
        Check(counter.Count("""{"op":"fits","text":"hello","budget":1}""").GetBoolean());
        Check(counter.Count("""{"op":"truncate","text":"hello world","budget":1}""").GetString() == "hello");
        string path = Path.Combine(fixtures, "square.png");
        var image = counter.Media(File.ReadAllBytes(path), """{"op":"image"}""");
        Check(JsonElement.DeepEquals(image, counter.Count(JsonSerializer.Serialize(new { op = "image_file", path }))));
        Parallel.For(0, 100, i => Check(counter.TextTokens("hello world") == 2));

        Throws<LexcountException>(() => counter.Count("malformed"));
        Throws<LexcountException>(() => counter.TextTokensUtf8([0xff]));
        Throws<LexcountException>(() => new Counter("unknown-model").Dispose());
        Throws<LexcountException>(() => new Counter("gpt-4o-2099-01-01", exactText: true).Dispose());
        using (var fallback = new Counter("gpt-4o-2099-01-01"))
            Check(fallback.Info.Quality == "estimate");
        Throws<ArgumentException>(() => new Counter("gpt-4o\0extra").Dispose());
        Throws<ArgumentException>(() => new Counter("gpt-4o", "bad\0cache").Dispose());
        Throws<ArgumentException>(() => Catalog.ModelInfo("gpt-4o\0extra"));
        Throws<ArgumentException>(() => counter.Count("{}\0"));
        Throws<ArgumentNullException>(() => counter.TextBatch(["ok", null!]));
        Throws<EncoderFallbackException>(() => counter.TextTokens("\ud800"));
        Throws<EncoderFallbackException>(() => counter.TextBatch(["\ud800", "\udc00"]));
        Throws<EncoderFallbackException>(() => counter.Count("\ud800"));

        var closed = new Counter("gpt-4o");
        var saved = closed.Count("""{"op":"text","text":"hello"}""");
        Check(closed.Info.Model == "gpt-4o");
        closed.Dispose();
        closed.Dispose();
        Check(saved.GetProperty("tokens").GetUInt64() == 1);
        Throws<ObjectDisposedException>(() => _ = closed.Info);
        Throws<ObjectDisposedException>(() => closed.Recount("x"));
        Throws<ObjectDisposedException>(() => closed.TextTokens("x"));
        Throws<ObjectDisposedException>(() => closed.TextBatch([]));
        Throws<ObjectDisposedException>(() => closed.Count("{}"));
        Throws<ObjectDisposedException>(() => _ = closed.Info);

        byte[] tokenizer = "aGVsbG8= 0\nIHdvcmxk 1\n"u8.ToArray();
        string file = Path.Combine(scratch, "手動.tiktoken");
        File.WriteAllBytes(file, tokenizer);
        using var fromBytes = Counter.FromTokenizerBytes("手動", "tiktoken", tokenizer, @"\s*\S+");
        using var fromFile = Counter.FromTokenizerFile("手動", "tiktoken", file, @"\s*\S+");
        Check(fromBytes.TextTokens("hello world") == 2);
        Check(fromBytes.Info == fromFile.Info);
        Check(fromFile.TextTokens("hello world") == 2);

        const string id = "Qwen/Qwen3-8B";
        string sha = Catalog.Artifacts().GetProperty(id).GetProperty("sha256").GetString()!;
        Throws<LexcountException>(() => Counter.FromArtifact(id, [1, 2, 3]).Dispose());
        Throws<LexcountException>(() => new Counter(id, scratch, exactText: true).Dispose());
        File.WriteAllBytes(Path.Combine(scratch, sha), [1, 2, 3]);
        Throws<LexcountException>(() => new Counter(id, scratch).Dispose());
        if (cache.Length == 0) return;
        byte[] bytes = File.ReadAllBytes(Path.Combine(cache, sha));
        using var pinned = Counter.FromArtifact(id, bytes, exactText: true);
        using var provisioned = new Counter(id, cache, exactText: true);
        Check(pinned.Info == provisioned.Info && pinned.Info.Quality == "exact");
        Check(pinned.Info.Method.EndsWith(sha, StringComparison.Ordinal));
        Check(pinned.TextTokens("你好") == provisioned.TextTokens("你好"));
        bytes[0] ^= 1;
        Throws<LexcountException>(() => Counter.FromArtifact(id, bytes).Dispose());
    }
}
