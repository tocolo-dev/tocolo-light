using System.Text;
using Tocolo.Light;

static void Check(bool ok)
{
    if (!ok) throw new Exception("C# contract mismatch");
}

static void Invalid(Action action)
{
    try { action(); }
    catch (ArgumentException) { return; }
    throw new Exception("Invalid input accepted");
}

int count = 0;
foreach (var row in File.ReadLines(args.Single()))
{
    string[] f = row.Split('\t');
    var mode = Enum.Parse<V1Mode>(f[1], ignoreCase: true);
    var counter = new V1Estimator(f[0], mode);
    string part = Encoding.UTF8.GetString(Convert.FromHexString(f[2] == "-" ? "" : f[2]));
    string text = string.Concat(Enumerable.Repeat(part, int.Parse(f[3])));
    var result = counter.Estimate(text);
    Check(result.Family == f[4] && result.Mode == mode);
    Check(result.Quality == "estimate" && result.Method == "tocolo-light-v1");
    Check(result.Tokens == ulong.Parse(f[5]) && result.Tokens == counter.Tokens(text));
    Check(result.SampledBytes == ulong.Parse(f[6]) && result.TotalBytes == ulong.Parse(f[7]));
    Check(result.Sampled == (result.SampledBytes < result.TotalBytes));
    count++;
}
Check(count >= 64);
var vectors = File.ReadAllLines(Path.Combine(Path.GetDirectoryName(args.Single())!, "contract-v3.tsv"));
Check(vectors.Length == 100);
foreach (var row in vectors)
{
    string[] f = row.Split('\t');
    var mode = Enum.Parse<Mode>(f[1], ignoreCase: true);
    var counter = new Estimator(f[0], mode);
    string part = Encoding.UTF8.GetString(Convert.FromHexString(f[2] == "-" ? "" : f[2]));
    string text = string.Concat(Enumerable.Repeat(part, int.Parse(f[3])));
    var result = counter.Estimate(text);
    Check(result.Family == f[4] && result.Mode == mode && result.Tokens == ulong.Parse(f[5]));
    Check(result.Quality == "estimate" && result.Method == "tocolo-light-v3");
    Check(result.SampledBytes == ulong.Parse(f[6]) && result.TotalBytes == ulong.Parse(f[7]));
    Check(counter.TokensBatch(new[] { text }).Single() == result.Tokens);
    Check(counter.Stream().Push(text) == ulong.Parse(f[8]));
    Check(Estimator.TokensRange(text, mode) == new TokenRange(ulong.Parse(f[9]), ulong.Parse(f[10]), ulong.Parse(f[11])));
    Check(counter.PrefixWithinTokens(text, ulong.Parse(f[12])) == int.Parse(f[13]));
    Check(counter.ChatTokens(new[] { new Message("user", text) }) == ulong.Parse(f[14]));
}
Invalid(() => new V1Estimator("unknown"));
Invalid(() => new V1Estimator(mode: (V1Mode)4));
Invalid(() => new V1Estimator().Tokens("\ud800"));
Invalid(() => new Estimator("unknown"));
Invalid(() => new Estimator(mode: (Mode)5));
Invalid(() => new Estimator().Tokens("\ud800"));
var univ = new Estimator();
Check(univ.Family == "universal" && univ.Mode == Mode.Selective && univ.Tokens("hello world") >= 2);
Check(Estimator.ForModel("gpt-6-2027").Family == "o200k");
Check(Estimator.ForModel("unknown-2027").Family == "universal");
var est = new Estimator("gpt-4o", Mode.Selective);
var full = new Estimator("gpt-4o", Mode.Full);
string doc = string.Concat(Enumerable.Repeat("The quick brown fox jumps over 123 lazy dogs! 中文\n", 12));
ulong fullTokens = full.Tokens(doc);
var shared = est.Stream();
string sharedChunk = string.Concat(Enumerable.Repeat(doc, 40));
Parallel.For(0, 32, i =>
{
    shared.Push(sharedChunk);
    Check(shared.Copy().Tokens() > 0);
});
Check(shared.Tokens() == full.Tokens(string.Concat(Enumerable.Repeat(sharedChunk, 32))));
var st = est.Stream();
ulong prefixTok = st.Push(doc[..80]);
var cp = st.Copy();
Check(st.Push(doc[80..]) == fullTokens && cp.Push(doc[80..]) == fullTokens);
var rst = est.Resume(doc[..80], prefixTok);
ulong rtok = rst.Push(doc[80..]);
Check(rtok + 1 >= fullTokens && fullTokens + 1 >= rtok);
Invalid(() => est.Resume("hello", 0));
var fa = est.Prepare(doc[..80]);
var fb = est.Prepare(doc[80..160]);
var fc = est.Prepare(doc[160..]);
var joined = fa.Join(fb).Join(fc);
Check(joined.Tokens() == fullTokens && fa.Splice(doc[80..160], fc) == fullTokens);
ulong avg = joined.AveragedTokens();
Check(avg + 2 >= fullTokens && fullTokens + 2 >= avg);
Check(est.Fits("hello world", 2) && !est.Fits("hello world", 1));
Check(est.Truncate(doc, 24).Length < doc.Length);
Invalid(() => fa.Join(new Fragment("hi", "claude-modern")));
Check(est.ChatTokens(new[] { new Message("system", "Be concise."), new Message("user", "hello world", "alice") }) > 10);
Check(est.ChatTokens(Array.Empty<Message>()) == 0);
var mGpt = new MediaEstimator("gpt-6-astra");
Check(mGpt.Profile == "gpt-6" && mGpt.Image(2048, 2048, Detail.High).Total == 3000);
var m4o = new MediaEstimator("gpt-4o");
Check(m4o.Profile == "gpt-4o" && m4o.Image(1024, 1024, Detail.High).Total == 765);
var toh = est.ToolOverhead();
Check(toh.Base == 12 && toh.PerTool == 8);
Check(est.ToolsTokens(Array.Empty<Tool>()) == 0);
Check(est.ToolsTokens(new[] { new Tool("get_weather", "Get weather", "{\"type\":\"object\"}") }) > 20);
var overhead = est.ChatOverhead();
foreach (string field in new[] { "small", new string('a', 1 << 17), new string('b', 524289) })
{
    int copies = field.Length < 10 ? 321 : 7;
    ulong body = est.Tokens(field);
    ulong chat = overhead.PerMessage + est.Tokens("user") + body + overhead.PerName + est.Tokens("x");
    ulong tool = toh.PerTool + est.Tokens("x") + body + est.Tokens("{}");
    Check(est.ChatTokens(Enumerable.Range(0, copies).Select(i => new Message("user", field, "x")))
          == overhead.ReplyPrimer + chat * (ulong)copies);
    Check(est.ToolsTokens(Enumerable.Range(0, copies).Select(i => new Tool("x", field, "{}")))
          == toh.Base + tool * (ulong)copies);
}
static IEnumerable<string> InvalidFields()
{
    yield return "\ud800" + new string('x', (1 << 19) - 1);
    throw new Exception("Read past an invalid full batch");
}
Invalid(() => est.ChatTokens(InvalidFields().Select(s => new Message("user", s))));
Invalid(() => est.ToolsTokens(InvalidFields().Select(s => new Tool("", s))));
var fitMsgs = new[]
{
    new Message("system", "Be concise."),
    new Message("user", "Old message one with extra words."),
    new Message("assistant", "Old reply one with extra words."),
    new Message("user", "Latest question."),
};
ulong pairBudget = est.ChatTokens(new[] { fitMsgs[0], fitMsgs[3] }) + 1;
var fp = est.FitMessages(fitMsgs, pairBudget, 1);
Check(fp.KeptLeading == 1 && fp.DroppedCount == 2 && fp.KeptCount == 2);
var nullMsg = new[] { new Message("assistant", null!) };
Check(est.ChatTokens(nullMsg) == est.ChatTokens(new[] { new Message("assistant", "") }));
Check(est.FitMessages(nullMsg, ulong.MaxValue).TotalTokens == est.ChatTokens(nullMsg));
var mGem = new MediaEstimator("google/gemini-3-flash-preview");
Check(mGem.Video(320, 176, 10000, Detail.Auto, true).Total == 910);
Invalid(() => new MediaEstimator("o200k"));
var rng = Estimator.TokensRange("hello world 中文🚀");
Check(rng.Low > 0 && rng.Low <= rng.Median && rng.Median <= rng.High);
Check(est.Truncate("alpha beta gamma delta epsilon", 3, SplitBoundary.Word).Length > 0);
var cks = est.Chunks("one two three four five six seven eight nine ten", 4, SplitBoundary.Word);
Check(cks.Count >= 2);
Check(est.Chunks("one two three four five six seven eight nine ten", 4, SplitBoundary.Word, 2).Count > cks.Count);
Check(est.TokensBatch(Array.Empty<string>()).Length == 0);
var batch = est.TokensBatch(new[] { "hello", "world", "" });
Check(batch.Length == 3 && batch[0] > 0 && batch[1] > 0 && batch[2] == 0);
var many = Enumerable.Range(0, 300).Select(i =>
    i % 3 == 0 ? $"short #{i}" : i % 3 == 1 ? string.Concat(Enumerable.Repeat("中文🚀 ", 12)) + i : string.Concat(Enumerable.Repeat("word ", 140)) + i).ToArray();
var manyOut = est.TokensBatch(many);
Check(manyOut.Length == many.Length);
for (int i = 0; i < many.Length; i++) Check(manyOut[i] == est.Tokens(many[i]));
Invalid(() => est.TokensBatch(new[] { "ok", "\ud800" }));
Check(Estimator.TokensRangeBatch(Array.Empty<string>()).Length == 0);
var rngMany = Estimator.TokensRangeBatch(many);
Check(rngMany.Length == many.Length);
for (int i = 0; i < many.Length; i++) Check(rngMany[i] == Estimator.TokensRange(many[i]));
Invalid(() => Estimator.TokensRangeBatch(new[] { "ok", "\ud800" }));
Invalid(() => est.Chunks("\ud800", 0));
Invalid(() => new MediaEstimator("gpt-4o").Image(64, 64, (Detail)99));
Check(est.PrefixWithinTokens("alpha beta gamma delta", 3, SplitBoundary.Word) == Encoding.UTF8.GetByteCount(est.Truncate("alpha beta gamma delta", 3, SplitBoundary.Word)));
// Wave 16: ArgumentNullException parameter checks, CRLF paragraph chunks, and media overflow
Invalid(() => new Estimator(null!));
Invalid(() => est.Tokens(null!));
Invalid(() => new MediaEstimator(null!));
try { mGem.Audio(ulong.MaxValue, 1); throw new Exception("Expected OverflowException"); }
catch (OverflowException) { }
string crlf = "First paragraph with several words here.\r\n\r\nSecond paragraph also has some text.\r\n\r\nThird paragraph ends here.";
var crlfChunks = est.Chunks(crlf, 12, SplitBoundary.Paragraph);
Check(crlfChunks.Count == 3 && string.Concat(crlfChunks) == crlf);
// Wave 24: Fragment.Join overflow throws OverflowException; cross-family Splice throws ArgumentException
Invalid(() => fa.Splice("mid", new Fragment("hi", "claude-modern")));
try
{
    var big = est.Prepare("a ");
    for (int i = 0; i < 70; i++) big = big.Join(big);
    throw new Exception("Expected OverflowException on Fragment.Join");
}
catch (OverflowException) { }
Console.WriteLine($"C# OK · {count} v1 and {vectors.Length} v3 vectors + unified/chat/media/chunk checks");
