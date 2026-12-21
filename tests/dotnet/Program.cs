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
    var mode = Enum.Parse<Mode>(f[1], ignoreCase: true);
    var counter = new Estimator(f[0], mode);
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
Invalid(() => new Estimator("unknown"));
Invalid(() => new Estimator(mode: (Mode)4));
Invalid(() => new Estimator().Tokens("\ud800"));
var v3 = new V3Estimator("gpt-4o", V3Mode.Selective);
var v3Full = new V3Estimator("gpt-4o", V3Mode.Full);
string doc = string.Concat(Enumerable.Repeat("The quick brown fox jumps over 123 lazy dogs! 中文\n", 12));
ulong fullTokens = v3Full.Tokens(doc);
var st = v3.Stream();
ulong prefixTok = st.Push(doc[..80]);
var cp = st.Copy();
Check(st.Push(doc[80..]) == fullTokens && cp.Push(doc[80..]) == fullTokens);
var rst = v3.Resume(doc[..80], prefixTok);
ulong rtok = rst.Push(doc[80..]);
Check(rtok + 1 >= fullTokens && fullTokens + 1 >= rtok);
Invalid(() => v3.Resume("hello", 0));
var fa = v3.Prepare(doc[..80]);
var fb = v3.Prepare(doc[80..160]);
var fc = v3.Prepare(doc[160..]);
var joined = fa.Join(fb).Join(fc);
Check(joined.Tokens() == fullTokens && fa.Splice(doc[80..160], fc) == fullTokens);
ulong avg = joined.AveragedTokens();
Check(avg + 2 >= fullTokens && fullTokens + 2 >= avg);
Check(v3.Fits("hello world", 2) && !v3.Fits("hello world", 1));
Check(v3.Truncate(doc, 24).Length < doc.Length);
Invalid(() => fa.Join(new V3Fragment("hi", "claude-modern")));
Console.WriteLine($"C# OK · {count} v1 vectors + v3 checks");
