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
Console.WriteLine($"C# OK · {count} vectors");
