using System.Text.Json;
using Lexcount;

if (args is ["--self-test", var fixtures, var scratch, var cache])
{
    Smoke.Run(fixtures, scratch, cache);
    Console.WriteLine("Lexcount .NET packed consumer passed");
    return 0;
}

// Match verification/bindings/c.c. Unexpected consumer failures must not
// become expected native errors when replaying negative contract cases.
if (args.Length != 3) return 2;
try
{
    using var counter = new Counter(args[0], args[1]);
    Console.WriteLine(counter.Count(args[2]).GetRawText());
    return 0;
}
catch (LexcountException ex)
{
    Console.Error.WriteLine(JsonSerializer.Serialize(new { error = ex.Message }));
    return 42;
}
