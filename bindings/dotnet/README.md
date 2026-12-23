# Tocolo Light for .NET

Tocolo Light estimates text, chat and media token counts locally. This
.NET 10 package contains native code for one runtime identifier. Use it
on the same operating system and CPU architecture as the package builder.

Build with `python3 scripts/package_extra.py --only dotnet` in a source
checkout. To install the resulting package in a .NET 10 console project,
replace the path below with the directory containing the local `.nupkg`.

```sh
dotnet add package Tocolo.Light --version 0.1.0 --source /path/to/dist
```

```csharp
using Tocolo.Light;

var est = new Estimator("gpt-4o");
ulong n = est.Tokens("hello world");
ulong chat = est.ChatTokens(new[] { new Message("user", "Hi!") });
Console.WriteLine($"Text {n}, chat {chat}");
```

A parameterless `Estimator` uses the model-independent Universal profile.
Match the model when you know its name. Unknown names and malformed UTF-16
are errors. Handle those errors before making a budget decision.

Leave room for framing, tools, media and the response. If exceeding a
limit has consequences, verify the final request with a matching exact
counter or the provider. A fixed margin can miss overflows.

The package includes `LICENSE` and `NOTICE` at its root.
