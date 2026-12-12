using System.Buffers;
using System.Text.Json;

namespace Tocolo;

/// <summary>A raw text count, including fidelity and tokenizer provenance.</summary>
public readonly record struct TextCount(ulong Tokens, string Quality, string Unit, string Method);

/// <summary>Resolved model ID and actual raw text counting method for an open counter.</summary>
public readonly record struct CounterInfo(string Model, string Quality, string Unit, string Method);

/// <summary>A reusable, thread-safe offline counter. Dispose it when finished.</summary>
public sealed class Counter : IDisposable
{
    private readonly CounterHandle handle;
    private sealed record Profile(CounterInfo Info);
    private Profile? profile;

    /// <summary>Open a model, optionally using a provisioned cache. Set exactText to reject estimates.</summary>
    public Counter(string model, string? cache = null, bool exactText = false)
    {
        Native.EnsureLoaded();
        nint status = Native.Open(Native.CString(model), cache is null ? null : Native.CString(cache),
            (byte)(exactText ? 1 : 0), out var result);
        handle = Native.Opened(status, result);
    }

    private Counter(CounterHandle handle) => this.handle = handle;

    /// <summary>Verify the pinned size and SHA-256, then open a catalog tokenizer from bytes.</summary>
    public static Counter FromArtifact(string model, ReadOnlySpan<byte> bytes, bool exactText = false)
    {
        Native.EnsureLoaded();
        nint status = Native.OpenArtifact(Native.CString(model), bytes, (nuint)bytes.Length,
            (byte)(exactText ? 1 : 0), out var result);
        return new(Native.Opened(status, result));
    }

    /// <summary>Load a custom tokenizer. Formats are hf_json, sentencepiece, tekken and tiktoken (requires pattern).</summary>
    public static Counter FromTokenizerBytes(string name, string format, ReadOnlySpan<byte> bytes, string? pattern = null)
    {
        Native.EnsureLoaded();
        nint status = Native.OpenTokenizerBytes(Native.CString(name), Native.CString(format),
            pattern is null ? null : Native.CString(pattern), bytes, (nuint)bytes.Length, out var result);
        return new(Native.Opened(status, result));
    }

    /// <summary>Load a custom tokenizer from a local file using the same formats as FromTokenizerBytes.</summary>
    public static Counter FromTokenizerFile(string name, string format, string path, string? pattern = null)
    {
        Native.EnsureLoaded();
        nint status = Native.OpenTokenizerFile(Native.CString(name), Native.CString(format),
            pattern is null ? null : Native.CString(pattern), Native.CString(path), out var result);
        return new(Native.Opened(status, result));
    }

    /// <summary>Inspect the active model, quality, unit and method without counting text.</summary>
    public CounterInfo Info
    {
        get
        {
            ObjectDisposedException.ThrowIf(handle.IsClosed, this);
            if (Volatile.Read(ref profile) is { } cached) return cached.Info;
            var value = Native.Response(Native.Info(handle));
            var result = new CounterInfo(value.GetProperty("model").GetString()!,
                value.GetProperty("quality").GetString()!, value.GetProperty("unit").GetString()!,
                value.GetProperty("method").GetString()!);
            Volatile.Write(ref profile, new Profile(result));
            return result;
        }
    }

    /// <summary>Count raw text, preserving embedded NULs and returning fidelity metadata.</summary>
    public TextCount Text(string text)
    {
        ulong tokens = TextTokens(text);
        var meta = Info;
        return new(tokens, meta.Quality, meta.Unit, meta.Method);
    }

    /// <summary>Reuse work across edits. Pass an empty string to clear the bounded document cache.</summary>
    public TextCount Recount(string text)
    {
        byte[] bytes = Native.Utf8.GetBytes(text);
        try
        {
            return ReadTextCount(Native.Recount(handle, bytes, (nuint)bytes.Length));
        }
        catch (EntryPointNotFoundException)
        {
            return Text(text);
        }
    }

    /// <summary>Count a query and one document with the default reranker formatting before truncation.</summary>
    public TextCount RerankPair(string query, string document)
    {
        byte[] q = Native.Utf8.GetBytes(query);
        byte[] d = Native.Utf8.GetBytes(document);
        try
        {
            return ReadTextCount(Native.RerankPair(handle, q, (nuint)q.Length, d, (nuint)d.Length));
        }
        catch (EntryPointNotFoundException missing)
        {
            throw new NotSupportedException("RerankPair requires a newer Tocolo native library.", missing);
        }
    }

    private static TextCount ReadTextCount(nint response)
    {
        var value = Native.Response(response);
        return new(value.GetProperty("tokens").GetUInt64(), value.GetProperty("quality").GetString()!,
            value.GetProperty("unit").GetString()!, value.GetProperty("method").GetString()!);
    }

    /// <summary>Count a UTF-8 buffer directly. Invalid UTF-8 produces a TocoloException.</summary>
    public ulong TextTokensUtf8(ReadOnlySpan<byte> utf8)
    {
        Native.Check(Native.TextTokens(handle, utf8, (nuint)utf8.Length, out ulong tokens));
        return tokens;
    }

    /// <summary>Count without JSON conversion. Inspect Info for the quality of this counter.</summary>
    public ulong TextTokens(string text)
    {
        int length = Native.Utf8.GetByteCount(text);
        byte[]? rented = null;
        Span<byte> buffer = length <= 1024 ? stackalloc byte[length] : (rented = ArrayPool<byte>.Shared.Rent(length));
        try
        {
            int written = Native.Utf8.GetBytes(text, buffer);
            return TextTokensUtf8(buffer[..written]);
        }
        finally
        {
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented, clearArray: true);
        }
    }

    /// <summary>Count independent strings in order with one native call. Empty items retain their positions.</summary>
    public ulong[] TextBatch(ReadOnlySpan<string> texts)
    {
        int length = 0;
        foreach (string text in texts)
            length = checked(length + Native.Utf8.GetByteCount(text));

        ulong[] counts = new ulong[texts.Length];
        Span<nuint> ends = texts.Length <= 128 ? stackalloc nuint[texts.Length] : new nuint[texts.Length];
        byte[]? rented = null;
        Span<byte> buffer = length <= 1024 ? stackalloc byte[length] : (rented = ArrayPool<byte>.Shared.Rent(length));
        try
        {
            int written = 0;
            for (int i = 0; i < texts.Length; i++)
            {
                written += Native.Utf8.GetBytes(texts[i], buffer[written..]);
                ends[i] = (nuint)written;
            }
            Native.Check(Native.TextBatch(handle, buffer[..written], (nuint)written, ends, (nuint)ends.Length, counts));
            return counts;
        }
        finally
        {
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented, clearArray: true);
        }
    }

    /// <summary>Execute a trusted ABI v2 operation. File operations read paths supplied in the JSON.</summary>
    public JsonElement Count(string requestJson) =>
        Native.Response(Native.Count(handle, Native.CString(requestJson)));

    /// <summary>Count encoded media bytes with image, pdf, wav or audio JSON options.</summary>
    public JsonElement Media(ReadOnlySpan<byte> data, string optionsJson) =>
        Native.Response(Native.Media(handle, data, (nuint)data.Length, Native.CString(optionsJson)));

    /// <summary>Release the native counter after any calls currently in progress finish.</summary>
    public void Dispose() => handle.Dispose();
}
