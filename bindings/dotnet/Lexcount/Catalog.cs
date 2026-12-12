using System.Text.Json;

namespace Lexcount;

/// <summary>An operation returned an error from the native Lexcount library.</summary>
public sealed class LexcountException(string message) : Exception(message);

/// <summary>Offline metadata queries that do not load a tokenizer.</summary>
public static class Catalog
{
    /// <summary>All canonical catalog entries, ordered by model ID.</summary>
    public static JsonElement Models()
    {
        Native.EnsureLoaded();
        return Native.Response(Native.Models());
    }

    /// <summary>Resolved catalog entry and capabilities for the requested ID, including snapshot fallbacks.</summary>
    public static JsonElement ModelInfo(string id)
    {
        Native.EnsureLoaded();
        return Native.Response(Native.ModelInfo(Native.CString(id)));
    }

    /// <summary>Registry of tokenizer artifacts, keyed by repository and including SHA-256 digests.</summary>
    public static JsonElement Artifacts()
    {
        Native.EnsureLoaded();
        return Native.Response(Native.Artifacts());
    }
}
