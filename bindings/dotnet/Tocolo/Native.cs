using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory | DllImportSearchPath.SafeDirectories)]

namespace Tocolo;

// Passing this handle directly to generated interop stubs keeps it alive until each call returns,
// including when another thread disposes the Counter during a count.
internal sealed class CounterHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public CounterHandle() : base(ownsHandle: true) { }

    protected override bool ReleaseHandle()
    {
        Native.Close(handle);
        return true;
    }
}

internal static partial class Native
{
    private const string Library = "tocolo";
    private static readonly Lazy<uint> Version = new(Load);
    internal static readonly UTF8Encoding Utf8 = new(false, throwOnInvalidBytes: true);

    internal static void EnsureLoaded() => _ = Version.Value;

    private static uint Load()
    {
        string? path = Environment.GetEnvironmentVariable("TOCOLO_LIBRARY");
        if (string.IsNullOrEmpty(path) && !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("LEXCOUNT_LIBRARY")))
            throw new ArgumentException("Replace LEXCOUNT_LIBRARY with TOCOLO_LIBRARY pointing to a Tocolo build.");
        if (!string.IsNullOrEmpty(path))
        {
            if (!Path.IsPathFullyQualified(path))
                throw new ArgumentException("TOCOLO_LIBRARY must be an absolute path.");
            // Keep the library loaded for as long as SafeHandle finalizers can run.
            nint module = NativeLibrary.Load(path);
            NativeLibrary.SetDllImportResolver(typeof(Native).Assembly,
                (name, _, _) => name == Library ? module : 0);
        }
        uint version = AbiVersion();
        if (version != 2)
            throw new NotSupportedException($"Expected Tocolo native ABI 2, found {version}.");
        return version;
    }

    // Only length-delimited buffers can carry embedded NULs. Reject ill-formed UTF-16
    // before the runtime's UTF-8 string marshaller can silently replace it.
    internal static string CString(string value, [CallerArgumentExpression(nameof(value))] string? name = null)
    {
        ArgumentNullException.ThrowIfNull(value, name);
        if (value.Contains('\0'))
            throw new ArgumentException("Embedded NUL is invalid in a C string.", name);
        _ = Utf8.GetByteCount(value);
        return value;
    }

    internal static unsafe JsonElement Response(nint address)
    {
        if (address == 0)
            throw new InvalidOperationException("No JSON response from Tocolo.");
        try
        {
            // The ABI owns this NUL-terminated UTF-8 buffer until Free. Parse copies
            // the bytes into the returned element, avoiding an intermediate UTF-16 string.
            var utf8 = MemoryMarshal.CreateReadOnlySpanFromNullTerminated((byte*)address);
            JsonElement result = JsonElement.Parse(utf8, new JsonDocumentOptions { MaxDepth = 256 });
            if (result.ValueKind == JsonValueKind.Object && result.TryGetProperty("error", out var error))
                throw new TocoloException(error.GetString()!);
            return result;
        }
        finally
        {
            Free(address);
        }
    }

    internal static void Check(nint status)
    {
        if (status == 0) return;
        _ = Response(status); // Throws for the ABI's JSON error envelope.
        throw new InvalidOperationException("Unexpected native error response.");
    }

    internal static CounterHandle Opened(nint status, CounterHandle handle)
    {
        try
        {
            Check(status);
            if (handle.IsInvalid)
                throw new InvalidOperationException("Tocolo returned an invalid counter.");
            return handle;
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    [LibraryImport(Library, EntryPoint = "tocolo_v2_abi_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial uint AbiVersion();

    [LibraryImport(Library, EntryPoint = "tocolo_v2_free")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void Free(nint address);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_close")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void Close(nint handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_open", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Open(string model, string? cache, byte exactText, out CounterHandle handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_open_artifact", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint OpenArtifact(string model, ReadOnlySpan<byte> data, nuint length,
        byte exactText, out CounterHandle handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_open_tokenizer_bytes", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint OpenTokenizerBytes(string name, string format, string? pattern,
        ReadOnlySpan<byte> data, nuint length, out CounterHandle handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_open_tokenizer_file", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint OpenTokenizerFile(string name, string format, string? pattern,
        string path, out CounterHandle handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_counter_info")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Info(CounterHandle handle);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_models")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Models();

    [LibraryImport(Library, EntryPoint = "tocolo_v2_model_info", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint ModelInfo(string id);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_artifacts")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Artifacts();

    [LibraryImport(Library, EntryPoint = "tocolo_v2_count", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Count(CounterHandle handle, string request);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_media", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Media(CounterHandle handle, ReadOnlySpan<byte> data, nuint length, string options);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_recount")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint Recount(CounterHandle handle, ReadOnlySpan<byte> data, nuint length);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_rerank_pair")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint RerankPair(CounterHandle handle, ReadOnlySpan<byte> query, nuint queryLength,
        ReadOnlySpan<byte> document, nuint documentLength);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_text_tokens")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint TextTokens(CounterHandle handle, ReadOnlySpan<byte> data, nuint length,
        out ulong tokens);

    [LibraryImport(Library, EntryPoint = "tocolo_v2_text_batch")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint TextBatch(CounterHandle handle, ReadOnlySpan<byte> data, nuint length,
        ReadOnlySpan<nuint> ends, nuint count, Span<ulong> tokens);
}
