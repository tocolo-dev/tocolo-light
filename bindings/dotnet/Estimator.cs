using System.Runtime.InteropServices;
using System.Text;

namespace Tocolo.Light;

public enum Mode { Balanced = 0, Fast = 1, Full = 2, Tiny = 3 }

public readonly record struct Estimate(
    ulong Tokens, ulong SampledBytes, ulong TotalBytes, string Family, Mode Mode)
{
    public string Method => "tocolo-light-v1";
    public string Quality => "estimate";
    public bool Sampled => SampledBytes < TotalBytes;
}

/// <summary>Reusable raw-text estimator. No request framing or media accounting.</summary>
public sealed class Estimator
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Family { get; }
    public Mode Mode { get; }

    public Estimator(string model = "o200k", Mode mode = Mode.Balanced)
    {
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = Native.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unknown Tocolo Light model or family", nameof(model));
        Family = Marshal.PtrToStringUTF8(Native.FamilyName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light family");
        Mode = mode;
    }

    public Estimate Estimate(string text)
    {
        // Throw on unpaired UTF-16 surrogates before entering the trusted ABI.
        byte[] input = Utf8.GetBytes(text);
        int status = Native.Count(_id, Mode, input, (nuint)input.Length, out var result);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new Estimate(result.Tokens, result.SampledBytes, (ulong)input.Length, Family, Mode);
    }

    public ulong Tokens(string text) => Estimate(text).Tokens;

    private static class Native
    {
        private const string Lib = "tocolo_light";

        [StructLayout(LayoutKind.Sequential)]
        public struct Result
        {
            public ulong Tokens;
            public ulong SampledBytes;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_abi_version", CallingConvention = CallingConvention.Cdecl)]
        public static extern uint Version();

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_resolve", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Resolve(byte[] name, nuint length);

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_family_name", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr FamilyName(int id);

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_estimate_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Count(int id, Mode mode, byte[] text, nuint length, out Result result);
    }
}

public enum V3Mode { Balanced = 0, Fast = 1, Full = 2, Tiny = 3, Selective = 4 }

public readonly record struct V3Estimate(
    ulong Tokens, ulong SampledBytes, ulong TotalBytes, string Family, V3Mode Mode)
{
    public string Method => "tocolo-light-v3";
    public string Quality => "estimate";
    public bool Sampled => SampledBytes < TotalBytes;
}

/// <summary>Unified all-26 v3 raw-text estimator (defaults to o200k and Selective).</summary>
public sealed class V3Estimator
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Family { get; }
    public V3Mode Mode { get; }

    public V3Estimator(string model = "o200k", V3Mode mode = V3Mode.Selective)
    {
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (NativeV3.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = NativeV3.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unknown Tocolo Light model or family", nameof(model));
        Family = Marshal.PtrToStringUTF8(NativeV3.FamilyName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light family");
        Mode = mode;
    }

    public V3Estimate Estimate(string text)
    {
        byte[] input = Utf8.GetBytes(text);
        int status = NativeV3.CountV3(_id, Mode, input, (nuint)input.Length, out var result);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new V3Estimate(result.Tokens, result.SampledBytes, (ulong)input.Length, Family, Mode);
    }

    public ulong Tokens(string text) => Estimate(text).Tokens;

    public bool Fits(string text, ulong maxTokens) => Tokens(text) <= maxTokens;

    public int PrefixWithinTokens(string text, ulong maxTokens)
    {
        byte[] input = Utf8.GetBytes(text);
        int status = NativeV3.PrefixV3(_id, input, (nuint)input.Length, maxTokens, out ulong cut);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return checked((int)cut);
    }

    public string Truncate(string text, ulong maxTokens)
    {
        byte[] input = Utf8.GetBytes(text);
        int status = NativeV3.PrefixV3(_id, input, (nuint)input.Length, maxTokens, out ulong cut);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return (int)cut >= input.Length ? text : Utf8.GetString(input, 0, (int)cut);
    }

    private static class NativeV3
    {
        private const string Lib = "tocolo_light";

        [StructLayout(LayoutKind.Sequential)]
        public struct Result
        {
            public ulong Tokens;
            public ulong SampledBytes;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_abi_version", CallingConvention = CallingConvention.Cdecl)]
        public static extern uint Version();

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_resolve", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Resolve(byte[] name, nuint length);

        [DllImport(Lib, EntryPoint = "tocolo_light_v1_family_name", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr FamilyName(int id);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_estimate_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int CountV3(int id, V3Mode mode, byte[] text, nuint length, out Result result);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_prefix_within_tokens_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int PrefixV3(int id, byte[] text, nuint length, ulong maxTokens, out ulong outBytes);
    }
}
