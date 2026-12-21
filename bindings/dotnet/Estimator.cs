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

/// <summary>Unified all-26 (+ universal) v3 raw-text estimator (defaults to universal and Selective).</summary>
public sealed class V3Estimator
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Family { get; }
    public V3Mode Mode { get; }

    private V3Estimator(int id, V3Mode mode)
    {
        _id = id;
        Family = Marshal.PtrToStringUTF8(NativeV3.ProfileName(id))
            ?? throw new InvalidOperationException("Missing Tocolo Light profile");
        Mode = mode;
    }

    public V3Estimator(string model = "universal", V3Mode mode = V3Mode.Selective)
    {
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (NativeV3.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = NativeV3.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unknown Tocolo Light model or family", nameof(model));
        Family = Marshal.PtrToStringUTF8(NativeV3.ProfileName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light profile");
        Mode = mode;
    }

    public static V3Estimator ForModel(string model, V3Mode mode = V3Mode.Selective)
    {
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (NativeV3.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        int id = NativeV3.ResolveLoose(name, (nuint)name.Length);
        if (id < 0) throw new ArgumentException("Invalid UTF-8 model name", nameof(model));
        return new V3Estimator(id, mode);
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

    public V3Stream Stream() => V3Stream.FromId(_id, Family);
    public V3Stream Resume(string prefix, ulong knownTokens) => V3Stream.ResumeId(_id, Family, prefix, knownTokens);
    public V3Fragment Prepare(string text) => V3Fragment.Prepare(_id, Family, text);

    internal static class NativeV3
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

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_stream_init", CallingConvention = CallingConvention.Cdecl)]
        public static extern int StreamInit(int id, byte[] state);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_stream_resume_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int StreamResume(int id, byte[] prefix, nuint length, ulong knownTokens, byte[] outState);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_stream_push_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int StreamPush(byte[] state, byte[] text, nuint length, out ulong outTokens);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_stream_tokens", CallingConvention = CallingConvention.Cdecl)]
        public static extern int StreamTokens(byte[] state, out ulong outTokens);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_fragment_prepare_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int FragmentPrepare(int id, byte[] text, nuint length, byte[] outState);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_fragment_join", CallingConvention = CallingConvention.Cdecl)]
        public static extern int FragmentJoin(byte[] left, byte[] right, byte[] outState);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_fragment_tokens", CallingConvention = CallingConvention.Cdecl)]
        public static extern int FragmentTokens(byte[] state, out ulong outTokens);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_fragment_averaged_tokens", CallingConvention = CallingConvention.Cdecl)]
        public static extern int FragmentAveragedTokens(byte[] state, out ulong outTokens);
    }
}

/// <summary>Append-only streaming v3 counter (40-byte state, matches V3Mode.Full bit-for-bit).</summary>
public sealed class V3Stream
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly byte[] _state;
    public string Family { get; }

    private V3Stream(byte[] state, string family)
    {
        _state = state;
        Family = family;
    }

    internal static V3Stream FromId(int id, string family)
    {
        byte[] state = new byte[40];
        int status = V3Estimator.NativeV3.StreamInit(id, state);
        if (status != 0) throw new ArgumentException("Unknown Tocolo Light model or family");
        return new V3Stream(state, family);
    }

    internal static V3Stream ResumeId(int id, string family, string prefix, ulong knownTokens)
    {
        byte[] input = Utf8.GetBytes(prefix);
        byte[] state = new byte[40];
        int status = V3Estimator.NativeV3.StreamResume(id, input, (nuint)input.Length, knownTokens, state);
        if (status != 0) throw new ArgumentException("Invalid prefix token count");
        return new V3Stream(state, family);
    }

    public static V3Stream Resume(string prefix, ulong knownTokens, string model = "universal") =>
        new V3Estimator(model, V3Mode.Full).Resume(prefix, knownTokens);

    public V3Stream(string model = "universal")
    {
        var est = new V3Estimator(model, V3Mode.Full);
        var s = est.Stream();
        _state = s._state;
        Family = s.Family;
    }

    public V3Stream Copy() => new((byte[])_state.Clone(), Family);

    public ulong Push(string chunk)
    {
        byte[] input = Utf8.GetBytes(chunk);
        int status = V3Estimator.NativeV3.StreamPush(_state, input, (nuint)input.Length, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }

    public ulong Tokens()
    {
        int status = V3Estimator.NativeV3.StreamTokens(_state, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }
}

/// <summary>Immutable O(1) associative v3 fragment monoid (64-byte state).</summary>
public sealed class V3Fragment
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly byte[] _state;
    private readonly int _id;
    public string Family { get; }

    private V3Fragment(byte[] state, int id, string family)
    {
        _state = state;
        _id = id;
        Family = family;
    }

    internal static V3Fragment Prepare(int id, string family, string text)
    {
        byte[] input = Utf8.GetBytes(text);
        byte[] state = new byte[64];
        int status = V3Estimator.NativeV3.FragmentPrepare(id, input, (nuint)input.Length, state);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new V3Fragment(state, id, family);
    }

    public V3Fragment(string text, string model = "universal")
    {
        var est = new V3Estimator(model, V3Mode.Full);
        var f = est.Prepare(text);
        _state = f._state;
        _id = f._id;
        Family = f.Family;
    }

    public V3Fragment Join(V3Fragment other)
    {
        ArgumentNullException.ThrowIfNull(other);
        byte[] outState = new byte[64];
        int status = V3Estimator.NativeV3.FragmentJoin(_state, other._state, outState);
        if (status == -1) throw new ArgumentException("Cannot join fragments from different families");
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new V3Fragment(outState, _id, Family);
    }

    public ulong Splice(string insert, V3Fragment suffix) =>
        Join(Prepare(_id, Family, insert)).Join(suffix).Tokens();

    public ulong Tokens()
    {
        int status = V3Estimator.NativeV3.FragmentTokens(_state, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }

    public ulong AveragedTokens()
    {
        int status = V3Estimator.NativeV3.FragmentAveragedTokens(_state, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }
}
