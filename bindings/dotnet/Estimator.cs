using System.Runtime.InteropServices;
using System.Text;

namespace Tocolo.Light;

public enum Mode { Balanced = 0, Fast = 1, Full = 2, Tiny = 3, Selective = 4 }

public readonly record struct Estimate(
    ulong Tokens, ulong SampledBytes, ulong TotalBytes, string Family, Mode Mode)
{
    public string Method => "tocolo-light-v3";
    public string Quality => "estimate";
    public bool Sampled => SampledBytes < TotalBytes;
}

/// <summary>Unified all-26 (+ universal) raw-text estimator (defaults to universal and Selective).</summary>
public sealed class Estimator
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Family { get; }
    public Mode Mode { get; }

    internal static ulong SaturatingAdd(ulong a, ulong b) => b > ulong.MaxValue - a ? ulong.MaxValue : a + b;
    internal static ulong SaturatingMul(ulong a, ulong b) => a == 0 || b == 0 ? 0 : (b > ulong.MaxValue / a ? ulong.MaxValue : a * b);

    private Estimator(int id, Mode mode)
    {
        _id = id;
        Family = Marshal.PtrToStringUTF8(Native.ProfileName(id))
            ?? throw new InvalidOperationException("Missing Tocolo Light profile");
        Mode = mode;
    }

    public Estimator(string model = "universal", Mode mode = Mode.Selective)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = Native.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unknown Tocolo Light model or family", nameof(model));
        Family = Marshal.PtrToStringUTF8(Native.ProfileName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light profile");
        Mode = mode;
    }

    public static Estimator ForModel(string model, Mode mode = Mode.Selective)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        int id = Native.ResolveLoose(name, (nuint)name.Length);
        if (id < 0) throw new ArgumentException("Invalid UTF-8 model name", nameof(model));
        return new Estimator(id, mode);
    }

    public Estimate Estimate(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        byte[] input = Utf8.GetBytes(text);
        int status = Native.Count(_id, Mode, input, (nuint)input.Length, out var result);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new Estimate(result.Tokens, result.SampledBytes, (ulong)input.Length, Family, Mode);
    }

    public ulong Tokens(string text) => Estimate(text).Tokens;

    public bool Fits(string text, ulong maxTokens) => Tokens(text) <= maxTokens;

    public int PrefixWithinTokens(string text, ulong maxTokens, SplitBoundary boundary = SplitBoundary.Char)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!Enum.IsDefined(boundary)) throw new ArgumentOutOfRangeException(nameof(boundary));
        byte[] input = Utf8.GetBytes(text);
        int status = boundary == SplitBoundary.Char
            ? Native.Prefix(_id, input, (nuint)input.Length, maxTokens, out ulong cut)
            : Native.PrefixAt(_id, input, (nuint)input.Length, maxTokens, (int)boundary, out cut);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return checked((int)cut);
    }

    public ulong[] TokensBatch(IEnumerable<string> texts)
    {
        ArgumentNullException.ThrowIfNull(texts);
        var outList = new List<ulong>();
        const int tileCap = 256;
        const int maxBytes = 1 << 20;
        var buf = new byte[8192];
        var offsets = new int[tileCap];
        var lens = new nuint[tileCap];
        var ptrs = new IntPtr[tileCap];
        var counts = new ulong[tileCap];
        int tileCount = 0;
        int bufPos = 0;

        void Flush()
        {
            if (tileCount == 0) return;
            GCHandle handle = GCHandle.Alloc(buf, GCHandleType.Pinned);
            try
            {
                IntPtr basePtr = handle.AddrOfPinnedObject();
                for (int i = 0; i < tileCount; i++)
                    ptrs[i] = lens[i] == 0 ? IntPtr.Zero : IntPtr.Add(basePtr, offsets[i]);
                int status = Native.CountBatch(_id, Mode, ptrs, lens, (nuint)tileCount, counts);
                if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
            }
            finally
            {
                handle.Free();
            }
            for (int i = 0; i < tileCount; i++) outList.Add(counts[i]);
            tileCount = 0;
            bufPos = 0;
        }

        foreach (var t in texts)
        {
            ArgumentNullException.ThrowIfNull(t);
            int byteCount = Utf8.GetByteCount(t);
            if (byteCount > maxBytes)
            {
                Flush();
                outList.Add(Tokens(t));
                continue;
            }
            if (tileCount == tileCap || (tileCount > 0 && bufPos + byteCount > maxBytes))
                Flush();
            if (bufPos + byteCount > buf.Length)
            {
                int nextCap = buf.Length;
                while (nextCap < bufPos + byteCount) nextCap *= 2;
                Array.Resize(ref buf, nextCap);
            }
            offsets[tileCount] = bufPos;
            lens[tileCount] = (nuint)byteCount;
            if (byteCount > 0)
            {
                Utf8.GetBytes(t, 0, t.Length, buf, bufPos);
                bufPos += byteCount;
            }
            tileCount++;
        }
        Flush();
        return outList.ToArray();
    }

    public static TokenRange TokensRange(string text, Mode mode = Mode.Selective)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] input = Utf8.GetBytes(text);
        int status = Native.TokensRange(mode, input, (nuint)input.Length, out var raw);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new TokenRange(raw.Low, raw.Median, raw.High);
    }

    public static TokenRange[] TokensRangeBatch(IEnumerable<string> texts, Mode mode = Mode.Selective)
    {
        ArgumentNullException.ThrowIfNull(texts);
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        var outList = new List<TokenRange>();
        const int tileCap = 256;
        const int maxBytes = 1 << 20;
        var buf = new byte[8192];
        var offsets = new int[tileCap];
        var lens = new nuint[tileCap];
        var ptrs = new IntPtr[tileCap];
        var rawOut = new Native.TokenRangeRaw[tileCap];
        int tileCount = 0;
        int bufPos = 0;

        void Flush()
        {
            if (tileCount == 0) return;
            GCHandle handle = GCHandle.Alloc(buf, GCHandleType.Pinned);
            try
            {
                IntPtr basePtr = handle.AddrOfPinnedObject();
                for (int i = 0; i < tileCount; i++)
                    ptrs[i] = lens[i] == 0 ? IntPtr.Zero : IntPtr.Add(basePtr, offsets[i]);
                int status = Native.TokensRangeBatch(mode, ptrs, lens, (nuint)tileCount, rawOut);
                if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
            }
            finally
            {
                handle.Free();
            }
            for (int i = 0; i < tileCount; i++)
                outList.Add(new TokenRange(rawOut[i].Low, rawOut[i].Median, rawOut[i].High));
            tileCount = 0;
            bufPos = 0;
        }

        foreach (var t in texts)
        {
            ArgumentNullException.ThrowIfNull(t);
            int byteCount = Utf8.GetByteCount(t);
            if (byteCount > maxBytes)
            {
                Flush();
                outList.Add(TokensRange(t, mode));
                continue;
            }
            if (tileCount == tileCap || (tileCount > 0 && bufPos + byteCount > maxBytes))
                Flush();
            if (bufPos + byteCount > buf.Length)
            {
                int nextCap = buf.Length;
                while (nextCap < bufPos + byteCount) nextCap *= 2;
                Array.Resize(ref buf, nextCap);
            }
            offsets[tileCount] = bufPos;
            lens[tileCount] = (nuint)byteCount;
            if (byteCount > 0)
            {
                Utf8.GetBytes(t, 0, t.Length, buf, bufPos);
                bufPos += byteCount;
            }
            tileCount++;
        }
        Flush();
        return outList.ToArray();
    }

    public string Truncate(string text, ulong maxTokens, SplitBoundary boundary = SplitBoundary.Char)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!Enum.IsDefined(boundary)) throw new ArgumentOutOfRangeException(nameof(boundary));
        byte[] input = Utf8.GetBytes(text);
        int status = Native.PrefixAt(_id, input, (nuint)input.Length, maxTokens, (int)boundary, out ulong cut);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        int cutLen = checked((int)cut);
        return cutLen >= input.Length ? text : Utf8.GetString(input, 0, cutLen);
    }

    public List<string> Chunks(
        string text, ulong maxTokens, SplitBoundary boundary = SplitBoundary.Char, ulong overlapTokens = 0)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!Enum.IsDefined(boundary)) throw new ArgumentOutOfRangeException(nameof(boundary));
        var outList = new List<string>();
        if (text.Length == 0) return outList;
        if (maxTokens == 0)
        {
            _ = Utf8.GetByteCount(text);
            return outList;
        }
        ulong effOverlap = overlapTokens < maxTokens ? overlapTokens : maxTokens - 1;
        byte[] full = Utf8.GetBytes(text);
        int total = full.Length;
        GCHandle handle = GCHandle.Alloc(full, GCHandleType.Pinned);
        try
        {
            IntPtr basePtr = handle.AddrOfPinnedObject();
            int pos = 0;
            while (pos < total)
            {
                int remLen = total - pos;
                IntPtr ptr = IntPtr.Add(basePtr, pos);
                int status = Native.PrefixAtPtr(_id, ptr, (nuint)remLen, maxTokens, (int)boundary, out ulong cut);
                if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
                int n = checked((int)cut);
                if (n == 0)
                {
                    byte lead = full[pos];
                    n = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                    if (n > remLen) n = remLen;
                }
                outList.Add(Utf8.GetString(full, pos, n));
                if (pos + n >= total) break;
                int step = n;
                if (effOverlap > 0)
                {
                    status = Native.OverlapStartPtr(_id, ptr, (nuint)n, effOverlap, (int)boundary, out ulong adv);
                    if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
                    step = checked((int)adv);
                    if (step == 0)
                    {
                        byte lead = full[pos];
                        step = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                    }
                    if (step > n) step = n;
                }
                pos += step;
            }
        }
        finally
        {
            handle.Free();
        }
        return outList;
    }

    public Stream Stream() => Light.Stream.FromId(_id, Family);
    public Stream Resume(string prefix, ulong knownTokens) => Light.Stream.ResumeId(_id, Family, prefix, knownTokens);
    public Fragment Prepare(string text) => Fragment.Prepare(_id, Family, text);

    public ChatOverhead ChatOverhead()
    {
        int status = Native.ChatOverhead(_id, out var oh);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new ChatOverhead(oh.PerMessage, oh.PerName, oh.ReplyPrimer);
    }

    // Bound the references and UTF-16 storage retained from lazy inputs.
    private sealed class FieldSum(Estimator estimator)
    {
        private const int MaxUnits = 1 << 19;
        private readonly List<string> _fields = new();
        private int _units;
        private ulong _total;

        public void Add(string? text)
        {
            if (string.IsNullOrEmpty(text)) return;
            if (text.Length > MaxUnits)
            {
                _total = SaturatingAdd(_total, estimator.Tokens(text));
                return;
            }
            if (text.Length > MaxUnits - _units) Flush();
            _fields.Add(text);
            _units += text.Length;
            if (_fields.Count == 256 || _units == MaxUnits) Flush();
        }

        public ulong Flush()
        {
            if (_fields.Count > 0)
            {
                foreach (ulong count in estimator.TokensBatch(_fields))
                    _total = SaturatingAdd(_total, count);
                _fields.Clear();
                _units = 0;
            }
            return _total;
        }
    }

    private ulong RoleTokens(string? role, Dictionary<string, ulong> cache)
    {
        if (string.IsNullOrEmpty(role)) return 0;
        if (role.Length > 32) return Tokens(role);
        if (cache.TryGetValue(role, out ulong known)) return known;
        ulong count = Tokens(role);
        if (cache.Count < 32) cache.Add(role, count);
        return count;
    }

    public ulong ChatTokens(IEnumerable<Message> messages)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var oh = ChatOverhead();
        var roleCache = new Dictionary<string, ulong>(4);
        var parts = new FieldSum(this);
        ulong total = 0;
        ulong count = 0;
        foreach (var msg in messages)
        {
            count++;
            ulong rt = RoleTokens(msg.Role, roleCache);
            total = SaturatingAdd(total, SaturatingAdd(oh.PerMessage, rt));
            parts.Add(msg.Content);
            if (msg.Name is not null)
            {
                total = SaturatingAdd(total, oh.PerName);
                parts.Add(msg.Name);
            }
        }
        if (count == 0) return 0;
        total = SaturatingAdd(total, oh.ReplyPrimer);
        return SaturatingAdd(total, parts.Flush());
    }

    public ToolOverhead ToolOverhead()
    {
        int status = Native.ToolOverhead(_id, out var oh);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new ToolOverhead(oh.Base, oh.PerTool);
    }

    public ulong ToolsTokens(IEnumerable<Tool> tools)
    {
        ArgumentNullException.ThrowIfNull(tools);
        var oh = ToolOverhead();
        var parts = new FieldSum(this);
        ulong count = 0;
        foreach (var tool in tools)
        {
            count++;
            parts.Add(tool.Name);
            parts.Add(tool.Description);
            parts.Add(tool.ParametersJson);
        }
        if (count == 0) return 0;
        ulong total = SaturatingAdd(oh.Base, SaturatingMul(count, oh.PerTool));
        return SaturatingAdd(total, parts.Flush());
    }

    public FitPlan FitMessages(IReadOnlyList<Message> messages, ulong maxTokens, int keepLeading = 1)
    {
        ArgumentNullException.ThrowIfNull(messages);
        if (keepLeading < 0) throw new ArgumentOutOfRangeException(nameof(keepLeading));
        int n = messages.Count;
        if (n == 0) return new FitPlan(0, 0, 0, 0, 0, 0);
        var oh = ChatOverhead();
        var roleCache = new Dictionary<string, ulong>(4);
        ulong MsgCost(Message msg)
        {
            ulong rt = RoleTokens(msg.Role, roleCache);
            ulong c = SaturatingAdd(SaturatingAdd(oh.PerMessage, rt), Tokens(msg.Content ?? ""));
            if (msg.Name is not null) c = SaturatingAdd(c, SaturatingAdd(oh.PerName, Tokens(msg.Name)));
            return c;
        }
        int pinned = Math.Min(keepLeading, n);
        ulong primer = oh.ReplyPrimer;
        ulong total = 0;
        int keptLeading = 0;
        for (int i = 0; i < pinned; i++)
        {
            ulong cost = MsgCost(messages[i]);
            ulong baseTok = keptLeading == 0 ? primer : total;
            if (baseTok > maxTokens || cost > maxTokens - baseTok) break;
            total = baseTok + cost;
            keptLeading++;
        }
        int dropEnd = n;
        if (keptLeading == pinned)
        {
            for (int idx = n - 1; idx >= pinned; idx--)
            {
                ulong cost = MsgCost(messages[idx]);
                ulong baseTok = total == 0 ? primer : total;
                if (baseTok > maxTokens || cost > maxTokens - baseTok) break;
                total = baseTok + cost;
                dropEnd = idx;
            }
        }
        int dropStart = keptLeading;
        int dropped = dropEnd - dropStart;
        return new FitPlan(keptLeading, dropStart, dropEnd, dropped, n - dropped, total);
    }

    internal static class Native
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

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_resolve", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Resolve(byte[] name, nuint length);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_resolve_loose", CallingConvention = CallingConvention.Cdecl)]
        public static extern int ResolveLoose(byte[] name, nuint length);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_profile_name", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr ProfileName(int id);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_estimate_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Count(int id, Mode mode, byte[] text, nuint length, out Result result);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_tokens_batch_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int CountBatch(int id, Mode mode, [In] IntPtr[] data, [In] nuint[] lens, nuint count, [Out] ulong[] outTokens);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_prefix_within_tokens_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Prefix(int id, byte[] text, nuint length, ulong maxTokens, out ulong outBytes);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_prefix_within_tokens_at_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int PrefixAt(int id, byte[] text, nuint length, ulong maxTokens, int boundary, out ulong outBytes);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_prefix_within_tokens_at_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int PrefixAtPtr(int id, IntPtr text, nuint length, ulong maxTokens, int boundary, out ulong outBytes);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_overlap_start_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int OverlapStartPtr(int id, IntPtr text, nuint length, ulong overlapTokens, int boundary, out ulong outBytes);

        [StructLayout(LayoutKind.Sequential)]
        public struct TokenRangeRaw
        {
            public ulong Low;
            public ulong Median;
            public ulong High;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_tokens_range_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int TokensRange(Mode mode, byte[] text, nuint length, out TokenRangeRaw outRange);

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_tokens_range_batch_valid_utf8", CallingConvention = CallingConvention.Cdecl)]
        public static extern int TokensRangeBatch(Mode mode, [In] IntPtr[] data, [In] nuint[] lens, nuint count, [Out] TokenRangeRaw[] outRanges);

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

        [StructLayout(LayoutKind.Sequential)]
        public struct ChatOverheadRaw
        {
            public uint PerMessage;
            public uint PerName;
            public uint ReplyPrimer;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_chat_overhead", CallingConvention = CallingConvention.Cdecl)]
        public static extern int ChatOverhead(int id, out ChatOverheadRaw outOverhead);

        [StructLayout(LayoutKind.Sequential)]
        public struct ToolOverheadRaw
        {
            public uint Base;
            public uint PerTool;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_v3_tool_overhead", CallingConvention = CallingConvention.Cdecl)]
        public static extern int ToolOverhead(int id, out ToolOverheadRaw outOverhead);
    }
}

public enum SplitBoundary { Char = 0, Word = 1, Line = 2, Paragraph = 3 }
public readonly record struct TokenRange(ulong Low, ulong Median, ulong High);
public readonly record struct ChatOverhead(uint PerMessage, uint PerName, uint ReplyPrimer);
public readonly record struct ToolOverhead(uint Base, uint PerTool);
public readonly record struct Tool(string Name, string Description = "", string ParametersJson = "");
public readonly record struct FitPlan(
    int KeptLeading, int DropStart, int DropEnd, int DroppedCount, int KeptCount, ulong TotalTokens);
public readonly record struct Message(string Role, string Content, string? Name = null);

public enum Detail { Auto = 0, Low = 1, Medium = 2, High = 3, Original = 4 }

public readonly record struct MediaCounts(ulong Image, ulong Audio, ulong Video, bool ClippedAudio)
{
    public ulong Total => Estimator.SaturatingAdd(Estimator.SaturatingAdd(Image, Audio), Video);
}

/// <summary>Metadata-only multimodal token estimator (requires specific model ID).</summary>
public sealed class MediaEstimator
{
    private const int MediaOverflow = -7;
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Profile { get; }

    public MediaEstimator(string model)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (Estimator.Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = Native.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unsupported media model", nameof(model));
        Profile = Marshal.PtrToStringUTF8(Native.ProfileName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light media profile");
    }

    private static MediaCounts Check(int status, in Native.CountsRaw raw)
    {
        if (status == MediaOverflow) throw new OverflowException("Media token count overflow");
        if (status != 0) throw new ArgumentException("Unsupported or invalid media request");
        return new MediaCounts(raw.Image, raw.Audio, raw.Video, raw.ClippedAudio != 0);
    }

    public MediaCounts Image(uint width, uint height, Detail detail = Detail.Auto)
    {
        if (!Enum.IsDefined(detail)) throw new ArgumentOutOfRangeException(nameof(detail));
        int status = Native.Image(_id, width, height, (int)detail, out var raw);
        return Check(status, in raw);
    }

    public MediaCounts Audio(ulong frames, uint rate)
    {
        int status = Native.Audio(_id, frames, rate, out var raw);
        return Check(status, in raw);
    }

    public MediaCounts Video(uint width, uint height, ulong millis, Detail detail = Detail.Auto, bool soundtrack = false)
    {
        if (!Enum.IsDefined(detail)) throw new ArgumentOutOfRangeException(nameof(detail));
        int status = Native.Video(_id, width, height, (int)detail, millis, (byte)(soundtrack ? 1 : 0), out var raw);
        return Check(status, in raw);
    }

    private static class Native
    {
        private const string Lib = "tocolo_light";

        [StructLayout(LayoutKind.Sequential)]
        public struct CountsRaw
        {
            public ulong Image;
            public ulong Audio;
            public ulong Video;
            public byte ClippedAudio;
            public byte R1, R2, R3, R4, R5, R6, R7;
        }

        [DllImport(Lib, EntryPoint = "tocolo_light_media_resolve", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Resolve(byte[] name, nuint length);

        [DllImport(Lib, EntryPoint = "tocolo_light_media_profile_name", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr ProfileName(int id);

        [DllImport(Lib, EntryPoint = "tocolo_light_media_image", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Image(int id, uint width, uint height, int detail, out CountsRaw outCounts);

        [DllImport(Lib, EntryPoint = "tocolo_light_media_audio", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Audio(int id, ulong frames, uint rate, out CountsRaw outCounts);

        [DllImport(Lib, EntryPoint = "tocolo_light_media_video", CallingConvention = CallingConvention.Cdecl)]
        public static extern int Video(int id, uint width, uint height, int detail, ulong millis, byte soundtrack, out CountsRaw outCounts);
    }
}

/// <summary>Append-only streaming counter (40-byte state, matches Mode.Full bit-for-bit).</summary>
public sealed class Stream
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly byte[] _state;
    public string Family { get; }

    private Stream(byte[] state, string family)
    {
        _state = state;
        Family = family;
    }

    internal static Stream FromId(int id, string family)
    {
        byte[] state = new byte[40];
        int status = Estimator.Native.StreamInit(id, state);
        if (status != 0) throw new ArgumentException("Unknown Tocolo Light model or family");
        return new Stream(state, family);
    }

    internal static Stream ResumeId(int id, string family, string prefix, ulong knownTokens)
    {
        ArgumentNullException.ThrowIfNull(prefix);
        byte[] input = Utf8.GetBytes(prefix);
        byte[] state = new byte[40];
        int status = Estimator.Native.StreamResume(id, input, (nuint)input.Length, knownTokens, state);
        if (status != 0) throw new ArgumentException("Invalid prefix token count");
        return new Stream(state, family);
    }

    public static Stream Resume(string prefix, ulong knownTokens, string model = "universal")
    {
        ArgumentNullException.ThrowIfNull(prefix);
        ArgumentNullException.ThrowIfNull(model);
        return new Estimator(model, Mode.Full).Resume(prefix, knownTokens);
    }

    public Stream(string model = "universal")
    {
        ArgumentNullException.ThrowIfNull(model);
        var est = new Estimator(model, Mode.Full);
        var s = est.Stream();
        _state = s._state;
        Family = s.Family;
    }

    // The state array is private and never returned. Hold its lock for the
    // entire native operation, including reads and snapshots.
    public Stream Copy()
    {
        lock (_state) return new((byte[])_state.Clone(), Family);
    }

    public ulong Push(string chunk)
    {
        ArgumentNullException.ThrowIfNull(chunk);
        byte[] input = Utf8.GetBytes(chunk);
        int status;
        ulong tokens;
        lock (_state) status = Estimator.Native.StreamPush(_state, input, (nuint)input.Length, out tokens);
        if (status == -4) throw new OverflowException("Stream length overflow");
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }

    public ulong Tokens()
    {
        int status;
        ulong tokens;
        lock (_state) status = Estimator.Native.StreamTokens(_state, out tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }
}

/// <summary>Immutable O(1) associative fragment monoid (64-byte state).</summary>
public sealed class Fragment
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly byte[] _state;
    private readonly int _id;
    public string Family { get; }

    private Fragment(byte[] state, int id, string family)
    {
        _state = state;
        _id = id;
        Family = family;
    }

    internal static Fragment Prepare(int id, string family, string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        byte[] input = Utf8.GetBytes(text);
        byte[] state = new byte[64];
        int status = Estimator.Native.FragmentPrepare(id, input, (nuint)input.Length, state);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new Fragment(state, id, family);
    }

    public Fragment(string text, string model = "universal")
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(model);
        var est = new Estimator(model, Mode.Full);
        var f = est.Prepare(text);
        _state = f._state;
        _id = f._id;
        Family = f.Family;
    }

    public Fragment Join(Fragment other)
    {
        ArgumentNullException.ThrowIfNull(other);
        byte[] outState = new byte[64];
        int status = Estimator.Native.FragmentJoin(_state, other._state, outState);
        if (status == -1) throw new ArgumentException("Cannot join fragments from different families");
        if (status == -4) throw new OverflowException("Fragment length overflow");
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new Fragment(outState, _id, Family);
    }

    public ulong Splice(string insert, Fragment suffix)
    {
        ArgumentNullException.ThrowIfNull(insert);
        ArgumentNullException.ThrowIfNull(suffix);
        if (_id != suffix._id) throw new ArgumentException("Cannot join fragments from different families");
        return Join(Prepare(_id, Family, insert)).Join(suffix).Tokens();
    }

    public ulong Tokens()
    {
        int status = Estimator.Native.FragmentTokens(_state, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }

    public ulong AveragedTokens()
    {
        int status = Estimator.Native.FragmentAveragedTokens(_state, out ulong tokens);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return tokens;
    }
}

public enum V1Mode { Balanced = 0, Fast = 1, Full = 2, Tiny = 3 }

public readonly record struct V1Estimate(
    ulong Tokens, ulong SampledBytes, ulong TotalBytes, string Family, V1Mode Mode)
{
    public string Method => "tocolo-light-v1";
    public string Quality => "estimate";
    public bool Sampled => SampledBytes < TotalBytes;
}

/// <summary>Legacy first-generation (tocolo-light-v1) estimator.</summary>
public sealed class V1Estimator
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly int _id;
    public string Family { get; }
    public V1Mode Mode { get; }

    public V1Estimator(string model = "o200k", V1Mode mode = V1Mode.Balanced)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode));
        if (Native.Version() != 1) throw new InvalidOperationException("Incompatible Tocolo Light ABI");
        byte[] name = Utf8.GetBytes(model);
        _id = Native.Resolve(name, (nuint)name.Length);
        if (_id < 0) throw new ArgumentException("Unknown Tocolo Light model or family", nameof(model));
        Family = Marshal.PtrToStringUTF8(Native.FamilyName(_id))
            ?? throw new InvalidOperationException("Missing Tocolo Light family");
        Mode = mode;
    }

    public V1Estimate Estimate(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        byte[] input = Utf8.GetBytes(text);
        int status = Native.Count(_id, Mode, input, (nuint)input.Length, out var result);
        if (status != 0) throw new InvalidOperationException($"Tocolo Light returned {status}");
        return new V1Estimate(result.Tokens, result.SampledBytes, (ulong)input.Length, Family, Mode);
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
        public static extern int Count(int id, V1Mode mode, byte[] text, nuint length, out Result result);
    }
}
