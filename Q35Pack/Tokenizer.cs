using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Q35Pack;

/// <summary>Everything the .asmbin tokenizer sections need, built from tokenizer.json.</summary>
public sealed class TokenizerData
{
    public const int HashBits = 19;
    public const int HashCap = 1 << HashBits;
    public const ulong EmptyKey = ulong.MaxValue;
    public const ulong HashMult = 0x9E3779B97F4A7C15UL;

    public int VocabSize;
    public uint[] ByteToId = new uint[256];
    public byte[] VocabEntries = Array.Empty<byte>();   // 8 bytes each: u32 offset, u16 len, u16 flags
    public byte[] VocabStrings = Array.Empty<byte>();
    public ulong[] SlotKey = new ulong[HashCap];
    public uint[] SlotRank = new uint[HashCap];
    public uint[] SlotMerged = new uint[HashCap];
    public int MergeCount;
    public string? PreTokenizerPattern;
    public readonly List<(int Id, string Content, bool Special)> Added = new();
    public readonly Dictionary<string, int> AddedIds = new();

    public static Dictionary<char, int> ByteDecoder()
    {
        var bs = new List<int>();
        for (int i = 33; i <= 126; i++) bs.Add(i);
        for (int i = 161; i <= 172; i++) bs.Add(i);
        for (int i = 174; i <= 255; i++) bs.Add(i);
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n); n++; }
        }
        var map = new Dictionary<char, int>();
        for (int i = 0; i < bs.Count; i++) map[(char)cs[i]] = bs[i];
        return map;
    }

    public static TokenizerData Load(string path, int vocabSize)
    {
        var td = new TokenizerData { VocabSize = vocabSize };
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        var model = root.GetProperty("model");

        var vocab = new Dictionary<string, int>(vocabSize);
        foreach (var p in model.GetProperty("vocab").EnumerateObject()) vocab[p.Name] = p.Value.GetInt32();

        if (root.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
        {
            foreach (var t in added.EnumerateArray())
            {
                int id = t.GetProperty("id").GetInt32();
                string content = t.GetProperty("content").GetString()!;
                bool special = t.TryGetProperty("special", out var sp) && sp.ValueKind == JsonValueKind.True;
                td.Added.Add((id, content, special));
                td.AddedIds[content] = id;
            }
        }

        td.PreTokenizerPattern = FindSplitPattern(root);

        var idToStr = new string?[vocabSize];
        foreach (var kv in vocab)
        {
            if (kv.Value < 0 || kv.Value >= vocabSize) throw new InvalidDataException("token id out of range: " + kv.Value);
            idToStr[kv.Value] = kv.Key;
        }
        var addedById = new Dictionary<int, (string Content, bool Special)>();
        foreach (var a in td.Added)
        {
            if (a.Id >= vocabSize) throw new InvalidDataException("added token id out of range: " + a.Id);
            addedById[a.Id] = (a.Content, a.Special);
        }

        var u2b = ByteDecoder();
        var entries = new MemoryStream(vocabSize * 8);
        var strings = new MemoryStream(8 << 20);
        var haveByte = new bool[256];
        var scratch = new List<byte>();
        var e = new byte[8];
        for (int tid = 0; tid < vocabSize; tid++)
        {
            byte[] raw;
            ushort flags = 0;
            if (addedById.TryGetValue(tid, out var ad))
            {
                raw = Encoding.UTF8.GetBytes(ad.Content);       // added tokens are plain UTF-8, not byte-level
                if (ad.Special) flags |= 1;
            }
            else
            {
                string s = idToStr[tid] ?? "";
                scratch.Clear();
                foreach (char ch in s)
                    if (u2b.TryGetValue(ch, out int b)) scratch.Add((byte)b);
                raw = scratch.ToArray();
                if (raw.Length == 1 && idToStr[tid] != null)
                {
                    td.ByteToId[raw[0]] = (uint)tid;
                    haveByte[raw[0]] = true;
                }
            }
            if (raw.Length > ushort.MaxValue) throw new InvalidDataException("token too long: " + tid);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(e.AsSpan(0, 4), (uint)strings.Length);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(e.AsSpan(4, 2), (ushort)raw.Length);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(e.AsSpan(6, 2), flags);
            entries.Write(e, 0, 8);
            strings.Write(raw, 0, raw.Length);
        }
        for (int b = 0; b < 256; b++)
            if (!haveByte[b]) throw new InvalidDataException("no single-byte token for byte " + b);
        td.VocabEntries = entries.ToArray();
        td.VocabStrings = strings.ToArray();

        Array.Fill(td.SlotKey, EmptyKey);
        int rank = 0;
        foreach (var m in model.GetProperty("merges").EnumerateArray())
        {
            string a, b;
            if (m.ValueKind == JsonValueKind.String)
            {
                string s = m.GetString()!;
                int sp = s.IndexOf(' ');
                a = s.Substring(0, sp); b = s.Substring(sp + 1);
            }
            else { a = m[0].GetString()!; b = m[1].GetString()!; }
            if (!vocab.TryGetValue(a, out int ia) || !vocab.TryGetValue(b, out int ib) || !vocab.TryGetValue(a + b, out int im))
                throw new InvalidDataException("merge " + rank + " references a token missing from vocab");
            ulong key = (uint)ia | ((ulong)(uint)ib << 32);
            int slot = (int)(unchecked(key * HashMult) >> (64 - HashBits));
            while (td.SlotKey[slot] != EmptyKey) slot = (slot + 1) & (HashCap - 1);
            td.SlotKey[slot] = key; td.SlotRank[slot] = (uint)rank; td.SlotMerged[slot] = (uint)im;
            rank++;
        }
        td.MergeCount = rank;
        if (rank >= HashCap) throw new InvalidDataException("too many merges for hash table");
        return td;
    }

    private static string? FindSplitPattern(JsonElement root)
    {
        if (!root.TryGetProperty("pre_tokenizer", out var pt) || pt.ValueKind != JsonValueKind.Object) return null;
        return FindIn(pt);
    }
    private static string? FindIn(JsonElement e)
    {
        if (e.ValueKind != JsonValueKind.Object) return null;
        if (e.TryGetProperty("type", out var ty) && ty.GetString() == "Split" &&
            e.TryGetProperty("pattern", out var pat) && pat.TryGetProperty("Regex", out var rx))
            return rx.GetString();
        if (e.TryGetProperty("pretokenizers", out var arr) && arr.ValueKind == JsonValueKind.Array)
            foreach (var c in arr.EnumerateArray()) { var r = FindIn(c); if (r != null) return r; }
        return null;
    }

    public byte[] ByteMapBytes()
    {
        var b = new byte[256 * 4];
        for (int i = 0; i < 256; i++) System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(i * 4), ByteToId[i]);
        return b;
    }
    public byte[] HashBytes()
    {
        var b = new byte[HashCap * 16];
        for (int i = 0; i < HashCap; i++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(i * 16, 8), SlotKey[i]);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(i * 16 + 8, 4), SlotRank[i]);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(i * 16 + 12, 4), SlotMerged[i]);
        }
        return b;
    }

    public ReadOnlySpan<byte> TokenBytes(int id)
    {
        int o = (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(VocabEntries.AsSpan(id * 8, 4));
        int n = System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(VocabEntries.AsSpan(id * 8 + 4, 2));
        return new ReadOnlySpan<byte>(VocabStrings, o, n);
    }

    public string TokenText(int id)
    {
        int o = (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(VocabEntries.AsSpan(id * 8, 4));
        int n = System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(VocabEntries.AsSpan(id * 8 + 4, 2));
        return Encoding.UTF8.GetString(VocabStrings, o, n);
    }
}

/// <summary>Reference encoder: exact regex pre-tokenizer + the same greedy BPE the assembly uses. Produces golden vectors.</summary>
public sealed class BpeReference
{
    private readonly TokenizerData _td;
    private readonly Regex? _pre;
    private readonly Regex? _special;

    public BpeReference(TokenizerData td)
    {
        _td = td;
        if (td.PreTokenizerPattern != null) _pre = new Regex(td.PreTokenizerPattern, RegexOptions.CultureInvariant);
        if (td.Added.Count > 0)
        {
            var alts = td.Added.OrderByDescending(a => a.Content.Length).Select(a => Regex.Escape(a.Content));
            _special = new Regex("(" + string.Join("|", alts) + ")", RegexOptions.CultureInvariant);
        }
    }

    public bool HasPreTokenizer => _pre != null;

    public List<int> Encode(string text)
    {
        var ids = new List<int>();
        if (_special == null) { EncodePlain(text, ids); return ids; }
        int last = 0;
        foreach (Match m in _special.Matches(text))
        {
            if (m.Index > last) EncodePlain(text.Substring(last, m.Index - last), ids);
            ids.Add(_td.AddedIds[m.Value]);
            last = m.Index + m.Length;
        }
        if (last < text.Length) EncodePlain(text.Substring(last), ids);
        return ids;
    }

    private void EncodePlain(string text, List<int> ids)
    {
        if (text.Length == 0) return;
        if (_pre == null) { ids.AddRange(EncodeBytes(Encoding.UTF8.GetBytes(text))); return; }
        foreach (Match m in _pre.Matches(text))
            if (m.Length > 0) ids.AddRange(EncodeBytes(Encoding.UTF8.GetBytes(m.Value)));
    }

    private int Lookup(ulong key, out uint rank, out uint merged)
    {
        int slot = (int)(unchecked(key * TokenizerData.HashMult) >> (64 - TokenizerData.HashBits));
        while (true)
        {
            ulong k = _td.SlotKey[slot];
            if (k == key) { rank = _td.SlotRank[slot]; merged = _td.SlotMerged[slot]; return slot; }
            if (k == TokenizerData.EmptyKey) { rank = 0; merged = 0; return -1; }
            slot = (slot + 1) & (TokenizerData.HashCap - 1);
        }
    }

    /// <summary>Mirrors bpe_encode in bpe.asm: repeatedly merge all non-overlapping occurrences of the lowest-rank pair.</summary>
    public List<int> EncodeBytes(byte[] utf8)
    {
        var t = new List<uint>(utf8.Length);
        foreach (byte b in utf8) t.Add(_td.ByteToId[b]);
        while (t.Count >= 2)
        {
            uint bestRank = uint.MaxValue, bestMerged = 0; ulong bestKey = 0;
            for (int i = 0; i + 1 < t.Count; i++)
            {
                ulong key = t[i] | ((ulong)t[i + 1] << 32);
                if (Lookup(key, out uint r, out uint mg) >= 0 && r < bestRank) { bestRank = r; bestMerged = mg; bestKey = key; }
            }
            if (bestRank == uint.MaxValue) break;
            var o = new List<uint>(t.Count);
            int j = 0;
            while (j < t.Count)
            {
                if (j + 1 < t.Count && (t[j] | ((ulong)t[j + 1] << 32)) == bestKey) { o.Add(bestMerged); j += 2; }
                else { o.Add(t[j]); j++; }
            }
            t = o;
        }
        var res = new List<int>(t.Count);
        foreach (uint x in t) res.Add((int)x);
        return res;
    }

    public List<int> BuildChat(string user, bool thinking)
    {
        int Id(string s) => _td.AddedIds.TryGetValue(s, out int v) ? v : throw new InvalidDataException("missing special token " + s);
        var ids = new List<int>();
        ids.Add(Id("<|im_start|>")); ids.AddRange(Encode("user\n")); ids.AddRange(Encode(user));
        ids.Add(Id("<|im_end|>")); ids.AddRange(Encode("\n"));
        ids.Add(Id("<|im_start|>")); ids.AddRange(Encode("assistant\n"));
        ids.Add(Id("<think>"));
        if (thinking) ids.AddRange(Encode("\n"));
        else { ids.AddRange(Encode("\n\n")); ids.Add(Id("</think>")); ids.AddRange(Encode("\n\n")); }
        return ids;
    }
}
