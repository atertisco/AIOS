using System.IO.MemoryMappedFiles;

namespace Q35Pack;

/// <summary>Structural checks of an .asmbin, plus optional numeric checks against the source checkpoint.</summary>
public static class Verifier
{
    private static int _fail;
    private static void Check(bool ok, string what)
    {
        Console.WriteLine((ok ? "PASS  " : "FAIL  ") + what);
        if (!ok) _fail++;
    }

    public static int Run(Options o)
    {
        if (o.Positional.Count < 1) throw new ArgumentException("usage: verify <file.asmbin> [--model model.safetensors]");
        string path = o.Positional[0];
        _fail = 0;
        long len = new FileInfo(path).Length;
        using var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var v = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

        Check(v.ReadUInt32(AsmBin.H_Magic) == AsmBin.Magic, "magic Q35A");
        Check(v.ReadUInt32(AsmBin.H_Version) == AsmBin.Version, "version 1");
        Check((long)v.ReadUInt64(AsmBin.H_TotalSize) == len, "total_file_size == actual size (" + len + ")");
        Check(v.ReadUInt32(AsmBin.H_Vocab) == AsmBin.Vocab && v.ReadUInt32(AsmBin.H_Hidden) == AsmBin.Hidden &&
              v.ReadUInt32(AsmBin.H_Interm) == AsmBin.Intermediate && v.ReadUInt32(AsmBin.H_Layers) == AsmBin.NumLayers, "model dimensions");
        Check(v.ReadUInt32(AsmBin.H_FullMask) == AsmBin.FullAttnMask, "full-attention mask 0x00888888");
        Check(v.ReadUInt32(AsmBin.H_Eos) == AsmBin.EosImEnd, "eos_token_id = 248046");

        long offByteMap = (long)v.ReadUInt64(AsmBin.H_OffByteMap), offEntries = (long)v.ReadUInt64(AsmBin.H_OffVocabEntries),
             offStrings = (long)v.ReadUInt64(AsmBin.H_OffVocabStrings), offHash = (long)v.ReadUInt64(AsmBin.H_OffBpeHash),
             offDescs = (long)v.ReadUInt64(AsmBin.H_OffLayerDescs), offEmbed = (long)v.ReadUInt64(AsmBin.H_OffEmbed),
             offFinal = (long)v.ReadUInt64(AsmBin.H_OffFinalNorm);
        foreach (var (n, off) in new[] { ("byte_map", offByteMap), ("vocab_entries", offEntries), ("vocab_strings", offStrings),
                 ("bpe_hash", offHash), ("layer_descs", offDescs), ("embed", offEmbed), ("final_norm", offFinal) })
            Check(off >= AsmBin.HeaderBytes && off < len && off % 64 == 0, "section " + n + " in range and 64-byte aligned");

        // layer descriptors: every used slot non-zero, aligned, in range
        bool descOk = true;
        for (int i = 0; i < AsmBin.NumLayers; i++)
        {
            int used = AsmBin.IsFullAttention(i) ? 11 : 12;
            for (int s = 0; s < 16; s++)
            {
                long val = (long)v.ReadUInt64(offDescs + i * AsmBin.LayerDescBytes + s * 8);
                bool shouldUse = s < used;
                if (shouldUse && (val < AsmBin.HeaderBytes || val >= len || val % 64 != 0)) descOk = false;
                if (!shouldUse && val != 0) descOk = false;
            }
        }
        Check(descOk, "24 layer descriptors: used slots valid, unused slots zero");

        // vocab entries stay inside the string pool; hash table sanity
        long poolMax = offHash - offStrings;
        bool vocabOk = true;
        for (int id = 0; id < AsmBin.Vocab && vocabOk; id += 1)
        {
            long eo = offEntries + (long)id * 8;
            long so = v.ReadUInt32(eo), sl = v.ReadUInt16(eo + 4);
            if (so + sl > poolMax) vocabOk = false;
        }
        Check(vocabOk, "all vocab entries inside the string pool");
        int bits = (int)v.ReadUInt32(AsmBin.H_BpeHashBits);
        long cap = 1L << bits, occupied = 0; bool slotsOk = true;
        for (long s = 0; s < cap; s++)
        {
            ulong key = v.ReadUInt64(offHash + s * 16);
            if (key == ulong.MaxValue) continue;
            occupied++;
            uint merged = v.ReadUInt32(offHash + s * 16 + 12);
            if (merged >= AsmBin.Vocab) slotsOk = false;
        }
        Check(slotsOk && occupied > 0 && occupied < cap / 2 + cap / 8, "BPE hash: " + occupied + " merges, load " + (100.0 * occupied / cap).ToString("F1") + "%");

        string? model = o.Get("model");
        if (model != null) CompareWithModel(v, model, offDescs, offEmbed, offFinal, !o.Flag("no-fold"));
        else Console.WriteLine("(skipping numeric checks; pass --model to compare against the checkpoint)");

        Console.WriteLine(_fail == 0 ? "ALL CHECKS PASSED" : _fail + " CHECK(S) FAILED");
        return _fail == 0 ? 0 : 1;
    }

    private static float[] DequantRow(MemoryMappedViewAccessor v, long baseOff, long row, int cols)
    {
        int blocks = cols / 32;
        var r = new float[cols];
        long rb = baseOff + row * blocks * Q8.BlockBytes;
        for (int b = 0; b < blocks; b++)
        {
            long bo = rb + (long)b * Q8.BlockBytes;
            float d = (float)BitConverter.UInt16BitsToHalf(v.ReadUInt16(bo));
            for (int i = 0; i < 32; i++) r[b * 32 + i] = d * v.ReadSByte(bo + 2 + i);
        }
        return r;
    }

    private static void CheckRow(MemoryMappedViewAccessor v, SafeTensors st, string name, long baseOff, long fusedRow, long srcRow, int cols, string label)
    {
        var info = st.Info(name);
        var src = new float[cols];
        st.ReadRange(info, srcRow * cols, cols, src);
        var got = DequantRow(v, baseOff, fusedRow, cols);
        double worst = 0; bool ok = true;
        for (int b = 0; b < cols / 32; b++)
        {
            float amax = 0; for (int i = 0; i < 32; i++) amax = MathF.Max(amax, MathF.Abs(src[b * 32 + i]));
            double tol = 0.51 * amax / 127.0 + 1e-3 * amax + 1e-7;
            for (int i = 0; i < 32; i++)
            {
                double e = Math.Abs(got[b * 32 + i] - src[b * 32 + i]);
                if (e > tol) ok = false;
                worst = Math.Max(worst, e);
            }
        }
        Check(ok, label + " (max abs error " + worst.ToString("E2") + ")");
    }

    private static void CompareWithModel(MemoryMappedViewAccessor v, string model, long offDescs, long offEmbed, long offFinal, bool fold)
    {
        using var st = new SafeTensors(model);
        const string embed = "model.language_model.embed_tokens.weight";
        foreach (int row in new[] { 0, 1, 12345, AsmBin.Vocab - 1 })
            CheckRow(v, st, embed, offEmbed, row, row, AsmBin.Hidden, "embed row " + row + " matches checkpoint");

        long Slot(int layer, int off) => (long)v.ReadUInt64(offDescs + layer * AsmBin.LayerDescBytes + off);
        float Norm(long off, int i) => v.ReadSingle(off + i * 4L);

        // fused DeltaNet projections: row 0 of each part, and the first row after each boundary
        long qkvz = Slot(0, AsmBin.L_DnQkvz), ba = Slot(0, AsmBin.L_DnBa);
        string a0 = AsmBin.P(0) + ".linear_attn";
        CheckRow(v, st, a0 + ".in_proj_qkv.weight", qkvz, 0, 0, AsmBin.Hidden, "layer0 fused qkvz row 0 == in_proj_qkv row 0");
        CheckRow(v, st, a0 + ".in_proj_qkv.weight", qkvz, 6143, 6143, AsmBin.Hidden, "layer0 fused qkvz row 6143 == in_proj_qkv last row");
        CheckRow(v, st, a0 + ".in_proj_z.weight", qkvz, 6144, 0, AsmBin.Hidden, "layer0 fused qkvz row 6144 == in_proj_z row 0");
        CheckRow(v, st, a0 + ".in_proj_b.weight", ba, 0, 0, AsmBin.Hidden, "layer0 fused ba row 0 == in_proj_b row 0");
        CheckRow(v, st, a0 + ".in_proj_a.weight", ba, 16, 0, AsmBin.Hidden, "layer0 fused ba row 16 == in_proj_a row 0");

        // conv1d transpose
        var conv = st.ReadAll(a0 + ".conv1d.weight");
        long convOff = Slot(0, AsmBin.L_DnConv);
        bool convOk = true;
        foreach (int ch in new[] { 0, 1, 777, 6143 })
            for (int tap = 0; tap < 4; tap++)
                if (v.ReadSingle(convOff + ((long)tap * 6144 + ch) * 4) != conv[ch * 4 + tap]) convOk = false;
        Check(convOk, "layer0 conv1d stored tap-major [4][6144]");

        // norm folding
        var inNorm = st.ReadAll(AsmBin.P(0) + ".input_layernorm.weight");
        float add = fold ? 1f : 0f;
        Check(Norm(Slot(0, AsmBin.L_InputNorm), 5) == inNorm[5] + add && Norm(Slot(0, AsmBin.L_InputNorm), 1023) == inNorm[1023] + add,
              "layer0 input_layernorm " + (fold ? "folded (+1)" : "raw"));
        var gn = st.ReadAll(a0 + ".norm.weight");
        Check(Norm(Slot(0, AsmBin.L_DnNorm), 7) == gn[7], "layer0 DeltaNet gated norm NOT folded");
        var qn = st.ReadAll(AsmBin.P(3) + ".self_attn.q_norm.weight");
        Check(Norm(Slot(3, AsmBin.L_GqaQNorm), 9) == qn[9] + add, "layer3 q_norm " + (fold ? "folded (+1)" : "raw"));
        var fn = st.ReadAll("model.language_model.norm.weight");
        Check(Norm(offFinal, 100) == fn[100] + add, "final norm " + (fold ? "folded (+1)" : "raw"));
    }
}
