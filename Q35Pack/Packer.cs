using System.Buffers.Binary;

namespace Q35Pack;

public static class Packer
{
    private sealed record Part(string Name, long Rows, long Cols);

    public static int Run(Options o)
    {
        string modelPath = o.Require("model");
        string tokPath = o.Require("tokenizer");
        string outPath = o.Require("out");
        bool fold = !o.Flag("no-fold");
        if (o.Flag("mtp")) throw new NotSupportedException("--mtp: MTP packing is not implemented in v1 (off_mtp stays 0)");

        using var st = new SafeTensors(modelPath);
        Console.WriteLine("model: " + st.Index.Count + " tensors; vision tensors are ignored");
        Console.WriteLine("RMSNorm +1 fold: " + (fold ? "ON (zero-centered norms)" : "OFF"));

        Console.Write("tokenizer: building tables... ");
        var td = TokenizerData.Load(tokPath, AsmBin.Vocab);
        Console.WriteLine(td.MergeCount + " merges, hash load " + (100.0 * td.MergeCount / TokenizerData.HashCap).ToString("F1") + "%, pre-tokenizer " + (td.PreTokenizerPattern != null ? "found" : "NOT found"));

        using var w = new AsmWriter(outPath);
        long offByteMap = w.WriteAligned(td.ByteMapBytes());
        long offEntries = w.WriteAligned(td.VocabEntries);
        long offStrings = w.WriteAligned(td.VocabStrings);
        long offHash = w.WriteAligned(td.HashBytes());
        long offDescs = w.WriteAligned(new byte[AsmBin.NumLayers * AsmBin.LayerDescBytes]);

        Console.Write("embedding/LM head (tied)... ");
        long offEmbed = WriteQ8(w, st, new[] { new Part("model.language_model.embed_tokens.weight", AsmBin.Vocab, AsmBin.Hidden) });
        Console.WriteLine("done");

        var descs = new byte[AsmBin.NumLayers * AsmBin.LayerDescBytes];
        void Slot(int layer, int slotOffset, long value) =>
            BinaryPrimitives.WriteUInt64LittleEndian(descs.AsSpan(layer * AsmBin.LayerDescBytes + slotOffset, 8), (ulong)value);

        const int H = AsmBin.Hidden, I = AsmBin.Intermediate;
        for (int i = 0; i < AsmBin.NumLayers; i++)
        {
            string p = AsmBin.P(i);
            Console.Write("layer " + i + (AsmBin.IsFullAttention(i) ? " (GQA)      " : " (DeltaNet) "));
            Slot(i, AsmBin.L_InputNorm, WriteNorm(w, st, p + ".input_layernorm.weight", H, fold));
            Slot(i, AsmBin.L_PostNorm, WriteNorm(w, st, p + ".post_attention_layernorm.weight", H, fold));
            Slot(i, AsmBin.L_MlpGate, WriteQ8(w, st, new[] { new Part(p + ".mlp.gate_proj.weight", I, H) }));
            Slot(i, AsmBin.L_MlpUp, WriteQ8(w, st, new[] { new Part(p + ".mlp.up_proj.weight", I, H) }));
            Slot(i, AsmBin.L_MlpDown, WriteQ8(w, st, new[] { new Part(p + ".mlp.down_proj.weight", H, I) }));
            if (AsmBin.IsFullAttention(i))
            {
                string a = p + ".self_attn";
                Slot(i, AsmBin.L_GqaQ, WriteQ8(w, st, new[] { new Part(a + ".q_proj.weight", 4096, H) }));   // 8 heads x (256 q + 256 gate)
                Slot(i, AsmBin.L_GqaK, WriteQ8(w, st, new[] { new Part(a + ".k_proj.weight", 512, H) }));
                Slot(i, AsmBin.L_GqaV, WriteQ8(w, st, new[] { new Part(a + ".v_proj.weight", 512, H) }));
                Slot(i, AsmBin.L_GqaO, WriteQ8(w, st, new[] { new Part(a + ".o_proj.weight", H, 2048) }));
                Slot(i, AsmBin.L_GqaQNorm, WriteNorm(w, st, a + ".q_norm.weight", 256, fold));
                Slot(i, AsmBin.L_GqaKNorm, WriteNorm(w, st, a + ".k_norm.weight", 256, fold));
            }
            else
            {
                string a = p + ".linear_attn";
                // Checkpoint stores separate projections; the assembly expects fused matrices.
                // Rows: [q 2048 | k 2048 | v 2048 | z 2048]  and  [beta 16 | alpha 16].
                Slot(i, AsmBin.L_DnQkvz, WriteQ8(w, st, new[] { new Part(a + ".in_proj_qkv.weight", 6144, H), new Part(a + ".in_proj_z.weight", 2048, H) }));
                Slot(i, AsmBin.L_DnBa, WriteQ8(w, st, new[] { new Part(a + ".in_proj_b.weight", 16, H), new Part(a + ".in_proj_a.weight", 16, H) }));
                Slot(i, AsmBin.L_DnConv, WriteConvTapMajor(w, st, a + ".conv1d.weight"));
                Slot(i, AsmBin.L_DnALog, WriteRaw(w, st, a + ".A_log", 16));
                Slot(i, AsmBin.L_DnDtBias, WriteRaw(w, st, a + ".dt_bias", 16));
                Slot(i, AsmBin.L_DnNorm, WriteRaw(w, st, a + ".norm.weight", 128));   // gated norm: plain weight, never folded
                Slot(i, AsmBin.L_DnOut, WriteQ8(w, st, new[] { new Part(a + ".out_proj.weight", H, 2048) }));
            }
            Console.WriteLine("ok");
        }
        long offFinalNorm = WriteNorm(w, st, "model.language_model.norm.weight", H, fold);
        long total = w.Fs.Length;

        w.Fs.Position = offDescs;
        w.Fs.Write(descs, 0, descs.Length);

        var h = new byte[AsmBin.HeaderBytes];
        void U32(int off, uint v) => BinaryPrimitives.WriteUInt32LittleEndian(h.AsSpan(off, 4), v);
        void U64(int off, long v) => BinaryPrimitives.WriteUInt64LittleEndian(h.AsSpan(off, 8), (ulong)v);
        U32(AsmBin.H_Magic, AsmBin.Magic); U32(AsmBin.H_Version, AsmBin.Version); U64(AsmBin.H_TotalSize, total);
        U32(AsmBin.H_Flags, AsmBin.FlagTieEmbeddings);
        U32(AsmBin.H_Vocab, AsmBin.Vocab); U32(AsmBin.H_Hidden, H); U32(AsmBin.H_Interm, I);
        U32(AsmBin.H_Layers, AsmBin.NumLayers); U32(AsmBin.H_FullMask, AsmBin.FullAttnMask);
        U32(AsmBin.H_GqaQ, 8); U32(AsmBin.H_GqaKv, 2); U32(AsmBin.H_GqaHd, 256); U32(AsmBin.H_GqaRope, 64);
        U32(AsmBin.H_LinQk, 16); U32(AsmBin.H_LinV, 16); U32(AsmBin.H_LinHd, 128); U32(AsmBin.H_ConvK, 4);
        BinaryPrimitives.WriteSingleLittleEndian(h.AsSpan(AsmBin.H_Eps, 4), 1e-6f);
        U32(AsmBin.H_Eos, AsmBin.EosImEnd);
        U64(AsmBin.H_OffByteMap, offByteMap); U64(AsmBin.H_OffVocabEntries, offEntries);
        U64(AsmBin.H_OffVocabStrings, offStrings); U64(AsmBin.H_OffBpeHash, offHash);
        U32(AsmBin.H_BpeHashBits, TokenizerData.HashBits);
        U64(AsmBin.H_OffLayerDescs, offDescs); U64(AsmBin.H_OffEmbed, offEmbed);
        U64(AsmBin.H_OffFinalNorm, offFinalNorm); U64(AsmBin.H_OffMtp, 0);
        w.Fs.Position = 0;
        w.Fs.Write(h, 0, h.Length);
        w.Fs.Flush();

        Console.WriteLine("wrote " + outPath + " (" + (total / 1048576.0).ToString("F1") + " MiB)");
        Console.WriteLine("next: q35pack verify " + outPath + " --model " + modelPath);
        return 0;
    }

    private static long WriteQ8(AsmWriter w, SafeTensors st, Part[] parts)
    {
        long off = w.Align64();
        foreach (var p in parts)
        {
            var t = st.Info(p.Name);
            if (t.Shape.Length != 2 || t.Shape[0] != p.Rows || t.Shape[1] != p.Cols)
                throw new InvalidDataException(p.Name + ": expected shape [" + p.Rows + "," + p.Cols + "] but found " + t.ShapeText);
            if (p.Cols % 32 != 0) throw new InvalidDataException(p.Name + ": columns not a multiple of 32");
            int chunk = (int)((4L << 20) / p.Cols * p.Cols);
            if (chunk < p.Cols) chunk = (int)p.Cols;
            var outBuf = new byte[chunk / 32 * Q8.BlockBytes];
            st.ForEachChunk(p.Name, chunk, (buf, n) =>
            {
                int nb = n / 32 * Q8.BlockBytes;
                Q8.Quantize(buf.AsSpan(0, n), outBuf.AsSpan(0, nb));
                w.Fs.Write(outBuf, 0, nb);
            });
        }
        return off;
    }

    private static long WriteNorm(AsmWriter w, SafeTensors st, string name, int len, bool fold)
    {
        var t = st.Info(name);
        if (t.Elements != len) throw new InvalidDataException(name + ": expected " + len + " elements, found " + t.ShapeText);
        var f = st.ReadAll(name);
        if (fold) for (int i = 0; i < f.Length; i++) f[i] += 1.0f;
        return w.WriteFloats(f);
    }

    private static long WriteRaw(AsmWriter w, SafeTensors st, string name, int len)
    {
        var t = st.Info(name);
        if (t.Elements != len) throw new InvalidDataException(name + ": expected " + len + " elements, found " + t.ShapeText);
        return w.WriteFloats(st.ReadAll(name));
    }

    /// <summary>conv1d.weight is [6144,1,4]; the assembly wants tap-major [4][6144] so 8 channels load contiguously.</summary>
    private static long WriteConvTapMajor(AsmWriter w, SafeTensors st, string name)
    {
        var t = st.Info(name);
        if (t.Elements != 6144 * 4) throw new InvalidDataException(name + ": expected 6144x1x4, found " + t.ShapeText);
        var src = st.ReadAll(name);
        var dst = new float[6144 * 4];
        for (int ch = 0; ch < 6144; ch++)
            for (int tap = 0; tap < 4; tap++)
                dst[tap * 6144 + ch] = src[ch * 4 + tap];
        return w.WriteFloats(dst);
    }
}
