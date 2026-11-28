using System.Buffers.Binary;

namespace Q35Pack;

/// <summary>Layout constants of qwen35.asmbin v1 (must match asmbin_fmt.inc).</summary>
public static class AsmBin
{
    public const uint Magic = 0x41353351u;          // "Q35A"
    public const uint Version = 1u;
    public const int HeaderBytes = 4096;
    public const int LayerDescBytes = 128;
    public const int NumLayers = 24;
    public const int Hidden = 1024;
    public const int Intermediate = 3584;
    public const int Vocab = 248320;
    public const uint FullAttnMask = 0x00888888u;   // layers 3,7,11,15,19,23
    public const uint FlagTieEmbeddings = 1u << 0;
    public const uint FlagHasMtp = 1u << 1;
    public const uint EosImEnd = 248046u;           // <|im_end|>; the main loop also stops on 248044 <|endoftext|>

    // Header field offsets
    public const int H_Magic = 0x00, H_Version = 0x04, H_TotalSize = 0x08, H_Flags = 0x10, H_Vocab = 0x14,
        H_Hidden = 0x18, H_Interm = 0x1C, H_Layers = 0x20, H_FullMask = 0x24, H_GqaQ = 0x28, H_GqaKv = 0x2C,
        H_GqaHd = 0x30, H_GqaRope = 0x34, H_LinQk = 0x38, H_LinV = 0x3C, H_LinHd = 0x40, H_ConvK = 0x44,
        H_Eps = 0x48, H_Eos = 0x4C, H_OffByteMap = 0x50, H_OffVocabEntries = 0x58, H_OffVocabStrings = 0x60,
        H_OffBpeHash = 0x68, H_BpeHashBits = 0x70, H_OffLayerDescs = 0x78, H_OffEmbed = 0x80,
        H_OffFinalNorm = 0x88, H_OffMtp = 0x90;

    // LayerDesc slot byte offsets (8 bytes each)
    public const int L_InputNorm = 0x00, L_PostNorm = 0x08, L_MlpGate = 0x10, L_MlpUp = 0x18, L_MlpDown = 0x20;
    public const int L_GqaQ = 0x28, L_GqaK = 0x30, L_GqaV = 0x38, L_GqaO = 0x40, L_GqaQNorm = 0x48, L_GqaKNorm = 0x50;
    public const int L_DnQkvz = 0x28, L_DnBa = 0x30, L_DnConv = 0x38, L_DnALog = 0x40, L_DnDtBias = 0x48,
        L_DnNorm = 0x50, L_DnOut = 0x58;

    public static bool IsFullAttention(int layer) => ((FullAttnMask >> layer) & 1u) != 0;

    public static string P(int layer) => "model.language_model.layers." + layer;
}

/// <summary>Sequential writer with 64-byte section alignment.</summary>
public sealed class AsmWriter : IDisposable
{
    public readonly FileStream Fs;
    public AsmWriter(string path)
    {
        Fs = new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.Read, 1 << 20);
        Fs.Write(new byte[AsmBin.HeaderBytes], 0, AsmBin.HeaderBytes);
    }
    public long Align64()
    {
        int pad = (int)((64 - (Fs.Position & 63)) & 63);
        if (pad > 0) Fs.Write(new byte[pad], 0, pad);
        return Fs.Position;
    }
    public long WriteAligned(byte[] data)
    {
        long off = Align64();
        Fs.Write(data, 0, data.Length);
        return off;
    }
    public long WriteFloats(float[] f)
    {
        var b = new byte[f.Length * 4];
        Buffer.BlockCopy(f, 0, b, 0, b.Length);
        return WriteAligned(b);
    }
    public void Dispose() => Fs.Dispose();
}
