using System.Buffers.Binary;

namespace Q35Pack;

/// <summary>Q8_0: 32 weights -> 34 bytes (FP16 scale + 32 x int8), values clamped to [-127,127].</summary>
public static class Q8
{
    public const int BlockElems = 32;
    public const int BlockBytes = 34;

    /// <summary>Quantizes one 32-float block into int8 values; returns the FP16-rounded scale.</summary>
    public static float QuantBlock(ReadOnlySpan<float> src, Span<sbyte> dst)
    {
        float amax = 0f;
        for (int i = 0; i < BlockElems; i++) amax = MathF.Max(amax, MathF.Abs(src[i]));
        float d = (float)(Half)(amax / 127f);
        float inv = d > 0f ? 1f / d : 0f;
        for (int i = 0; i < BlockElems; i++)
        {
            int q = (int)MathF.Round(src[i] * inv, MidpointRounding.ToEven);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[i] = (sbyte)q;
        }
        return d;
    }

    /// <summary>w.Length must be a multiple of 32; dst.Length must be w.Length/32*34.</summary>
    public static void Quantize(ReadOnlySpan<float> w, Span<byte> dst)
    {
        if (w.Length % BlockElems != 0) throw new ArgumentException("length not a multiple of 32");
        int blocks = w.Length / BlockElems;
        for (int b = 0; b < blocks; b++)
        {
            var src = w.Slice(b * BlockElems, BlockElems);
            float amax = 0f;
            for (int i = 0; i < BlockElems; i++) amax = MathF.Max(amax, MathF.Abs(src[i]));
            Half dh = (Half)(amax / 127f);
            float d = (float)dh;                       // quantize with the FP16-rounded scale, as stored
            float inv = d > 0f ? 1f / d : 0f;
            int o = b * BlockBytes;
            BinaryPrimitives.WriteUInt16LittleEndian(dst.Slice(o, 2), BitConverter.HalfToUInt16Bits(dh));
            for (int i = 0; i < BlockElems; i++)
            {
                int q = (int)MathF.Round(src[i] * inv, MidpointRounding.ToEven);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dst[o + 2 + i] = unchecked((byte)(sbyte)q);
            }
        }
    }
}
