using System.Diagnostics;
using System.Text;

namespace Q35Pack;

public interface IMat
{
    int Rows { get; }
    int Cols { get; }
    void MatVec(float[] x, float[] y);
    void CopyRow(int r, float[] dst);
}

/// <summary>BF16 weights kept as 16-bit values; exact copy of the checkpoint.</summary>
public sealed class Bf16Mat : IMat
{
    private readonly ushort[] _w;
    public int Rows { get; }
    public int Cols { get; }

    public Bf16Mat(SafeTensors st, string name, int rows, int cols)
    {
        var t = st.Info(name);
        if (t.Shape.Length != 2 || t.Shape[0] != rows || t.Shape[1] != cols)
            throw new InvalidDataException(name + ": expected [" + rows + "," + cols + "] found " + t.ShapeText);
        Rows = rows; Cols = cols;
        _w = new ushort[(long)rows * cols];
        long pos = 0;
        int chunk = (int)((4L << 20) / cols * cols);
        st.ForEachChunk(name, chunk, (buf, n) =>
        {
            for (int i = 0; i < n; i++) _w[pos + i] = (ushort)(BitConverter.SingleToUInt32Bits(buf[i]) >> 16);
            pos += n;
        });
    }

    public void MatVec(float[] x, float[] y)
    {
        int cols = Cols; var w = _w; int rows = Rows;
        Parallel.For(0, (rows + 63) / 64, c =>
        {
            int r0 = c * 64, r1 = Math.Min(rows, r0 + 64);
            for (int r = r0; r < r1; r++)
            {
                long o = (long)r * cols;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int i = 0; i + 3 < cols; i += 4)
                {
                    s0 += BitConverter.UInt32BitsToSingle((uint)w[o + i] << 16) * x[i];
                    s1 += BitConverter.UInt32BitsToSingle((uint)w[o + i + 1] << 16) * x[i + 1];
                    s2 += BitConverter.UInt32BitsToSingle((uint)w[o + i + 2] << 16) * x[i + 2];
                    s3 += BitConverter.UInt32BitsToSingle((uint)w[o + i + 3] << 16) * x[i + 3];
                }
                y[r] = (s0 + s1) + (s2 + s3);
            }
        });
    }

    public void CopyRow(int r, float[] dst)
    {
        long o = (long)r * Cols;
        for (int i = 0; i < Cols; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)_w[o + i] << 16);
    }
}

/// <summary>Q8_0 weights with Q8_0 activations and integer dot products, emulating the assembly kernels.</summary>
public sealed class Q8Mat : IMat
{
    private readonly sbyte[] _q;
    private readonly float[] _d;
    public int Rows { get; }
    public int Cols { get; }

    public Q8Mat(SafeTensors st, string name, int rows, int cols)
    {
        var t = st.Info(name);
        if (t.Shape.Length != 2 || t.Shape[0] != rows || t.Shape[1] != cols)
            throw new InvalidDataException(name + ": expected [" + rows + "," + cols + "] found " + t.ShapeText);
        Rows = rows; Cols = cols;
        _q = new sbyte[(long)rows * cols];
        _d = new float[(long)rows * cols / 32];
        long pos = 0;
        int chunk = (int)((4L << 20) / cols * cols);
        st.ForEachChunk(name, chunk, (buf, n) =>
        {
            int nb = n / 32; long b0 = pos / 32;
            for (int b = 0; b < nb; b++)
                _d[b0 + b] = Q8.QuantBlock(buf.AsSpan(b * 32, 32), _q.AsSpan((int)((b0 + b) * 32), 32));
            pos += n;
        });
    }

    public void MatVec(float[] x, float[] y)
    {
        int cols = Cols, nb = cols / 32, rows = Rows;
        var xq = new sbyte[cols]; var xd = new float[nb];
        for (int b = 0; b < nb; b++) xd[b] = Q8.QuantBlock(x.AsSpan(b * 32, 32), xq.AsSpan(b * 32, 32));
        var q = _q; var d = _d;
        Parallel.For(0, (rows + 63) / 64, c =>
        {
            int r0 = c * 64, r1 = Math.Min(rows, r0 + 64);
            for (int r = r0; r < r1; r++)
            {
                long ob = (long)r * nb; float s = 0;
                for (int b = 0; b < nb; b++)
                {
                    long oq = (ob + b) * 32; int acc = 0;
                    for (int i = 0; i < 32; i++) acc += q[oq + i] * xq[b * 32 + i];
                    s += acc * d[ob + b] * xd[b];
                }
                y[r] = s;
            }
        });
    }

    public void CopyRow(int r, float[] dst)
    {
        int nb = Cols / 32; long ob = (long)r * nb;
        for (int b = 0; b < nb; b++)
        {
            float d = _d[ob + b];
            for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * _q[(ob + b) * 32 + i];
        }
    }
}

/// <summary>Independent C# forward pass of Qwen3.5-0.8B (text), written from the Hugging Face reference code.</summary>
public sealed class RefModel
{
    private const int H = 1024, I = 3584, NL = 24, V = 248320;
    private const float Eps = 1e-6f;

    private sealed class Layer
    {
        public bool Full;
        public float[] InNorm = null!, PostNorm = null!;
        public IMat Gate = null!, Up = null!, Down = null!;
        public IMat Q = null!, K = null!, Vp = null!, O = null!;
        public float[] QNorm = null!, KNorm = null!;
        public IMat Qkv = null!, Z = null!, B = null!, A = null!, Out = null!;
        public float[] Conv = null!, ALog = null!, DtBias = null!, NormW = null!;
    }

    private readonly IMat _embed;
    private readonly float[] _finalNorm;
    private readonly Layer[] _layers = new Layer[NL];
    private readonly float[][] _conv = new float[18][];
    private readonly float[][] _state = new float[18][];
    private readonly float[][] _kc = new float[6][];
    private readonly float[][] _vc = new float[6][];
    private readonly float[] _invFreq = new float[32];
    public readonly int MaxSeq;

    public RefModel(SafeTensors st, bool q8, int maxSeq)
    {
        MaxSeq = maxSeq;
        IMat Mat(string n, int r, int c) => q8 ? new Q8Mat(st, n, r, c) : new Bf16Mat(st, n, r, c);
        _embed = Mat("model.language_model.embed_tokens.weight", V, H);
        _finalNorm = st.ReadAll("model.language_model.norm.weight");
        int dn = 0, fa = 0;
        for (int l = 0; l < NL; l++)
        {
            string p = AsmBin.P(l);
            var ly = new Layer { Full = AsmBin.IsFullAttention(l) };
            ly.InNorm = st.ReadAll(p + ".input_layernorm.weight");
            ly.PostNorm = st.ReadAll(p + ".post_attention_layernorm.weight");
            ly.Gate = Mat(p + ".mlp.gate_proj.weight", I, H);
            ly.Up = Mat(p + ".mlp.up_proj.weight", I, H);
            ly.Down = Mat(p + ".mlp.down_proj.weight", H, I);
            if (ly.Full)
            {
                string a = p + ".self_attn";
                ly.Q = Mat(a + ".q_proj.weight", 4096, H);
                ly.K = Mat(a + ".k_proj.weight", 512, H);
                ly.Vp = Mat(a + ".v_proj.weight", 512, H);
                ly.O = Mat(a + ".o_proj.weight", H, 2048);
                ly.QNorm = st.ReadAll(a + ".q_norm.weight");
                ly.KNorm = st.ReadAll(a + ".k_norm.weight");
                _kc[fa] = new float[(long)maxSeq * 512]; _vc[fa] = new float[(long)maxSeq * 512]; fa++;
            }
            else
            {
                string a = p + ".linear_attn";
                ly.Qkv = Mat(a + ".in_proj_qkv.weight", 6144, H);
                ly.Z = Mat(a + ".in_proj_z.weight", 2048, H);
                ly.B = Mat(a + ".in_proj_b.weight", 16, H);
                ly.A = Mat(a + ".in_proj_a.weight", 16, H);
                ly.Out = Mat(a + ".out_proj.weight", H, 2048);
                ly.Conv = st.ReadAll(a + ".conv1d.weight");      // [6144][4], tap 0 = oldest
                ly.ALog = st.ReadAll(a + ".A_log");
                ly.DtBias = st.ReadAll(a + ".dt_bias");
                ly.NormW = st.ReadAll(a + ".norm.weight");
                _conv[dn] = new float[6144 * 3]; _state[dn] = new float[16 * 128 * 128]; dn++;
            }
            _layers[l] = ly;
        }
        for (int i = 0; i < 32; i++) _invFreq[i] = (float)Math.Pow(10_000_000.0, -2.0 * i / 64.0);
    }

    public void Reset()
    {
        foreach (var c in _conv) Array.Clear(c);
        foreach (var s in _state) Array.Clear(s);
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));

    /// <summary>y = x * rsqrt(mean(x^2)+eps) * (1 + w). In-place safe.</summary>
    private static void RmsNorm1p(float[] x, int xo, float[] w, int n, float[] dst, int dso)
    {
        float ss = 0; for (int i = 0; i < n; i++) ss += x[xo + i] * x[xo + i];
        float inv = 1f / MathF.Sqrt(ss / n + Eps);
        for (int i = 0; i < n; i++) dst[dso + i] = x[xo + i] * inv * (1f + w[i]);
    }

    public float[]? Forward(int token, int pos, bool needLogits, Action<string, float[]>? dump)
    {
        if (pos >= MaxSeq) throw new InvalidOperationException("position exceeds --maxseq");
        var x = new float[H];
        _embed.CopyRow(token, x);
        dump?.Invoke("embed", x);
        int dn = 0, fa = 0;
        for (int l = 0; l < NL; l++)
        {
            var ly = _layers[l];
            var h = new float[H];
            RmsNorm1p(x, 0, ly.InNorm, H, h, 0);
            float[] mix = ly.Full ? Attention(ly, h, pos, fa++) : DeltaNet(ly, h, dn++);
            dump?.Invoke("L" + l + ".mixer", mix);
            for (int i = 0; i < H; i++) x[i] += mix[i];
            var h2 = new float[H];
            RmsNorm1p(x, 0, ly.PostNorm, H, h2, 0);
            var g = new float[I]; var u = new float[I];
            ly.Gate.MatVec(h2, g); ly.Up.MatVec(h2, u);
            for (int i = 0; i < I; i++) g[i] = Silu(g[i]) * u[i];
            var m = new float[H];
            ly.Down.MatVec(g, m);
            dump?.Invoke("L" + l + ".mlp", m);
            for (int i = 0; i < H; i++) x[i] += m[i];
            dump?.Invoke("L" + l + ".out", x);
        }
        if (!needLogits) return null;
        var xn = new float[H];
        RmsNorm1p(x, 0, _finalNorm, H, xn, 0);
        dump?.Invoke("final_norm", xn);
        var logits = new float[V];
        _embed.MatVec(xn, logits);
        dump?.Invoke("logits", logits);
        return logits;
    }

    private float[] DeltaNet(Layer ly, float[] h, int di)
    {
        var qkv = new float[6144]; ly.Qkv.MatVec(h, qkv);
        var z = new float[2048]; ly.Z.MatVec(h, z);
        var b = new float[16]; ly.B.MatVec(h, b);
        var a = new float[16]; ly.A.MatVec(h, a);

        var st = _conv[di];
        var cv = new float[6144];
        for (int c = 0; c < 6144; c++)
        {
            float s0 = st[c * 3], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], cur = qkv[c];
            float o = ly.Conv[c * 4] * s0 + ly.Conv[c * 4 + 1] * s1 + ly.Conv[c * 4 + 2] * s2 + ly.Conv[c * 4 + 3] * cur;
            cv[c] = Silu(o);
            st[c * 3] = s1; st[c * 3 + 1] = s2; st[c * 3 + 2] = cur;
        }

        var S = _state[di];
        var core = new float[2048];
        const float qScale = 0.08838834764831845f;   // 1/sqrt(128)
        Parallel.For(0, 16, hd =>
        {
            var q = new float[128]; var k = new float[128]; var v = new float[128];
            for (int i = 0; i < 128; i++) { q[i] = cv[hd * 128 + i]; k[i] = cv[2048 + hd * 128 + i]; v[i] = cv[4096 + hd * 128 + i]; }
            float sq = 0, sk = 0;
            for (int i = 0; i < 128; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
            float nq = 1f / MathF.Sqrt(sq + 1e-6f) * qScale, nk = 1f / MathF.Sqrt(sk + 1e-6f);
            for (int i = 0; i < 128; i++) { q[i] *= nq; k[i] *= nk; }

            float beta = 1f / (1f + MathF.Exp(-b[hd]));
            float u = a[hd] + ly.DtBias[hd];
            float sp = u > 20f ? u : MathF.Log(1f + MathF.Exp(u));
            float decay = MathF.Exp(-MathF.Exp(ly.ALog[hd]) * sp);

            int so = hd * 128 * 128;
            var kv = new float[128]; var o = new float[128];
            for (int kd = 0; kd < 128; kd++)
            {
                int r = so + kd * 128;
                for (int vd = 0; vd < 128; vd++) { S[r + vd] *= decay; kv[vd] += S[r + vd] * k[kd]; }
            }
            for (int vd = 0; vd < 128; vd++) kv[vd] = (v[vd] - kv[vd]) * beta;      // delta
            for (int kd = 0; kd < 128; kd++)
            {
                int r = so + kd * 128;
                for (int vd = 0; vd < 128; vd++) { S[r + vd] += k[kd] * kv[vd]; o[vd] += S[r + vd] * q[kd]; }
            }
            float ms = 0; for (int i = 0; i < 128; i++) ms += o[i] * o[i];
            float inv = 1f / MathF.Sqrt(ms / 128f + Eps);
            for (int i = 0; i < 128; i++)
                core[hd * 128 + i] = ly.NormW[i] * (o[i] * inv) * Silu(z[hd * 128 + i]);   // plain weight, then SiLU(z) gate
        });

        var y = new float[H];
        ly.Out.MatVec(core, y);
        return y;
    }

    private void Rope(float[] a, int off, int pos)
    {
        for (int i = 0; i < 32; i++)
        {
            double ang = pos * (double)_invFreq[i];
            float c = (float)Math.Cos(ang), s = (float)Math.Sin(ang);
            float x1 = a[off + i], x2 = a[off + i + 32];
            a[off + i] = x1 * c - x2 * s;
            a[off + i + 32] = x2 * c + x1 * s;
        }
    }

    private float[] Attention(Layer ly, float[] h, int pos, int fi)
    {
        var qg = new float[4096]; ly.Q.MatVec(h, qg);
        var k = new float[512]; ly.K.MatVec(h, k);
        var v = new float[512]; ly.Vp.MatVec(h, v);
        var q = new float[2048]; var gate = new float[2048];
        for (int hd = 0; hd < 8; hd++)
            for (int i = 0; i < 256; i++) { q[hd * 256 + i] = qg[hd * 512 + i]; gate[hd * 256 + i] = qg[hd * 512 + 256 + i]; }
        for (int hd = 0; hd < 8; hd++) { RmsNorm1p(q, hd * 256, ly.QNorm, 256, q, hd * 256); Rope(q, hd * 256, pos); }
        for (int kh = 0; kh < 2; kh++) { RmsNorm1p(k, kh * 256, ly.KNorm, 256, k, kh * 256); Rope(k, kh * 256, pos); }
        Array.Copy(k, 0, _kc[fi], (long)pos * 512, 512);
        Array.Copy(v, 0, _vc[fi], (long)pos * 512, 512);
        var kc = _kc[fi]; var vc = _vc[fi];

        var o = new float[2048];
        Parallel.For(0, 8, hd =>
        {
            int kh = hd / 4;
            var sc = new float[pos + 1];
            float mx = float.NegativeInfinity;
            for (int j = 0; j <= pos; j++)
            {
                float d = 0; long ko = (long)j * 512 + kh * 256;
                for (int i = 0; i < 256; i++) d += q[hd * 256 + i] * kc[ko + i];
                sc[j] = d * 0.0625f; if (sc[j] > mx) mx = sc[j];
            }
            float sum = 0;
            for (int j = 0; j <= pos; j++) { sc[j] = MathF.Exp(sc[j] - mx); sum += sc[j]; }
            for (int j = 0; j <= pos; j++)
            {
                float p = sc[j] / sum; long vo = (long)j * 512 + kh * 256;
                for (int i = 0; i < 256; i++) o[hd * 256 + i] += p * vc[vo + i];
            }
            for (int i = 0; i < 256; i++) o[hd * 256 + i] *= 1f / (1f + MathF.Exp(-gate[hd * 256 + i]));
        });
        var y = new float[H];
        ly.O.MatVec(o, y);
        return y;
    }
}

public static class RefCmd
{
    public static int Run(Options o)
    {
        string modelPath = o.Require("model"), tokPath = o.Require("tokenizer");
        string prompt = (o.Get("prompt") ?? (o.Positional.Count > 0 ? o.Positional[0] : "Hello")).Replace("\\n", "\n");
        bool q8 = o.Flag("q8"), thinking = o.Flag("thinking");
        int maxNew = int.Parse(o.Get("max") ?? "64"), maxSeq = int.Parse(o.Get("maxseq") ?? "2048");
        string? dumpPath = o.Get("dump");

        var td = TokenizerData.Load(tokPath, AsmBin.Vocab);
        var enc = new BpeReference(td);
        var ids = enc.BuildChat(prompt, thinking);
        Console.WriteLine("prompt tokens: " + ids.Count + "   mode: " + (q8 ? "Q8_0 emulation" : "BF16 weights, FP32 math"));

        var sw = Stopwatch.StartNew();
        using var st = new SafeTensors(modelPath);
        var model = new RefModel(st, q8, Math.Max(maxSeq, ids.Count + maxNew + 1));
        Console.WriteLine("loaded in " + sw.Elapsed.TotalSeconds.ToString("F1") + " s");

        BinaryWriter? bw = dumpPath != null ? new BinaryWriter(File.Create(dumpPath)) : null;
        int dumpPos = int.Parse(o.Get("dump-pos") ?? "-1");
        if (dumpPos < 0) dumpPos = ids.Count - 1;
        Action<string, float[]>? dumper = bw == null ? null : (name, data) =>
        {
            bw.Write(name); bw.Write(data.Length);
            var bytes = new byte[data.Length * 4]; Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length); bw.Write(bytes);
        };

        float[]? logits = null;
        sw.Restart();
        for (int i = 0; i < ids.Count; i++)
        {
            bool last = i == ids.Count - 1;
            logits = model.Forward(ids[i], i, last || i == dumpPos, i == dumpPos ? dumper : null);
        }
        Console.WriteLine("prefill " + ids.Count + " tokens in " + sw.Elapsed.TotalSeconds.ToString("F1") + " s");

        Console.WriteLine("top-5 next tokens:");
        foreach (int id in TopK(logits!, 5)) Console.WriteLine("  " + id + "  logit=" + logits![id].ToString("F3") + "  \"" + td.TokenText(id).Replace("\n", "\\n") + "\"");

        Console.WriteLine("--- generation (greedy) ---");
        var dec = Encoding.UTF8.GetDecoder();
        int pos = ids.Count, gen = 0;
        sw.Restart();
        while (gen < maxNew)
        {
            int next = TopK(logits!, 1)[0];
            if (next == (int)AsmBin.EosImEnd || next == 248044) break;
            var tb = td.TokenBytes(next).ToArray();
            var chars = new char[Encoding.UTF8.GetMaxCharCount(tb.Length) + 4];
            int nc = dec.GetChars(tb, 0, tb.Length, chars, 0, false);
            Console.Write(new string(chars, 0, nc));
            gen++;
            logits = model.Forward(next, pos++, true, null);
        }
        Console.WriteLine();
        Console.WriteLine("--- " + gen + " tokens, " + (gen / Math.Max(sw.Elapsed.TotalSeconds, 1e-9)).ToString("F2") + " tok/s ---");
        bw?.Dispose();
        if (dumpPath != null) Console.WriteLine("wrote activations for position " + dumpPos + " to " + dumpPath);
        return 0;
    }

    private static int[] TopK(float[] x, int k)
    {
        var best = new int[k]; var val = new float[k];
        Array.Fill(val, float.NegativeInfinity);
        for (int i = 0; i < x.Length; i++)
        {
            if (x[i] <= val[k - 1]) continue;
            int j = k - 1;
            while (j > 0 && val[j - 1] < x[i]) { val[j] = val[j - 1]; best[j] = best[j - 1]; j--; }
            val[j] = x[i]; best[j] = i;
        }
        return best;
    }
}

public static class RefCmpCmd
{
    private static Dictionary<string, float[]> Load(string path)
    {
        var d = new Dictionary<string, float[]>();
        using var br = new BinaryReader(File.OpenRead(path));
        while (br.BaseStream.Position < br.BaseStream.Length)
        {
            string name = br.ReadString(); int n = br.ReadInt32();
            var bytes = br.ReadBytes(n * 4); var f = new float[n]; Buffer.BlockCopy(bytes, 0, f, 0, bytes.Length);
            d[name] = f;
        }
        return d;
    }

    public static int Run(Options o)
    {
        if (o.Positional.Count < 2) throw new ArgumentException("usage: refcmp <a.bin> <b.bin>");
        var a = Load(o.Positional[0]); var b = Load(o.Positional[1]);
        Console.WriteLine("tensor".PadRight(14) + "cosine      max|diff|    rel-RMS");
        double worstCos = 1;
        foreach (var kv in a)
        {
            if (!b.TryGetValue(kv.Key, out var y) || y.Length != kv.Value.Length) { Console.WriteLine(kv.Key.PadRight(14) + "missing or size mismatch"); continue; }
            var x = kv.Value; double dot = 0, na = 0, nb = 0, md = 0, ds = 0;
            for (int i = 0; i < x.Length; i++)
            {
                dot += (double)x[i] * y[i]; na += (double)x[i] * x[i]; nb += (double)y[i] * y[i];
                md = Math.Max(md, Math.Abs(x[i] - y[i])); ds += ((double)x[i] - y[i]) * ((double)x[i] - y[i]);
            }
            double cos = dot / (Math.Sqrt(na * nb) + 1e-30); worstCos = Math.Min(worstCos, cos);
            Console.WriteLine(kv.Key.PadRight(14) + cos.ToString("F6").PadRight(12) + md.ToString("E2").PadRight(13) + (Math.Sqrt(ds / (na + 1e-30))).ToString("E2"));
        }
        Console.WriteLine("worst cosine: " + worstCos.ToString("F6"));
        return 0;
    }
}
