using System.Text;

namespace Q35Pack;

public static class Inspect
{
    public static int Run(Options o)
    {
        if (o.Positional.Count < 1) throw new ArgumentException("usage: inspect <model.safetensors> [--prefix p] [--stats]");
        using var st = new SafeTensors(o.Positional[0]);
        string prefix = o.Get("prefix") ?? "";
        bool stats = o.Flag("stats");
        long total = 0; int shown = 0;
        var groups = new SortedDictionary<string, int>();
        foreach (var t in st.Index.Values.OrderBy(x => x.Name, StringComparer.Ordinal))
        {
            string g = t.Name.StartsWith("model.visual", StringComparison.Ordinal) ? "model.visual.*"
                     : t.Name.StartsWith("mtp.", StringComparison.Ordinal) ? "mtp.*"
                     : t.Name.StartsWith("model.language_model.layers.", StringComparison.Ordinal) ? "model.language_model.layers.*"
                     : t.Name;
            groups[g] = groups.GetValueOrDefault(g) + 1;
            total += t.Elements;
            if (!t.Name.StartsWith(prefix, StringComparison.Ordinal)) continue;
            shown++;
            string line = t.Name.PadRight(70) + t.Dtype.PadRight(5) + t.ShapeText;
            if (stats && t.Elements <= (1 << 20))
            {
                var f = st.ReadAll(t.Name);
                double mean = 0; float mn = float.MaxValue, mx = float.MinValue;
                foreach (var x in f) { mean += x; mn = MathF.Min(mn, x); mx = MathF.Max(mx, x); }
                line += "  mean=" + (mean / f.Length).ToString("F4") + " min=" + mn.ToString("F4") + " max=" + mx.ToString("F4");
            }
            Console.WriteLine(line);
        }
        Console.WriteLine();
        Console.WriteLine(shown + " tensors shown, " + st.Index.Count + " total, " + (total / 1e6).ToString("F1") + "M elements");
        foreach (var kv in groups) Console.WriteLine("  group " + kv.Key + ": " + kv.Value);
        return 0;
    }
}

public static class TokenizeCmd
{
    public static int Run(Options o)
    {
        if (o.Positional.Count < 1) throw new ArgumentException("usage: tokenize --tokenizer tokenizer.json \"text\" [--chat] [--thinking]");
        var td = TokenizerData.Load(o.Require("tokenizer"), AsmBin.Vocab);
        var enc = new BpeReference(td);
        Console.WriteLine("pre-tokenizer regex: " + (enc.HasPreTokenizer ? "yes" : "NO (plain BPE over whole text)"));
        string text = o.Positional[0].Replace("\\n", "\n");
        var ids = o.Flag("chat") ? enc.BuildChat(text, o.Flag("thinking")) : enc.Encode(text);
        Console.WriteLine(ids.Count + " tokens");
        Console.WriteLine(string.Join(" ", ids));
        var sb = new StringBuilder();
        foreach (int id in ids) sb.Append(id).Append(":\"").Append(td.TokenText(id).Replace("\n", "\\n")).Append("\" ");
        Console.WriteLine(sb.ToString());
        return 0;
    }
}
