namespace Q35Pack;

public sealed class Options
{
    public readonly Dictionary<string, string> Named = new(StringComparer.OrdinalIgnoreCase);
    public readonly List<string> Positional = new();

    public static Options Parse(string[] args)
    {
        var o = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.StartsWith("--", StringComparison.Ordinal))
            {
                string key = a.Substring(2);
                string val = "true";
                int eq = key.IndexOf('=');
                if (eq >= 0) { val = key.Substring(eq + 1); key = key.Substring(0, eq); }
                else if (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                    val = args[++i];
                o.Named[key] = val;
            }
            else o.Positional.Add(a);
        }
        return o;
    }

    public string? Get(string key) => Named.TryGetValue(key, out var v) ? v : null;
    public bool Flag(string key) => Named.TryGetValue(key, out var v) && !string.Equals(v, "false", StringComparison.OrdinalIgnoreCase);
    public string Require(string key) => Get(key) ?? throw new ArgumentException("missing --" + key);
}
