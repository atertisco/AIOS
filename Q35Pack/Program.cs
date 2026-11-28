namespace Q35Pack;

public static class Program
{
    private static void Usage()
    {
        Console.WriteLine("q35pack - offline packer for the Qwen3.5-0.8B UEFI assembly engine");
        Console.WriteLine("  inspect  <model.safetensors> [--prefix p] [--stats]");
        Console.WriteLine("  pack     --model model.safetensors --tokenizer tokenizer.json --out qwen35.asmbin [--no-fold]");
        Console.WriteLine("  verify   <qwen35.asmbin> [--model model.safetensors] [--no-fold]");
        Console.WriteLine("  tokenize --tokenizer tokenizer.json \"text\" [--chat] [--thinking]");
        Console.WriteLine("  ref      --model model.safetensors --tokenizer tokenizer.json --prompt \"text\" [--q8] [--max 64] [--dump out.bin] [--dump-pos N]");
        Console.WriteLine("  refcmp   <a.bin> <b.bin>");
    }

    public static int Main(string[] args)
    {
        try
        {
            if (args.Length == 0) { Usage(); return 1; }
            var opt = Options.Parse(args.Skip(1).ToArray());
            switch (args[0])
            {
                case "inspect": return Inspect.Run(opt);
                case "pack": return Packer.Run(opt);
                case "verify": return Verifier.Run(opt);
                case "tokenize": return TokenizeCmd.Run(opt);
                case "ref": return RefCmd.Run(opt);
                case "refcmp": return RefCmpCmd.Run(opt);
                default: Usage(); return 1;
            }
        }
        catch (Exception e)
        {
            Console.Error.WriteLine("error: " + e.Message);
            return 2;
        }
    }
}
