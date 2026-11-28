using System.Buffers.Binary;
using System.IO.MemoryMappedFiles;
using System.Text.Json;

namespace Q35Pack;

public sealed record TensorInfo(string Name, string Dtype, long[] Shape, long Begin, long End)
{
    public long Elements { get { long n = 1; foreach (var s in Shape) n *= s; return n; } }
    public int ElemSize => Dtype switch
    {
        "F32" => 4,
        "F16" => 2,
        "BF16" => 2,
        _ => throw new NotSupportedException("unsupported dtype " + Dtype + " in " + Name)
    };
    public string ShapeText => "[" + string.Join(",", Shape) + "]";
}

/// <summary>Memory-mapped, read-only .safetensors reader (single file).</summary>
public sealed class SafeTensors : IDisposable
{
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _view;
    private readonly long _dataStart;
    public readonly Dictionary<string, TensorInfo> Index = new();

    public SafeTensors(string path)
    {
        _mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        long n = (long)_view.ReadUInt64(0);
        if (n <= 0 || n > 100_000_000) throw new InvalidDataException("bad safetensors header length");
        var json = new byte[n];
        _view.ReadArray(8, json, 0, (int)n);
        _dataStart = 8 + n;
        using var doc = JsonDocument.Parse(json);
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            if (p.Name == "__metadata__") continue;
            var off = p.Value.GetProperty("data_offsets");
            var shape = new List<long>();
            foreach (var d in p.Value.GetProperty("shape").EnumerateArray()) shape.Add(d.GetInt64());
            Index[p.Name] = new TensorInfo(p.Name, p.Value.GetProperty("dtype").GetString()!,
                shape.ToArray(), off[0].GetInt64(), off[1].GetInt64());
        }
    }

    public TensorInfo Info(string name)
    {
        if (!Index.TryGetValue(name, out var t))
            throw new KeyNotFoundException("tensor not found: " + name + " (run 'inspect' to list names)");
        return t;
    }

    public bool Has(string name) => Index.ContainsKey(name);

    /// <summary>Reads the whole tensor as FP32. Use only for small tensors.</summary>
    public float[] ReadAll(string name)
    {
        var t = Info(name);
        long n = t.Elements;
        if (n > int.MaxValue / 2) throw new InvalidOperationException("tensor too large for ReadAll: " + name);
        var dst = new float[n];
        ReadRange(t, 0, (int)n, dst);
        return dst;
    }

    /// <summary>Streams a tensor as FP32 in chunks of at most chunkElems (buffer is reused between calls).</summary>
    public void ForEachChunk(string name, int chunkElems, Action<float[], int> consume)
    {
        var t = Info(name);
        long total = t.Elements;
        var buf = new float[chunkElems];
        for (long pos = 0; pos < total; pos += chunkElems)
        {
            int n = (int)Math.Min(chunkElems, total - pos);
            ReadRange(t, pos, n, buf);
            consume(buf, n);
        }
    }

    /// <summary>Reads elements [start, start+count) as FP32.</summary>
    public void ReadRange(TensorInfo t, long start, int count, float[] dst)
    {
        int es = t.ElemSize;
        var raw = new byte[(long)count * es];
        _view.ReadArray(_dataStart + t.Begin + start * es, raw, 0, raw.Length);
        switch (t.Dtype)
        {
            case "F32":
                for (int i = 0; i < count; i++) dst[i] = BitConverter.ToSingle(raw, i * 4);
                break;
            case "BF16":
                for (int i = 0; i < count; i++)
                {
                    uint u = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
                    dst[i] = BitConverter.UInt32BitsToSingle(u << 16);
                }
                break;
            case "F16":
                for (int i = 0; i < count; i++)
                    dst[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2)));
                break;
            default:
                throw new NotSupportedException(t.Dtype);
        }
    }

    public void Dispose() { _view.Dispose(); _mmf.Dispose(); }
}
