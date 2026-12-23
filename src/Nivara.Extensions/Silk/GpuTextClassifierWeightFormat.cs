using System.Text;

namespace Nivara.Silk;

/// <summary>Versioned native binary weight bundle for GPU text classifiers (.ntcw).</summary>
public static class GpuTextClassifierWeightFormat
{
    private static readonly byte[] Magic = "NTCW"u8.ToArray();
    private const int Version = 1;

    /// <summary>Saved classifier kind.</summary>
    public enum Kind
    {
        /// <summary>Linear classifier.</summary>
        Linear = 1,
        /// <summary>Convolutional classifier.</summary>
        Conv = 2,
        /// <summary>Token classifier.</summary>
        Token = 3,
    }

    /// <summary>One named tensor payload.</summary>
    public sealed record Tensor(string Name, int DType, int[] Shape, byte[] Payload);

    /// <summary>Bundle contents.</summary>
    public sealed record Bundle(Kind ClassifierKind, GpuTextClassifierPrecision Precision, GpuTextClassifierQuantization Quantization,
        int VocabSize, int EmbeddingDim, int HiddenDim, int MaxSeqLen, int NumClasses, IReadOnlyList<Tensor> Tensors);

    /// <summary>Saves a bundle.</summary>
    public static void Save(string path, Bundle bundle)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
        bw.Write(Magic);
        bw.Write(Version);
        bw.Write((int)bundle.ClassifierKind);
        bw.Write((int)bundle.Precision);
        bw.Write((int)bundle.Quantization);
        bw.Write(bundle.VocabSize);
        bw.Write(bundle.EmbeddingDim);
        bw.Write(bundle.HiddenDim);
        bw.Write(bundle.MaxSeqLen);
        bw.Write(bundle.NumClasses);
        bw.Write(bundle.Tensors.Count);
        foreach (var t in bundle.Tensors)
        {
            bw.Write(t.Name);
            bw.Write(t.DType);
            bw.Write(t.Shape.Length);
            foreach (var d in t.Shape) bw.Write(d);
            bw.Write(t.Payload.Length);
            bw.Write(t.Payload);
        }
    }

    /// <summary>Loads a bundle.</summary>
    public static Bundle Load(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);
        var magic = br.ReadBytes(4);
        if (magic.Length != 4 || !magic.AsSpan().SequenceEqual(Magic)) throw new InvalidDataException("Invalid NTCW magic.");
        int version = br.ReadInt32();
        if (version != Version) throw new InvalidDataException($"Unsupported NTCW version {version}.");
        var kind = (Kind)br.ReadInt32();
        var precision = (GpuTextClassifierPrecision)br.ReadInt32();
        var quant = (GpuTextClassifierQuantization)br.ReadInt32();
        int vocab = br.ReadInt32(); int embed = br.ReadInt32(); int hidden = br.ReadInt32(); int seq = br.ReadInt32(); int classes = br.ReadInt32();
        int count = br.ReadInt32();
        var tensors = new List<Tensor>(count);
        for (int i = 0; i < count; i++)
        {
            string name = br.ReadString();
            int dtype = br.ReadInt32();
            int rank = br.ReadInt32();
            var shape = new int[rank];
            for (int d = 0; d < rank; d++) shape[d] = br.ReadInt32();
            int len = br.ReadInt32();
            var payload = br.ReadBytes(len);
            if (payload.Length != len) throw new InvalidDataException($"Truncated tensor payload '{name}'.");
            tensors.Add(new Tensor(name, dtype, shape, payload));
        }
        return new Bundle(kind, precision, quant, vocab, embed, hidden, seq, classes, tensors);
    }

    /// <summary>Quantizes float weights to INT8 block-32 payload (scale per block + int8 values).</summary>
    public static byte[] QuantizeInt8Block32(ReadOnlySpan<float> values, int blockSize = 32)
    {
        if (blockSize <= 0) throw new ArgumentOutOfRangeException(nameof(blockSize));
        int n = values.Length;
        int blocks = (n + blockSize - 1) / blockSize;
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write(blockSize);
        bw.Write(n);
        bw.Write(blocks);
        for (int b = 0; b < blocks; b++)
        {
            int start = b * blockSize;
            int len = Math.Min(blockSize, n - start);
            float maxAbs = 0f;
            for (int i = 0; i < len; i++) maxAbs = Math.Max(maxAbs, MathF.Abs(values[start + i]));
            float scale = maxAbs == 0f ? 1f : maxAbs / 127f;
            bw.Write(scale);
            for (int i = 0; i < blockSize; i++)
            {
                float v = i < len ? values[start + i] : 0f;
                int q = (int)MathF.Round(v / scale);
                if (q > 127) q = 127; if (q < -128) q = -128;
                bw.Write((sbyte)q);
            }
        }
        return ms.ToArray();
    }

    /// <summary>Quantizes float weights to flat INT8 block-32 arrays (weights + per-block scales), for runtime kernels that use linear block indexing (wIdx >> 5).</summary>
    internal static (sbyte[] Weights, float[] Scales) QuantizeInt8Block32Flat(ReadOnlySpan<float> values, int blockSize = 32)
    {
        if (blockSize <= 0) throw new ArgumentOutOfRangeException(nameof(blockSize));
        int n = values.Length;
        int blocks = (n + blockSize - 1) / blockSize;
        var weights = new sbyte[n];
        var scales = new float[blocks];
        for (int b = 0; b < blocks; b++)
        {
            int start = b * blockSize;
            int len = Math.Min(blockSize, n - start);
            float maxAbs = 0f;
            for (int i = 0; i < len; i++) maxAbs = Math.Max(maxAbs, MathF.Abs(values[start + i]));
            float scale = maxAbs == 0f ? 1f : maxAbs / 127f;
            scales[b] = scale;
            float inv = 1f / scale;
            for (int i = 0; i < len; i++)
            {
                int q = (int)MathF.Round(values[start + i] * inv);
                if (q > 127) q = 127; if (q < -127) q = -127;
                weights[start + i] = (sbyte)q;
            }
        }
        return (weights, scales);
    }

    /// <summary>Dequantizes INT8 block-32 payload to float weights.</summary>
    public static float[] DequantizeInt8Block32(ReadOnlySpan<byte> payload)
    {
        using var ms = new MemoryStream(payload.ToArray());
        using var br = new BinaryReader(ms);
        int blockSize = br.ReadInt32();
        int n = br.ReadInt32();
        int blocks = br.ReadInt32();
        var dst = new float[n];
        for (int b = 0; b < blocks; b++)
        {
            int start = b * blockSize;
            int len = Math.Min(blockSize, n - start);
            float scale = br.ReadSingle();
            for (int i = 0; i < blockSize; i++)
            {
                sbyte q = br.ReadSByte();
                if (i < len) dst[start + i] = q * scale;
            }
        }
        return dst;
    }
}
