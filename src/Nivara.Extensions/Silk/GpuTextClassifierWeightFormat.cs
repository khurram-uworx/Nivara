using System.Buffers.Binary;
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
}
