using Microsoft.Extensions.AI;
using System.Security.Cryptography;
using System.Text;

namespace Nivara.Samples.Vdm;

/// <summary>
/// Deterministic, dependency-free MEAI embedding generator for demo/tests.
/// Produces stable unit vectors from text so the sample runs with no model weights.
/// Replace with MiniLM/Gemma2/any IEmbeddingGenerator&lt;string,Embedding&lt;float&gt;&gt; in real use.
/// </summary>
public sealed class HashEmbeddingGenerator(int dimensions = 384, string modelName = "nivara-hash-v1")
    : IEmbeddingGenerator<string, Embedding<float>>
{
    public EmbeddingGeneratorMetadata Metadata { get; } = new("NivaraVdm.Hash", defaultModelId: modelName, defaultModelDimensions: dimensions);

    public int Dimensions { get; } = dimensions;

    public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
        IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(values);
        var list = values.ToList();
        var result = new GeneratedEmbeddings<Embedding<float>>(list.Count);
        foreach (var value in list)
        {
            cancellationToken.ThrowIfCancellationRequested();
            result.Add(new Embedding<float>(Embed(value)));
        }
        return await Task.FromResult(result);
    }

    public ReadOnlyMemory<float> Embed(string text)
    {
        var vector = new float[Dimensions];
        if (string.IsNullOrWhiteSpace(text))
            return vector;

        // Token + character n-gram hashing (deterministic, cheap, no weights).
        foreach (var feature in Features(text))
        {
            int slot = HashSlot(feature, Dimensions);
            int sign = (HashSlot("sign:" + feature, Dimensions * 2) % 2 == 0) ? 1 : -1;
            vector[slot] += sign;
        }

        // L2 normalize so cosine similarity is dot product.
        double norm = 0;
        for (int i = 0; i < vector.Length; i++) norm += (double)vector[i] * vector[i];
        norm = Math.Sqrt(norm);
        if (norm > 0)
        {
            float inv = (float)(1.0 / norm);
            for (int i = 0; i < vector.Length; i++) vector[i] *= inv;
        }

        return vector;
    }

    static IEnumerable<string> Features(string text)
    {
        var tokens = Tokenize(text).ToList();
        foreach (var t in tokens)
        {
            yield return "tok:" + t;
            if (t.Length >= 3)
            {
                for (int i = 0; i <= t.Length - 3; i++)
                    yield return "ng:" + t.Substring(i, 3);
            }
        }
        for (int i = 0; i + 1 < tokens.Count; i++)
            yield return "bi:" + tokens[i] + "_" + tokens[i + 1];
    }

    static IEnumerable<string> Tokenize(string text)
    {
        var sb = new StringBuilder();
        foreach (char c in text.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(c))
            {
                sb.Append(c);
            }
            else if (sb.Length > 0)
            {
                yield return sb.ToString();
                sb.Clear();
            }
        }
        if (sb.Length > 0)
            yield return sb.ToString();
    }

    static int HashSlot(string token, int size)
    {
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(token));
        uint value = BitConverter.ToUInt32(bytes, 0);
        return (int)(value % (uint)size);
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceType == typeof(HashEmbeddingGenerator) ? this : null;

    public void Dispose() { }
}
