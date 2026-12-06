using Microsoft.ML.Tokenizers;

namespace Nivara.AI;

/// <summary>
/// Tokenizer wrapper for EmbeddingGemma-2 text embeddings (Gemma SentencePiece model).
/// </summary>
public sealed class EmbeddingGemma2Tokenizer
{
    readonly Tokenizer tokenizer;

    EmbeddingGemma2Tokenizer(Tokenizer tokenizer)
    {
        this.tokenizer = tokenizer;
    }

    /// <summary>Loads a Gemma SentencePiece tokenizer from a <c>tokenizer.model</c> file.</summary>
    public static EmbeddingGemma2Tokenizer Load(string modelPath, bool addBeginOfSentence = true, bool addEndOfSentence = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        using var stream = File.OpenRead(modelPath);
        var sp = SentencePieceTokenizer.Create(stream, addBeginOfSentence, addEndOfSentence);
        return new EmbeddingGemma2Tokenizer(sp);
    }

    /// <summary>Loads from a model directory containing <c>tokenizer.model</c>.</summary>
    public static EmbeddingGemma2Tokenizer LoadFromDirectory(string modelDir, bool addBeginOfSentence = true, bool addEndOfSentence = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        return Load(Path.Combine(modelDir, "tokenizer.model"), addBeginOfSentence, addEndOfSentence);
    }

    /// <summary>Encodes text to token ids (truncated to <paramref name="maxLength"/>).</summary>
    public int[] Encode(string text, int maxLength)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (maxLength <= 0) throw new ArgumentOutOfRangeException(nameof(maxLength));

        var ids = tokenizer.EncodeToIds(text);
        if (ids.Count <= maxLength)
            return ids is int[] arr ? arr : ids.ToArray();

        var result = new int[maxLength];
        for (int i = 0; i < maxLength; i++)
            result[i] = ids[i];
        return result;
    }

    /// <summary>Encodes text and returns padded ids + attention mask (1=real, 0=pad).</summary>
    public (int[] InputIds, float[] AttentionMask, int Length) EncodePadded(string text, int maxLength, int padTokenId = 0)
    {
        var ids = Encode(text, maxLength);
        var inputIds = new int[maxLength];
        var mask = new float[maxLength];
        int len = Math.Min(ids.Length, maxLength);
        Array.Copy(ids, inputIds, len);
        for (int i = 0; i < len; i++)
            mask[i] = 1f;
        for (int i = len; i < maxLength; i++)
            inputIds[i] = padTokenId;
        return (inputIds, mask, len);
    }
}
