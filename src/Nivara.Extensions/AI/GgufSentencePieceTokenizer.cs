using Microsoft.ML.Tokenizers;

namespace Nivara.AI;

/// <summary>
/// Tokenizer for GGUF-embedded llama/SentencePiece metadata (tokens + scores + token_type).
/// Built by reconstructing a SentencePiece model proto and loading via <see cref="LlamaTokenizer"/>.
/// </summary>
internal sealed class GgufSentencePieceTokenizer : ILocalChatTokenizer
{
    readonly Tokenizer tokenizer;
    readonly Dictionary<string, int> vocab;
    readonly int unkId;

    GgufSentencePieceTokenizer(Tokenizer tokenizer, Dictionary<string, int> vocab, int unkId)
    {
        this.tokenizer = tokenizer;
        this.vocab = vocab;
        this.unkId = unkId;
    }

    public int VocabSize => vocab.Count;

    public int UnknownTokenId => unkId;

    public int TokenId(string token)
    {
        ArgumentNullException.ThrowIfNull(token);
        return vocab.TryGetValue(token, out var id) ? id : -1;
    }

    public IReadOnlyList<int> Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length == 0)
            return [];
        // BOS/EOS disabled at tokenizer creation; chat prompt builder/bundle owns special tokens.
        return tokenizer.EncodeToIds(text);
    }

    public string Decode(IReadOnlyList<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0)
            return string.Empty;
        return tokenizer.Decode(ids) ?? string.Empty;
    }

    public static GgufSentencePieceTokenizer Create(
        IReadOnlyList<string> tokens,
        IReadOnlyList<float> scores,
        IReadOnlyList<int> tokenTypes,
        int bosId,
        int eosId,
        int unkId,
        int padId,
        string source)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(scores);
        ArgumentNullException.ThrowIfNull(tokenTypes);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        if (tokens.Count == 0)
            throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens is empty.");
        if (scores.Count != tokens.Count)
            throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.scores length ({scores.Count}) does not match tokenizer.ggml.tokens length ({tokens.Count}).");
        if (tokenTypes.Count != tokens.Count)
            throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.token_type length ({tokenTypes.Count}) does not match tokenizer.ggml.tokens length ({tokens.Count}).");
        if ((uint)unkId >= (uint)tokens.Count)
            throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.unknown_token_id={unkId} is outside token range [0, {tokens.Count}).");

        var vocab = new Dictionary<string, int>(tokens.Count, StringComparer.Ordinal);
        for (int i = 0; i < tokens.Count; i++)
        {
            var token = tokens[i] ?? throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens[{i}] is null.");
            if (!vocab.TryAdd(token, i))
                throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': duplicate token string at id {i}.");
        }

        byte[] model = GgufSentencePieceModelBuilder.BuildModelProto(tokens, scores, tokenTypes, bosId, eosId, unkId, padId);
        using var ms = new MemoryStream(model);
        try
        {
            var tokenizer = LlamaTokenizer.Create(ms, addBeginningOfSentence: false, addEndOfSentence: false);
            return new GgufSentencePieceTokenizer(tokenizer, vocab, unkId);
        }
        catch (Exception ex) when (ex is not NotSupportedException)
        {
            throw new NotSupportedException(
                $"Unsupported embedded GGUF llama/SentencePiece tokenizer metadata in '{source}': failed to construct tokenizer from tokens+scores+token_type. {ex.Message}",
                ex);
        }
    }
}
