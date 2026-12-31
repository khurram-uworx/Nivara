namespace Nivara.AI;

internal static class GgufTokenizerBuilder
{
    internal static bool IsSupportedGpt2Pre(string pre) => pre is "qwen2" or "gpt-2" or "gpt2";

    internal static string SupportedGpt2PreValues => "qwen2, gpt-2, gpt2";

    public static ILocalChatTokenizer BuildEmbeddedTokenizer(Dictionary<string, object?> metadata, string source)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        var capability = GgufModelProbe.DetectEmbeddedTokenizerCapability(metadata, source);
        if (!capability.IsSupported)
            throw new NotSupportedException(capability.Reason);

        return capability.Kind switch
        {
            GgufEmbeddedTokenizerKind.Gpt2Bpe => BuildGpt2BpeTokenizer(metadata, source),
            GgufEmbeddedTokenizerKind.LlamaSentencePiece => BuildLlamaSentencePieceTokenizer(metadata, source),
            _ => throw new NotSupportedException(capability.Reason)
        };
    }

    public static Gpt2BpeTokenizer BuildGpt2BpeTokenizer(Dictionary<string, object?> metadata, string source)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        var capability = GgufModelProbe.DetectEmbeddedTokenizerCapability(metadata, source);
        if (!capability.IsSupported)
            throw new NotSupportedException(capability.Reason);
        if (capability.Kind != GgufEmbeddedTokenizerKind.Gpt2Bpe)
            throw new NotSupportedException($"Embedded GGUF tokenizer in '{source}' is '{capability.Model}' (kind={capability.Kind}), not a supported gpt2 BPE tokenizer.");

        var tokens = ReadStringArray(metadata, "tokenizer.ggml.tokens", source);
        var merges = ReadStringArray(metadata, "tokenizer.ggml.merges", source);
        var tokenTypes = ReadIntArray(metadata, "tokenizer.ggml.token_type", source);
        string pre = metadata.TryGetValue("tokenizer.ggml.pre", out var preObj) && preObj is not null
            ? preObj.ToString() ?? string.Empty
            : string.Empty;
        int unkId = ReadTokenId(metadata, "tokenizer.ggml.unknown_token_id", source, defaultValue: 0);

        return Gpt2BpeTokenizer.CreateFromGgufGpt2Bpe(tokens, merges, tokenTypes, pre, unkId, source);
    }

    public static ILocalChatTokenizer BuildLlamaSentencePieceTokenizer(Dictionary<string, object?> metadata, string source)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        var capability = GgufModelProbe.DetectEmbeddedTokenizerCapability(metadata, source);
        if (!capability.IsSupported)
            throw new NotSupportedException(capability.Reason);
        if (capability.Kind != GgufEmbeddedTokenizerKind.LlamaSentencePiece)
            throw new NotSupportedException($"Embedded GGUF tokenizer in '{source}' is '{capability.Model}' (kind={capability.Kind}), not a supported llama/SentencePiece tokenizer.");

        var tokens = ReadStringArray(metadata, "tokenizer.ggml.tokens", source);
        var scores = ReadFloatArray(metadata, "tokenizer.ggml.scores", source);
        var tokenTypes = ReadIntArray(metadata, "tokenizer.ggml.token_type", source);
        int bosId = ReadTokenId(metadata, "tokenizer.ggml.bos_token_id", source, defaultValue: 1);
        int eosId = ReadTokenId(metadata, "tokenizer.ggml.eos_token_id", source, defaultValue: 2);
        int unkId = ReadTokenId(metadata, "tokenizer.ggml.unknown_token_id", source, defaultValue: 0);
        int padId = ReadTokenId(metadata, "tokenizer.ggml.padding_token_id", source, defaultValue: -1);

        return GgufSentencePieceTokenizer.Create(tokens, scores, tokenTypes, bosId, eosId, unkId, padId, source);
    }

    public static string? ReadChatTemplate(Dictionary<string, object?> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (metadata.TryGetValue("tokenizer.chat_template", out var value) && value is string s && !string.IsNullOrWhiteSpace(s))
            return s;
        return null;
    }

    static string[] ReadStringArray(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is not object?[] arr)
            throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}' must be a string array.");
        var result = new string[arr.Length];
        for (int i = 0; i < arr.Length; i++)
        {
            result[i] = arr[i] as string
                ?? throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}[{i}]' must be a string.");
        }
        return result;
    }

    static int[] ReadIntArray(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is not object?[] arr)
            throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}' must be an integer array.");
        var result = new int[arr.Length];
        for (int i = 0; i < arr.Length; i++)
        {
            result[i] = arr[i] switch
            {
                int i32 => i32,
                uint u32 => checked((int)u32),
                long i64 => checked((int)i64),
                ulong u64 => checked((int)u64),
                short i16 => i16,
                ushort u16 => u16,
                byte b => b,
                sbyte sb => sb,
                _ => throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}[{i}]' must be an integer.")
            };
        }
        return result;
    }

    static float[] ReadFloatArray(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is not object?[] arr)
            throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}' must be a numeric array.");
        var result = new float[arr.Length];
        for (int i = 0; i < arr.Length; i++)
        {
            result[i] = arr[i] switch
            {
                float f => f,
                double d => (float)d,
                int i32 => i32,
                long i64 => i64,
                _ => throw new NotSupportedException($"Missing or invalid embedded GGUF tokenizer metadata in '{source}': '{key}[{i}]' must be numeric.")
            };
        }
        return result;
    }

    static int ReadTokenId(Dictionary<string, object?> metadata, string key, string source, int defaultValue)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            return defaultValue;
        return value switch
        {
            int i32 => i32,
            uint u32 => checked((int)u32),
            long i64 => checked((int)i64),
            ulong u64 => checked((int)u64),
            short i16 => i16,
            ushort u16 => u16,
            byte b => b,
            sbyte sb => sb,
            _ => throw new NotSupportedException($"Invalid embedded GGUF tokenizer metadata in '{source}': '{key}' must be an integer token id.")
        };
    }
}
