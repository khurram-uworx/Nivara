using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AI;

public sealed class GgufTokenizerBuilderTests
{
    [Test]
    public void BuildGpt2BpeTokenizer_SupportedQwen2Metadata_BuildsTokenizer()
    {
        var metadata = SupportedMetadata();

        var tokenizer = GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf");

        Assert.That(tokenizer.TokenId("<|im_start|>"), Is.GreaterThanOrEqualTo(0));
        Assert.That(tokenizer.TokenId("<|im_end|>"), Is.GreaterThanOrEqualTo(0));
        Assert.That(tokenizer.TokenId("<|endoftext|>"), Is.GreaterThanOrEqualTo(0));

        var ids = tokenizer.Encode("hello");
        Assert.That(ids, Is.Not.Empty);
        var decoded = tokenizer.Decode(ids);
        Assert.That(decoded, Does.Contain("hello").IgnoreCase);
    }

    [Test]
    public void BuildGpt2BpeTokenizer_SupportedGpt2Pre_UsesDefaultGpt2Pretokenizer()
    {
        var metadata = SupportedMetadata();
        metadata["tokenizer.ggml.pre"] = "gpt-2";

        var tokenizer = GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf");

        var ids = tokenizer.Encode("hello");
        Assert.That(ids, Is.Not.Empty);
    }

    [Test]
    public void BuildGpt2BpeTokenizer_MissingMerges_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        metadata.Remove("tokenizer.ggml.merges");

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("merges").IgnoreCase);
    }

    [Test]
    public void BuildGpt2BpeTokenizer_UnknownPre_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        metadata["tokenizer.ggml.pre"] = "lfm2";

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("pretokenizer").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("lfm2"));
    }

    [Test]
    public void BuildGpt2BpeTokenizer_DuplicateToken_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        var tokens = ((object?[])metadata["tokenizer.ggml.tokens"]!).Cast<string>().ToArray();
        tokens[1] = tokens[0];
        metadata["tokenizer.ggml.tokens"] = tokens.Cast<object?>().ToArray();

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("duplicate token").IgnoreCase);
    }

    [Test]
    public void BuildGpt2BpeTokenizer_InvalidMergeRow_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        metadata["tokenizer.ggml.merges"] = new object?[] { "not-a-merge" };

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("merge").IgnoreCase);
    }

    [Test]
    public void BuildGpt2BpeTokenizer_LlamaModel_MissingScores_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        metadata["tokenizer.ggml.model"] = "llama";
        metadata.Remove("tokenizer.ggml.merges");

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("scores").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("llama").IgnoreCase);
    }

    [Test]
    public void BuildEmbeddedTokenizer_LlamaMistralWitness_BuildsTokenizerWithExpectedIds()
    {
        const string path = @"D:\models\TheBloke--Mistral-7B-Instruct-v0.1-GGUF\mistral-7b-instruct-v0.1.Q4_K_M.gguf";
        if (!File.Exists(path))
            Assert.Ignore($"Mistral GGUF witness not present: {path}");

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, path);

        var spec = GgufModelProbe.ProbeGguf(container, path);
        Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.True);
        Assert.That(spec.EmbeddedTokenizer.Kind, Is.EqualTo(GgufEmbeddedTokenizerKind.LlamaSentencePiece));
        Assert.That(spec.EmbeddedTokenizer.Model, Is.EqualTo("llama"));

        var tokenizer = GgufTokenizerBuilder.BuildEmbeddedTokenizer(container.Metadata, path);

        Assert.That(tokenizer.TokenId("<s>"), Is.EqualTo(1));
        Assert.That(tokenizer.TokenId("</s>"), Is.EqualTo(2));
        Assert.That(tokenizer.TokenId("<unk>"), Is.EqualTo(0));

        // Reference IDs from Microsoft.ML.Tokenizers LlamaTokenizer (v3.0.0) over the original
        // Mistral tokenizer.model, matched by the GGUF-reconstructed SentencePiece proto.
        var cases = new (string Text, int[] Ids)[]
        {
            ("Hello world", [22557, 1526]),
            ("Hello", [22557]),
            (" hello", [28705, 6312, 28709]),
            ("hello", [6312, 28709]),
            ("The quick brown fox jumps over the lazy dog.", [415, 2936, 9060, 285, 1142, 461, 10575, 754, 272, 17898, 3914, 28723]),
            ("[INST] Hello [/INST]", [733, 16289, 28793, 22557, 733, 28748, 16289, 28793]),
            ("Line1\nLine2", [9127, 28740, 13, 4010, 28750]),
            ("Symbols: #, @, 123!", [19775, 28713, 28747, 422, 28725, 802, 28725, 28705, 28740, 28750, 28770, 28808]),
            ("Café naïve résumé", [334, 2015, 28797, 1879, 28920, 333, 11310, 383, 28797]),
        };

        foreach (var (text, expected) in cases)
        {
            var actual = tokenizer.Encode(text);
            Assert.That(actual, Is.EqualTo(expected), $"Encode mismatch for: {text}");
            Assert.That(tokenizer.Decode(actual), Is.EqualTo(text), $"Decode round-trip mismatch for: {text}");
        }
    }

    [Test]
    public void BuildEmbeddedTokenizer_LlamaWithMerges_FailsLoudlyAsAmbiguous()
    {
        var metadata = LlamaMetadata();
        metadata["tokenizer.ggml.merges"] = new object?[] { "a b" };

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildEmbeddedTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("ambiguous").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("llama").IgnoreCase);
    }

    static Dictionary<string, object?> LlamaMetadata()
    {
        var tokens = new object?[] { "<unk>", "<s>", "</s>", "▁he", "llo", "▁world" };
        var scores = new object?[] { 0f, 0f, 0f, -1f, -2f, -3f };
        var tokenTypes = new object?[] { 2, 3, 3, 1, 1, 1 };
        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["tokenizer.ggml.model"] = "llama",
            ["tokenizer.ggml.tokens"] = tokens,
            ["tokenizer.ggml.scores"] = scores,
            ["tokenizer.ggml.token_type"] = tokenTypes,
            ["tokenizer.ggml.bos_token_id"] = 1,
            ["tokenizer.ggml.eos_token_id"] = 2,
            ["tokenizer.ggml.unknown_token_id"] = 0,
        };
    }

    static Dictionary<string, object?> SupportedMetadata()
    {
        var tokens = new object?[]
        {
            "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ":", ";", "<", "=", ">", "?", "@",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
            "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "[", "]", "_",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
            "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "\u0120t", "\u0120a", "\u0120the", "in", "er", "\u0120h",
            "<|endoftext|>", "<|im_start|>", "<|im_end|>"
        };
        var merges = new object?[] { "\u0120 t", "\u0120 a", "i n", "e r", "\u0120t h" };
        var tokenTypes = tokens.Select((_, i) => (object?)1).ToArray();
        tokenTypes[^3] = 3;
        tokenTypes[^2] = 3;
        tokenTypes[^1] = 3;

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["tokenizer.ggml.model"] = "gpt2",
            ["tokenizer.ggml.pre"] = "qwen2",
            ["tokenizer.ggml.tokens"] = tokens,
            ["tokenizer.ggml.merges"] = merges,
            ["tokenizer.ggml.token_type"] = tokenTypes,
            ["tokenizer.ggml.bos_token_id"] = tokens.Length - 3,
            ["tokenizer.ggml.eos_token_id"] = tokens.Length - 1,
            ["tokenizer.ggml.unknown_token_id"] = tokens.Length - 3,
            ["tokenizer.ggml.padding_token_id"] = tokens.Length - 3,
        };
    }
}
