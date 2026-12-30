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
    public void BuildGpt2BpeTokenizer_LlamaModel_FailsLoudly()
    {
        var metadata = SupportedMetadata();
        metadata["tokenizer.ggml.model"] = "llama";
        metadata.Remove("tokenizer.ggml.merges");

        var ex = Assert.Throws<NotSupportedException>(() => GgufTokenizerBuilder.BuildGpt2BpeTokenizer(metadata, "test.gguf"));

        Assert.That(ex!.Message, Does.Contain("llama").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("unsupported").IgnoreCase);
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
