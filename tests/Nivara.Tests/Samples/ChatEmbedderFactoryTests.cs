using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class ChatEmbedderFactoryTests
{
    [Test]
    public void CanonicalKind_Null_ThrowsWithSelectionMessage()
    {
        var ex = Assert.Throws<ArgumentException>(() => ChatEmbedderFactory.CanonicalKind(null));

        Assert.That(ex!.Message, Does.Contain("--embedder minilm"));
        Assert.That(ex!.Message, Does.Contain("embeddinggemma2"));
    }

    [Test]
    public void CanonicalKind_Unknown_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() => ChatEmbedderFactory.CanonicalKind("bert"));

        Assert.That(ex!.Message, Does.Contain("Unknown embedder 'bert'"));
    }

    [Test]
    public void CanonicalKind_GemmaAlias_Normalizes()
    {
        Assert.That(ChatEmbedderFactory.CanonicalKind("gemma"), Is.EqualTo(ChatEmbedderFactory.EmbeddingGemma2Kind));
        Assert.That(ChatEmbedderFactory.CanonicalKind("embeddinggemma2"), Is.EqualTo(ChatEmbedderFactory.EmbeddingGemma2Kind));
        Assert.That(ChatEmbedderFactory.CanonicalKind("minilm"), Is.EqualTo(ChatEmbedderFactory.MiniLmKind));
    }

    [Test]
    public void Create_MissingModelDir_FailsLoudly()
    {
        var missing = Path.Combine(Path.GetTempPath(), "nivara-missing-" + Guid.NewGuid().ToString("N"));

        var ex = Assert.Throws<DirectoryNotFoundException>(() => ChatEmbedderFactory.Create("minilm", missing, useSilk: false));

        Assert.That(ex!.Message, Does.Contain("MiniLM weights not found"));
        Assert.That(ex.Message, Does.Contain(missing));
    }

    [Test]
    public void Create_MissingGemmaModelDir_FailsLoudly()
    {
        var missing = Path.Combine(Path.GetTempPath(), "nivara-missing-" + Guid.NewGuid().ToString("N"));

        var ex = Assert.Throws<DirectoryNotFoundException>(() => ChatEmbedderFactory.Create("embeddinggemma2", missing, useSilk: false));

        Assert.That(ex!.Message, Does.Contain("EmbeddingGemma-2 weights not found"));
        Assert.That(ex.Message, Does.Contain("hf download google/embeddinggemma-2"));
    }
}
