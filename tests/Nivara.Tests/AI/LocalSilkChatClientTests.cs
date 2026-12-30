using Microsoft.Extensions.AI;
using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AI;

public sealed class LocalSilkChatClientTests
{
    static readonly string RepoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
    static readonly string QwenHfDir = Path.Combine(RepoRoot, "samples", "data", "qwen2.5-0.5b-instruct");

    static bool HasQwenTokenizerFiles()
        => Directory.Exists(QwenHfDir)
            && File.Exists(Path.Combine(QwenHfDir, "vocab.json"))
            && File.Exists(Path.Combine(QwenHfDir, "merges.txt"));

    static Gpt2BpeTokenizer LoadQwenTokenizerOrIgnore()
    {
        if (!HasQwenTokenizerFiles())
            Assert.Ignore($"Qwen tokenizer files not present: {QwenHfDir}");

        string vocab = Path.Combine(QwenHfDir, "vocab.json");
        string merges = Path.Combine(QwenHfDir, "merges.txt");
        string tokenizerJson = Path.Combine(QwenHfDir, "tokenizer.json");
        return File.Exists(tokenizerJson)
            ? new Gpt2BpeTokenizer(vocab, merges, tokenizerJsonPath: tokenizerJson)
            : new Gpt2BpeTokenizer(vocab, merges);
    }

    static LocalLlamaModelSpec MakeSpec(int vocabSize) => new(
        SourceKind: LocalModelSourceKind.HfDirectory,
        SourcePath: QwenHfDir,
        Architecture: "qwen2",
        HiddenSize: 8,
        NumHiddenLayers: 1,
        NumAttentionHeads: 2,
        NumKeyValueHeads: 2,
        IntermediateSize: 16,
        VocabSize: vocabSize,
        MaxPositionEmbeddings: 64,
        RmsNormEps: 1e-6f,
        RopeTheta: 10000f,
        TieWordEmbeddings: true,
        AttentionBias: false,
        BosTokenId: 0,
        EosTokenId: 3,
        PadTokenId: 0,
        TokenizerHint: "qwen2",
        TensorNames: [],
        DetectedCapabilities: []);

    static LocalSilkChatBundle MakeBundle(
        Gpt2BpeTokenizer tokenizer,
        int vocabSize,
        Func<int[], float[]> prefill,
        Func<int, int, float[]> cached,
        Action? onDispose = null,
        Func<int, bool>? isStopToken = null,
        Func<int[], int>? prefillArgmax = null,
        Func<int, int, int>? cachedArgmax = null)
    {
        return new LocalSilkChatBundle(
            spec: MakeSpec(vocabSize),
            templateKind: LocalChatTemplateKind.Qwen,
            tokenizer: tokenizer,
            stopTokenIds: [3],
            maxPositionEmbeddings: 64,
            vocabSize: vocabSize,
            deviceDescription: "fake-device",
            dispose: onDispose ?? (() => { }),
            prefill: prefill,
            cached: cached,
            lastLogits: _ => throw new NotSupportedException("LastLogits not used in this test."),
            resetCache: () => { },
            isStopToken: isStopToken ?? (id => id == 3),
            prefillArgmax: prefillArgmax,
            cachedArgmax: cachedArgmax,
            lastLogitsArgmax: null);
    }

    [Test]
    public void AsChatClient_ReturnsClientWithMetadataAndServices()
    {
        var tokenizer = LoadQwenTokenizerOrIgnore();
        using var bundle = MakeBundle(tokenizer, vocabSize: 32, prefill: _ => new float[32], cached: (_, _) => new float[32]);

        IChatClient client = bundle.AsChatClient(maxNewTokens: 7, temperature: 0.2f, topP: 0.9f, seed: 42, useKvCache: true);

        Assert.That(client, Is.InstanceOf<LocalSilkChatClient>());
        var metadata = client.GetService(typeof(ChatClientMetadata)) as ChatClientMetadata;
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.ProviderName, Is.EqualTo("Nivara"));
        Assert.That(metadata.DefaultModelId, Is.EqualTo(bundle.Spec.SourcePath));
        Assert.That(client.GetService(typeof(LocalSilkChatBundle)), Is.SameAs(bundle));
        Assert.That(client.GetService(typeof(LocalSilkChatClient)), Is.SameAs(client));
        Assert.That(client.GetService(typeof(string)), Is.Null);
    }

    [Test]
    public void Dispose_DoesNotDisposeBundle()
    {
        var tokenizer = LoadQwenTokenizerOrIgnore();
        bool disposed = false;
        var bundle = MakeBundle(tokenizer, vocabSize: 32, prefill: _ => new float[32], cached: (_, _) => new float[32], onDispose: () => disposed = true);

        IChatClient client = bundle.AsChatClient();
        client.Dispose();

        Assert.That(disposed, Is.False);
        bundle.Dispose();
        Assert.That(disposed, Is.True);
    }

    [Test]
    public async Task GetResponseAsync_Greedy_ReturnsAssistantMessage()
    {
        var tokenizer = LoadQwenTokenizerOrIgnore();
        int prefillCalls = 0;
        int cachedCalls = 0;
        using var bundle = MakeBundle(
            tokenizer,
            vocabSize: 32,
            prefill: _ =>
            {
                prefillCalls++;
                return Logits(tokenId: 1, vocab: 32);
            },
            cached: (_, _) =>
            {
                cachedCalls++;
                return Logits(tokenId: 3, vocab: 32); // stop
            });

        IChatClient client = bundle.AsChatClient(maxNewTokens: 8, temperature: 0f);
        var response = await client.GetResponseAsync([new ChatMessage(ChatRole.User, "Hi")]);

        Assert.That(response.Messages, Has.Count.EqualTo(1));
        Assert.That(response.Messages[0].Role, Is.EqualTo(ChatRole.Assistant));
        Assert.That(response.Messages[0].Text, Is.EqualTo(tokenizer.Decode([1])));
        Assert.That(prefillCalls, Is.EqualTo(1));
        Assert.That(cachedCalls, Is.EqualTo(1));
    }

    [Test]
    public async Task GetStreamingResponseAsync_StreamsUpdates_AndRespectsMaxOutputTokens()
    {
        var tokenizer = LoadQwenTokenizerOrIgnore();
        int cachedArgmaxCalls = 0;
        using var bundle = MakeBundle(
            tokenizer,
            vocabSize: 32,
            prefill: _ => Logits(tokenId: 1, vocab: 32),
            cached: (_, _) => Logits(tokenId: 2, vocab: 32),
            prefillArgmax: _ => 1,
            cachedArgmax: (_, _) =>
            {
                cachedArgmaxCalls++;
                return 2;
            });

        IChatClient client = bundle.AsChatClient(maxNewTokens: 1, temperature: 0f);
        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in client.GetStreamingResponseAsync(
            [new ChatMessage(ChatRole.User, "Hi")],
            new ChatOptions { MaxOutputTokens = 3 }))
        {
            updates.Add(update);
        }

        string expected = tokenizer.Decode([1]) + tokenizer.Decode([2]) + tokenizer.Decode([2]);
        Assert.That(updates, Has.Count.EqualTo(3));
        Assert.That(updates.Select(u => u.Role), Is.All.EqualTo(ChatRole.Assistant));
        Assert.That(string.Concat(updates.Select(u => u.Text)), Is.EqualTo(expected));
        Assert.That(cachedArgmaxCalls, Is.EqualTo(3));
    }

    [Test]
    public async Task GetResponseAsync_RespectsCancellation()
    {
        var tokenizer = LoadQwenTokenizerOrIgnore();
        using var bundle = MakeBundle(
            tokenizer,
            vocabSize: 32,
            prefill: _ => Logits(tokenId: 1, vocab: 32),
            cached: (_, _) => Logits(tokenId: 1, vocab: 32),
            prefillArgmax: _ => 1,
            cachedArgmax: (_, _) => 1);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        IChatClient client = bundle.AsChatClient(maxNewTokens: 8, temperature: 0f);

        Assert.That(async () =>
            await client.GetResponseAsync([new ChatMessage(ChatRole.User, "Hi")], cancellationToken: cts.Token),
            Throws.InstanceOf<OperationCanceledException>());
    }

    static float[] Logits(int tokenId, int vocab)
    {
        var logits = new float[vocab];
        for (int i = 0; i < vocab; i++)
            logits[i] = -10f;
        logits[tokenId] = 10f;
        return logits;
    }
}
