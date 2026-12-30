using Microsoft.Extensions.AI;
using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AI;

public sealed class LocalSilkChatClientTests
{
    string? tempDir;
    Gpt2BpeTokenizer tokenizer = null!;

    [OneTimeSetUp]
    public void SetUp()
    {
        tempDir = Path.Combine(Path.GetTempPath(), "nivara-meai-client-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);

        File.WriteAllText(Path.Combine(tempDir, "vocab.json"),
            """{"!":1,"\"":2,"#":3,"<|endoftext|>":0,"<|im_start|>":4,"<|im_end|>":5,"H":6,"i":7}""");
        File.WriteAllText(Path.Combine(tempDir, "merges.txt"), "#version: 0.1\n");
        File.WriteAllText(Path.Combine(tempDir, "tokenizer.json"),
            """{"added_tokens":[{"id":4,"content":"<|im_start|>","special":true},{"id":5,"content":"<|im_end|>","special":true},{"id":0,"content":"<|endoftext|>","special":true}],"model":{"vocab":{"!":1,"\"":2,"#":3,"<|endoftext|>":0,"<|im_start|>":4,"<|im_end|>":5,"H":6,"i":7},"merges":[]}}""");

        tokenizer = new Gpt2BpeTokenizer(
            Path.Combine(tempDir, "vocab.json"),
            Path.Combine(tempDir, "merges.txt"),
            tokenizerJsonPath: Path.Combine(tempDir, "tokenizer.json"));
    }

    [OneTimeTearDown]
    public void TearDown()
    {
        if (tempDir is not null)
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    static LocalLlamaModelSpec MakeSpec(int vocabSize) => new(
        SourceKind: LocalModelSourceKind.HfDirectory,
        SourcePath: "fake-model",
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

    LocalSilkChatBundle MakeBundle(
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
        using var bundle = MakeBundle(vocabSize: 32, prefill: _ => new float[32], cached: (_, _) => new float[32]);

        IChatClient client = bundle.AsChatClient(maxNewTokens: 7, temperature: 0.2f, topP: 0.9f, seed: 42, useKvCache: true);

        Assert.That(client, Is.InstanceOf<LocalSilkChatClient>());
        var metadata = client.GetService(typeof(ChatClientMetadata)) as ChatClientMetadata;
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.ProviderName, Is.EqualTo("Nivara"));
        Assert.That(metadata.DefaultModelId, Is.EqualTo(bundle.Spec.SourcePath));
        Assert.That(client.GetService(typeof(IChatClient)), Is.SameAs(client));
        Assert.That(client.GetService(typeof(LocalSilkChatBundle)), Is.SameAs(bundle));
        Assert.That(client.GetService(typeof(LocalSilkChatClient)), Is.SameAs(client));
        Assert.That(client.GetService(typeof(string)), Is.Null);
    }

    [Test]
    public void Dispose_DoesNotDisposeBundle()
    {
        bool disposed = false;
        var bundle = MakeBundle(vocabSize: 32, prefill: _ => new float[32], cached: (_, _) => new float[32], onDispose: () => disposed = true);

        IChatClient client = bundle.AsChatClient();
        client.Dispose();

        Assert.That(disposed, Is.False);
        bundle.Dispose();
        Assert.That(disposed, Is.True);
    }

    [Test]
    public async Task GetResponseAsync_Greedy_ReturnsAssistantMessage()
    {
        int prefillCalls = 0;
        int cachedCalls = 0;
        using var bundle = MakeBundle(
            vocabSize: 32,
            prefill: _ =>
            {
                prefillCalls++;
                return Logits(tokenId: 1, vocab: 32);
            },
            cached: (_, _) =>
            {
                cachedCalls++;
                return Logits(tokenId: 3, vocab: 32);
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
        int cachedArgmaxCalls = 0;
        using var bundle = MakeBundle(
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
        using var bundle = MakeBundle(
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
