using Microsoft.Extensions.AI;
using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;
using System.Runtime.CompilerServices;

namespace Nivara.Tests.Samples;

[TestFixture]
public class RagEvalJudgeTests
{
    sealed class FakeChatClient : IChatClient
    {
        readonly Func<string, ChatOptions?, CancellationToken, Task<ChatResponse>> handler;
        public List<(string Prompt, ChatOptions? Options)> Calls { get; } = [];

        public FakeChatClient(Func<string, ChatOptions?, CancellationToken, Task<ChatResponse>> handler)
        {
            this.handler = handler;
        }

        public ChatClientMetadata Metadata => new("fake");

        public Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
        {
            var prompt = string.Join("\n", messages.Select(m => m.Text));
            Calls.Add((prompt, options));
            return handler(prompt, options, cancellationToken);
        }

        public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            var response = await GetResponseAsync(messages, options, cancellationToken);
            yield return new ChatResponseUpdate(ChatRole.Assistant, response.Text);
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }

    static ChatResponse TextResponse(string text) => new(new ChatMessage(ChatRole.Assistant, text));

    [Test]
    public async Task GradeChunksAsync_SortsByChunkId_ForDeterministicBatching()
    {
        var seenBatches = new List<List<string>>();
        var client = new FakeChatClient((prompt, options, _) =>
        {
            var batch = new List<string>();
            foreach (var token in new[] { "TEXT-A", "TEXT-B", "TEXT-C" }
                .Select(t => (Text: t, Index: prompt.IndexOf(t, StringComparison.Ordinal)))
                .Where(t => t.Index >= 0)
                .OrderBy(t => t.Index))
            {
                batch.Add(token.Text);
            }

            seenBatches.Add(batch);
            var grades = Enumerable.Repeat(1, batch.Count);
            return Task.FromResult(TextResponse("[" + string.Join(",", grades) + "]"));
        });

        var passages = new List<(string ChunkId, string Text)>
        {
            ("c", "TEXT-C"),
            ("a", "TEXT-A"),
            ("b", "TEXT-B"),
        };

        var result = await RagEvalJudge.GradeChunksAsync(client, "q", passages, runs: 1, temperature: 0, seed: 42);

        Assert.Multiple(() =>
        {
            Assert.That(seenBatches, Has.Count.EqualTo(1));
            Assert.That(seenBatches[0], Is.EqualTo(new[] { "TEXT-A", "TEXT-B", "TEXT-C" }));
            Assert.That(result.Grades.Keys, Is.EquivalentTo(new[] { "a", "b", "c" }));
            Assert.That(result.Stats.Calls, Is.EqualTo(1));
            Assert.That(result.Stats.Batches, Is.EqualTo(1));
            Assert.That(result.Stats.Retries, Is.EqualTo(0));
            Assert.That(result.Stats.ParseFailures, Is.EqualTo(0));
            Assert.That(result.Stats.TransportFailures, Is.EqualTo(0));
            Assert.That(client.Calls[0].Options?.Temperature, Is.EqualTo(0f));
            Assert.That(client.Calls[0].Options?.Seed, Is.EqualTo(42));
            Assert.That(client.Calls[0].Options?.ResponseFormat, Is.EqualTo(ChatResponseFormat.Json));
        });
    }

    [Test]
    public async Task GradeChunksAsync_MalformedResponse_ThrowsAndDoesNotFabricateZeros()
    {
        var client = new FakeChatClient((_, _, _) => Task.FromResult(TextResponse("not json")));

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await RagEvalJudge.GradeChunksAsync(client, "q", new[] { ("a", "text") }, runs: 1, temperature: 0, seed: 1, maxAttempts: 2));

        Assert.That(ex!.Message, Does.Contain("Judge failed"));
        Assert.That(ex.Message, Does.Contain("parse failures"));
    }

    [Test]
    public async Task GradeChunksAsync_WrongGradeCount_Throws()
    {
        var client = new FakeChatClient((_, _, _) => Task.FromResult(TextResponse("[1]")));

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await RagEvalJudge.GradeChunksAsync(client, "q", new[] { ("a", "t1"), ("b", "t2") }, runs: 1, temperature: 0, seed: 1, maxAttempts: 1));

        Assert.That(ex!.InnerException, Is.TypeOf<FormatException>());
        Assert.That(ex.InnerException!.Message, Does.Contain("grade count"));
    }

    [Test]
    public async Task GradeChunksAsync_TransportFailureThenSuccess_Retries()
    {
        var attempts = 0;
        var client = new FakeChatClient((_, _, _) =>
        {
            attempts++;
            if (attempts == 1)
                throw new HttpRequestException("boom");
            return Task.FromResult(TextResponse("[2]"));
        });

        var result = await RagEvalJudge.GradeChunksAsync(client, "q", new[] { ("a", "text") }, runs: 1, temperature: 0, seed: 7, maxAttempts: 3);

        Assert.Multiple(() =>
        {
            Assert.That(attempts, Is.EqualTo(2));
            Assert.That(result.Grades["a"].Grade, Is.EqualTo(2));
            Assert.That(result.Grades["a"].Runs, Is.EqualTo(1));
            Assert.That(result.Stats.Calls, Is.EqualTo(2));
            Assert.That(result.Stats.Retries, Is.EqualTo(1));
            Assert.That(result.Stats.TransportFailures, Is.EqualTo(1));
            Assert.That(result.Stats.ParseFailures, Is.EqualTo(0));
        });
    }

    [Test]
    public async Task GradeChunksAsync_TransportFailuresExhausted_Throws()
    {
        var client = new FakeChatClient((_, _, _) => throw new HttpRequestException("down"));

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await RagEvalJudge.GradeChunksAsync(client, "q", new[] { ("a", "text") }, runs: 1, temperature: 0, seed: 1, maxAttempts: 2));

        Assert.That(ex!.Message, Does.Contain("Transport failures: 2"));
    }

    [Test]
    public async Task GradeChunksAsync_MultipleRuns_UsesDifferentSeeds()
    {
        var seeds = new List<long?>();
        var client = new FakeChatClient((_, options, _) =>
        {
            seeds.Add(options?.Seed);
            return Task.FromResult(TextResponse("[1]"));
        });

        await RagEvalJudge.GradeChunksAsync(client, "q", new[] { ("a", "text") }, runs: 3, temperature: 0.2, seed: 100);

        Assert.That(seeds, Is.EqualTo(new long?[] { 100, 101, 102 }));
    }
}
