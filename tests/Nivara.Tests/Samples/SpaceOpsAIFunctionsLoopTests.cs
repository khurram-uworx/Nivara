using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples;
using NUnit.Framework;
using System.Runtime.CompilerServices;
using System.Text.Json;

namespace Nivara.Tests.Samples;

[TestFixture]
public class SpaceOpsAIFunctionsLoopTests
{
    sealed class FakeChatClient : IChatClient
    {
        readonly Func<List<ChatMessage>, ChatOptions?, CancellationToken, Task<ChatResponse>> handler;

        public FakeChatClient(Func<List<ChatMessage>, ChatOptions?, CancellationToken, Task<ChatResponse>> handler)
        {
            this.handler = handler;
        }

        public List<List<ChatMessage>> SeenMessages { get; } = [];
        public List<ChatOptions?> SeenOptions { get; } = [];

        public ChatClientMetadata Metadata => new("fake");

        public Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
        {
            var snapshot = messages.ToList();
            SeenMessages.Add(snapshot);
            SeenOptions.Add(options);
            return handler(snapshot, options, cancellationToken);
        }

        public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            var response = await GetResponseAsync(messages, options, cancellationToken);
            foreach (var message in response.Messages)
            {
                yield return new ChatResponseUpdate(message.Role, message.Contents)
                {
                    MessageId = response.ResponseId ?? "fake"
                };
            }
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }

    [Test]
    public async Task NearestReferenceTool_FunctionInvokingChatClient_InvokesToolAndConsumesResult()
    {
        float[] query = [1f, 0f];
        int[] referenceLabelIndices = [0, 1, 2];
        float[] referencesFlat = [1f, 0f, 0f, 1f, -1f, 0f];
        string[] labels = ["a", "b", "c"];
        var expected = SpaceOps.NearestReference(query, referenceLabelIndices, Rows(referencesFlat, 2), labels);

        FunctionResultContent? capturedResult = null;
        var callCount = 0;

        var fake = new FakeChatClient((messages, _, _) =>
        {
            callCount++;
            if (callCount == 1)
            {
                return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant,
                [
                    new FunctionCallContent("call-1", SpaceOpsAIFunctions.NearestReferenceToolName, new Dictionary<string, object?>
                    {
                        ["query"] = query,
                        ["referenceLabelIndices"] = referenceLabelIndices,
                        ["referencesFlat"] = referencesFlat,
                        ["labels"] = labels,
                    })
                ])));
            }

            capturedResult = messages.SelectMany(m => m.Contents).OfType<FunctionResultContent>().Single();
            return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, "Nearest label is a.")));
        });

        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        using var loop = new FunctionInvokingChatClient(fake)
        {
            MaximumIterationsPerRequest = 3,
        };

        var history = new List<ChatMessage>
        {
            new(ChatRole.User, "Find the nearest reference for [1,0].")
        };

        var response = await loop.GetResponseAsync(history, new ChatOptions { Tools = [tool] });
        var messages = response.Messages;

        Assert.That(callCount, Is.EqualTo(2));
        Assert.That(messages.Any(m => m.Contents.OfType<FunctionCallContent>().Any(c => c.Name == SpaceOpsAIFunctions.NearestReferenceToolName)), Is.True);
        Assert.That(messages.Any(m => m.Role == ChatRole.Tool), Is.True);

        Assert.That(capturedResult, Is.Not.Null);
        Assert.That(capturedResult!.CallId, Is.EqualTo("call-1"));

        var json = ToJson(capturedResult.Result);
        Assert.That(json.GetProperty("label").GetString(), Is.EqualTo(expected.Label));
        Assert.That(json.GetProperty("labelIndex").GetInt32(), Is.EqualTo(expected.LabelIndex));
        Assert.That(json.GetProperty("margin").GetDouble(), Is.EqualTo(expected.Margin).Within(1e-12));
        Assert.That(json.GetProperty("bestScore").GetDouble(), Is.EqualTo(expected.BestScore).Within(1e-12));
        Assert.That(json.GetProperty("secondBestScore").GetDouble(), Is.EqualTo(expected.SecondBestScore).Within(1e-12));
        Assert.That(json.GetProperty("semantics").GetString(), Does.Contain("not a posterior"));

        var finalAssistant = messages.LastOrDefault(m => m.Role == ChatRole.Assistant && !m.Contents.OfType<FunctionCallContent>().Any());
        Assert.That(finalAssistant, Is.Not.Null);
        Assert.That(finalAssistant!.Text, Is.EqualTo("Nearest label is a."));
    }

    [Test]
    public async Task NearestReferenceTool_FunctionInvokingChatClient_InvalidArguments_SurfacesClearError()
    {
        var callCount = 0;
        var fake = new FakeChatClient((_, _, _) =>
        {
            callCount++;
            return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant,
            [
                new FunctionCallContent("call-bad", SpaceOpsAIFunctions.NearestReferenceToolName, new Dictionary<string, object?>
                {
                    ["query"] = new[] { 1f, 0f },
                    ["referenceLabelIndices"] = new[] { 0, 1 },
                    ["referencesFlat"] = new[] { 1f, 0f, 0f },
                    ["labels"] = new[] { "a", "b" },
                })
            ])));
        });

        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        using var loop = new FunctionInvokingChatClient(fake)
        {
            MaximumIterationsPerRequest = 3,
            MaximumConsecutiveErrorsPerRequest = 0,
        };

        var ex = await Assert.ThrowsAsync<ArgumentException>(async () =>
            await loop.GetResponseAsync(
                [new ChatMessage(ChatRole.User, "Bad args")],
                new ChatOptions { Tools = [tool] }));

        Assert.That(ex!.Message, Does.Contain("not a multiple of vector dimension 2"));
        Assert.That(callCount, Is.EqualTo(1));
    }

    [Test]
    public async Task NearestReferenceTool_FunctionInvokingChatClient_InvalidArguments_FeedsErrorBackToModel()
    {
        FunctionResultContent? capturedResult = null;
        var callCount = 0;

        var fake = new FakeChatClient((messages, _, _) =>
        {
            callCount++;
            if (callCount == 1)
            {
                return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant,
                [
                    new FunctionCallContent("call-bad", SpaceOpsAIFunctions.NearestReferenceToolName, new Dictionary<string, object?>
                    {
                        ["query"] = new[] { 1f, 0f },
                        ["referenceLabelIndices"] = new[] { 0, 1 },
                        ["referencesFlat"] = new[] { 1f, 0f, 0f },
                        ["labels"] = new[] { "a", "b" },
                    })
                ])));
            }

            capturedResult = messages.SelectMany(m => m.Contents).OfType<FunctionResultContent>().Single();
            return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, "Tool arguments were invalid.")));
        });

        var tool = SpaceOpsAIFunctions.CreateNearestReferenceTool();
        using var loop = new FunctionInvokingChatClient(fake)
        {
            MaximumIterationsPerRequest = 3,
        };

        var response = await loop.GetResponseAsync(
            [new ChatMessage(ChatRole.User, "Bad args")],
            new ChatOptions { Tools = [tool] });

        Assert.That(callCount, Is.EqualTo(2));
        Assert.That(response.Messages.Any(m => m.Contents.OfType<FunctionCallContent>().Any(c => c.Name == SpaceOpsAIFunctions.NearestReferenceToolName)), Is.True);
        Assert.That(response.Messages.Any(m => m.Role == ChatRole.Tool), Is.True);

        Assert.That(capturedResult, Is.Not.Null);
        Assert.That(capturedResult!.CallId, Is.EqualTo("call-bad"));
        Assert.That(capturedResult.Exception, Is.TypeOf<ArgumentException>());
        Assert.That(capturedResult.Exception!.Message, Does.Contain("not a multiple of vector dimension 2"));
        Assert.That(capturedResult.Result?.ToString(), Is.EqualTo("Error: Function failed."));
        Assert.That(capturedResult.Result?.ToString(), Does.Not.Contain("not a multiple of vector dimension"));

        var finalAssistant = response.Messages.LastOrDefault(m => m.Role == ChatRole.Assistant && !m.Contents.OfType<FunctionCallContent>().Any());
        Assert.That(finalAssistant, Is.Not.Null);
        Assert.That(finalAssistant!.Text, Is.EqualTo("Tool arguments were invalid."));
    }

    static ReadOnlyMemory<float>[] Rows(float[] flat, int dimensions)
    {
        var rows = new ReadOnlyMemory<float>[flat.Length / dimensions];
        for (int i = 0; i < rows.Length; i++)
            rows[i] = flat.AsMemory(i * dimensions, dimensions);
        return rows;
    }

    static JsonElement ToJson(object? value) =>
        value is JsonElement element ? element : JsonSerializer.SerializeToElement(value);
}
