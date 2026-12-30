using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Chat.Shared;
using NUnit.Framework;

namespace Nivara.Tests.Chat;

[TestFixture]
public sealed class CausalLmChatClientBaseStreamingTests
{
    [Test]
    public async Task GetStreamingResponseAsync_YieldsTokensIncrementally_BeforeGenerationCompletes()
    {
        var client = new FakeStreamingClient(1, 2, 3);

        await using var enumerator = client.GetStreamingResponseAsync([new ChatMessage(ChatRole.User, "hi")]).GetAsyncEnumerator();

        Assert.That(await enumerator.MoveNextAsync(), Is.True);
        Assert.That(enumerator.Current.Text, Is.EqualTo("<1>"));
        Assert.That(client.YieldedCount, Is.EqualTo(1), "first streamed token must be observed before generating remaining tokens");

        Assert.That(await enumerator.MoveNextAsync(), Is.True);
        Assert.That(enumerator.Current.Text, Is.EqualTo("<2>"));
        Assert.That(client.YieldedCount, Is.EqualTo(2));

        Assert.That(await enumerator.MoveNextAsync(), Is.True);
        Assert.That(enumerator.Current.Text, Is.EqualTo("<3>"));
        Assert.That(client.YieldedCount, Is.EqualTo(3));

        Assert.That(await enumerator.MoveNextAsync(), Is.False);
    }

    sealed class FakeStreamingClient : CausalLmChatClientBase
    {
        readonly int[] ids;

        public FakeStreamingClient(params int[] ids)
            : base(0f, 1f, 128, false, new Random(0))
        {
            this.ids = ids;
        }

        public int YieldedCount { get; private set; }

        public override ChatClientMetadata? Metadata => new("test");

        protected override IEnumerable<int> GenerateIds(IEnumerable<ChatMessage> messages, CancellationToken cancellationToken)
        {
            foreach (var id in ids)
            {
                YieldedCount++;
                yield return id;
            }
        }

        protected override string RenderPrompt(IEnumerable<ChatMessage> messages) => string.Empty;
        protected override IReadOnlyList<int> Encode(string prompt) => Array.Empty<int>();
        protected override string DecodeToken(int tokenId) => $"<{tokenId}>";
        protected override string DecodeAll(IReadOnlyList<int> ids) => string.Concat(ids.Select(i => $"<{i}>"));
        protected override CausalLmOps BuildOps() => throw new NotSupportedException();
    }
}
