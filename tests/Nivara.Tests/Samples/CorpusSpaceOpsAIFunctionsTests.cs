using Microsoft.Extensions.AI;
using Nivara.AI;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Samples;

[TestFixture]
public sealed class CorpusSpaceOpsAIFunctionsTests
{
    const string Embedding = "Embedding";

    [Test]
    public void CreateAll_ExposesExpectedToolNames()
    {
        var (frame, embed) = BuildCorpus();
        var tools = CorpusSpaceOpsAIFunctions.CreateAll(frame, embed);

        Assert.That(tools.Select(t => t.Name), Is.EquivalentTo(new[]
        {
            CorpusSpaceOpsAIFunctions.CheckQueryInScopeToolName,
            CorpusSpaceOpsAIFunctions.FindOutlierChunksToolName,
            CorpusSpaceOpsAIFunctions.NearestDocSectionToolName,
            CorpusSpaceOpsAIFunctions.CompareCorpusShiftToolName
        }));
    }

    [Test]
    public async Task CreateAll_OptionsOverload_UsesConfiguredDefaults()
    {
        var (frame, embed) = BuildCorpus();
        var tools = CorpusSpaceOpsAIFunctions.CreateAll(frame, embed, new CorpusSpaceOpsOptions
        {
            DefaultTopN = 1
        });

        var outliers = tools.Single(t => t.Name == CorpusSpaceOpsAIFunctions.FindOutlierChunksToolName);
        var result = await outliers.InvokeAsync(new AIFunctionArguments { ["k"] = 1 }); // topN omitted -> uses DefaultTopN=1

        var json = JsonSerializer.Serialize(result);
        using var doc = JsonDocument.Parse(json);
        Assert.That(doc.RootElement.GetProperty("items").GetArrayLength(), Is.EqualTo(1));
    }

    [Test]
    public async Task CheckQueryInScope_UsesEmbeddingAndReturnsMembershipResult()
    {
        var (frame, embed) = BuildCorpus();
        var tool = CorpusSpaceOpsAIFunctions.CreateCheckQueryInScopeTool(frame, embed);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["query"] = "docs question",
            ["k"] = 1,
            ["quantile"] = 1.0
        });

        var membership = ReadResult<MembershipResult>(result);
        Assert.That(membership, Is.Not.Null);
        Assert.That(membership!.IsMember, Is.True);
        Assert.That(membership.Distance, Is.EqualTo(0d).Within(1e-9));
        Assert.That(membership.Semantics, Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task FindOutlierChunks_ReadsMetadataFromFrameColumns()
    {
        var (frame, embed) = BuildCorpus();
        var tool = CorpusSpaceOpsAIFunctions.CreateFindOutlierChunksTool(frame, defaultTopN: 2);

        var result = await tool.InvokeAsync(new AIFunctionArguments { ["k"] = 1, ["topN"] = 1 });

        var json = JsonSerializer.Serialize(result);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var items = root.GetProperty("items");
        Assert.That(items.GetArrayLength(), Is.EqualTo(1));
        var first = items[0];
        Assert.That(first.GetProperty("chunkId").GetString(), Is.EqualTo("docs-1"));
        Assert.That(first.GetProperty("source").GetString(), Is.EqualTo("corpus/guide.md"));
        Assert.That(first.GetProperty("title").GetString(), Is.EqualTo("Guide"));
        Assert.That(first.GetProperty("aclGroup").GetString(), Is.EqualTo("docs"));
        Assert.That(first.GetProperty("score").GetDouble(), Is.GreaterThan(1.0));
        Assert.That(root.GetProperty("semantics").GetString(), Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task NearestDocSection_RoutesQueryToAclGroupWithMargin()
    {
        var (frame, embed) = BuildCorpus();
        var tool = CorpusSpaceOpsAIFunctions.CreateNearestDocSectionTool(frame, embed);

        var result = await tool.InvokeAsync(new AIFunctionArguments { ["query"] = "adr question", ["distance"] = "cosine" });

        var nearest = ReadResult<NearestReferenceResult>(result);
        Assert.That(nearest, Is.Not.Null);
        Assert.That(nearest!.Label, Is.EqualTo("adr"));
        Assert.That(nearest.Margin, Is.GreaterThan(0d));
        Assert.That(nearest.Semantics, Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task CompareCorpusShift_ReportsShiftBetweenDifferentGroups()
    {
        var (frame, _) = BuildCorpus();
        var tool = CorpusSpaceOpsAIFunctions.CreateCompareCorpusShiftTool(frame);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["groupA"] = "docs",
            ["groupB"] = "adr",
            ["permutations"] = 99,
            ["seed"] = 42,
            ["alpha"] = 0.2,
            ["bandwidth"] = 1.0
        });

        var shift = ReadResult<PopulationShiftResult>(result);
        Assert.That(shift, Is.Not.Null);
        Assert.That(shift!.EffectSize, Is.GreaterThan(0d));
        Assert.That(shift.PValue, Is.GreaterThanOrEqualTo(0d).And.LessThanOrEqualTo(1d));
        Assert.That(shift.Permutations, Is.EqualTo(99));
        Assert.That(shift.Semantics, Does.Contain("p-value is not P(shifted)"));
    }

    static (NivaraFrame Frame, Func<string, CancellationToken, Task<float[]?>> Embed) BuildCorpus()
    {
        var frame = NivaraFrame.Create(
            ("ChunkId", (IColumn)NivaraColumn.Create(new[] { "docs-1", "docs-2", "adr-1", "adr-2" })),
            ("Source", (IColumn)NivaraColumn.Create(new[] { "corpus/guide.md", "corpus/guide.md", "corpus/adr/001.md", "corpus/adr/001.md" })),
            ("Title", (IColumn)NivaraColumn.Create(new[] { "Guide", "Guide", "ADR 1", "ADR 1" })),
            ("AclGroup", (IColumn)NivaraColumn.Create(new[] { "docs", "docs", "adr", "adr" })),
            ("Content", (IColumn)NivaraColumn.Create(new[] { "a", "b", "c", "d" })),
            (Embedding, (IColumn)NivaraColumn.Create(new[]
            {
                new float[] { 1f, 0f, 0f },
                new float[] { 0f, 0f, 1f },
                new float[] { 0f, 1f, 0f },
                new float[] { 0f, 0.9f, 0.1f }
            })));

        return (frame, EmbedAsync);
    }

    static Task<float[]?> EmbedAsync(string text, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        float[] vector = text.Contains("adr", StringComparison.OrdinalIgnoreCase)
            ? [0f, 1f, 0f]
            : text.Contains("outlier", StringComparison.OrdinalIgnoreCase)
                ? [0f, 0f, 1f]
                : [1f, 0f, 0f];
        return Task.FromResult<float[]?>(vector);
    }

    static T? ReadResult<T>(object? result) where T : class
    {
        if (result is T typed)
            return typed;
        if (result is JsonElement element)
            return element.Deserialize<T>(new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
        var json = JsonSerializer.Serialize(result);
        return JsonSerializer.Deserialize<T>(json, new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
    }
}
