using Microsoft.Extensions.AI;
using Nivara;
using Nivara.AI;
using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Samples;

[TestFixture]
public class RagSpaceOpsToolsTests
{
    static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    static T? ReadResult<T>(object? result) where T : class
    {
        if (result is T typed)
            return typed;
        if (result is JsonElement element)
            return element.Deserialize<T>(JsonOptions);
        if (result is null)
            return null;
        return JsonSerializer.Deserialize<T>(JsonSerializer.Serialize(result), JsonOptions);
    }
    [Test]
    public void CreateAll_ReturnsFourCorpusBoundTools_WithCaveatedDescriptions()
    {
        var (frame, chunks) = BuildCorpus();

        var tools = RagSpaceOpsTools.CreateAll(frame, chunks, EmbedAsync, defaultTopN: 2);

        Assert.That(tools.Select(t => t.Name), Is.EquivalentTo(new[]
        {
            RagSpaceOpsTools.CheckQueryInScopeToolName,
            RagSpaceOpsTools.FindOutlierChunksToolName,
            RagSpaceOpsTools.NearestDocSectionToolName,
            RagSpaceOpsTools.CompareCorpusShiftToolName
        }));

        foreach (var tool in tools)
        {
            Assert.That(tool.Description, Does.Contain("not a posterior").IgnoreCase, tool.Name);
            Assert.That(tool.JsonSchema.GetProperty("type").GetString(), Is.EqualTo("object"));
        }

        Assert.That(tools.Single(t => t.Name == RagSpaceOpsTools.CompareCorpusShiftToolName).Description,
            Does.Contain("p-value is not P(shifted)"));
        Assert.That(tools.Single(t => t.Name == RagSpaceOpsTools.FindOutlierChunksToolName).Description,
            Does.Contain("Larger means more isolated"));
    }

    [Test]
    public async Task CheckQueryInScope_UsesEmbeddingAndReturnsMembershipResult()
    {
        var (frame, chunks) = BuildCorpus();
        var tool = RagSpaceOpsTools.CreateCheckQueryInScopeTool(frame, EmbedAsync);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["query"] = "docs question",
            ["k"] = 1,
            ["quantile"] = 1.0
        });

        var membership = ReadResult<MembershipResult>(result);
        Assert.That(membership, Is.Not.Null, $"Actual type: {result?.GetType().FullName ?? "null"}");
        Assert.That(membership!.IsMember, Is.True);
        Assert.That(membership.Distance, Is.EqualTo(0d).Within(1e-9));
        Assert.That(membership.Semantics, Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task FindOutlierChunks_ReturnsMostIsolatedChunkFirst()
    {
        var (frame, chunks) = BuildCorpus();
        var tool = RagSpaceOpsTools.CreateFindOutlierChunksTool(frame, chunks, defaultTopN: 2);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["k"] = 1,
            ["topN"] = 1
        });

        var json = JsonSerializer.Serialize(result);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        Assert.That(root.GetProperty("semantics").GetString(), Does.Contain("not a posterior").IgnoreCase);
        var items = root.GetProperty("items");
        Assert.That(items.GetArrayLength(), Is.EqualTo(1));
        var first = items[0];
        Assert.That(first.GetProperty("rank").GetInt32(), Is.EqualTo(1));
        Assert.That(first.GetProperty("aclGroup").GetString(), Is.EqualTo("outlier"));
        Assert.That(first.GetProperty("chunkId").GetString(), Is.EqualTo("outlier-1"));
        Assert.That(first.GetProperty("score").GetDouble(), Is.GreaterThan(1.0));
    }

    [Test]
    public async Task NearestDocSection_RoutesQueryToAclGroupWithMargin()
    {
        var (frame, chunks) = BuildCorpus();
        var tool = RagSpaceOpsTools.CreateNearestDocSectionTool(frame, EmbedAsync);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["query"] = "adr question",
            ["distance"] = "cosine"
        });

        var nearest = ReadResult<NearestReferenceResult>(result);
        Assert.That(nearest, Is.Not.Null, $"Actual type: {result?.GetType().FullName ?? "null"}");
        Assert.That(nearest!.Label, Is.EqualTo("adr"));
        Assert.That(nearest.Margin, Is.GreaterThan(0d));
        Assert.That(nearest.Semantics, Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task CompareCorpusShift_ReportsShiftBetweenDifferentGroups()
    {
        var (frame, chunks) = BuildCorpus();
        var tool = RagSpaceOpsTools.CreateCompareCorpusShiftTool(frame);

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
        Assert.That(shift, Is.Not.Null, $"Actual type: {result?.GetType().FullName ?? "null"}");
        Assert.That(shift!.EffectSize, Is.GreaterThan(0d));
        Assert.That(shift.PValue, Is.GreaterThanOrEqualTo(0d).And.LessThanOrEqualTo(1d));
        Assert.That(shift.Semantics, Does.Contain("p-value is not P(shifted)"));
    }

    [Test]
    public async Task CreateAll_FiltersNullEmbeddingsAndKeepsChunkAlignment()
    {
        var (frame, chunks) = BuildCorpusWithNullEmbedding();

        var tools = RagSpaceOpsTools.CreateAll(frame, chunks, EmbedAsync, defaultTopN: 2);
        var outliers = tools.Single(t => t.Name == RagSpaceOpsTools.FindOutlierChunksToolName);

        var result = await outliers.InvokeAsync(new AIFunctionArguments { ["k"] = 1, ["topN"] = 10 });
        var json = JsonSerializer.Serialize(result);
        using var doc = JsonDocument.Parse(json);
        var items = doc.RootElement.GetProperty("items");
        Assert.That(items.GetArrayLength(), Is.EqualTo(3));
        var ids = items.EnumerateArray().Select(x => x.GetProperty("chunkId").GetString()).ToArray();
        Assert.That(ids, Does.Not.Contain("null-1"));
    }

    [Test]
    public async Task CompareCorpusShift_UnknownGroup_ThrowsClearError()
    {
        var (frame, _) = BuildCorpus();
        var tool = RagSpaceOpsTools.CreateCompareCorpusShiftTool(frame);

        var ex = await Assert.ThrowsAsync<ArgumentException>(async () => await tool.InvokeAsync(new AIFunctionArguments
        {
            ["groupA"] = "docs",
            ["groupB"] = "missing"
        }));

        Assert.That(ex!.Message, Does.Contain("missing"));
    }

    [Test]
    public void CreateAll_NoUsableRows_ThrowsClearError()
    {
        var frame = NivaraFrame.Create(
            ("ChunkId", NivaraColumn.Create(new[] { "a" })),
            ("Source", NivaraColumn.Create(new[] { "corpus/a.md" })),
            ("Title", NivaraColumn.Create(new[] { "A" })),
            ("AclGroup", NivaraColumn.Create(new[] { "docs" })),
            ("Content", NivaraColumn.Create(new[] { "text" })),
            ("Embedding", NivaraColumn.Create(new float[]?[] { null })));
        var chunks = new[] { new RagChunk("a", "corpus/a.md", "A", "A", "docs", "text") };

        var ex = Assert.Throws<InvalidOperationException>(() => RagSpaceOpsTools.CreateAll(frame, chunks, EmbedAsync));
        Assert.That(ex!.Message, Does.Contain("non-null embeddings"));
    }

    static Task<float[]?> EmbedAsync(string text, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        float[] vector = text.Contains("adr", StringComparison.OrdinalIgnoreCase)
            ? [1f, 0f, 0f]
            : text.Contains("outlier", StringComparison.OrdinalIgnoreCase)
                ? [0f, 0f, 1f]
                : [0f, 1f, 0f];
        return Task.FromResult<float[]?>(vector);
    }

    static (NivaraFrame Frame, IReadOnlyList<RagChunk> Chunks) BuildCorpus()
    {
        var chunks = new List<RagChunk>
        {
            new("docs-1", "corpus/A.md", "A", "A", "docs", "alpha"),
            new("docs-2", "corpus/B.md", "B", "B", "docs", "beta"),
            new("adr-1", "corpus/adr/001.md", "ADR 1", "ADR 1", "adr", "decision"),
            new("adr-2", "corpus/adr/002.md", "ADR 2", "ADR 2", "adr", "decision2"),
            new("outlier-1", "notes/weird.md", "Weird", "Weird", "outlier", "zzz"),
        };

        var frame = NivaraFrame.Create(
            ("ChunkId", NivaraColumn.Create(chunks.Select(c => c.ChunkId).ToArray())),
            ("Source", NivaraColumn.Create(chunks.Select(c => c.Source).ToArray())),
            ("Title", NivaraColumn.Create(chunks.Select(c => c.Title).ToArray())),
            ("SectionPath", NivaraColumn.Create(chunks.Select(c => c.SectionPath).ToArray())),
            ("AclGroup", NivaraColumn.Create(chunks.Select(c => c.AclGroup).ToArray())),
            ("Content", NivaraColumn.Create(chunks.Select(c => c.Content).ToArray())),
            ("Embedding", NivaraColumn.Create(new float[]?[]
            {
                [0f, 1f, 0f],
                [0f, 0.9f, 0.1f],
                [1f, 0f, 0f],
                [0.9f, 0.1f, 0f],
                [0f, 0f, 1f]
            })));

        return (frame, chunks);
    }

    static (NivaraFrame Frame, IReadOnlyList<RagChunk> Chunks) BuildCorpusWithNullEmbedding()
    {
        var chunks = new List<RagChunk>
        {
            new("docs-1", "corpus/A.md", "A", "A", "docs", "alpha"),
            new("null-1", "corpus/N.md", "N", "N", "docs", "null"),
            new("adr-1", "corpus/adr/001.md", "ADR 1", "ADR 1", "adr", "decision"),
            new("outlier-1", "notes/weird.md", "Weird", "Weird", "outlier", "zzz"),
        };

        var frame = NivaraFrame.Create(
            ("ChunkId", NivaraColumn.Create(chunks.Select(c => c.ChunkId).ToArray())),
            ("Source", NivaraColumn.Create(chunks.Select(c => c.Source).ToArray())),
            ("Title", NivaraColumn.Create(chunks.Select(c => c.Title).ToArray())),
            ("SectionPath", NivaraColumn.Create(chunks.Select(c => c.SectionPath).ToArray())),
            ("AclGroup", NivaraColumn.Create(chunks.Select(c => c.AclGroup).ToArray())),
            ("Content", NivaraColumn.Create(chunks.Select(c => c.Content).ToArray())),
            ("Embedding", NivaraColumn.Create(new float[]?[]
            {
                [0f, 1f, 0f],
                null,
                [1f, 0f, 0f],
                [0f, 0f, 1f]
            })));

        return (frame, chunks);
    }
}
