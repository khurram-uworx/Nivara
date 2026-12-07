using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.VectorData;
using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AI;

/// <summary>
/// Tests for mapping Nivara embedding-frame rows to Microsoft.Extensions.VectorData record collections.
/// </summary>
[TestFixture]
public class NivaraVectorDataExtensionsTests
{
    const string Embedding = "Embedding";

    sealed class TestRecord
    {
        [VectorStoreKey]
        public string Key { get; set; } = string.Empty;

        [VectorStoreData]
        public string Text { get; set; } = string.Empty;

        [VectorStoreVector(2)]
        public ReadOnlyMemory<float> Vector { get; set; }
    }

    static NivaraFrame EmbeddingFrame(params float[]?[] vectors)
    {
        var rows = new float[vectors.Length][];
        for (var i = 0; i < vectors.Length; i++)
            rows[i] = vectors[i]!;

        return NivaraFrame.Create(
            ("Id", (IColumn)NivaraColumn<string>.Create(Enumerable.Range(0, vectors.Length).Select(i => $"id-{i}").ToArray())),
            ("Text", (IColumn)NivaraColumn<string>.Create(Enumerable.Range(0, vectors.Length).Select(i => $"text-{i}").ToArray())),
            (Embedding, (IColumn)NivaraColumn<float[]>.Create(rows)));
    }

    static (InMemoryVectorStore Store, VectorStoreCollection<string, TestRecord> Collection) CreateCollection(string name = "docs")
    {
        var store = new InMemoryVectorStore();
        var collection = store.GetCollection<string, TestRecord>(name);
        return (store, collection);
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_MapsRowsAndUpserts()
    {
        var frame = EmbeddingFrame([1f, 0f], [0f, 1f]);
        var (store, collection) = CreateCollection();
        await collection.EnsureCollectionExistsAsync();

        var upserted = await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord
        {
            Key = frame.GetColumn<string>("Id")[row],
            Text = frame.GetColumn<string>("Text")[row],
            Vector = frame.GetColumn<float[]>(Embedding)[row]
        });

        Assert.That(upserted, Is.EqualTo(2));
        var first = await collection.GetAsync("id-0");
        Assert.That(first, Is.Not.Null);
        Assert.That(first!.Text, Is.EqualTo("text-0"));
        Assert.That(first.Vector.ToArray(), Is.EqualTo(new[] { 1f, 0f }));

        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_DefaultSkipsNullEmbeddingRows()
    {
        var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f]);
        var (store, collection) = CreateCollection();
        await collection.EnsureCollectionExistsAsync();

        var upserted = await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord
        {
            Key = frame.GetColumn<string>("Id")[row],
            Text = frame.GetColumn<string>("Text")[row],
            Vector = frame.GetColumn<float[]>(Embedding).IsNull(row) ? default : frame.GetColumn<float[]>(Embedding)[row]
        });

        Assert.That(upserted, Is.EqualTo(2));
        Assert.That(await collection.GetAsync("id-0"), Is.Not.Null);
        Assert.That(await collection.GetAsync("id-1"), Is.Null);
        Assert.That(await collection.GetAsync("id-2"), Is.Not.Null);

        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_ThrowPolicy_ThrowsOnNullEmbeddingRow()
    {
        var frame = EmbeddingFrame([1f, 0f], null);
        var (store, collection) = CreateCollection();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord
            {
                Key = frame.GetColumn<string>("Id")[row],
                Text = frame.GetColumn<string>("Text")[row],
                Vector = default
            }, nullRowPolicy: NullEmbeddingRowPolicy.Throw));

        Assert.That(ex!.Message, Does.Contain("Row 1"));
        Assert.That(ex.Message, Does.Contain("null embedding"));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_DimensionMismatch_ThrowsWithRow()
    {
        var frame = EmbeddingFrame([1f, 0f], [1f, 2f, 3f]);
        var (store, collection) = CreateCollection();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord
            {
                Key = frame.GetColumn<string>("Id")[row],
                Vector = frame.GetColumn<float[]>(Embedding)[row]
            }));

        Assert.That(ex!.Message, Does.Contain("Row 1"));
        Assert.That(ex.Message, Does.Contain("2").And.Contain("3"));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_AllNullWithoutDimension_Throws()
    {
        var frame = EmbeddingFrame(null, null);
        var (store, collection) = CreateCollection();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord { Key = $"id-{row}" }));

        Assert.That(ex!.Message, Does.Contain("dimension cannot be inferred"));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_AllNullWithExplicitDimensionAndSkip_UpsertsNone()
    {
        var frame = EmbeddingFrame(null, null);
        var (store, collection) = CreateCollection();
        await collection.EnsureCollectionExistsAsync();

        var upserted = await collection.UpsertEmbeddingFrameAsync(frame,
            row => new TestRecord { Key = $"id-{row}" },
            dimension: 2);

        Assert.That(upserted, Is.EqualTo(0));
        Assert.That(await collection.GetAsync("id-0"), Is.Null);
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_ExplicitDimensionMismatch_Throws()
    {
        var frame = EmbeddingFrame([1f, 0f, 2f]);
        var (store, collection) = CreateCollection();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame,
                row => new TestRecord { Key = $"id-{row}", Vector = frame.GetColumn<float[]>(Embedding)[row] },
                dimension: 2));

        Assert.That(ex!.Message, Does.Contain("dimension 3"));
        Assert.That(ex.Message, Does.Contain("2 was specified"));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_EmptyFrame_UpsertsNone()
    {
        var frame = EmbeddingFrame();
        var (store, collection) = CreateCollection();
        await collection.EnsureCollectionExistsAsync();

        var upserted = await collection.UpsertEmbeddingFrameAsync(frame,
            row => new TestRecord { Key = $"id-{row}" },
            dimension: 2);

        Assert.That(upserted, Is.EqualTo(0));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_NullCollection_Throws()
    {
        var frame = EmbeddingFrame([1f, 0f]);

        await Assert.ThrowsAsync<ArgumentNullException>(async () =>
            await NivaraVectorDataExtensions.UpsertEmbeddingFrameAsync<string, TestRecord>(null!, frame, _ => new TestRecord()));
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_NullFrame_Throws()
    {
        var (_, collection) = CreateCollection();

        await Assert.ThrowsAsync<ArgumentNullException>(async () =>
            await collection.UpsertEmbeddingFrameAsync<string, TestRecord>(null!, _ => new TestRecord()));
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_NullFactory_Throws()
    {
        var frame = EmbeddingFrame([1f, 0f]);
        var (_, collection) = CreateCollection();

        await Assert.ThrowsAsync<ArgumentNullException>(async () =>
            await collection.UpsertEmbeddingFrameAsync<string, TestRecord>(frame, null!));
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_UndefinedPolicy_Throws()
    {
        var frame = EmbeddingFrame([1f, 0f]);
        var (_, collection) = CreateCollection();

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord { Key = $"id-{row}" }, nullRowPolicy: (NullEmbeddingRowPolicy)99));
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_NullRecordFactoryResult_Throws()
    {
        var frame = EmbeddingFrame([1f, 0f]);
        var (store, collection) = CreateCollection();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(async () =>
            await collection.UpsertEmbeddingFrameAsync(frame, _ => null!));

        Assert.That(ex!.Message, Does.Contain("returned null"));
        store.Dispose();
    }

    [Test]
    public async Task UpsertEmbeddingFrameAsync_ThenSearch_FindsNearestRecord()
    {
        var frame = NivaraFrame.Create(
            ("Id", (IColumn)NivaraColumn<string>.Create(["a", "b", "c"])),
            ("Text", (IColumn)NivaraColumn<string>.Create(["alpha", "beta", "gamma"])),
            (Embedding, (IColumn)NivaraColumn<float[]>.Create(new float[][] { [1f, 0f], [0f, 1f], [0.9f, 0.1f] })));

        var (store, collection) = CreateCollection("search-docs");
        await collection.EnsureCollectionExistsAsync();

        await collection.UpsertEmbeddingFrameAsync(frame, row => new TestRecord
        {
            Key = frame.GetColumn<string>("Id")[row],
            Text = frame.GetColumn<string>("Text")[row],
            Vector = frame.GetColumn<float[]>(Embedding)[row]
        });

        var results = new List<VectorSearchResult<TestRecord>>();
        await foreach (var result in collection.SearchAsync(new ReadOnlyMemory<float>([1f, 0f]), 2))
            results.Add(result);

        Assert.That(results.Count, Is.EqualTo(2));
        Assert.That(results[0].Record.Key, Is.EqualTo("a"));
        Assert.That(results.Select(r => r.Record.Key), Does.Contain("c"));

        store.Dispose();
    }
}
