using Nivara.Expressions;
using Nivara.Helpers;
using Nivara.IO;
using Nivara.Operations;
using Nivara.Query;
using NUnit.Framework;

namespace Nivara.Tests.Execution;

[TestFixture]
public class RowGroupGatherTests
{
    [Test]
    public void EmptyMiddleChunk_DoesNotEndTheScan()
    {
        var source = new HoleSource();
        ColumnFilterHelper.ResetReflectionInvokeCount();
        using var query = new QueryFrame(source)
            .Where(ColumnExpressions.Col("A") >= ColumnExpressions.Lit(1))
            .Where(ColumnExpressions.Col("A") <= ColumnExpressions.Lit(10))
            .Sort("A", SortDirection.Ascending);
        using var result = query.Collect();

        Assert.That(source.ChunksRead, Is.EqualTo(new[] { 0, 1, 2 }));
        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(result.GetColumn<int>("A").ToArray(), Is.EqualTo(new[] { 1, 2, 3 }));
        Assert.That(result.GetColumn<string>("S").ToArray(), Is.EqualTo(new[] { "a", "b", "c" }));

        var line = query.GetExecutionDiagnostics()?.PhaseLine ?? "";
        var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        Assert.That(parts.Count(p => p.StartsWith("Filter=", StringComparison.Ordinal)), Is.EqualTo(1), line);
        Assert.That(parts.Count(p => p.StartsWith("Sort=", StringComparison.Ordinal)), Is.EqualTo(1), line);
        Assert.That(line, Does.Contain("scan="));
    }

    [Test]
    public void TwoWhere_WithoutSort_AppendsSurvivorsFromLaterChunks()
    {
        var source = new HoleSource();
        ColumnFilterHelper.ResetReflectionInvokeCount();
        using var query = new QueryFrame(source)
            .Where(ColumnExpressions.Col("A") >= ColumnExpressions.Lit(1))
            .Where(ColumnExpressions.Col("A") <= ColumnExpressions.Lit(10));
        using var result = query.Collect();

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(result.GetColumn<int>("A").ToArray(), Is.EqualTo(new[] { 1, 3, 2 }));
        Assert.That(result.GetColumn<int>("A").TryGetSpan(out _), Is.True, "survivors are one flat column, not a chunk per row group");
        Assert.That(result.GetColumn<string>("S").ToArray(), Is.EqualTo(new[] { "a", "c", "b" }));
    }

    [Test]
    public void Parquet_TwoBoundsAndSort_GathersSurvivorsBeforeConcatenation()
    {
        var path = Path.Combine(Path.GetTempPath(), $"nivara-gather-{Guid.NewGuid():N}.parquet");
        try
        {
            var values = Enumerable.Range(0, 10)
                .Concat(Enumerable.Range(1000, 10))
                .Concat(Enumerable.Range(50, 10))
                .ToArray();
            var names = Enumerable.Range(0, 10).Select(i => $"L{i}")
                .Concat(Enumerable.Range(0, 10).Select(i => $"M{i}"))
                .Concat(Enumerable.Range(0, 10).Select(i => $"H{i}"))
                .ToArray();
            using (var frame = NivaraFrame.Create(
                ("Value", NivaraColumn.Create(values)),
                ("Name", NivaraColumn.Create(names))))
            {
                NivaraParquetWriter.WriteParquet(
                    frame,
                    path,
                    ParquetWriteOptions.Default.With(rowGroupSize: 10, compression: ParquetCompression.None));
            }

            ColumnFilterHelper.ResetReflectionInvokeCount();
            using var query = NivaraParquetReader.ScanAsQueryFrame(path)
                .Where(ColumnExpressions.Col("Value") >= ColumnExpressions.Lit(0))
                .Where(ColumnExpressions.Col("Value") <= ColumnExpressions.Lit(100))
                .Sort("Value", SortDirection.Ascending);
            using var result = query.Collect();

            Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
            Assert.That(result.RowCount, Is.EqualTo(20));
            Assert.That(result.GetColumn<int>("Value")[0], Is.EqualTo(0));
            Assert.That(result.GetColumn<int>("Value")[9], Is.EqualTo(9));
            Assert.That(result.GetColumn<int>("Value")[10], Is.EqualTo(50));
            Assert.That(result.GetColumn<int>("Value")[19], Is.EqualTo(59));
            Assert.That(result.GetColumn<string>("Name")[0], Is.EqualTo("L0"));
            Assert.That(result.GetColumn<string>("Name")[10], Is.EqualTo("H0"));
            Assert.That(result.GetColumn<string>("Name").ToArray(), Does.Not.Contain("M0"));

            var diagnostics = query.GetExecutionDiagnostics();
            Assert.That(diagnostics!.RowsRead, Is.EqualTo(20), "the middle row group cannot match either bound and must not be decoded");
            var line = diagnostics.PhaseLine;
            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            Assert.That(parts.Count(p => p.StartsWith("Filter=", StringComparison.Ordinal)), Is.EqualTo(1), line);
            Assert.That(parts.Count(p => p.StartsWith("Sort=", StringComparison.Ordinal)), Is.EqualTo(1), line);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    sealed class HoleSource : IQuerySource, ICountedChunkSource
    {
        public List<int> ChunksRead { get; } = [];

        public Schema Schema => new([("A", typeof(int)), ("S", typeof(string))]);

        public bool IsLazy => true;

        public bool CanReadInChunks => true;

        public int ChunkCount => 3;

        public IReadOnlyDictionary<string, IColumn> CreateEmptyColumns()
            => new Dictionary<string, IColumn>
            {
                ["A"] = NivaraColumn.Create(Array.Empty<int>()),
                ["S"] = NivaraColumn.Create(Array.Empty<string>())
            };

        public IReadOnlyDictionary<string, IColumn> Execute()
            => throw new InvalidOperationException("Row-group gather must not concatenate before filtering.");

        public IReadOnlyDictionary<string, IColumn> ReadChunk(int chunkIndex, int chunkSize)
        {
            ChunksRead.Add(chunkIndex);
            return chunkIndex switch
            {
                0 => Columns([1, 100], ["a", "drop"]),
                1 => new Dictionary<string, IColumn>(),
                2 => Columns([3, 2], ["c", "b"]),
                _ => new Dictionary<string, IColumn>()
            };
        }

        public ValueTask<IReadOnlyDictionary<string, IColumn>> ReadChunkAsync(
            int chunkIndex, int chunkSize, CancellationToken cancellationToken = default)
            => new(ReadChunk(chunkIndex, chunkSize));

        public void Dispose() { }

        static Dictionary<string, IColumn> Columns(int[] values, string[] labels)
            => new(StringComparer.OrdinalIgnoreCase)
            {
                ["A"] = NivaraColumn.Create(values),
                ["S"] = NivaraColumn.Create(labels)
            };
    }
}
