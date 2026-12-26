using Nivara.Storage;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Nivara.PerformanceTests;

/// <summary>
/// <c>--chunked-baseline</c> (aliases <c>--chunked</c>, <c>--chunked-vs-flat</c>):
/// establishes the one-copy cost baseline for chunked-vs-flat column operations
/// (#1076, follow-up to #862 / PR #1073) and the slice-allocation churn baseline
/// (#1093).
///
/// <para>The #1076 baseline measured chunked arithmetic that materialised one contiguous
/// copy per operand on first request, then ran the existing flat kernel. #2078 routed
/// the operations whose uncached ratio cleared 1.15 around that copy. The ratios recorded
/// in this project's README are that pre-kernel decision, not a live invariant. The probe
/// still measures cost against chunk count, operand count, and operation, using the
/// <c>TransposeKernelProbe</c> discipline: warm both routes, alternate which route is
/// measured first, report a distribution (wins + median ratio), never a single estimate.</para>
/// <para>Pure-slice cells (#1093) isolate <c>ChunkedColumn&lt;T&gt;.Slice</c>
/// allocation/structural churn from materialisation: a multi-chunk-spanning slice
/// allocates a temporary <c>List</c> plus a new <c>ChunkedColumn&lt;T&gt;</c>
/// (three arrays), while a single-chunk-result slice returns a zero-copy
/// <c>ColumnStorage&lt;T&gt;</c> view. Repeated-slice cells model streaming-window
/// churn.</para>
/// </summary>
static class ChunkedColumnProbe
{
    const int TotalN = 1_000_000;
    static readonly int[] ChunkCounts = [2, 8, 64];
    const int Rounds = 30;
    const int Warmups = 5;
    const double NoiseBand = 0.03;
    const int WindowSlices = 1024;
    const int WindowLen = 4096;

    sealed class Cell
    {
        public string Name = "";
        public int ChunkCount;
        public bool Nulls;
        public Action Flat = () => { };
        public Action Chunked = () => { };
    }

    static readonly List<Cell> s_cells = [];

    public static int Run()
    {
        Console.WriteLine("=== #1076/#1093 chunked-vs-flat baseline ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}");
        Console.WriteLine($"Interleaved design: {Rounds} A/B rounds per cell, first route alternates every round,");
        Console.WriteLine($"{Warmups} untimed warmups per route. A ratio > 1 means CHUNKED is SLOWER (one-copy/alloc cost).");
        Console.WriteLine($"Noise band: +/-{NoiseBand:P0}.");
        if (IsDebugBuild())
        {
            Console.WriteLine();
            Console.WriteLine("  *** DEBUG BUILD - numbers are NOT evidence. Run with -c Release.");
        }
        Console.WriteLine();

        BuildCells();

        foreach (int k in ChunkCounts)
        {
            Console.WriteLine($"########## {k} chunks (chunk length {TotalN / k:N0}) ##########");
            Console.WriteLine();
            foreach (Cell cell in s_cells.Where(c => c.ChunkCount == k))
            {
                RunCell(cell);
            }
        }

        Console.WriteLine("Legend: ratio = median(chunked ms) / median(flat ms). > 1 means chunked pays one-copy/alloc cost.");
        Console.WriteLine("  uncached                = fresh column each timed call (materialises on first read).");
        Console.WriteLine("  cached                  = instance reused, materialised copy already present (second call).");
        Console.WriteLine("  slice+op                = Slice() (no copy) followed by op (materialises the slice).");
        Console.WriteLine("  pure slice multi-chunk  = Slice() only; multi-chunk span allocates List + 3 arrays + ChunkedColumn (#1093).");
        Console.WriteLine("  pure slice single-chunk = Slice() only; single-chunk result is a ColumnStorage zero-copy view (#1093).");
        Console.WriteLine($"  repeated slice window   = {WindowSlices} sliding Slice() calls/round across a chunk boundary (#1093).");
        return 0;
    }

    static bool IsDebugBuild()
    {
#if DEBUG
        return true;
#else
        return false;
#endif
    }

    static void BuildCells()
    {
        s_cells.Clear();
        foreach (int k in ChunkCounts)
        {
            int chunkLength = TotalN / k;
            ColumnStorage<int>[] chunksNN = MakeChunks(k, nulls: false);
            ColumnStorage<int>[] chunksNull = MakeChunks(k, nulls: true);

            int[] flatDataNN = MakeData(TotalN, nulls: false).data;
            (int[] flatDataNull, bool[] flatMaskNull) = MakeData(TotalN, nulls: true);

            ColumnStorage<int> flatStoreNN = new ColumnStorage<int>(flatDataNN);
            ColumnStorage<int> flatStoreNN2 = new ColumnStorage<int>(flatDataNN);
            ColumnStorage<int> flatStoreNull = new ColumnStorage<int>(new ReadOnlyMemory<int>(flatDataNull), new ReadOnlyMemory<bool>(flatMaskNull));

            // Cached instances: distinct objects so a two-operand op materialises both.
            NivaraColumn<int> flatCachedA = NivaraColumn.Create(flatDataNN);
            NivaraColumn<int> flatCachedB = NivaraColumn.Create(flatDataNN);
            NivaraColumn<int> flatCachedNullA = NivaraColumn<int>.CreateFromSpans(flatDataNull, flatMaskNull);
            NivaraColumn<int> flatCachedNullB = NivaraColumn<int>.CreateFromSpans(flatDataNull, flatMaskNull);

            NivaraColumn<int> chunkedCachedA = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN));
            NivaraColumn<int> chunkedCachedB = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN));
            NivaraColumn<int> chunkedCachedNullA = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNull));
            NivaraColumn<int> chunkedCachedNullB = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNull));

            // Materialise the cached instances once up front.
            _ = chunkedCachedA + 1;
            _ = chunkedCachedB + 1;
            _ = chunkedCachedNullA + 1;
            _ = chunkedCachedNullB + 1;
            _ = flatCachedA + 1;
            _ = flatCachedB + 1;
            _ = flatCachedNullA + 1;
            _ = flatCachedNullB + 1;

            // 1 operand, scalar, uncached (first materialisation each call)
            AddCell($"scalar add (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c + 1; },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c + 1; });
            AddCell($"scalar add (1 op) cached 2nd", k, false,
                flat: () => { _ = flatCachedA + 1; },
                chunked: () => { _ = chunkedCachedA + 1; });

            // 2 operands, column add
            AddCell($"column add (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a + b; },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a + b; });
            AddCell($"column add (2 ops) cached 2nd", k, false,
                flat: () => { _ = flatCachedA + flatCachedB; },
                chunked: () => { _ = chunkedCachedA + chunkedCachedB; });

            // equality (scalar 1 op, column 2 ops)
            AddCell($"equals scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.EqualTo(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.EqualTo(1); });
            AddCell($"equals scalar (1 op) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.EqualTo(1); },
                chunked: () => { _ = chunkedCachedA.EqualTo(1); });
            AddCell($"equals column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.EqualTo(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.EqualTo(b); });
            AddCell($"equals column (2 ops) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.EqualTo(flatCachedB); },
                chunked: () => { _ = chunkedCachedA.EqualTo(chunkedCachedB); });

            // greater-than
            AddCell($"greater-than scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.GreaterThan(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.GreaterThan(1); });
            AddCell($"greater-than scalar (1 op) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.GreaterThan(1); },
                chunked: () => { _ = chunkedCachedA.GreaterThan(1); });
            AddCell($"greater-than column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.GreaterThan(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.GreaterThan(b); });
            AddCell($"greater-than column (2 ops) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.GreaterThan(flatCachedB); },
                chunked: () => { _ = chunkedCachedA.GreaterThan(chunkedCachedB); });

            // less-than
            AddCell($"less-than scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.LessThan(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.LessThan(1); });
            AddCell($"less-than scalar (1 op) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.LessThan(1); },
                chunked: () => { _ = chunkedCachedA.LessThan(1); });
            AddCell($"less-than column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.LessThan(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.LessThan(b); });
            AddCell($"less-than column (2 ops) cached 2nd", k, false,
                flat: () => { _ = flatCachedA.LessThan(flatCachedB); },
                chunked: () => { _ = chunkedCachedA.LessThan(chunkedCachedB); });

            // Siblings left on the slow path by the first #2078 decision. Uncached only.
            // Column divide uses a constant 2, because the identity data contains 0.
            var twos = new int[TotalN];
            Array.Fill(twos, 2);
            var flatTwos = new ColumnStorage<int>(twos);
            var chunksTwos = new ColumnStorage<int>[k];
            for (int ci = 0; ci < k; ci++)
            {
                var chunkTwos = new int[chunkLength];
                Array.Fill(chunkTwos, 2);
                chunksTwos[ci] = new ColumnStorage<int>(chunkTwos);
            }

            AddCell($"multiply scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.Multiply(2); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.Multiply(2); });
            AddCell($"multiply column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatTwos); _ = a.Multiply(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksTwos)); _ = a.Multiply(b); });
            AddCell($"subtract scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.Subtract(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.Subtract(1); });
            AddCell($"subtract column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.Subtract(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.Subtract(b); });
            AddCell($"divide scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.Divide(2); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.Divide(2); });
            AddCell($"divide column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatTwos); _ = a.Divide(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksTwos)); _ = a.Divide(b); });
            AddCell($"not-equal scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.NotEqualTo(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.NotEqualTo(1); });
            AddCell($"not-equal column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.NotEqualTo(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.NotEqualTo(b); });
            AddCell($"gte scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.GreaterThanOrEqual(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.GreaterThanOrEqual(1); });
            AddCell($"gte column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.GreaterThanOrEqual(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.GreaterThanOrEqual(b); });
            AddCell($"lte scalar (1 op) uncached", k, false,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNN); _ = c.LessThanOrEqual(1); },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = c.LessThanOrEqual(1); });
            AddCell($"lte column (2 ops) uncached", k, false,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNN); var b = new NivaraColumn<int>(flatStoreNN2); _ = a.LessThanOrEqual(b); },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNN)); _ = a.LessThanOrEqual(b); });

            // Null-bearing operands (mask copy path): scalar + column add.
            AddCell($"scalar add w/ nulls (1 op) uncached", k, true,
                flat: () => { var c = new NivaraColumn<int>(flatStoreNull); _ = c + 1; },
                chunked: () => { var c = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNull)); _ = c + 1; });
            AddCell($"scalar add w/ nulls (1 op) cached 2nd", k, true,
                flat: () => { _ = flatCachedNullA + 1; },
                chunked: () => { _ = chunkedCachedNullA + 1; });
            AddCell($"column add w/ nulls (2 ops) uncached", k, true,
                flat: () => { var a = new NivaraColumn<int>(flatStoreNull); var b = new NivaraColumn<int>(flatStoreNull); _ = a + b; },
                chunked: () => { var a = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNull)); var b = new NivaraColumn<int>(new ChunkedColumn<int>(chunksNull)); _ = a + b; });
            AddCell($"column add w/ nulls (2 ops) cached 2nd", k, true,
                flat: () => { _ = flatCachedNullA + flatCachedNullB; },
                chunked: () => { _ = chunkedCachedNullA + chunkedCachedNullB; });

            // Slice then op (no materialisation yet).
            int sliceStart = TotalN / 4;
            int sliceLength = TotalN / 2;
            AddCell($"slice+scalar add (uncached)", k, false,
                flat: () => { var s = flatCachedA.Slice(sliceStart, sliceLength); _ = s + 1; },
                chunked: () => { var s = chunkedCachedA.Slice(sliceStart, sliceLength); _ = s + 1; });
            AddCell($"slice+scalar add w/ nulls (uncached)", k, true,
                flat: () => { var s = flatCachedNullA.Slice(sliceStart, sliceLength); _ = s + 1; },
                chunked: () => { var s = chunkedCachedNullA.Slice(sliceStart, sliceLength); _ = s + 1; });

            // Pure slice churn (#1093): isolates allocation/structural cost from materialisation.
            // Multi-chunk span returns a ChunkedColumn<T> (List + 3 arrays + object); flat returns a ColumnStorage view.
            AddCell($"pure slice multi-chunk (uncached)", k, false,
                flat: () => { GC.KeepAlive(flatCachedA.Slice(sliceStart, sliceLength)); },
                chunked: () => { GC.KeepAlive(chunkedCachedA.Slice(sliceStart, sliceLength)); });

            // Single-chunk result: both sides return a ColumnStorage<T> zero-copy view (no ChunkedColumn allocation).
            int singleChunkLen = Math.Min(4096, chunkLength);
            AddCell($"pure slice single-chunk (uncached)", k, false,
                flat: () => { GC.KeepAlive(flatCachedA.Slice(0, singleChunkLen)); },
                chunked: () => { GC.KeepAlive(chunkedCachedA.Slice(0, singleChunkLen)); });

            // Streaming-window-shaped churn (#1093): repeated sliding slices across a chunk boundary,
            // modelling StreamingWindowProcessor.sliceRange/takeLastRows patterns.
            int boundaryStart = chunkLength - WindowLen / 2;
            AddCell($"repeated slice window ({WindowSlices}/round)", k, false,
                flat: () =>
                {
                    for (int i = 0; i < WindowSlices; i++)
                        GC.KeepAlive(flatCachedA.Slice(boundaryStart + i, WindowLen));
                },
                chunked: () =>
                {
                    for (int i = 0; i < WindowSlices; i++)
                        GC.KeepAlive(chunkedCachedA.Slice(boundaryStart + i, WindowLen));
                });
        }
    }

    static void AddCell(string name, int k, bool nulls, Action flat, Action chunked)
    {
        s_cells.Add(new Cell { Name = name, ChunkCount = k, Nulls = nulls, Flat = flat, Chunked = chunked });
    }

    static (int[] data, bool[] mask) MakeData(int n, bool nulls)
    {
        var data = new int[n];
        for (int i = 0; i < n; i++) data[i] = i;
        if (!nulls) return (data, Array.Empty<bool>());
        var mask = new bool[n];
        for (int i = 0; i < n; i++) if (i % 7 == 0) mask[i] = true;
        return (data, mask);
    }

    static ColumnStorage<int>[] MakeChunks(int k, bool nulls)
    {
        int chunkLength = TotalN / k;
        var chunks = new ColumnStorage<int>[k];
        for (int ci = 0; ci < k; ci++)
        {
            var data = new int[chunkLength];
            for (int i = 0; i < chunkLength; i++) data[i] = ci * chunkLength + i;
            if (!nulls)
            {
                chunks[ci] = new ColumnStorage<int>(data);
            }
            else
            {
                var mask = new bool[chunkLength];
                for (int i = 0; i < chunkLength; i++) if ((ci * chunkLength + i) % 7 == 0) mask[i] = true;
                chunks[ci] = new ColumnStorage<int>(new ReadOnlyMemory<int>(data), new ReadOnlyMemory<bool>(mask));
            }
        }
        return chunks;
    }

    static void RunCell(Cell cell)
    {
        string label = $"{cell.Name,-34} {(cell.Nulls ? "null" : "    ")}";
        // Warmup
        for (int w = 0; w < Warmups; w++)
        {
            cell.Flat();
            cell.Chunked();
        }

        var flatTicks = new long[Rounds];
        var chunkedTicks = new long[Rounds];
        for (int r = 0; r < Rounds; r++)
        {
            if (r % 2 == 0)
            {
                flatTicks[r] = Time(cell.Flat);
                chunkedTicks[r] = Time(cell.Chunked);
            }
            else
            {
                chunkedTicks[r] = Time(cell.Chunked);
                flatTicks[r] = Time(cell.Flat);
            }
        }

        double[] flatMs = flatTicks.Select(t => t * 1000.0 / Stopwatch.Frequency).ToArray();
        double[] chunkedMs = chunkedTicks.Select(t => t * 1000.0 / Stopwatch.Frequency).ToArray();
        double medianFlat = Median(flatMs);
        double medianChunked = Median(chunkedMs);
        double ratio = medianChunked / medianFlat;
        int chunkedWins = chunkedTicks.Zip(flatTicks, (c, f) => c < f ? 1 : 0).Sum();

        Console.WriteLine($"  {label}  flat {medianFlat,7:F3} ms  chunked {medianChunked,7:F3} ms  ratio {ratio,6:F3}  wins {chunkedWins,2}/{Rounds}  (min/max chunked {chunkedMs.Min():F3}/{chunkedMs.Max():F3})");
    }

    static long Time(Action action)
    {
        long start = Stopwatch.GetTimestamp();
        action();
        return Stopwatch.GetTimestamp() - start;
    }

    static double Median(double[] values)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        int middle = sorted.Length / 2;
        return (sorted.Length & 1) == 1
            ? sorted[middle]
            : (sorted[middle - 1] + sorted[middle]) / 2.0;
    }
}
