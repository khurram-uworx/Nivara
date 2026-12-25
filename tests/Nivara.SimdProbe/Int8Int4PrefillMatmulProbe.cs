using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using Nivara.AutoDiff.Nn;
using Nivara.Tensors;

namespace Nivara.SimdProbe;

/// <summary>
/// CPU INT8/INT4 block-32 prefill matmul probe (issue #2043).
/// Compares the current flat full-K scalar kernel (post-#2039/#2041, contiguous scale gather)
/// against parity-preserving SIMD candidates and the old block-boundary/MultiplyCore structure
/// (measurement-only baseline). Prefill shapes only (aRows &gt; 1).
///
/// Contract: accumulation must remain flat across full K in ascending k order (no per-block
/// boundary sum) and use plain mul+add (no FMA) to preserve #2039 parity. Candidates that are
/// not bitwise-identical to the flat scalar reference are reported as NOT BITWISE and are not
/// eligible for kernel adoption.
/// </summary>
internal static class Int8Int4PrefillMatmulProbe
{
    static readonly (string Label, int ARows, int ACols, int BCols)[] Shapes =
    [
        ("smollm q/o prefill  [8x576x576]", 8, 576, 576),
        ("smollm gate/up [8x576x1536]", 8, 576, 1536),
        ("smollm down [8x1536x576]", 8, 1536, 576),
        ("qwen qkv/o prefill [8x896x896]", 8, 896, 896),
        ("qwen gate/up [8x896x4864]", 8, 896, 4864),
        ("qwen down [8x4864x896]", 8, 4864, 896),
        ("smollm q/o prompt32 [32x576x576]", 32, 576, 576),
    ];

    static bool quick;
    static int rounds = 7;

    public static int Run(string[] args)
    {
        bool correctnessOnly = args.Any(a => string.Equals(a, "--correctness", StringComparison.OrdinalIgnoreCase));
        quick = args.Any(a => string.Equals(a, "--quick", StringComparison.OrdinalIgnoreCase));
        rounds = quick ? 3 : 7;
        int maxShapes = ParseIntArg(args, "--max-shapes") ?? (quick ? 2 : Shapes.Length);
        var shapes = Shapes.Take(Math.Clamp(maxShapes, 1, Shapes.Length)).ToArray();

        int failures = 0;
        Console.WriteLine("=== INT8/INT4 block-32 prefill matmul probe (#2043) ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Arch: {RuntimeInformation.OSArchitecture}");
        Console.WriteLine($"Mode: {(correctnessOnly ? "correctness only" : "correctness + benchmark (human-run; Release)")}{(quick ? " [quick]" : string.Empty)}");
        Console.WriteLine($"Shapes: {shapes.Length}/{Shapes.Length}  Rounds: {rounds}");
        Console.WriteLine("Contract: flat full-K ascending-k accumulation, no per-block boundary sum, no FMA.");
        Console.WriteLine();

        failures += RunCorrectness(shapes);
        if (!correctnessOnly)
            failures += RunBenchmark(shapes);

        Console.WriteLine(failures == 0 ? "Int8Int4PrefillMatmulProbe PASSED." : $"{failures} check(s) FAILED.");
        return failures;
    }

    static int? ParseIntArg(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase) && int.TryParse(args[i + 1], out int value))
                return value;
        }

        return null;
    }

    static int RunCorrectness((string Label, int ARows, int ACols, int BCols)[] shapes)
    {
        int failures = 0;
        Console.WriteLine("=== Correctness (bitwise vs flat scalar reference) ===");
        foreach (var (label, aRows, aCols, bCols) in shapes)
        {
            failures += CheckInt8(label, aRows, aCols, bCols);
            failures += CheckInt4(label, aRows, aCols, bCols);
        }
        Console.WriteLine();
        return failures;
    }

    static int CheckInt8(string label, int aRows, int aCols, int bCols)
    {
        int failures = 0;
        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);

        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        float[] reference = FlatScalarReferenceInt8(a, w, aRows, aCols, bCols);

        failures += CheckCandidate("INT8 current-kernel", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            Int8Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        failures += CheckCandidate("INT8 simd-dequant-row-saxpy", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            SimdDequantRowSaxpyInt8(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        failures += CheckCandidate("INT8 simd-convert-dequant-row-saxpy", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            SimdConvertDequantRowSaxpyInt8(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        // Measurement-only baseline: not parity-equivalent by design (#2039 evidence).
        var old = OldBlockBoundaryInt8(a, w, aRows, aCols, bCols);
        ReportDelta("INT8 old-block-boundary (baseline, not bitwise-required)", label, reference, old);

        return failures;
    }

    static int CheckInt4(string label, int aRows, int aCols, int bCols)
    {
        int failures = 0;
        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);

        var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int4Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        float[] reference = FlatScalarReferenceInt4(a, w, aRows, aCols, bCols);

        failures += CheckCandidate("INT4 current-kernel", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            Int4Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        failures += CheckCandidate("INT4 simd-dequant-row-saxpy", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            SimdDequantRowSaxpyInt4(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        failures += CheckCandidate("INT4 simd-branchless-dequant-row-saxpy", label, reference, () =>
        {
            var actual = new float[aRows * bCols];
            SimdBranchlessDequantRowSaxpyInt4(a, w, actual, aRows, aCols, bCols);
            return actual;
        }, requireBitwise: true);

        var old = OldBlockBoundaryInt4(a, w, aRows, aCols, bCols);
        ReportDelta("INT4 old-block-boundary (baseline, not bitwise-required)", label, reference, old);

        return failures;
    }

    static int CheckCandidate(string name, string label, float[] reference, Func<float[]> run, bool requireBitwise)
    {
        float[] actual = run();
        int diffCount = 0;
        double maxAbs = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            int aBits = BitConverter.SingleToInt32Bits(actual[i]);
            int eBits = BitConverter.SingleToInt32Bits(reference[i]);
            if (aBits != eBits)
            {
                diffCount++;
                double d = Math.Abs((double)actual[i] - reference[i]);
                if (d > maxAbs) maxAbs = d;
            }
        }

        bool bitwise = diffCount == 0;
        string status = bitwise ? "BITWISE" : (requireBitwise ? "NOT BITWISE (FAIL)" : "NOT BITWISE");
        Console.WriteLine($"  [{status}] {name} | {label} | diff={diffCount}/{reference.Length} maxAbs={maxAbs:G9}");
        return requireBitwise && !bitwise ? 1 : 0;
    }

    static void ReportDelta(string name, string label, float[] reference, float[] actual)
    {
        int diffCount = 0;
        double maxAbs = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(actual[i]) != BitConverter.SingleToInt32Bits(reference[i]))
            {
                diffCount++;
                double d = Math.Abs((double)actual[i] - reference[i]);
                if (d > maxAbs) maxAbs = d;
            }
        }
        Console.WriteLine($"  [INFO] {name} | {label} | diff={diffCount}/{reference.Length} maxAbs={maxAbs:G9}");
    }

    static int RunBenchmark((string Label, int ARows, int ACols, int BCols)[] shapes)
    {
        Console.WriteLine("=== Benchmark (prefill, aRows>1; median of interleaved rounds) ===");
        Console.WriteLine("  Columns: current = flat scalar kernel; simd = dequant-row + separate mul/add (no FMA); old = block-boundary MultiplyCore (not parity-equivalent).");
        Console.WriteLine();

        foreach (var (label, aRows, aCols, bCols) in shapes)
        {
            BenchInt8(label, aRows, aCols, bCols);
            BenchInt4(label, aRows, aCols, bCols);
        }
        Console.WriteLine();
        return 0;
    }

    static void BenchInt8(string label, int aRows, int aCols, int bCols)
    {
        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);
        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);
        var output = new float[aRows * bCols];

        Action current = () => Int8Block32Kernels.MatMulTransposedB(a, w, output, aRows, aCols, bCols);
        Action simd = () => SimdDequantRowSaxpyInt8(a, w, output, aRows, aCols, bCols);
        Action simdConvert = () => SimdConvertDequantRowSaxpyInt8(a, w, output, aRows, aCols, bCols);
        Action old = () => OldBlockBoundaryInt8(a, w, aRows, aCols, bCols, output);

        for (int i = 0; i < 8; i++) { current(); simd(); simdConvert(); old(); }
        int iters = ChooseIters(aRows, aCols, bCols);
        var (curMs, simdMs, oldMs) = MeasureInterleaved(iters, current, simd, old);
        double convMs = MeasureMedian(iters, simdConvert);
        Console.WriteLine($"  INT8 {label}");
        Console.WriteLine($"    current: {curMs,8:F3} ms/iter   simd-scalar-dequant: {simdMs,8:F3} ms/iter   simd-convert-dequant: {convMs,8:F3} ms/iter   old(boundary): {oldMs,8:F3} ms/iter");
        Console.WriteLine($"             simd-scalar/current={simdMs / curMs:F3}x   simd-convert/current={convMs / curMs:F3}x   old/current={oldMs / curMs:F3}x");
    }

    static void BenchInt4(string label, int aRows, int aCols, int bCols)
    {
        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);
        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
        var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int4Block32Quantizer.ToWeight(qw, qs, aCols, bCols);
        var output = new float[aRows * bCols];

        Action current = () => Int4Block32Kernels.MatMulTransposedB(a, w, output, aRows, aCols, bCols);
        Action simd = () => SimdDequantRowSaxpyInt4(a, w, output, aRows, aCols, bCols);
        Action simdBranchless = () => SimdBranchlessDequantRowSaxpyInt4(a, w, output, aRows, aCols, bCols);
        Action old = () => OldBlockBoundaryInt4(a, w, aRows, aCols, bCols, output);

        for (int i = 0; i < 8; i++) { current(); simd(); simdBranchless(); old(); }
        int iters = ChooseIters(aRows, aCols, bCols);
        var (curMs, simdMs, oldMs) = MeasureInterleaved(iters, current, simd, old);
        double branchlessMs = MeasureMedian(iters, simdBranchless);
        Console.WriteLine($"  INT4 {label}");
        Console.WriteLine($"    current: {curMs,8:F3} ms/iter   simd: {simdMs,8:F3} ms/iter   simd-branchless: {branchlessMs,8:F3} ms/iter   old(boundary): {oldMs,8:F3} ms/iter");
        Console.WriteLine($"             simd/current={simdMs / curMs:F3}x   simd-branchless/current={branchlessMs / curMs:F3}x   old/current={oldMs / curMs:F3}x");
    }

    static int ChooseIters(int aRows, int aCols, int bCols)
    {
        long work = (long)aRows * aCols * bCols;
        int baseIters = work >= 20_000_000 ? 80 : (work >= 5_000_000 ? 200 : 600);
        return quick ? Math.Max(20, baseIters / 4) : baseIters;
    }

    static (double CurrentMs, double SimdMs, double OldMs) MeasureInterleaved(int iters, Action current, Action simd, Action old)
    {
        // Interleave and alternate first-measured side to reduce drift bias.
        var cur = new double[rounds];
        var sv = new double[rounds];
        var ov = new double[rounds];
        for (int r = 0; r < rounds; r++)
        {
            if ((r & 1) == 0)
            {
                cur[r] = Measure(iters, current);
                sv[r] = Measure(iters, simd);
                ov[r] = Measure(iters, old);
            }
            else
            {
                ov[r] = Measure(iters, old);
                sv[r] = Measure(iters, simd);
                cur[r] = Measure(iters, current);
            }
        }

        Array.Sort(cur);
        Array.Sort(sv);
        Array.Sort(ov);
        return (cur[rounds / 2], sv[rounds / 2], ov[rounds / 2]);
    }

    static double MeasureMedian(int iters, Action action)
    {
        var samples = new double[rounds];
        for (int r = 0; r < rounds; r++)
            samples[r] = Measure(iters, action);
        Array.Sort(samples);
        return samples[rounds / 2];
    }

    static double Measure(int iters, Action action)
    {
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) action();
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds / iters;
    }

    // --- Flat scalar reference (matches tests / #2039 contract) ---

    static float[] FlatScalarReferenceInt8(ReadOnlySpan<float> a, Int8Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        int numBlocks = w.NumBlocks;
        for (int r = 0; r < aRows; r++)
        {
            ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
            Span<float> outRow = output.AsSpan(r * bCols, bCols);
            for (int k = 0; k < aCols; k++)
            {
                float av = aRow[k];
                int baseIdx = k * bCols;
                int kb = k / Int8Block32Weight.BlockSize;
                for (int c = 0; c < bCols; c++)
                    outRow[c] += av * ((float)w.Data[baseIdx + c] * w.Scales[c * numBlocks + kb]);
            }
        }

        return output;
    }

    static float[] FlatScalarReferenceInt4(ReadOnlySpan<float> a, Int4Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        int numBlocks = w.NumBlocks;
        for (int r = 0; r < aRows; r++)
        {
            ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
            Span<float> outRow = output.AsSpan(r * bCols, bCols);
            for (int k = 0; k < aCols; k++)
            {
                float av = aRow[k];
                int baseIdx = k * bCols;
                int kb = k / Int4Block32Weight.BlockSize;
                for (int c = 0; c < bCols; c++)
                {
                    int linearIndex = baseIdx + c;
                    byte packed = w.Data[linearIndex / 2];
                    int nibble = (linearIndex & 1) == 0 ? (packed & 0xF) : ((packed >> 4) & 0xF);
                    int q = nibble >= 8 ? nibble - 16 : nibble;
                    outRow[c] += av * (q * w.Scales[c * numBlocks + kb]);
                }
            }
        }

        return output;
    }

    // --- SIMD candidate: flat k-order preserved, dequant row then separate mul/add (no FMA) ---

    static void SimdDequantRowSaxpyInt8(ReadOnlySpan<float> a, Int8Block32Weight w, Span<float> output,
        int aRows, int aCols, int bCols)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int8Block32Weight.BlockSize;
        float[] scaleScratch = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        float[] dequantRow = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    for (int c = 0; c < bCols; c++)
                        scaleScratch[c] = w.Scales[c * numBlocks + kb];

                    for (int k = kStart; k < kEnd; k++)
                    {
                        float av = aRow[k];
                        int baseIdx = k * bCols;

                        // Dequant contiguous row: temp[c] = (float)wData[k,c] * scaleScratch[c]
                        for (int c = 0; c < bCols; c++)
                            dequantRow[c] = (float)w.Data[baseIdx + c] * scaleScratch[c];

                        // SAXPY with separate mul and add (no FMA): outRow[c] += av * temp[c]
                        // Two TensorPrimitives passes keep operations separate (no fused multiply-add).
                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), av, new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Add(outRow, new ReadOnlySpan<float>(dequantRow, 0, bCols), outRow);
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
            System.Buffers.ArrayPool<float>.Shared.Return(dequantRow);
        }
    }

    static void SimdConvertDequantRowSaxpyInt8(ReadOnlySpan<float> a, Int8Block32Weight w, Span<float> output,
        int aRows, int aCols, int bCols)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int8Block32Weight.BlockSize;
        float[] scaleScratch = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        float[] dequantRow = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    for (int c = 0; c < bCols; c++)
                        scaleScratch[c] = w.Scales[c * numBlocks + kb];

                    for (int k = kStart; k < kEnd; k++)
                    {
                        float av = aRow[k];
                        int baseIdx = k * bCols;

                        // SIMD dequant: convert sbyte->float, then multiply by scale (separate passes, no FMA).
                        TensorPrimitives.ConvertChecked<sbyte, float>(new ReadOnlySpan<sbyte>(w.Data, baseIdx, bCols), new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), new ReadOnlySpan<float>(scaleScratch, 0, bCols), new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), av, new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Add(outRow, new ReadOnlySpan<float>(dequantRow, 0, bCols), outRow);
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
            System.Buffers.ArrayPool<float>.Shared.Return(dequantRow);
        }
    }

    static void SimdDequantRowSaxpyInt4(ReadOnlySpan<float> a, Int4Block32Weight w, Span<float> output,
        int aRows, int aCols, int bCols)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int4Block32Weight.BlockSize;
        float[] scaleScratch = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        float[] dequantRow = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    for (int c = 0; c < bCols; c++)
                        scaleScratch[c] = w.Scales[c * numBlocks + kb];

                    for (int k = kStart; k < kEnd; k++)
                    {
                        float av = aRow[k];
                        int baseIdx = k * bCols;

                        for (int c = 0; c < bCols; c++)
                        {
                            int linearIndex = baseIdx + c;
                            byte packed = w.Data[linearIndex / 2];
                            int nibble = (linearIndex & 1) == 0 ? (packed & 0xF) : ((packed >> 4) & 0xF);
                            int q = nibble >= 8 ? nibble - 16 : nibble;
                            dequantRow[c] = q * scaleScratch[c];
                        }

                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), av, new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Add(outRow, new ReadOnlySpan<float>(dequantRow, 0, bCols), outRow);
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
            System.Buffers.ArrayPool<float>.Shared.Return(dequantRow);
        }
    }

    static void SimdBranchlessDequantRowSaxpyInt4(ReadOnlySpan<float> a, Int4Block32Weight w, Span<float> output,
        int aRows, int aCols, int bCols)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int4Block32Weight.BlockSize;
        float[] scaleScratch = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        float[] dequantRow = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    for (int c = 0; c < bCols; c++)
                        scaleScratch[c] = w.Scales[c * numBlocks + kb];

                    for (int k = kStart; k < kEnd; k++)
                    {
                        float av = aRow[k];
                        int baseIdx = k * bCols;

                        int c = 0;
                        int linearBase = baseIdx;
                        if ((linearBase & 1) != 0 && c < bCols)
                        {
                            byte packed = w.Data[linearBase / 2];
                            int nibble = (packed >> 4) & 0xF;
                            int q = nibble - ((nibble >> 3) * 16);
                            dequantRow[c] = q * scaleScratch[c];
                            c++;
                        }
                        for (; c + 1 < bCols; c += 2)
                        {
                            int linearIndex = linearBase + c;
                            byte packed = w.Data[linearIndex / 2];
                            int lo = packed & 0xF;
                            int hi = (packed >> 4) & 0xF;
                            dequantRow[c] = (lo - ((lo >> 3) * 16)) * scaleScratch[c];
                            dequantRow[c + 1] = (hi - ((hi >> 3) * 16)) * scaleScratch[c + 1];
                        }
                        if (c < bCols)
                        {
                            int linearIndex = linearBase + c;
                            byte packed = w.Data[linearIndex / 2];
                            int lo = packed & 0xF;
                            dequantRow[c] = (lo - ((lo >> 3) * 16)) * scaleScratch[c];
                        }

                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), av, new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Add(outRow, new ReadOnlySpan<float>(dequantRow, 0, bCols), outRow);
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
            System.Buffers.ArrayPool<float>.Shared.Return(dequantRow);
        }
    }

    // --- Old block-boundary / MultiplyCore structure (measurement-only baseline, #2039 pre-fix) ---

    static float[] OldBlockBoundaryInt8(ReadOnlySpan<float> a, Int8Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        OldBlockBoundaryInt8(a, w, aRows, aCols, bCols, output);
        return output;
    }

    static void OldBlockBoundaryInt8(ReadOnlySpan<float> a, Int8Block32Weight w, int aRows, int aCols, int bCols, Span<float> output)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int8Block32Weight.BlockSize;
        float[] dequant = System.Buffers.ArrayPool<float>.Shared.Rent(blockSize * bCols);
        float[] blockResult = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    int bs = kEnd - kStart;
                    if (bs <= 0) break;

                    for (int t = 0; t < bs; t++)
                    {
                        int k = kStart + t;
                        int baseIdx = k * bCols;
                        for (int c = 0; c < bCols; c++)
                        {
                            float scale = w.Scales[c * numBlocks + kb];
                            dequant[t * bCols + c] = w.Data[baseIdx + c] * scale;
                        }
                    }

                    ReadOnlySpan<float> aBlock = aRow.Slice(kStart, bs);
                    TensorsHelper.MultiplyCore<float>(aBlock, dequant.AsSpan(0, bs * bCols), blockResult, 1, bs, bCols, bTransposed: false);
                    for (int c = 0; c < bCols; c++) outRow[c] += blockResult[c];
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(dequant, clearArray: false);
            System.Buffers.ArrayPool<float>.Shared.Return(blockResult, clearArray: false);
        }
    }

    static float[] OldBlockBoundaryInt4(ReadOnlySpan<float> a, Int4Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        OldBlockBoundaryInt4(a, w, aRows, aCols, bCols, output);
        return output;
    }

    static void OldBlockBoundaryInt4(ReadOnlySpan<float> a, Int4Block32Weight w, int aRows, int aCols, int bCols, Span<float> output)
    {
        int numBlocks = w.NumBlocks;
        int blockSize = Int4Block32Weight.BlockSize;
        float[] dequant = System.Buffers.ArrayPool<float>.Shared.Rent(blockSize * bCols);
        float[] blockResult = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    int bs = kEnd - kStart;
                    if (bs <= 0) break;

                    for (int t = 0; t < bs; t++)
                    {
                        int k = kStart + t;
                        int baseIdx = k * bCols;
                        for (int c = 0; c < bCols; c++)
                        {
                            float scale = w.Scales[c * numBlocks + kb];
                            int linearIndex = baseIdx + c;
                            byte packed = w.Data[linearIndex / 2];
                            int nibble = (linearIndex & 1) == 0 ? (packed & 0xF) : ((packed >> 4) & 0xF);
                            int q = nibble >= 8 ? nibble - 16 : nibble;
                            dequant[t * bCols + c] = q * scale;
                        }
                    }

                    ReadOnlySpan<float> aBlock = aRow.Slice(kStart, bs);
                    TensorsHelper.MultiplyCore<float>(aBlock, dequant.AsSpan(0, bs * bCols), blockResult, 1, bs, bCols, bTransposed: false);
                    for (int c = 0; c < bCols; c++) outRow[c] += blockResult[c];
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(dequant, clearArray: false);
            System.Buffers.ArrayPool<float>.Shared.Return(blockResult, clearArray: false);
        }
    }
}
