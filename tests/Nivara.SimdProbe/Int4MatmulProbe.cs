using Nivara.AutoDiff.Nn;
using Nivara.Tensors;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Nivara.SimdProbe;

/// <summary>
/// CPU INT4 block-32 matmul probe. Measures the fused dequant+matmul kernel
/// (<see cref="Int4Block32Kernels.MatMulTransposedB"/>) against a pre-dequantized
/// F32 dense reference matmul and reports INT8 fused for context.
/// </summary>
internal static class Int4MatmulProbe
{
    static readonly (string Label, int Out, int In)[] Shapes =
    [
        ("qkv/o   [  896 x  896]", 896, 896),
        ("gate/up [ 4864 x  896]", 4864, 896),
        ("down    [  896 x 4864]", 896, 4864),
        ("lm_head [151936 x  896]", 151936, 896),
    ];

    public static int Run()
    {
        int failures = 0;
        Console.WriteLine("=== INT4 block-32 matmul probe ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Arch: {RuntimeInformation.OSArchitecture}");
        Console.WriteLine();
        failures += RunCorrectness();
        failures += RunBenchmark();
        Console.WriteLine(failures == 0 ? "Int4MatmulProbe PASSED." : $"{failures} check(s) FAILED.");
        return failures;
    }

    static int RunCorrectness()
    {
        int failures = 0;
        Console.WriteLine("=== Correctness (INT4 fused vs dequantized reference) ===");
        foreach (var (label, outDim, inDim) in Shapes)
        {
            var rng = new Random(42);
            var a = new float[inDim];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            var dense = new float[outDim * inDim];
            for (int i = 0; i < dense.Length; i++) dense[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

            var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, outDim, inDim);
            var w = Int4Block32Quantizer.ToWeight(qw, qs, inDim, outDim);
            var dequant = Int4Block32Quantizer.Dequantize(qw, qs, inDim, outDim);

            var expected = new float[outDim];
            DenseMatMul(a, dequant, expected, 1, inDim, outDim);

            var actual = new float[outDim];
            Int4Block32Kernels.MatMulTransposedB(a, w, actual, 1, inDim, outDim);

            float maxAbs = 0f;
            float maxRel = 0f;
            for (int i = 0; i < expected.Length; i++)
            {
                float abs = MathF.Abs(actual[i] - expected[i]);
                float rel = abs / MathF.Max(1e-6f, MathF.Abs(expected[i]));
                if (abs > maxAbs) maxAbs = abs;
                if (rel > maxRel) maxRel = rel;
            }

            bool ok = maxAbs <= 1e-3f;
            Console.WriteLine($"  {(ok ? "OK" : "BAD")} {label}: maxAbs={maxAbs:E3} maxRel={maxRel:E3}");
            if (!ok) failures++;
        }
        Console.WriteLine();
        return failures;
    }

    static int RunBenchmark()
    {
        Console.WriteLine("=== Benchmark (single-token decode, 1 x in -> 1 x out) ===");
        Console.WriteLine("  Columns: dense-f32 = pre-dequantized F32 MultiplyCore; int4 = fused dequant+matmul; int8 = fused dequant+matmul.");
        Console.WriteLine();

        foreach (var (label, outDim, inDim) in Shapes)
        {
            var rng = new Random(42);
            var a = new float[inDim];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
            var dense = new float[outDim * inDim];
            for (int i = 0; i < dense.Length; i++) dense[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

            var (qw4, qs4) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, outDim, inDim);
            var w4 = Int4Block32Quantizer.ToWeight(qw4, qs4, inDim, outDim);
            var dequant4 = Int4Block32Quantizer.Dequantize(qw4, qs4, inDim, outDim);

            var (qw8, qs8) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, outDim, inDim);
            var w8 = Int8Block32Quantizer.ToWeight(qw8, qs8, inDim, outDim);

            var output = new float[outDim];

            // Warmup
            for (int i = 0; i < 16; i++)
            {
                DenseMatMul(a, dequant4, output, 1, inDim, outDim);
                Int4Block32Kernels.MatMulTransposedB(a, w4, output, 1, inDim, outDim);
                Int8Block32Kernels.MatMulTransposedB(a, w8, output, 1, inDim, outDim);
            }

            int iters = outDim >= 100000 ? 200 : (outDim >= 4000 ? 1000 : 4000);
            double denseMs = Measure(iters, () => DenseMatMul(a, dequant4, output, 1, inDim, outDim));
            double int4Ms = Measure(iters, () => Int4Block32Kernels.MatMulTransposedB(a, w4, output, 1, inDim, outDim));
            double int8Ms = Measure(iters, () => Int8Block32Kernels.MatMulTransposedB(a, w8, output, 1, inDim, outDim));

            Console.WriteLine($"  {label}");
            Console.WriteLine($"    dense-f32: {denseMs,8:F3} ms/iter   int4: {int4Ms,8:F3} ms/iter   int8: {int8Ms,8:F3} ms/iter   int4/dense={int4Ms / denseMs:F2}x   int8/dense={int8Ms / denseMs:F2}x");
        }
        Console.WriteLine();
        return 0;
    }

    static double Measure(int iters, Action action)
    {
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) action();
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds / iters;
    }

    static void DenseMatMul(ReadOnlySpan<float> a, ReadOnlySpan<float> bTransposed, float[] output, int aRows, int aCols, int bCols)
    {
        // bTransposed is [aCols, bCols] row-major (same layout as quantized weights / dequantized buffer).
        // MultiplyCore expects B as [bCols,aCols] when bTransposed:true, or [aCols,bCols] when bTransposed:false.
        // Our dequant buffer is [inDim,outDim] = [aCols,bCols] (not transposed) so bTransposed:false.
        TensorsHelper.MultiplyCore<float>(a, bTransposed, output, aRows, aCols, bCols, bTransposed: false);
    }
}
