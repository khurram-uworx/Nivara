using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Nivara.SimdProbe;

/// <summary>
/// Two probe families share this runner:
/// <list type="bullet">
///   <item>can .NET 11 hardware intrinsics accelerate BFloat16 / Half compute via
///   widen-compute-narrow, where the BCL TensorPrimitives path runs scalar loops?</item>
///   <item><c>tensor-api</c> — what is the correct way to read one row of a rank-2
///   <c>Tensor&lt;T&gt;</c>, and which plausible-looking forms are traps? It prints the real
///   API surface instead of asking the reader to infer it. Off by default, since it is a
///   correctness probe and not part of the BFloat16/Half investigation.</item>
///   <item><c>chunked-arrow</c> — which Apache.Arrow construction route preserves per-column
///   chunk counts (issue #862)? It is the gate for the opt-in chunk-preserving export path.</item>
/// </list>
/// </summary>
internal class Program
{
    static int Main(string[] args)
    {
        // tensor-api is a separate concern from the BFloat16/Half investigation, so it answers
        // before the banner that describes the BFloat16 question would be misleading for it.
        if (args.Length > 0 && args[0] == "tensor-api")
            return TensorApiProbe.Run();

        if (args.Length > 0 && args[0] == "chunked-arrow")
            return ChunkedArrowProbe.Run();

        if (args.Length > 0 && args[0] == "metrics")
            return ClassificationCountingProbe.Run();

        if (args.Length > 0 && args[0] == "blas")
            return BlasProbe.Run();

        // nvz-read is an IO baseline for issue #1725 (memory-mapping evaluation), not part of the
        // BFloat16/Half investigation.
        if (args.Length > 0 && args[0] == "nvz-read")
            return NvzReadProbe.Run(args);

        // int4-matmul probes the CPU INT4 block-32 fused dequant+matmul kernel (issue #2032 follow-up).
        if (args.Length > 0 && args[0] == "int4-matmul")
            return Int4MatmulProbe.Run();

        // int8-int4-prefill probes flat-accumulation INT8/INT4 block-32 prefill matmul (issue #2043).
        if (args.Length > 0 && args[0] == "int8-int4-prefill")
            return Int8Int4PrefillMatmulProbe.Run(args);

        Console.WriteLine("=== BFloat16 / Half SIMD Probe ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}");
        Console.WriteLine($"Vector128.IsHardwareAccelerated: {Vector128.IsHardwareAccelerated}");
        Console.WriteLine();

        string mode = args.Length > 0 ? args[0] : "all";
        return mode switch
        {
            "cpu" => CpuIdProbe.Run(),
            "support" => SupportReport.Run(),
            "correctness" => Correctness.RunAll(),
            "benchmark" => Benchmark.RunAll(),
            "scalar" => ScalarKernelProbe.Run(),
            "transpose" => TransposeKernelProbe.Run(),
            "all" => CpuIdProbe.Run() + SupportReport.Run() + Correctness.RunAll() + Benchmark.RunAll(),
            _ => SupportReport.Run() + Correctness.RunAll() + Benchmark.RunAll()
        };
    }
}
