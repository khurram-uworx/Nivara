using System;

namespace Nivara.Silk;

/// <summary>
/// Shared LoRA-aware decode composition helpers for Silk runners.
/// Keeps LoRA delta application and fused decode fallbacks consistent across SmolLM/Qwen.
/// </summary>
internal static class SilkLoraDecodeOps
{
    public static bool AnyLora(ReadOnlySpan<nint> loraA)
    {
        for (int i = 0; i < loraA.Length; i++)
            if (loraA[i] != 0) return true;
        return false;
    }

    public static void GemmWithLora(
        SilkRuntime runtime,
        Action<nint, nint, nint, int, int, int> gemm,
        nint input,
        nint baseWeight,
        nint loraA,
        nint loraB,
        int loraRank,
        float loraScale,
        nint loraTmpBuf,
        nint output,
        int rows,
        int inFeatures,
        int outFeatures)
    {
        gemm(input, baseWeight, output, rows, inFeatures, outFeatures);
        if (loraA == 0) return;
        if (loraTmpBuf == 0)
            throw new InvalidOperationException("LoRA scratch buffer is not allocated.");

        SilkLauncher.Gemm(runtime, input, loraA, loraTmpBuf, rows, inFeatures, loraRank);
        if (rows == 1)
            SilkLauncher.GemmGemvScaledAdd(runtime, loraTmpBuf, loraB, output, loraScale, loraRank, outFeatures);
        else
            SilkLauncher.GemmScaledAdd(runtime, loraTmpBuf, loraB, output, loraScale, rows, loraRank, outFeatures);
    }

    /// <summary>
    /// Applies LoRA delta only: <c>output += scale * (input * A) * B</c>.
    /// </summary>
    public static void AddLoraDelta(
        SilkRuntime runtime,
        nint input,
        nint loraA,
        nint loraB,
        int loraRank,
        float loraScale,
        nint loraTmpBuf,
        nint output,
        int rows,
        int inFeatures,
        int outFeatures)
    {
        if (loraA == 0) return;
        if (loraTmpBuf == 0)
            throw new InvalidOperationException("LoRA scratch buffer is not allocated.");

        SilkLauncher.Gemm(runtime, input, loraA, loraTmpBuf, rows, inFeatures, loraRank);
        if (rows == 1)
            SilkLauncher.GemmGemvScaledAdd(runtime, loraTmpBuf, loraB, output, loraScale, loraRank, outFeatures);
        else
            SilkLauncher.GemmScaledAdd(runtime, loraTmpBuf, loraB, output, loraScale, rows, loraRank, outFeatures);
    }

    public static void RmsNormGemvWithLora(
        SilkRuntime runtime,
        Action<nint, nint, nint, int, int, int> gemm,
        nint normed,
        nint x,
        nint gamma,
        ReadOnlySpan<SilkLauncher.GemvSlot> slots,
        ReadOnlySpan<nint> loraA,
        ReadOnlySpan<nint> loraB,
        bool hasBias,
        int rows,
        int cols,
        float eps,
        int loraRank,
        float loraScale,
        nint loraTmpBuf)
    {
        SilkLauncher.RmsNorm(runtime, x, gamma, normed, rows, cols, eps);
        for (int i = 0; i < slots.Length; i++)
        {
            var s = slots[i];
            nint a = i < loraA.Length ? loraA[i] : 0;
            nint b = i < loraB.Length ? loraB[i] : 0;
            GemmWithLora(runtime, gemm, normed, s.Weight, a, b, loraRank, loraScale, loraTmpBuf, s.Output, rows, cols, s.Cols);
            if (hasBias && s.Bias != 0)
                SilkLauncher.AddBias(runtime, s.Output, s.Bias, s.Output, rows, s.Cols);
        }
    }
}
