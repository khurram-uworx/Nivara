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

    public static void DecodeOproj(
        SilkRuntime runtime,
        Action<nint, nint, nint, int, int, int> gemm,
        nint q,
        nint kCache,
        nint vCache,
        nint contextScratch,
        nint wo,
        nint loraA,
        nint loraB,
        nint residual,
        nint outBuf,
        int kvLen,
        int numHeads,
        int numKvHeads,
        int headDim,
        int qDim,
        int hiddenDim,
        float scale,
        bool bf16Weights,
        bool int8Weights,
        SilkFlashDecodeMode flashDecodeMode,
        int flashDecodeKvChunkSize,
        nint flashPartialMx,
        nint flashPartialSum,
        nint flashPartialAccv,
        int loraRank,
        float loraScale,
        nint loraTmpBuf)
    {
        if (loraA != 0 && int8Weights)
            throw new NotSupportedException("LoRA-active decode fusion is not supported for INT8 base weights; use BF16/F32 weights or disable LoRA on this path.");

        if (loraA == 0)
        {
            if (flashDecodeMode == SilkFlashDecodeMode.On)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                    kvLen, numHeads, numKvHeads, headDim, scale,
                    flashDecodeMode, flashDecodeKvChunkSize,
                    flashPartialMx, flashPartialSum, flashPartialAccv);

                if (bf16Weights)
                    SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                else
                    SilkLauncher.GemmGemvAdd(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                return;
            }

            if (bf16Weights)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, numHeads, numKvHeads, headDim, scale);
                SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                return;
            }

            SilkLauncher.DecodeGqaAttentionOproj(runtime, q, kCache, vCache, contextScratch, wo, residual, outBuf,
                kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);
            return;
        }

        // LoRA-active: keep base fused attention+oproj+residual, then add LoRA delta on context.
        // DecodeGqaAttentionOprojFused does not write contextScratch; force 2-step path when needed.
        if (flashDecodeMode == SilkFlashDecodeMode.On)
        {
            SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                kvLen, numHeads, numKvHeads, headDim, scale,
                flashDecodeMode, flashDecodeKvChunkSize,
                flashPartialMx, flashPartialSum, flashPartialAccv);
        }
        else
        {
            SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, numHeads, numKvHeads, headDim, scale);
        }

        if (bf16Weights)
            SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
        else
            SilkLauncher.GemmGemvAdd(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);

        AddLoraDelta(runtime, contextScratch, loraA, loraB, loraRank, loraScale, loraTmpBuf, outBuf, 1, qDim, hiddenDim);
    }
}
