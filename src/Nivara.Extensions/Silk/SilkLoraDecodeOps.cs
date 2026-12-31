using System.Numerics;

namespace Nivara.Silk;

/// <summary>
/// Format-aware base GEMM for LoRA composition. For f32/bf16 weights, <paramref name="bScale"/> and
/// <paramref name="numBlocks"/> are ignored. For INT8 block-quantized weights, <paramref name="bScale"/>
/// points at per-block scales and <paramref name="numBlocks"/> is the block count along the K dimension.
/// </summary>
internal delegate void SilkBaseGemm(nint a, nint b, nint bScale, nint c, int aRows, int aCols, int bCols, int numBlocks);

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
        SilkBaseGemm gemm,
        nint input,
        nint baseWeight,
        nint baseScale,
        int baseNumBlocks,
        nint loraA,
        nint loraB,
        int loraRank,
        float loraScale,
        nint loraTmpBuf,
        nint output,
        int rows,
        int inFeatures,
        int outFeatures,
        bool bf16Weights,
        bool int8Weights,
        bool int4Weights = false)
    {
        if (loraA == 0)
        {
            gemm(input, baseWeight, baseScale, output, rows, inFeatures, outFeatures, baseNumBlocks);
            return;
        }

        // True single-kernel base+LoRA GEMV fusion (#1546): decode rows==1, rank within local-mem cap.
        if (rows == 1 && loraRank > 0 && loraRank <= SilkKernels.MaxLoraRank)
        {
            if (int4Weights)
            {
                SilkLauncher.GemmGemvLoraInt4(runtime, input, baseWeight, baseScale, loraA, loraB, output, loraScale, inFeatures, outFeatures, loraRank, baseNumBlocks);
                return;
            }
            if (int8Weights)
            {
                SilkLauncher.GemmGemvLoraInt8(runtime, input, baseWeight, baseScale, loraA, loraB, output, loraScale, inFeatures, outFeatures, loraRank, baseNumBlocks);
                return;
            }
            if (bf16Weights)
            {
                SilkLauncher.GemmGemvLoraBf16(runtime, input, baseWeight, loraA, loraB, output, loraScale, inFeatures, outFeatures, loraRank);
                return;
            }

            SilkLauncher.GemmGemvLora(runtime, input, baseWeight, loraA, loraB, output, loraScale, inFeatures, outFeatures, loraRank);
            return;
        }

        gemm(input, baseWeight, baseScale, output, rows, inFeatures, outFeatures, baseNumBlocks);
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
        SilkBaseGemm gemm,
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
        nint loraTmpBuf,
        bool bf16Weights,
        bool int8Weights,
        bool int4Weights = false)
    {
        SilkLauncher.RmsNorm(runtime, x, gamma, normed, rows, cols, eps);
        int numBlocks = (cols + (int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize) - 1) / (int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize);
        for (int i = 0; i < slots.Length; i++)
        {
            var s = slots[i];
            nint a = i < loraA.Length ? loraA[i] : 0;
            nint b = i < loraB.Length ? loraB[i] : 0;
            GemmWithLora(runtime, gemm, normed, s.Weight, s.Scale, numBlocks, a, b, loraRank, loraScale, loraTmpBuf, s.Output, rows, cols, s.Cols, bf16Weights, int8Weights, int4Weights);
            if (hasBias && s.Bias != 0)
                SilkLauncher.AddBias(runtime, s.Output, s.Bias, s.Output, rows, s.Cols);
        }
    }

    public static void DecodeOproj(
        SilkRuntime runtime,
        SilkBaseGemm gemm,
        nint q,
        nint kCache,
        nint vCache,
        nint contextScratch,
        nint wo,
        nint woScale,
        int woNumBlocks,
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
        bool int4Weights,
        SilkFlashDecodeMode flashDecodeMode,
        int flashDecodeKvChunkSize,
        nint flashPartialMx,
        nint flashPartialSum,
        nint flashPartialAccv,
        int loraRank,
        float loraScale,
        nint loraTmpBuf,
        int kvStart = 0,
        SilkDecodePhaseTimer? phaseTimer = null)
    {
        if ((int8Weights || int4Weights) && loraA == 0)
        {
            if (flashDecodeMode == SilkFlashDecodeMode.On)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                    kvLen, kvStart, numHeads, numKvHeads, headDim, scale,
                    flashDecodeMode, flashDecodeKvChunkSize,
                    flashPartialMx, flashPartialSum, flashPartialAccv);
            }
            else
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
            }
            phaseTimer?.MarkAttention();

            if (int4Weights)
                SilkLauncher.GemmGemvAddSubgroupInt4(runtime, contextScratch, wo, woScale, outBuf, residual, qDim, hiddenDim, woNumBlocks);
            else
                SilkLauncher.GemmGemvAddSubgroupInt8(runtime, contextScratch, wo, woScale, outBuf, residual, qDim, hiddenDim, woNumBlocks);
            phaseTimer?.MarkOProj();
            return;
        }

        if (loraA == 0)
        {
            if (flashDecodeMode == SilkFlashDecodeMode.On)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                    kvLen, kvStart, numHeads, numKvHeads, headDim, scale,
                    flashDecodeMode, flashDecodeKvChunkSize,
                    flashPartialMx, flashPartialSum, flashPartialAccv);
                phaseTimer?.MarkAttention();

                if (bf16Weights)
                    SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                else
                    SilkLauncher.GemmGemvAdd(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                phaseTimer?.MarkOProj();
                return;
            }

            if (bf16Weights)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
                phaseTimer?.MarkAttention();
                SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
                phaseTimer?.MarkOProj();
                return;
            }

            if (kvStart == 0)
            {
                SilkLauncher.DecodeGqaAttentionOproj(runtime, q, kCache, vCache, contextScratch, wo, residual, outBuf,
                    kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);
                phaseTimer?.MarkUnsplit();
                return;
            }

            SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
            phaseTimer?.MarkAttention();
            SilkLauncher.GemmGemvAdd(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
            phaseTimer?.MarkOProj();
            return;
        }

        // LoRA-active: keep base attention+oproj+residual, then add fp32 LoRA delta on context.
        // DecodeGqaAttentionOprojFused does not write contextScratch; 2-step path is required.
        // flashDecodeMode == On also requires 2-step partial+reduce attention so contextScratch is preserved.
        if (flashDecodeMode == SilkFlashDecodeMode.On)
        {
            SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                kvLen, kvStart, numHeads, numKvHeads, headDim, scale,
                flashDecodeMode, flashDecodeKvChunkSize,
                flashPartialMx, flashPartialSum, flashPartialAccv);
        }
        else
        {
            SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
        }
        phaseTimer?.MarkAttention();

        // True single-kernel base+residual+LoRA GEMV fusion (#1546).
        if (loraRank > 0 && loraRank <= SilkKernels.MaxLoraRank)
        {
            if (int4Weights)
                SilkLauncher.GemmGemvAddLoraInt4(runtime, contextScratch, wo, woScale, loraA, loraB, outBuf, residual, loraScale, qDim, hiddenDim, loraRank, woNumBlocks);
            else if (int8Weights)
                SilkLauncher.GemmGemvAddLoraInt8(runtime, contextScratch, wo, woScale, loraA, loraB, outBuf, residual, loraScale, qDim, hiddenDim, loraRank, woNumBlocks);
            else if (bf16Weights)
                SilkLauncher.GemmGemvAddLoraBf16(runtime, contextScratch, wo, loraA, loraB, outBuf, residual, loraScale, qDim, hiddenDim, loraRank);
            else
                SilkLauncher.GemmGemvAddLora(runtime, contextScratch, wo, loraA, loraB, outBuf, residual, loraScale, qDim, hiddenDim, loraRank);
            phaseTimer?.MarkOProj();
            return;
        }

        if (int4Weights)
            SilkLauncher.GemmGemvAddSubgroupInt4(runtime, contextScratch, wo, woScale, outBuf, residual, qDim, hiddenDim, woNumBlocks);
        else if (int8Weights)
            SilkLauncher.GemmGemvAddSubgroupInt8(runtime, contextScratch, wo, woScale, outBuf, residual, qDim, hiddenDim, woNumBlocks);
        else if (bf16Weights)
            SilkLauncher.GemmGemvAddSubgroupBf16(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);
        else
            SilkLauncher.GemmGemvAdd(runtime, contextScratch, wo, outBuf, residual, qDim, hiddenDim);

        AddLoraDelta(runtime, contextScratch, loraA, loraB, loraRank, loraScale, loraTmpBuf, outBuf, 1, qDim, hiddenDim);
        phaseTimer?.MarkOProj();
    }

    public static void MlpBlock(
        SilkRuntime runtime,
        SilkBaseGemm gemm,
        nint x,
        nint gamma,
        nint wg,
        nint wgScale,
        int wgNumBlocks,
        nint gateLoraA,
        nint gateLoraB,
        nint wu,
        nint wuScale,
        int wuNumBlocks,
        nint upLoraA,
        nint upLoraB,
        nint wd,
        nint wdScale,
        int wdNumBlocks,
        nint downLoraA,
        nint downLoraB,
        nint normed,
        nint gate,
        nint up,
        nint mlp,
        nint projected,
        nint outBuf,
        nint residual,
        int hidden,
        int inter,
        float eps,
        bool bf16Weights,
        bool int8Weights,
        bool useSubgroupSwiGlu,
        int loraRank,
        float loraScale,
        nint loraTmpBuf,
        bool int4Weights = false)
    {
        bool anyLora = gateLoraA != 0 || upLoraA != 0 || downLoraA != 0;
        if (!anyLora)
        {
            if (int4Weights)
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroupInt4(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGluInt4(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
                SilkLauncher.GemmGemvAddSubgroupInt4(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
            }
            else if (int8Weights)
            {
                SilkLauncher.RmsNormGemvSwiGluSubgroupInt8(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
                SilkLauncher.GemmGemvAddSubgroupInt8(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
            }
            else if (bf16Weights)
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroupBf16(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGluBf16(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                SilkLauncher.GemmGemvAddSubgroupBf16(runtime, mlp, wd, outBuf, residual, inter, hidden);
            }
            else
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroup(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGlu(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                SilkLauncher.GemmGemvAddSubgroup(runtime, mlp, wd, outBuf, residual, inter, hidden);
            }
            return;
        }

        if (gateLoraA == 0 && upLoraA == 0)
        {
            // Base gate/up+swiglu can stay fused; down LoRA (if any) is linear after MLP.
            if (int4Weights)
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroupInt4(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGluInt4(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
            }
            else if (int8Weights)
            {
                SilkLauncher.RmsNormGemvSwiGluSubgroupInt8(runtime, x, gamma, wg, wgScale, wu, wuScale, mlp, hidden, inter, wgNumBlocks, eps);
            }
            else if (bf16Weights)
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroupBf16(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGluBf16(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
            }
            else
            {
                if (useSubgroupSwiGlu)
                    SilkLauncher.RmsNormGemvSwiGluSubgroup(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
                else
                    SilkLauncher.RmsNormGemvSwiGlu(runtime, x, gamma, wg, wu, mlp, hidden, inter, eps);
            }
        }
        else
        {
            // Gate/up LoRA deltas are pre-SwiGLU: silu(gate+Δgate)*(up+Δup).
            SilkLauncher.RmsNorm(runtime, x, gamma, normed, 1, hidden, eps);
            GemmWithLora(runtime, gemm, normed, wg, wgScale, wgNumBlocks, gateLoraA, gateLoraB, loraRank, loraScale, loraTmpBuf, gate, 1, hidden, inter, bf16Weights, int8Weights, int4Weights);
            GemmWithLora(runtime, gemm, normed, wu, wuScale, wuNumBlocks, upLoraA, upLoraB, loraRank, loraScale, loraTmpBuf, up, 1, hidden, inter, bf16Weights, int8Weights, int4Weights);
            SilkLauncher.SwiGlu(runtime, gate, up, mlp, 1, inter);
        }

        if (downLoraA == 0)
        {
            if (int4Weights)
                SilkLauncher.GemmGemvAddSubgroupInt4(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
            else if (int8Weights)
                SilkLauncher.GemmGemvAddSubgroupInt8(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
            else if (bf16Weights)
                SilkLauncher.GemmGemvAddSubgroupBf16(runtime, mlp, wd, outBuf, residual, inter, hidden);
            else
                SilkLauncher.GemmGemvAddSubgroup(runtime, mlp, wd, outBuf, residual, inter, hidden);
            return;
        }

        // True single-kernel base+residual+LoRA GEMV fusion (#1546).
        if (loraRank > 0 && loraRank <= SilkKernels.MaxLoraRank)
        {
            if (int4Weights)
                SilkLauncher.GemmGemvAddLoraInt4(runtime, mlp, wd, wdScale, downLoraA, downLoraB, outBuf, residual, loraScale, inter, hidden, loraRank, wdNumBlocks);
            else if (int8Weights)
                SilkLauncher.GemmGemvAddLoraInt8(runtime, mlp, wd, wdScale, downLoraA, downLoraB, outBuf, residual, loraScale, inter, hidden, loraRank, wdNumBlocks);
            else if (bf16Weights)
                SilkLauncher.GemmGemvAddLoraBf16(runtime, mlp, wd, downLoraA, downLoraB, outBuf, residual, loraScale, inter, hidden, loraRank);
            else
                SilkLauncher.GemmGemvAddLora(runtime, mlp, wd, downLoraA, downLoraB, outBuf, residual, loraScale, inter, hidden, loraRank);
            return;
        }

        if (int4Weights)
            SilkLauncher.GemmGemvAddSubgroupInt4(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
        else if (int8Weights)
            SilkLauncher.GemmGemvAddSubgroupInt8(runtime, mlp, wd, wdScale, outBuf, residual, inter, hidden, wdNumBlocks);
        else if (bf16Weights)
            SilkLauncher.GemmGemvAddSubgroupBf16(runtime, mlp, wd, outBuf, residual, inter, hidden);
        else
            SilkLauncher.GemmGemvAddSubgroup(runtime, mlp, wd, outBuf, residual, inter, hidden);

        AddLoraDelta(runtime, mlp, downLoraA, downLoraB, loraRank, loraScale, loraTmpBuf, outBuf, 1, inter, hidden);
    }

    /// <summary>
    /// Merges a LoRA delta into a transposed F32 weight buffer in place.
    /// Weight layout is [inFeatures, outFeatures] row-major (Silk transposed layout).
    /// Delta matches CPU merge: w[i*out + j] += scale * sum_k(A[i*rank+k] * B[k*out+j]).
    /// </summary>
    public static void MergeTransposedWeightF32(
        SilkRuntime runtime,
        nint weightBuffer,
        int inFeatures,
        int outFeatures,
        float[] aData,
        float[] bData,
        int rank,
        float scale)
    {
        if (weightBuffer == 0) throw new ArgumentException("Weight buffer is null.", nameof(weightBuffer));
        var w = runtime.Download(weightBuffer, inFeatures * outFeatures);
        ApplyLoraDeltaTransposed(w, aData, bData, inFeatures, outFeatures, rank, scale);
        runtime.Upload(weightBuffer, w);
    }

    /// <summary>
    /// Merges a LoRA delta into a transposed F16 (Half) weight buffer in place.
    /// </summary>
    public static void MergeTransposedWeightF16(
        SilkRuntime runtime,
        nint weightBuffer,
        int inFeatures,
        int outFeatures,
        float[] aData,
        float[] bData,
        int rank,
        float scale)
    {
        if (weightBuffer == 0) throw new ArgumentException("Weight buffer is null.", nameof(weightBuffer));
        var bits = runtime.DownloadUshort(weightBuffer, inFeatures * outFeatures);
        var w = new float[bits.Length];
        for (int i = 0; i < bits.Length; i++) w[i] = (float)BitConverter.UInt16BitsToHalf(bits[i]);
        ApplyLoraDeltaTransposed(w, aData, bData, inFeatures, outFeatures, rank, scale);
        for (int i = 0; i < bits.Length; i++) bits[i] = BitConverter.HalfToUInt16Bits((Half)w[i]);
        runtime.Upload(weightBuffer, bits.AsSpan());
    }

    /// <summary>
    /// Merges a LoRA delta into a transposed BF16 weight buffer in place.
    /// </summary>
    public static void MergeTransposedWeightBf16(
        SilkRuntime runtime,
        nint weightBuffer,
        int inFeatures,
        int outFeatures,
        float[] aData,
        float[] bData,
        int rank,
        float scale)
    {
        if (weightBuffer == 0) throw new ArgumentException("Weight buffer is null.", nameof(weightBuffer));
        var bf16 = runtime.DownloadBFloat16(weightBuffer, inFeatures * outFeatures);
        var w = new float[bf16.Length];
        for (int i = 0; i < bf16.Length; i++) w[i] = (float)bf16[i];
        ApplyLoraDeltaTransposed(w, aData, bData, inFeatures, outFeatures, rank, scale);
        var merged = new BFloat16[w.Length];
        for (int i = 0; i < w.Length; i++) merged[i] = (BFloat16)w[i];
        runtime.Upload(weightBuffer, merged.AsSpan());
    }

    static void ApplyLoraDeltaTransposed(
        float[] w,
        float[] aData,
        float[] bData,
        int inFeatures,
        int outFeatures,
        int rank,
        float scale)
    {
        if (aData.Length != inFeatures * rank)
            throw new InvalidOperationException($"LoRA A length mismatch: expected {inFeatures * rank}, got {aData.Length}.");
        if (bData.Length != rank * outFeatures)
            throw new InvalidOperationException($"LoRA B length mismatch: expected {rank * outFeatures}, got {bData.Length}.");
        if (w.Length != inFeatures * outFeatures)
            throw new InvalidOperationException($"Weight length mismatch: expected {inFeatures * outFeatures}, got {w.Length}.");

        for (int i = 0; i < inFeatures; i++)
        {
            int wRow = i * outFeatures;
            int aRow = i * rank;
            for (int j = 0; j < outFeatures; j++)
            {
                float sum = 0f;
                for (int k = 0; k < rank; k++)
                    sum += aData[aRow + k] * bData[k * outFeatures + j];
                w[wRow + j] += scale * sum;
            }
        }
    }
}
