namespace Nivara.Silk;

/// <summary>
/// Typed dispatch shared by the three Silk runners. Each method sets one kernel's arguments and
/// runs it over the geometry <see cref="SilkKernels"/> owns, so a runner cannot drift from the
/// kernel's argument order or its grid. The runners keep their own <c>Launch*</c> wrappers where
/// the call closes over runner state (hidden size, epsilon, scale, attention band).
/// </summary>
internal static class SilkLauncher
{
    /// <summary>One output slot of <see cref="RmsNormGemv"/>: its weight matrix, an optional bias
    /// row, its destination, and its output width. Trailing slots are omitted rather than passed as
    /// four zeros, so a call site cannot wire a slot's width to another slot's buffer.</summary>
    public readonly record struct GemvSlot(nint Weight, nint Bias, nint Output, int Cols, nint Scale = 0);

    public static void Gather(SilkRuntime runtime, nint table, nint ids, nint y, int n, int hidden)
    {
        runtime.SetBuffer(SilkKernels.GatherRows, 0, table);
        runtime.SetBuffer(SilkKernels.GatherRows, 1, ids);
        runtime.SetBuffer(SilkKernels.GatherRows, 2, y);
        runtime.SetUInt32(SilkKernels.GatherRows, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.GatherRows, 4, (uint)hidden);
        Linear(runtime, SilkKernels.GatherRows, n);
    }

    /// <summary>Fused gather + scalar scale (issue #2006): <c>y[idx] = table[ids[row]*hidden+col] * s</c>.</summary>
    public static void GatherScale(SilkRuntime runtime, nint table, nint ids, nint y, float s, int n, int hidden)
    {
        runtime.SetBuffer(SilkKernels.GatherRowsScale, 0, table);
        runtime.SetBuffer(SilkKernels.GatherRowsScale, 1, ids);
        runtime.SetBuffer(SilkKernels.GatherRowsScale, 2, y);
        runtime.SetFloat32(SilkKernels.GatherRowsScale, 3, s);
        runtime.SetUInt32(SilkKernels.GatherRowsScale, 4, (uint)n);
        runtime.SetUInt32(SilkKernels.GatherRowsScale, 5, (uint)hidden);
        Linear(runtime, SilkKernels.GatherRowsScale, n);
    }

    public static void GatherBf16(SilkRuntime runtime, nint table, nint ids, nint y, int n, int hidden)
    {
        runtime.SetBuffer(SilkKernels.GatherRowsBf16, 0, table);
        runtime.SetBuffer(SilkKernels.GatherRowsBf16, 1, ids);
        runtime.SetBuffer(SilkKernels.GatherRowsBf16, 2, y);
        runtime.SetUInt32(SilkKernels.GatherRowsBf16, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.GatherRowsBf16, 4, (uint)hidden);
        Linear(runtime, SilkKernels.GatherRowsBf16, n);
    }

    public static void GatherF16(SilkRuntime runtime, nint table, nint ids, nint y, int n, int hidden)
    {
        runtime.SetBuffer(SilkKernels.GatherRowsF16, 0, table);
        runtime.SetBuffer(SilkKernels.GatherRowsF16, 1, ids);
        runtime.SetBuffer(SilkKernels.GatherRowsF16, 2, y);
        runtime.SetUInt32(SilkKernels.GatherRowsF16, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.GatherRowsF16, 4, (uint)hidden);
        Linear(runtime, SilkKernels.GatherRowsF16, n);
    }

    public static void LayerNormBf16Act(
        SilkRuntime runtime, nint src, nint gamma, nint beta, nint y, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.LayerNormBf16Act, 0, src);
        runtime.SetBuffer(SilkKernels.LayerNormBf16Act, 1, gamma);
        runtime.SetBuffer(SilkKernels.LayerNormBf16Act, 2, beta);
        runtime.SetBuffer(SilkKernels.LayerNormBf16Act, 3, y);
        runtime.SetUInt32(SilkKernels.LayerNormBf16Act, 4, (uint)rows);
        runtime.SetUInt32(SilkKernels.LayerNormBf16Act, 5, (uint)cols);
        runtime.SetFloat32(SilkKernels.LayerNormBf16Act, 6, eps);
        Linear(runtime, SilkKernels.LayerNormBf16Act, rows);
    }

    public static void AddBf16Act(SilkRuntime runtime, nint a, nint b, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.AddBf16Act, 0, a);
        runtime.SetBuffer(SilkKernels.AddBf16Act, 1, b);
        runtime.SetBuffer(SilkKernels.AddBf16Act, 2, y);
        runtime.SetUInt32(SilkKernels.AddBf16Act, 3, (uint)n);
        Linear(runtime, SilkKernels.AddBf16Act, n);
    }

    public static void AddBiasBf16Act(SilkRuntime runtime, nint x, nint bias, nint y, int rows, int cols)
    {
        runtime.SetBuffer(SilkKernels.AddBiasBf16Act, 0, x);
        runtime.SetBuffer(SilkKernels.AddBiasBf16Act, 1, bias);
        runtime.SetBuffer(SilkKernels.AddBiasBf16Act, 2, y);
        runtime.SetUInt32(SilkKernels.AddBiasBf16Act, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.AddBiasBf16Act, 4, (uint)cols);
        Linear(runtime, SilkKernels.AddBiasBf16Act, rows * cols);
    }

    public static void GatherBf16Act(SilkRuntime runtime, nint table, nint ids, nint y, int n, int hidden)
    {
        runtime.SetBuffer(SilkKernels.GatherRowsBf16Act, 0, table);
        runtime.SetBuffer(SilkKernels.GatherRowsBf16Act, 1, ids);
        runtime.SetBuffer(SilkKernels.GatherRowsBf16Act, 2, y);
        runtime.SetUInt32(SilkKernels.GatherRowsBf16Act, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.GatherRowsBf16Act, 4, (uint)hidden);
        Linear(runtime, SilkKernels.GatherRowsBf16Act, n);
    }
    public static void LayerNorm(
        SilkRuntime runtime, nint src, nint gamma, nint beta, nint y, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.LayerNorm, 0, src);
        runtime.SetBuffer(SilkKernels.LayerNorm, 1, gamma);
        runtime.SetBuffer(SilkKernels.LayerNorm, 2, beta);
        runtime.SetBuffer(SilkKernels.LayerNorm, 3, y);
        runtime.SetUInt32(SilkKernels.LayerNorm, 4, (uint)rows);
        runtime.SetUInt32(SilkKernels.LayerNorm, 5, (uint)cols);
        runtime.SetFloat32(SilkKernels.LayerNorm, 6, eps);
        Linear(runtime, SilkKernels.LayerNorm, rows);
    }

    public static void LayerNormResidual(
        SilkRuntime runtime, nint a, nint b, nint gamma, nint beta, nint y, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.LayerNormResidual, 0, a);
        runtime.SetBuffer(SilkKernels.LayerNormResidual, 1, b);
        runtime.SetBuffer(SilkKernels.LayerNormResidual, 2, gamma);
        runtime.SetBuffer(SilkKernels.LayerNormResidual, 3, beta);
        runtime.SetBuffer(SilkKernels.LayerNormResidual, 4, y);
        runtime.SetUInt32(SilkKernels.LayerNormResidual, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.LayerNormResidual, 6, (uint)cols);
        runtime.SetFloat32(SilkKernels.LayerNormResidual, 7, eps);
        Linear(runtime, SilkKernels.LayerNormResidual, rows);
    }

    public static void AttentionBf16Act(
        SilkRuntime runtime, nint q, nint k, nint v, nint mask, nint output,
        int batch, int seqLen, int numHeads, int headDim, float scale)
    {
        string kernelName = SilkKernels.AttentionBf16Act;
        runtime.SetBuffer(kernelName, 0, q);
        runtime.SetBuffer(kernelName, 1, k);
        runtime.SetBuffer(kernelName, 2, v);
        runtime.SetBuffer(kernelName, 3, mask);
        runtime.SetBuffer(kernelName, 4, output);
        runtime.SetUInt32(kernelName, 5, (uint)batch);
        runtime.SetUInt32(kernelName, 6, (uint)seqLen);
        runtime.SetUInt32(kernelName, 7, (uint)numHeads);
        runtime.SetUInt32(kernelName, 8, (uint)headDim);
        runtime.SetInt32(kernelName, 9, -1);
        runtime.SetFloat32(kernelName, 10, scale);
        int total = batch * numHeads * seqLen;
        // use Linear global rounding
        int g = (total == 0 ? 1 : total);
        runtime.Run(kernelName, [(nuint)SilkKernels.AttentionGlobal(g)], [(nuint)SilkKernels.AttentionGroupSize]);
    }
    /// <summary>
    /// The bias-free ModernBERT GEMM: three buffers and the three dimensions, no epilogue.
    /// </summary>
    public static void Gemm(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.Gemm, 0, a);
        runtime.SetBuffer(SilkKernels.Gemm, 1, b);
        runtime.SetBuffer(SilkKernels.Gemm, 2, c);
        runtime.SetUInt32(SilkKernels.Gemm, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.Gemm, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.Gemm, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.Gemm, aRows, bCols);
    }


    /// <summary>
    /// A Row4 epilogue GEMM (<c>gemm_row4_bias</c>, <c>gemm_row4_gelu</c>, <c>gemm_row4_relu</c>,
    /// <c>gemm_row4_qkv</c>): the six shared arguments plus, when <paramref name="blockWidth"/> is
    /// set, the extra block width <c>gemm_row4_qkv</c> takes.
    /// </summary>
    public static void GemmEpilogue(
        SilkRuntime runtime, string kernel, nint a, nint b, nint c, nint bias,
        int aRows, int aCols, int bCols, int? blockWidth = null)
    {
        runtime.SetBuffer(kernel, 0, a);
        runtime.SetBuffer(kernel, 1, b);
        runtime.SetBuffer(kernel, 2, c);
        runtime.SetBuffer(kernel, 3, bias);
        runtime.SetUInt32(kernel, 4, (uint)aRows);
        runtime.SetUInt32(kernel, 5, (uint)aCols);
        runtime.SetUInt32(kernel, 6, (uint)bCols);
        if (blockWidth is int width)
            runtime.SetUInt32(kernel, 7, (uint)width);
        GemmGrid(runtime, kernel, aRows, bCols);
    }

    /// <summary>INT8-weight variant of <see cref="GemmEpilogue"/> for block32-quantized weights (dequant-on-kernel).</summary>
    public static void GemmEpilogueInt8(
        SilkRuntime runtime, string kernel, nint a, nint b, nint bscale, nint c, nint bias,
        int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(kernel, 0, a);
        runtime.SetBuffer(kernel, 1, b);
        runtime.SetBuffer(kernel, 2, bscale);
        runtime.SetBuffer(kernel, 3, c);
        runtime.SetBuffer(kernel, 4, bias);
        runtime.SetUInt32(kernel, 5, (uint)aRows);
        runtime.SetUInt32(kernel, 6, (uint)aCols);
        runtime.SetUInt32(kernel, 7, (uint)bCols);
        runtime.SetUInt32(kernel, 8, (uint)numBlocks);
        GemmGrid(runtime, kernel, aRows, bCols);
    }

    /// <summary>INT4-weight variant of <see cref="GemmEpilogue"/> for block32-quantized weights (dequant-on-kernel).</summary>
    public static void GemmEpilogueInt4(
        SilkRuntime runtime, string kernel, nint a, nint b, nint bscale, nint c, nint bias,
        int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(kernel, 0, a);
        runtime.SetBuffer(kernel, 1, b);
        runtime.SetBuffer(kernel, 2, bscale);
        runtime.SetBuffer(kernel, 3, c);
        runtime.SetBuffer(kernel, 4, bias);
        runtime.SetUInt32(kernel, 5, (uint)aRows);
        runtime.SetUInt32(kernel, 6, (uint)aCols);
        runtime.SetUInt32(kernel, 7, (uint)bCols);
        runtime.SetUInt32(kernel, 8, (uint)numBlocks);
        GemmGrid(runtime, kernel, aRows, bCols);
    }

    /// <summary>Fused GEMM + bias + half-split RoPE epilogue for Q/K prefill projections (#1542).</summary>
    public static void GemmBiasRope(
        SilkRuntime runtime, nint a, nint b, nint c, nint bias, nint posIds, nint cos, nint sin,
        int aRows, int aCols, int bCols, int numHeads, int headDim, bool hasBias)
    {
        GemmBiasRopeImpl(runtime, SilkKernels.GemmBiasRope, a, b, c, bias, posIds, cos, sin, aRows, aCols, bCols, numHeads, headDim, hasBias);
    }

    /// <summary>BF16-weight variant of <see cref="GemmBiasRope"/> (#1542).</summary>
    public static void GemmBiasRopeBf16(
        SilkRuntime runtime, nint a, nint b, nint c, nint bias, nint posIds, nint cos, nint sin,
        int aRows, int aCols, int bCols, int numHeads, int headDim, bool hasBias)
    {
        GemmBiasRopeImpl(runtime, SilkKernels.GemmBiasRopeBf16, a, b, c, bias, posIds, cos, sin, aRows, aCols, bCols, numHeads, headDim, hasBias);
    }

    /// <summary>F16-weight variant of <see cref="GemmBiasRope"/> (#1548).</summary>
    public static void GemmBiasRopeF16(
        SilkRuntime runtime, nint a, nint b, nint c, nint bias, nint posIds, nint cos, nint sin,
        int aRows, int aCols, int bCols, int numHeads, int headDim, bool hasBias)
    {
        GemmBiasRopeImpl(runtime, SilkKernels.GemmBiasRopeF16, a, b, c, bias, posIds, cos, sin, aRows, aCols, bCols, numHeads, headDim, hasBias);
    }

    /// <summary>Activation-level BF16 variant of <see cref="GemmBiasRope"/> (#1548).</summary>
    public static void GemmBiasRopeBf16Act(
        SilkRuntime runtime, nint a, nint b, nint c, nint bias, nint posIds, nint cos, nint sin,
        int aRows, int aCols, int bCols, int numHeads, int headDim, bool hasBias)
    {
        GemmBiasRopeImpl(runtime, SilkKernels.GemmBiasRopeBf16Act, a, b, c, bias, posIds, cos, sin, aRows, aCols, bCols, numHeads, headDim, hasBias);
    }

    static void GemmBiasRopeImpl(
        SilkRuntime runtime, string kernel, nint a, nint b, nint c, nint bias, nint posIds, nint cos, nint sin,
        int aRows, int aCols, int bCols, int numHeads, int headDim, bool hasBias)
    {
        if (headDim != SilkKernels.GemmTileCols)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, $"GemmBiasRope requires headDim == {SilkKernels.GemmTileCols}.");
        if (bCols % headDim != 0)
            throw new ArgumentException($"bCols ({bCols}) must be a multiple of headDim ({headDim}).", nameof(bCols));
        runtime.SetBuffer(kernel, 0, a);
        runtime.SetBuffer(kernel, 1, b);
        runtime.SetBuffer(kernel, 2, c);
        runtime.SetBuffer(kernel, 3, bias);
        runtime.SetBuffer(kernel, 4, posIds);
        runtime.SetBuffer(kernel, 5, cos);
        runtime.SetBuffer(kernel, 6, sin);
        runtime.SetUInt32(kernel, 7, (uint)aRows);
        runtime.SetUInt32(kernel, 8, (uint)aCols);
        runtime.SetUInt32(kernel, 9, (uint)bCols);
        runtime.SetUInt32(kernel, 10, (uint)numHeads);
        runtime.SetUInt32(kernel, 11, (uint)headDim);
        runtime.SetUInt32(kernel, 12, hasBias ? 1u : 0u);
        GemmGrid(runtime, kernel, aRows, bCols);
    }

    public static void Attention(
        SilkRuntime runtime, nint q, nint k, nint v, nint mask, nint output,
        int batch, int seqLen, int numHeads, int headDim, int band, float scale)
    {
        string kernelName = band >= 0
            && 2 * band + 1 <= SilkKernels.SlidingAttentionCacheSize
            ? SilkKernels.AttentionSliding
            : SilkKernels.Attention;

        runtime.SetBuffer(kernelName, 0, q);
        runtime.SetBuffer(kernelName, 1, k);
        runtime.SetBuffer(kernelName, 2, v);
        runtime.SetBuffer(kernelName, 3, mask);
        runtime.SetBuffer(kernelName, 4, output);
        runtime.SetUInt32(kernelName, 5, (uint)batch);
        runtime.SetUInt32(kernelName, 6, (uint)seqLen);
        runtime.SetUInt32(kernelName, 7, (uint)numHeads);
        runtime.SetUInt32(kernelName, 8, (uint)headDim);
        runtime.SetInt32(kernelName, 9, band);
        runtime.SetFloat32(kernelName, 10, scale);
        runtime.Run(
            kernelName,
            [(nuint)SilkKernels.AttentionGlobal(batch * numHeads * seqLen)],
            [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void AttentionBackwardPrep(
        SilkRuntime runtime, nint qkv, nint mask, nint dAttn, nint probs, nint delta,
        int batch, int seqLen, int numHeads, int headDim, int band, float scale)
    {
        runtime.SetBuffer(SilkKernels.AttentionBackwardPrep, 0, qkv);
        runtime.SetBuffer(SilkKernels.AttentionBackwardPrep, 1, mask);
        runtime.SetBuffer(SilkKernels.AttentionBackwardPrep, 2, dAttn);
        runtime.SetBuffer(SilkKernels.AttentionBackwardPrep, 3, probs);
        runtime.SetBuffer(SilkKernels.AttentionBackwardPrep, 4, delta);
        runtime.SetUInt32(SilkKernels.AttentionBackwardPrep, 5, (uint)batch);
        runtime.SetUInt32(SilkKernels.AttentionBackwardPrep, 6, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.AttentionBackwardPrep, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.AttentionBackwardPrep, 8, (uint)headDim);
        runtime.SetInt32(SilkKernels.AttentionBackwardPrep, 9, band);
        runtime.SetFloat32(SilkKernels.AttentionBackwardPrep, 10, scale);
        runtime.Run(
            SilkKernels.AttentionBackwardPrep,
            [(nuint)SilkKernels.AttentionGlobal(batch * numHeads * seqLen)],
            [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void CausalAttentionBackwardPrep(
        SilkRuntime runtime, nint qkv, nint dAttn, nint probs, nint delta,
        int batch, int seqLen, int numHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.CausalAttentionBackwardPrep, 0, qkv);
        runtime.SetBuffer(SilkKernels.CausalAttentionBackwardPrep, 1, dAttn);
        runtime.SetBuffer(SilkKernels.CausalAttentionBackwardPrep, 2, probs);
        runtime.SetBuffer(SilkKernels.CausalAttentionBackwardPrep, 3, delta);
        runtime.SetUInt32(SilkKernels.CausalAttentionBackwardPrep, 4, (uint)batch);
        runtime.SetUInt32(SilkKernels.CausalAttentionBackwardPrep, 5, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.CausalAttentionBackwardPrep, 6, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.CausalAttentionBackwardPrep, 7, (uint)headDim);
        runtime.SetFloat32(SilkKernels.CausalAttentionBackwardPrep, 8, scale);
        runtime.Run(
            SilkKernels.CausalAttentionBackwardPrep,
            [(nuint)SilkKernels.AttentionGlobal(batch * numHeads * seqLen)],
            [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void AttentionBackwardDq(
        SilkRuntime runtime, nint qkv, nint probs, nint delta, nint dAttn, nint dQkv,
        int batch, int seqLen, int numHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.AttentionBackwardDq, 0, qkv);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDq, 1, probs);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDq, 2, delta);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDq, 3, dAttn);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDq, 4, dQkv);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDq, 5, (uint)batch);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDq, 6, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDq, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDq, 8, (uint)headDim);
        runtime.SetFloat32(SilkKernels.AttentionBackwardDq, 9, scale);
        runtime.Run(
            SilkKernels.AttentionBackwardDq,
            [(nuint)SilkKernels.AttentionGlobal(batch * numHeads * seqLen)],
            [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void AttentionBackwardDkv(
        SilkRuntime runtime, nint qkv, nint probs, nint delta, nint dAttn, nint dQkv,
        int batch, int seqLen, int numHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.AttentionBackwardDkv, 0, qkv);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDkv, 1, probs);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDkv, 2, delta);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDkv, 3, dAttn);
        runtime.SetBuffer(SilkKernels.AttentionBackwardDkv, 4, dQkv);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDkv, 5, (uint)batch);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDkv, 6, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDkv, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.AttentionBackwardDkv, 8, (uint)headDim);
        runtime.SetFloat32(SilkKernels.AttentionBackwardDkv, 9, scale);
        runtime.Run(
            SilkKernels.AttentionBackwardDkv,
            [(nuint)SilkKernels.AttentionGlobal(batch * numHeads * seqLen)],
            [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void CausalGqaAttentionBackwardPrep(
        SilkRuntime runtime, nint q, nint k, nint v, nint dAttn, nint lse, nint delta,
        int seqLen, int numHeads, int numKvHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 0, q);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 1, k);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 2, v);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 3, dAttn);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 4, lse);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardPrep, 5, delta);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardPrep, 6, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardPrep, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardPrep, 8, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardPrep, 9, (uint)headDim);
        runtime.SetFloat32(SilkKernels.CausalGqaAttentionBackwardPrep, 10, scale);
        runtime.Run(SilkKernels.CausalGqaAttentionBackwardPrep,
            [(nuint)SilkKernels.AttentionGlobal(seqLen * numHeads)], [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void CausalGqaAttentionBackwardDq(
        SilkRuntime runtime, nint q, nint k, nint v, nint dAttn, nint lse, nint delta, nint dQ,
        int seqLen, int numHeads, int numKvHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 0, q);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 1, k);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 2, v);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 3, dAttn);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 4, lse);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 5, delta);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDq, 6, dQ);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDq, 7, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDq, 8, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDq, 9, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDq, 10, (uint)headDim);
        runtime.SetFloat32(SilkKernels.CausalGqaAttentionBackwardDq, 11, scale);
        runtime.Run(SilkKernels.CausalGqaAttentionBackwardDq,
            [(nuint)SilkKernels.AttentionGlobal(seqLen * numHeads)], [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void CausalGqaAttentionBackwardDkv(
        SilkRuntime runtime, nint q, nint k, nint v, nint dAttn, nint lse, nint delta, nint dK, nint dV,
        int seqLen, int numHeads, int numKvHeads, int headDim, float scale)
    {
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 0, q);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 1, k);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 2, v);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 3, dAttn);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 4, lse);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 5, delta);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 6, dK);
        runtime.SetBuffer(SilkKernels.CausalGqaAttentionBackwardDkv, 7, dV);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDkv, 8, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDkv, 9, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDkv, 10, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttentionBackwardDkv, 11, (uint)headDim);
        runtime.SetFloat32(SilkKernels.CausalGqaAttentionBackwardDkv, 12, scale);
        runtime.Run(SilkKernels.CausalGqaAttentionBackwardDkv,
            [(nuint)SilkKernels.AttentionGlobal(seqLen * numKvHeads)], [(nuint)SilkKernels.AttentionGroupSize]);
    }

    public static void Add(SilkRuntime runtime, nint a, nint b, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Add, 0, a);
        runtime.SetBuffer(SilkKernels.Add, 1, b);
        runtime.SetBuffer(SilkKernels.Add, 2, y);
        runtime.SetUInt32(SilkKernels.Add, 3, (uint)n);
        Linear(runtime, SilkKernels.Add, n);
    }

    public static void AddBias(SilkRuntime runtime, nint x, nint bias, nint y, int rows, int cols)
    {
        runtime.SetBuffer(SilkKernels.AddBias, 0, x);
        runtime.SetBuffer(SilkKernels.AddBias, 1, bias);
        runtime.SetBuffer(SilkKernels.AddBias, 2, y);
        runtime.SetUInt32(SilkKernels.AddBias, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.AddBias, 4, (uint)cols);
        Linear(runtime, SilkKernels.AddBias, rows * cols);
    }

    public static void Split(SilkRuntime runtime, nint src, nint dst, int rows, int cols, int parts, int part)
    {
        runtime.SetBuffer(SilkKernels.SplitColumns, 0, src);
        runtime.SetBuffer(SilkKernels.SplitColumns, 1, dst);
        runtime.SetUInt32(SilkKernels.SplitColumns, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.SplitColumns, 3, (uint)cols);
        runtime.SetUInt32(SilkKernels.SplitColumns, 4, (uint)parts);
        runtime.SetUInt32(SilkKernels.SplitColumns, 5, (uint)part);
        Linear(runtime, SilkKernels.SplitColumns, rows * cols);
    }

    public static void Rotary(
        SilkRuntime runtime, nint buffer, nint posIds, nint cos, nint sin, int rows, int numHeads, int headDim, int halfDim)
    {
        runtime.SetBuffer(SilkKernels.Rotary, 0, buffer);
        runtime.SetBuffer(SilkKernels.Rotary, 1, posIds);
        runtime.SetBuffer(SilkKernels.Rotary, 2, cos);
        runtime.SetBuffer(SilkKernels.Rotary, 3, sin);
        runtime.SetBuffer(SilkKernels.Rotary, 4, buffer);
        runtime.SetUInt32(SilkKernels.Rotary, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.Rotary, 6, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.Rotary, 7, (uint)headDim);
        Linear(runtime, SilkKernels.Rotary, rows * numHeads * halfDim);
    }

    public static void RotaryBackward(
        SilkRuntime runtime, nint dy, nint posIds, nint cos, nint sin, nint dx, int rows, int numHeads, int headDim, int halfDim)
    {
        runtime.SetBuffer(SilkKernels.RotaryBackward, 0, dy);
        runtime.SetBuffer(SilkKernels.RotaryBackward, 1, posIds);
        runtime.SetBuffer(SilkKernels.RotaryBackward, 2, cos);
        runtime.SetBuffer(SilkKernels.RotaryBackward, 3, sin);
        runtime.SetBuffer(SilkKernels.RotaryBackward, 4, dx);
        runtime.SetUInt32(SilkKernels.RotaryBackward, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.RotaryBackward, 6, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.RotaryBackward, 7, (uint)headDim);
        Linear(runtime, SilkKernels.RotaryBackward, rows * numHeads * halfDim);
    }

    /// <summary>Fused Q+K half-split RoPE in one dispatch. Saves one kernel dispatch per layer
    /// compared with two separate <see cref="Rotary"/> launches.</summary>
    public static void RotaryQk(
        SilkRuntime runtime, nint q, nint k, nint posIds, nint cos, nint sin,
        int rows, int numHeadsQ, int numHeadsK, int headDim, int halfDim)
    {
        runtime.SetBuffer(SilkKernels.RotaryQk, 0, q);
        runtime.SetBuffer(SilkKernels.RotaryQk, 1, k);
        runtime.SetBuffer(SilkKernels.RotaryQk, 2, posIds);
        runtime.SetBuffer(SilkKernels.RotaryQk, 3, cos);
        runtime.SetBuffer(SilkKernels.RotaryQk, 4, sin);
        runtime.SetBuffer(SilkKernels.RotaryQk, 5, q);
        runtime.SetBuffer(SilkKernels.RotaryQk, 6, k);
        runtime.SetUInt32(SilkKernels.RotaryQk, 7, (uint)rows);
        runtime.SetUInt32(SilkKernels.RotaryQk, 8, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RotaryQk, 9, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RotaryQk, 10, (uint)headDim);
        Linear(runtime, SilkKernels.RotaryQk, rows * (numHeadsQ + numHeadsK) * halfDim);
    }

    /// <summary>Fused Q+K bias add + half-split RoPE in one dispatch (#1461 prefill path).</summary>
    public static void RotaryQkBias(
        SilkRuntime runtime, nint q, nint k, nint biasQ, nint biasK, nint posIds, nint cos, nint sin,
        int rows, int numHeadsQ, int numHeadsK, int headDim, int halfDim, bool hasBias)
    {
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 0, q);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 1, k);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 2, biasQ);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 3, biasK);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 4, posIds);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 5, cos);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 6, sin);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 7, q);
        runtime.SetBuffer(SilkKernels.RotaryQkBias, 8, k);
        runtime.SetUInt32(SilkKernels.RotaryQkBias, 9, (uint)rows);
        runtime.SetUInt32(SilkKernels.RotaryQkBias, 10, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RotaryQkBias, 11, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RotaryQkBias, 12, (uint)headDim);
        runtime.SetUInt32(SilkKernels.RotaryQkBias, 13, hasBias ? 1u : 0u);
        Linear(runtime, SilkKernels.RotaryQkBias, rows * (numHeadsQ + numHeadsK) * halfDim);
    }

    public static void GeGlu(SilkRuntime runtime, nint src, nint y, int rows, int intermediate)
    {
        runtime.SetBuffer(SilkKernels.GeGlu, 0, src);
        runtime.SetBuffer(SilkKernels.GeGlu, 1, y);
        runtime.SetUInt32(SilkKernels.GeGlu, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.GeGlu, 3, (uint)intermediate);
        Linear(runtime, SilkKernels.GeGlu, rows * intermediate);
    }

    public static void RmsNorm(SilkRuntime runtime, nint src, nint gamma, nint y, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNorm, 0, src);
        runtime.SetBuffer(SilkKernels.RmsNorm, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNorm, 2, y);
        runtime.SetUInt32(SilkKernels.RmsNorm, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.RmsNorm, 4, (uint)cols);
        runtime.SetFloat32(SilkKernels.RmsNorm, 5, eps);
        Linear(runtime, SilkKernels.RmsNorm, rows);
    }

    /// <summary>Fused residual add + RMSNorm: <c>residualOut = residual + delta</c>,
    /// <c>normedOut = rmsnorm(residualOut) * gamma</c>. <paramref name="residualOut"/> may alias
    /// <paramref name="residual"/>.</summary>
    public static void RmsNormResidual(
        SilkRuntime runtime, nint residual, nint delta, nint gamma, nint residualOut, nint normedOut,
        int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormResidual, 0, residual);
        runtime.SetBuffer(SilkKernels.RmsNormResidual, 1, delta);
        runtime.SetBuffer(SilkKernels.RmsNormResidual, 2, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormResidual, 3, residualOut);
        runtime.SetBuffer(SilkKernels.RmsNormResidual, 4, normedOut);
        runtime.SetUInt32(SilkKernels.RmsNormResidual, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.RmsNormResidual, 6, (uint)cols);
        runtime.SetFloat32(SilkKernels.RmsNormResidual, 7, eps);
        Linear(runtime, SilkKernels.RmsNormResidual, rows);
    }

    public static void Silu(SilkRuntime runtime, nint src, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Silu, 0, src);
        runtime.SetBuffer(SilkKernels.Silu, 1, y);
        runtime.SetUInt32(SilkKernels.Silu, 2, (uint)n);
        Linear(runtime, SilkKernels.Silu, n);
    }

    public static void SwiGlu(SilkRuntime runtime, nint gate, nint up, nint y, int rows, int intermediate)
    {
        runtime.SetBuffer(SilkKernels.SwiGlu, 0, gate);
        runtime.SetBuffer(SilkKernels.SwiGlu, 1, up);
        runtime.SetBuffer(SilkKernels.SwiGlu, 2, y);
        runtime.SetUInt32(SilkKernels.SwiGlu, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.SwiGlu, 4, (uint)intermediate);
        Linear(runtime, SilkKernels.SwiGlu, rows * intermediate);
    }

    public static void SwiGluBackward(SilkRuntime runtime, nint dy, nint gate, nint up, nint dGate, nint dUp, int rows, int intermediate)
    {
        runtime.SetBuffer(SilkKernels.SwiGluBackward, 0, dy);
        runtime.SetBuffer(SilkKernels.SwiGluBackward, 1, gate);
        runtime.SetBuffer(SilkKernels.SwiGluBackward, 2, up);
        runtime.SetBuffer(SilkKernels.SwiGluBackward, 3, dGate);
        runtime.SetBuffer(SilkKernels.SwiGluBackward, 4, dUp);
        runtime.SetUInt32(SilkKernels.SwiGluBackward, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.SwiGluBackward, 6, (uint)intermediate);
        Linear(runtime, SilkKernels.SwiGluBackward, rows * intermediate);
    }

    public static void CausalGqaAttention(
        SilkRuntime runtime, nint q, nint k, nint v, nint output,
        int seqLen, int numHeads, int numKvHeads, int headDim, float scale)
        => CausalGqaAttention(runtime, q, k, v, output, seqLen, numHeads, numKvHeads, headDim, scale, 0);

    public static void CausalGqaAttention(
        SilkRuntime runtime, nint q, nint k, nint v, nint output,
        int seqLen, int numHeads, int numKvHeads, int headDim, float scale, int slidingWindow)
    {
        if (slidingWindow < 0)
            throw new ArgumentOutOfRangeException(nameof(slidingWindow), slidingWindow, "slidingWindow must be >= 0 (0 means full context).");

        runtime.SetBuffer(SilkKernels.CausalGqaAttention, 0, q);
        runtime.SetBuffer(SilkKernels.CausalGqaAttention, 1, k);
        runtime.SetBuffer(SilkKernels.CausalGqaAttention, 2, v);
        runtime.SetBuffer(SilkKernels.CausalGqaAttention, 3, output);
        runtime.SetUInt32(SilkKernels.CausalGqaAttention, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.CausalGqaAttention, 5, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttention, 6, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.CausalGqaAttention, 7, (uint)headDim);
        runtime.SetFloat32(SilkKernels.CausalGqaAttention, 8, scale);
        runtime.SetUInt32(SilkKernels.CausalGqaAttention, 9, (uint)slidingWindow);
        int total = seqLen * numHeads;
        runtime.Run(
            SilkKernels.CausalGqaAttention,
            [(nuint)SilkKernels.LinearGlobal(total)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Bidirectional GQA attention for encoder models (supports sliding band and padding mask).</summary>
    public static void BatchedGqaAttention(
        SilkRuntime runtime, nint q, nint k, nint v, nint mask, nint output,
        int batch, int seqLen, int numHeads, int numKvHeads, int headDim, int band, float scale)
    {
        runtime.SetBuffer(SilkKernels.BatchedGqaAttention, 0, q);
        runtime.SetBuffer(SilkKernels.BatchedGqaAttention, 1, k);
        runtime.SetBuffer(SilkKernels.BatchedGqaAttention, 2, v);
        runtime.SetBuffer(SilkKernels.BatchedGqaAttention, 3, mask);
        runtime.SetBuffer(SilkKernels.BatchedGqaAttention, 4, output);
        runtime.SetUInt32(SilkKernels.BatchedGqaAttention, 5, (uint)batch);
        runtime.SetUInt32(SilkKernels.BatchedGqaAttention, 6, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.BatchedGqaAttention, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.BatchedGqaAttention, 8, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.BatchedGqaAttention, 9, (uint)headDim);
        runtime.SetInt32(SilkKernels.BatchedGqaAttention, 10, band);
        runtime.SetFloat32(SilkKernels.BatchedGqaAttention, 11, scale);
        int total = batch * seqLen * numHeads;
        runtime.Run(
            SilkKernels.BatchedGqaAttention,
            [(nuint)SilkKernels.LinearGlobal(total)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void DecodeGqaAttention(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
        int kvLen, int numHeads, int numKvHeads, int headDim, float scale)
        => DecodeGqaAttention(runtime, q, kCache, vCache, output, kvLen, 0, numHeads, numKvHeads, headDim, scale);

    public static void DecodeGqaAttention(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
        int kvLen, int kvStart, int numHeads, int numKvHeads, int headDim, float scale)
    {
        if (kvStart < 0 || kvStart > kvLen)
            throw new ArgumentOutOfRangeException(nameof(kvStart), kvStart, $"kvStart must be in [0, {kvLen}].");

        runtime.SetBuffer(SilkKernels.DecodeGqaAttention, 0, q);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttention, 1, kCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttention, 2, vCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttention, 3, output);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttention, 4, (uint)kvLen);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttention, 5, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttention, 6, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttention, 7, (uint)headDim);
        runtime.SetFloat32(SilkKernels.DecodeGqaAttention, 8, scale);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttention, 9, (uint)kvStart);
        int groupSize = SilkKernels.AttentionGroupSize;
        runtime.Run(
            SilkKernels.DecodeGqaAttention,
            [(nuint)(numHeads * groupSize)],
            [(nuint)groupSize]);
    }

    /// <summary>
    /// Decode (single-query) GQA attention with optional flash-decoding (kv-split + reduction, #1497).
    /// <see cref="SilkFlashDecodeMode.Off"/> preserves the existing single-pass split behavior.
    /// <see cref="SilkFlashDecodeMode.On"/> splits kvLen into chunks across work-groups per head,
    /// emits per-head per-chunk online-softmax partials, then reduces them into <paramref name="output"/>.
    /// Impossible or numerically unsound configurations fail loudly.
    /// </summary>
    public static void DecodeGqaAttention(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
        int kvLen, int numHeads, int numKvHeads, int headDim, float scale,
        SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize,
        nint partialMx, nint partialSum, nint partialAccv)
        => DecodeGqaAttention(runtime, q, kCache, vCache, output, kvLen, 0, numHeads, numKvHeads, headDim, scale,
            flashDecodeMode, flashDecodeKvChunkSize, partialMx, partialSum, partialAccv);

    /// <summary>
    /// Decode (single-query) GQA attention with optional flash-decoding and a sliding-window start bound.
    /// <paramref name="kvStart"/> is the first KV position to attend (0 for full context).
    /// </summary>
    public static void DecodeGqaAttention(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
        int kvLen, int kvStart, int numHeads, int numKvHeads, int headDim, float scale,
        SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize,
        nint partialMx, nint partialSum, nint partialAccv)
    {
        if (kvStart < 0 || kvStart > kvLen)
            throw new ArgumentOutOfRangeException(nameof(kvStart), kvStart, $"kvStart must be in [0, {kvLen}].");

        if (flashDecodeMode == SilkFlashDecodeMode.Off)
        {
            DecodeGqaAttention(runtime, q, kCache, vCache, output, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
            return;
        }

        if (flashDecodeMode != SilkFlashDecodeMode.On)
            throw new ArgumentOutOfRangeException(nameof(flashDecodeMode), flashDecodeMode, "Unsupported flash-decode mode.");

        ValidateFlashDecodeRuntimeConfig(runtime, kvLen, numHeads, numKvHeads, headDim, flashDecodeKvChunkSize);
        int numChunks = GetFlashDecodeChunkCount(kvLen, flashDecodeKvChunkSize);
        EnsureFlashDecodePartials(partialMx, partialSum, partialAccv, numHeads, headDim, numChunks);

        DecodeGqaAttentionSplitKvPartial(runtime, q, kCache, vCache, partialMx, partialSum, partialAccv,
            kvLen, kvStart, numHeads, numKvHeads, headDim, scale, flashDecodeKvChunkSize, numChunks);
        DecodeGqaAttentionSplitKvReduce(runtime, partialMx, partialSum, partialAccv, output,
            numHeads, headDim, numChunks);
    }

    /// <summary>Returns the number of kv chunks for flash-decoding.</summary>
    public static int GetFlashDecodeChunkCount(int kvLen, int flashDecodeKvChunkSize)
    {
        ValidateFlashDecodeChunkSize(flashDecodeKvChunkSize);
        if (kvLen < 0)
            throw new ArgumentOutOfRangeException(nameof(kvLen), kvLen, "kvLen must be >= 0.");
        return kvLen == 0 ? 0 : (kvLen + flashDecodeKvChunkSize - 1) / flashDecodeKvChunkSize;
    }

    static void ValidateFlashDecodeChunkSize(int flashDecodeKvChunkSize)
    {
        if (flashDecodeKvChunkSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(flashDecodeKvChunkSize), flashDecodeKvChunkSize,
                "Flash-decode kv chunk size must be a positive integer.");
    }

    /// <summary>Validates flash-decode configuration independent of kvLen. Throws loudly on impossible/unsound values.</summary>
    public static void ValidateFlashDecodeConfig(SilkRuntime runtime, int numHeads, int numKvHeads, int headDim, int flashDecodeKvChunkSize)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be > 0.");
        if (numKvHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numKvHeads), numKvHeads, "numKvHeads must be > 0.");
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads}).", nameof(numHeads));
        if (headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be > 0.");
        if (headDim > SilkKernels.MaxHeadDim)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim,
                $"headDim ({headDim}) exceeds Silk MaxHeadDim ({SilkKernels.MaxHeadDim}); flash-decode cannot represent this configuration.");
        ValidateFlashDecodeChunkSize(flashDecodeKvChunkSize);

        runtime.EnsureAttentionLocalMemory(headDim);
        if (runtime.MaxWorkGroupSize < (ulong)SilkKernels.AttentionGroupSize)
            throw new InvalidOperationException(
                $"Flash-decode requires device MaxWorkGroupSize >= {SilkKernels.AttentionGroupSize}; {runtime.DeviceName} reports {runtime.MaxWorkGroupSize}.");
    }

    static void ValidateFlashDecodeRuntimeConfig(SilkRuntime runtime, int kvLen, int numHeads, int numKvHeads, int headDim, int flashDecodeKvChunkSize)
    {
        if (kvLen < 0)
            throw new ArgumentOutOfRangeException(nameof(kvLen), kvLen, "kvLen must be >= 0.");
        if (kvLen == 0)
            throw new ArgumentOutOfRangeException(nameof(kvLen), kvLen,
                "Flash-decode requires kvLen > 0; an empty KV cache has no attention work to split.");
        ValidateFlashDecodeConfig(runtime, numHeads, numKvHeads, headDim, flashDecodeKvChunkSize);
    }

    static void EnsureFlashDecodePartials(nint partialMx, nint partialSum, nint partialAccv, int numHeads, int headDim, int numChunks)
    {
        if (numChunks <= 0)
            throw new ArgumentOutOfRangeException(nameof(numChunks), numChunks, "Flash-decode requires at least one kv chunk.");
        if (partialMx == 0 || partialSum == 0 || partialAccv == 0)
            throw new ArgumentException("Flash-decode requires non-null partialMx, partialSum, and partialAccv scratch buffers.");

        // Validate sizing math loudly (overflow => impossible config).
        int partialCount = checked(numHeads * numChunks);
        _ = checked(partialCount * SilkKernels.MaxHeadDim);
        if (headDim <= 0 || headDim > SilkKernels.MaxHeadDim)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim,
                $"headDim must be in [1, {SilkKernels.MaxHeadDim}] for flash-decode partials.");
    }

    /// <summary>Flash-decode partial kernel: one work-group per (head, kv-chunk).</summary>
    public static void DecodeGqaAttentionSplitKvPartial(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint partialMx, nint partialSum, nint partialAccv,
        int kvLen, int numHeads, int numKvHeads, int headDim, float scale, int kvChunkSize, int numChunks)
        => DecodeGqaAttentionSplitKvPartial(runtime, q, kCache, vCache, partialMx, partialSum, partialAccv,
            kvLen, 0, numHeads, numKvHeads, headDim, scale, kvChunkSize, numChunks);

    /// <summary>Flash-decode partial kernel with sliding-window start bound.</summary>
    public static void DecodeGqaAttentionSplitKvPartial(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint partialMx, nint partialSum, nint partialAccv,
        int kvLen, int kvStart, int numHeads, int numKvHeads, int headDim, float scale, int kvChunkSize, int numChunks)
    {
        if (kvStart < 0 || kvStart > kvLen)
            throw new ArgumentOutOfRangeException(nameof(kvStart), kvStart, $"kvStart must be in [0, {kvLen}].");

        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 0, q);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 1, kCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 2, vCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 3, partialMx);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 4, partialSum);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvPartial, 5, partialAccv);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 6, (uint)kvLen);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 8, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 9, (uint)headDim);
        runtime.SetFloat32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 10, scale);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 11, (uint)kvChunkSize);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 12, (uint)numChunks);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvPartial, 13, (uint)kvStart);
        int groupSize = SilkKernels.AttentionGroupSize;
        runtime.Run(
            SilkKernels.DecodeGqaAttentionSplitKvPartial,
            [(nuint)(numHeads * numChunks * groupSize)],
            [(nuint)groupSize]);
    }

    /// <summary>Flash-decode reduction kernel: merges per-chunk partials into final context.</summary>
    public static void DecodeGqaAttentionSplitKvReduce(
        SilkRuntime runtime, nint partialMx, nint partialSum, nint partialAccv, nint output,
        int numHeads, int headDim, int numChunks)
    {
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvReduce, 0, partialMx);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvReduce, 1, partialSum);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvReduce, 2, partialAccv);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionSplitKvReduce, 3, output);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvReduce, 4, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvReduce, 5, (uint)headDim);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionSplitKvReduce, 6, (uint)numChunks);
        int groupSize = SilkKernels.AttentionGroupSize;
        runtime.Run(
            SilkKernels.DecodeGqaAttentionSplitKvReduce,
            [(nuint)(numHeads * groupSize)],
            [(nuint)groupSize]);
    }

    /// <summary>Combined cached-decode attention + O-projection (#672, Stage A2): runs
    /// <c>decode_gqa_attention</c> into <paramref name="contextScratch"/> then the flat O-proj
    /// GEMV. The fused single-WG kernel (<see cref="DecodeGqaAttentionOprojFused"/>) is capability-gated
    /// by <see cref="SilkRuntime.CanFuseDecodeOproj"/> but is not selected by default: measured
    /// #1496 sweep on a maxWG 1024 iGPU (Intel(R) Graphics DEV_7DD1) showed fused 3.5x–11.6x
    /// slower than split across kvLen 128/512/2048/8192 (SmolLM+Qwen shapes). Split is the
    /// measured default; the fused path remains available for explicit/benchmark use.</summary>
    public static void DecodeGqaAttentionOproj(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint contextScratch,
        nint Wo, nint residual, nint outBuf, int kvLen, int numHeads, int numKvHeads,
        int headDim, int qDim, int hiddenDim, float scale)
        => DecodeGqaAttentionOproj(runtime, q, kCache, vCache, contextScratch, Wo, residual, outBuf,
            kvLen, 0, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);

    /// <summary>Combined cached-decode attention + O-projection with a sliding-window start bound.</summary>
    public static void DecodeGqaAttentionOproj(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint contextScratch,
        nint Wo, nint residual, nint outBuf, int kvLen, int kvStart, int numHeads, int numKvHeads,
        int headDim, int qDim, int hiddenDim, float scale)
    {
        // #1496: prefer split by default. Fused kernel does not support sliding-window kvStart.
        DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads, numKvHeads, headDim, scale);
        GemmGemvAdd(runtime, contextScratch, Wo, outBuf, residual, qDim, hiddenDim);
    }

    /// <summary>
    /// Combined cached-decode attention + O-projection with optional flash-decoding (#1497).
    /// When <paramref name="flashDecodeMode"/> is <see cref="SilkFlashDecodeMode.On"/>, the fused
    /// O-proj kernel is not used; flash-decode attention partial+reduce runs into
    /// <paramref name="contextScratch"/> followed by the flat O-proj GEMV. Impossible or numerically
    /// unsound configurations fail loudly.
    /// </summary>
    public static void DecodeGqaAttentionOproj(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint contextScratch,
        nint Wo, nint residual, nint outBuf, int kvLen, int numHeads, int numKvHeads,
        int headDim, int qDim, int hiddenDim, float scale,
        SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize,
        nint partialMx, nint partialSum, nint partialAccv)
        => DecodeGqaAttentionOproj(runtime, q, kCache, vCache, contextScratch, Wo, residual, outBuf,
            kvLen, 0, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale,
            flashDecodeMode, flashDecodeKvChunkSize, partialMx, partialSum, partialAccv);

    /// <summary>
    /// Combined cached-decode attention + O-projection with optional flash-decoding and a sliding-window start bound.
    /// </summary>
    public static void DecodeGqaAttentionOproj(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint contextScratch,
        nint Wo, nint residual, nint outBuf, int kvLen, int kvStart, int numHeads, int numKvHeads,
        int headDim, int qDim, int hiddenDim, float scale,
        SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize,
        nint partialMx, nint partialSum, nint partialAccv)
    {
        if (flashDecodeMode == SilkFlashDecodeMode.Off)
        {
            DecodeGqaAttentionOproj(runtime, q, kCache, vCache, contextScratch, Wo, residual, outBuf,
                kvLen, kvStart, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);
            return;
        }

        if (flashDecodeMode != SilkFlashDecodeMode.On)
            throw new ArgumentOutOfRangeException(nameof(flashDecodeMode), flashDecodeMode, "Unsupported flash-decode mode.");

        DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
            kvLen, kvStart, numHeads, numKvHeads, headDim, scale,
            flashDecodeMode, flashDecodeKvChunkSize, partialMx, partialSum, partialAccv);
        GemmGemvAdd(runtime, contextScratch, Wo, outBuf, residual, qDim, hiddenDim);
    }

    /// <summary>True single-work-group fused decode attention + O-projection (#691). Requires
    /// <see cref="SilkRuntime.CanFuseDecodeOproj"/> to be true; otherwise use
    /// <c>DecodeGqaAttentionOproj</c>.</summary>
    public static void DecodeGqaAttentionOprojFused(
        SilkRuntime runtime, nint q, nint kCache, nint vCache, nint Wo, nint residual,
        nint outBuf, int kvLen, int numHeads, int numKvHeads, int headDim, int hiddenDim,
        float scale)
    {
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 0, q);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 1, kCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 2, vCache);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 3, Wo);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 4, residual);
        runtime.SetBuffer(SilkKernels.DecodeGqaAttentionOprojFused, 5, outBuf);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionOprojFused, 6, (uint)kvLen);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionOprojFused, 7, (uint)numHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionOprojFused, 8, (uint)numKvHeads);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionOprojFused, 9, (uint)headDim);
        runtime.SetUInt32(SilkKernels.DecodeGqaAttentionOprojFused, 10, (uint)hiddenDim);
        runtime.SetFloat32(SilkKernels.DecodeGqaAttentionOprojFused, 11, scale);
        runtime.EnsureFusedDecodeOprojLocalMemory(numHeads, headDim);
        int groupSize = numHeads * SilkKernels.AttentionGroupSize;
        runtime.Run(
            SilkKernels.DecodeGqaAttentionOprojFused,
            [(nuint)groupSize],
            [(nuint)groupSize]);
    }

    public static void EmbedSum(
        SilkRuntime runtime, nint ids, nint posIds, nint word, nint pos, nint tokenType, nint y,
        int total, int hidden, int includeTokenType)
    {
        runtime.SetBuffer(SilkKernels.EmbedSum, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbedSum, 1, posIds);
        runtime.SetBuffer(SilkKernels.EmbedSum, 2, word);
        runtime.SetBuffer(SilkKernels.EmbedSum, 3, pos);
        runtime.SetBuffer(SilkKernels.EmbedSum, 4, tokenType);
        runtime.SetBuffer(SilkKernels.EmbedSum, 5, y);
        runtime.SetUInt32(SilkKernels.EmbedSum, 6, (uint)total);
        runtime.SetUInt32(SilkKernels.EmbedSum, 7, (uint)hidden);
        runtime.SetUInt32(SilkKernels.EmbedSum, 8, (uint)includeTokenType);
        Linear(runtime, SilkKernels.EmbedSum, total);
    }

    /// <summary>
    /// Allocates a buffer, uploads <paramref name="data"/>, and releases the buffer if the upload
    /// throws. Callers that track owned buffers separately (the BERT encoder runner) do not use this.
    /// </summary>
    public static nint Upload(SilkRuntime runtime, float[] data)
    {
        nint buffer = runtime.Allocate(data.Length);
        try
        {
            runtime.Upload(buffer, data);
            return buffer;
        }
        catch
        {
            runtime.Release(buffer);
            throw;
        }
    }

    static void Linear(SilkRuntime runtime, string kernel, int total)
        => runtime.Run(
            kernel,
            [(nuint)SilkKernels.LinearGlobal(total)],
            [(nuint)SilkKernels.LinearGroupSize]);

    public static void SoftmaxCrossEntropyBackward(
        SilkRuntime runtime, nint logits, nint labels, nint dLogits,
        int n, int numClasses, float scale, int ignoreIndex = -1)
    {
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        runtime.SetBuffer(SilkKernels.SoftmaxCrossEntropyBackward, 0, logits);
        runtime.SetBuffer(SilkKernels.SoftmaxCrossEntropyBackward, 1, labels);
        runtime.SetBuffer(SilkKernels.SoftmaxCrossEntropyBackward, 2, dLogits);
        runtime.SetUInt32(SilkKernels.SoftmaxCrossEntropyBackward, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.SoftmaxCrossEntropyBackward, 4, (uint)numClasses);
        runtime.SetFloat32(SilkKernels.SoftmaxCrossEntropyBackward, 5, scale);
        runtime.SetInt32(SilkKernels.SoftmaxCrossEntropyBackward, 6, ignoreIndex);
        runtime.Run(
            SilkKernels.SoftmaxCrossEntropyBackward,
            [(nuint)SilkKernels.LinearGlobal(n)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void ChunkedCrossEntropyMaxSumExp(
        SilkRuntime runtime, nint logitsChunk, nint labels, nint rowMax, nint rowSumExp,
        int n, int chunkSize, int ignoreIndex = -1)
    {
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (chunkSize <= 0) throw new ArgumentOutOfRangeException(nameof(chunkSize));
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyMaxSumExp, 0, logitsChunk);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyMaxSumExp, 1, labels);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyMaxSumExp, 2, rowMax);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyMaxSumExp, 3, rowSumExp);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyMaxSumExp, 4, (uint)n);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyMaxSumExp, 5, (uint)chunkSize);
        runtime.SetInt32(SilkKernels.ChunkedCrossEntropyMaxSumExp, 6, ignoreIndex);
        runtime.Run(
            SilkKernels.ChunkedCrossEntropyMaxSumExp,
            [(nuint)SilkKernels.LinearGlobal(n)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void ChunkedCrossEntropyBackwardChunk(
        SilkRuntime runtime, nint logitsChunk, nint labels, nint dLogitsChunk, nint rowMax, nint rowSumExp, nint rowLoss,
        int n, int chunkStart, int chunkSize, float scale, int ignoreIndex = -1)
    {
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (chunkStart < 0) throw new ArgumentOutOfRangeException(nameof(chunkStart));
        if (chunkSize <= 0) throw new ArgumentOutOfRangeException(nameof(chunkSize));
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 0, logitsChunk);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 1, labels);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 2, dLogitsChunk);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 3, rowMax);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 4, rowSumExp);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyBackwardChunk, 5, rowLoss);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyBackwardChunk, 6, (uint)n);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyBackwardChunk, 7, (uint)chunkStart);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyBackwardChunk, 8, (uint)chunkSize);
        runtime.SetFloat32(SilkKernels.ChunkedCrossEntropyBackwardChunk, 9, scale);
        runtime.SetInt32(SilkKernels.ChunkedCrossEntropyBackwardChunk, 10, ignoreIndex);
        runtime.Run(
            SilkKernels.ChunkedCrossEntropyBackwardChunk,
            [(nuint)SilkKernels.LinearGlobal(n)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void ChunkedCrossEntropyLossChunk(
        SilkRuntime runtime, nint logitsChunk, nint labels, nint rowMax, nint rowSumExp, nint rowLoss,
        int n, int chunkStart, int chunkSize, int ignoreIndex = -1)
    {
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (chunkStart < 0) throw new ArgumentOutOfRangeException(nameof(chunkStart));
        if (chunkSize <= 0) throw new ArgumentOutOfRangeException(nameof(chunkSize));
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyLossChunk, 0, logitsChunk);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyLossChunk, 1, labels);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyLossChunk, 2, rowMax);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyLossChunk, 3, rowSumExp);
        runtime.SetBuffer(SilkKernels.ChunkedCrossEntropyLossChunk, 4, rowLoss);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyLossChunk, 5, (uint)n);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyLossChunk, 6, (uint)chunkStart);
        runtime.SetUInt32(SilkKernels.ChunkedCrossEntropyLossChunk, 7, (uint)chunkSize);
        runtime.SetInt32(SilkKernels.ChunkedCrossEntropyLossChunk, 8, ignoreIndex);
        runtime.Run(
            SilkKernels.ChunkedCrossEntropyLossChunk,
            [(nuint)SilkKernels.LinearGlobal(n)],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Scale(SilkRuntime runtime, nint x, nint y, float s, int n)
    {
        runtime.SetBuffer(SilkKernels.Scale, 0, x);
        runtime.SetBuffer(SilkKernels.Scale, 1, y);
        runtime.SetFloat32(SilkKernels.Scale, 2, s);
        runtime.SetUInt32(SilkKernels.Scale, 3, (uint)n);
        Linear(runtime, SilkKernels.Scale, n);
    }

    /// <summary>Elementwise multiply: <c>y[i] = a[i] * b[i]</c>.</summary>
    public static void Mul(SilkRuntime runtime, nint a, nint b, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Mul, 0, a);
        runtime.SetBuffer(SilkKernels.Mul, 1, b);
        runtime.SetBuffer(SilkKernels.Mul, 2, y);
        runtime.SetUInt32(SilkKernels.Mul, 3, (uint)n);
        Linear(runtime, SilkKernels.Mul, n);
    }

    /// <summary>Fused LoRA epilogue (issue #1462): <c>y[i] += x[i] * scale</c>. Replaces Scale+Add.</summary>
    public static void AddScaled(SilkRuntime runtime, nint x, nint y, float scale, int n)
    {
        runtime.SetBuffer(SilkKernels.AddScaled, 0, x);
        runtime.SetBuffer(SilkKernels.AddScaled, 1, y);
        runtime.SetFloat32(SilkKernels.AddScaled, 2, scale);
        runtime.SetUInt32(SilkKernels.AddScaled, 3, (uint)n);
        Linear(runtime, SilkKernels.AddScaled, n);
    }

    static void GemmGrid(SilkRuntime runtime, string kernel, int aRows, int bCols)
        => runtime.Run(
            kernel,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);

    public static void KnnKthSquaredEuclideanFromGram(SilkRuntime runtime, nint gram, nint output, nint heap, int n, int k)
    {
        if (n < 2) throw new ArgumentOutOfRangeException(nameof(n));
        if (k < 1 || k >= n) throw new ArgumentOutOfRangeException(nameof(k));
        runtime.SetBuffer(SilkKernels.KnnKthSquaredEuclideanFromGram, 0, gram);
        runtime.SetBuffer(SilkKernels.KnnKthSquaredEuclideanFromGram, 1, output);
        runtime.SetBuffer(SilkKernels.KnnKthSquaredEuclideanFromGram, 2, heap);
        runtime.SetUInt32(SilkKernels.KnnKthSquaredEuclideanFromGram, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.KnnKthSquaredEuclideanFromGram, 4, (uint)k);
        uint local = 64;
        uint global = ((uint)n + local - 1) / local * local;
        runtime.Run(SilkKernels.KnnKthSquaredEuclideanFromGram, [(nuint)global], [(nuint)local]);
    }

    public static void KnnKthCosineDistanceFromGram(SilkRuntime runtime, nint gram, nint output, nint heap, int n, int k)
    {
        if (n < 2) throw new ArgumentOutOfRangeException(nameof(n));
        if (k < 1 || k >= n) throw new ArgumentOutOfRangeException(nameof(k));
        runtime.SetBuffer(SilkKernels.KnnKthCosineDistanceFromGram, 0, gram);
        runtime.SetBuffer(SilkKernels.KnnKthCosineDistanceFromGram, 1, output);
        runtime.SetBuffer(SilkKernels.KnnKthCosineDistanceFromGram, 2, heap);
        runtime.SetUInt32(SilkKernels.KnnKthCosineDistanceFromGram, 3, (uint)n);
        runtime.SetUInt32(SilkKernels.KnnKthCosineDistanceFromGram, 4, (uint)k);
        uint local = 64;
        uint global = ((uint)n + local - 1) / local * local;
        runtime.Run(SilkKernels.KnnKthCosineDistanceFromGram, [(nuint)global], [(nuint)local]);
    }
    public static void ArgMaxPartial(
        SilkRuntime runtime, nint input, nint partialIndex, nint partialValue, int n, int groups)
    {
        if (groups <= 0) throw new ArgumentOutOfRangeException(nameof(groups));
        if (n < 0) throw new ArgumentOutOfRangeException(nameof(n));
        runtime.SetBuffer(SilkKernels.ArgMax, 0, input);
        runtime.SetBuffer(SilkKernels.ArgMax, 1, partialIndex);
        runtime.SetBuffer(SilkKernels.ArgMax, 2, partialValue);
        runtime.SetUInt32(SilkKernels.ArgMax, 3, (uint)n);
        runtime.Run(
            SilkKernels.ArgMax,
            [(nuint)(groups * 256)],
            [(nuint)256]);
    }

    public static void RmsNormLmHead(
        SilkRuntime runtime, nint x, nint gamma, nint weight, nint logits,
        int aRows, int aCols, int bCols, float eps)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.RmsNormLmHead, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHead, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHead, 2, weight);
        runtime.SetBuffer(SilkKernels.RmsNormLmHead, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHead, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.RmsNormLmHead, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHead, 6, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHead, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormLmHead,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }


    public static void RmsNormLmHeadBf16(
        SilkRuntime runtime, nint x, nint gamma, nint weight, nint logits,
        int aRows, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadBf16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadBf16, 2, weight);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadBf16, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadBf16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadBf16, 6, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadBf16, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormLmHeadBf16,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    public static void RmsNormLmHeadF16(
        SilkRuntime runtime, nint x, nint gamma, nint weight, nint logits,
        int aRows, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadF16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadF16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadF16, 2, weight);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadF16, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadF16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadF16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadF16, 6, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadF16, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormLmHeadF16,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }
    public static void GemmAdd(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual,
        int aRows, int aCols, int bCols)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmAdd, 0, a);
        runtime.SetBuffer(SilkKernels.GemmAdd, 1, b);
        runtime.SetBuffer(SilkKernels.GemmAdd, 2, c);
        runtime.SetBuffer(SilkKernels.GemmAdd, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmAdd, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmAdd, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmAdd, 6, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmAdd,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    /// <summary>INT8-weight variant of <see cref="GemmAdd"/>: fused GEMM + residual add where B is block32-quantized INT8.</summary>
    public static void GemmAddInt8(
        SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual,
        int aRows, int aCols, int bCols, int numBlocks)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmAddInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmAddInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmAddInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmAddInt8, 3, c);
        runtime.SetBuffer(SilkKernels.GemmAddInt8, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmAddInt8, 5, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmAddInt8, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmAddInt8, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmAddInt8, 8, (uint)numBlocks);
        runtime.Run(
            SilkKernels.GemmAddInt8,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    /// <summary>INT4-weight variant of <see cref="GemmAdd"/>: fused GEMM + residual add where B is block32-quantized INT4.</summary>
    public static void GemmAddInt4(
        SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual,
        int aRows, int aCols, int bCols, int numBlocks)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmAddInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmAddInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmAddInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmAddInt4, 3, c);
        runtime.SetBuffer(SilkKernels.GemmAddInt4, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmAddInt4, 5, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmAddInt4, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmAddInt4, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmAddInt4, 8, (uint)numBlocks);
        runtime.Run(
            SilkKernels.GemmAddInt4,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    /// <summary>BF16-weight variant of <see cref="GemmAdd"/>: fused GEMM + residual add where B is BF16.</summary>
    public static void GemmAddBf16(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual,
        int aRows, int aCols, int bCols)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmAddBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmAddBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmAddBf16, 2, c);
        runtime.SetBuffer(SilkKernels.GemmAddBf16, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmAddBf16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmAddBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmAddBf16, 6, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmAddBf16,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    public static void GemmAddF16(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual,
        int aRows, int aCols, int bCols)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmAddF16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmAddF16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmAddF16, 2, c);
        runtime.SetBuffer(SilkKernels.GemmAddF16, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmAddF16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmAddF16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmAddF16, 6, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmAddF16,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    /// <summary>Fused LoRA epilogue (issue #1462): GEMM with scaled accumulate into output,
    /// <c>c += scale * (a*b)</c>. Used when LoRA A/B are F32.</summary>
    public static void GemmScaledAdd(
        SilkRuntime runtime, nint a, nint b, nint c, float scale,
        int aRows, int aCols, int bCols)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmScaledAdd, 0, a);
        runtime.SetBuffer(SilkKernels.GemmScaledAdd, 1, b);
        runtime.SetBuffer(SilkKernels.GemmScaledAdd, 2, c);
        runtime.SetFloat32(SilkKernels.GemmScaledAdd, 3, scale);
        runtime.SetUInt32(SilkKernels.GemmScaledAdd, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmScaledAdd, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmScaledAdd, 6, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmScaledAdd,
            [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
            [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
    }

    /// <summary>Flat single-row GEMV + residual add for cached-decode O-projection (#672, Stage A1).
    /// a is [aCols], b is [aCols*bCols] (B row-major), result c = a·B + residual. Single row only.</summary>
    public static void GemmGemvAdd(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvAdd, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAdd, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAdd, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAdd, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAdd, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAdd, 5, (uint)bCols);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(
            SilkKernels.GemmGemvAdd,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused LoRA decode epilogue (issue #1462): single-row GEMV with scaled accumulate,
    /// <c>c += scale * (a*b)</c>. Used when LoRA A/B are F32.</summary>
    public static void GemmGemvScaledAdd(
        SilkRuntime runtime, nint a, nint b, nint c, float scale, int aCols, int bCols)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvScaledAdd, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvScaledAdd, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvScaledAdd, 2, c);
        runtime.SetFloat32(SilkKernels.GemmGemvScaledAdd, 3, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvScaledAdd, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvScaledAdd, 5, (uint)bCols);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(
            SilkKernels.GemmGemvScaledAdd,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+LoRA decode GEMV fusion (#1546): computes
    /// <c>c = a*bBase + scale * (a*loraA)*loraB</c> in one launch. LoRA A tmp is computed
    /// cooperatively in local memory; <paramref name="loraRank"/> must be &lt;=
    /// <see cref="SilkKernels.MaxLoraRank"/>.</summary>
    public static void GemmGemvLora(
        SilkRuntime runtime, nint a, nint bBase, nint loraA, nint loraB, nint c, float scale,
        int aCols, int bCols, int loraRank)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvLora, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvLora, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvLora, 2, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvLora, 3, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvLora, 4, c);
        runtime.SetFloat32(SilkKernels.GemmGemvLora, 5, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvLora, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLora, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLora, 8, (uint)loraRank);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvLora, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+residual+LoRA decode GEMV fusion (#1546): computes
    /// <c>c = a*bBase + residual + scale * (a*loraA)*loraB</c> in one launch.</summary>
    public static void GemmGemvAddLora(
        SilkRuntime runtime, nint a, nint bBase, nint loraA, nint loraB, nint c, nint residual, float scale,
        int aCols, int bCols, int loraRank)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 2, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 3, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 4, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLora, 5, residual);
        runtime.SetFloat32(SilkKernels.GemmGemvAddLora, 6, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLora, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLora, 8, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLora, 9, (uint)loraRank);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddLora, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAdd"/> using subgroup reductions
    /// where available; falls back to <see cref="GemmGemvAdd"/> otherwise.</summary>
    public static void GemmGemvAddSubgroup(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddSubgroup))
        {
            GemmGemvAdd(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroup, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroup, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroup, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroup, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroup, 5, (uint)bCols);
        int t = SilkKernels.GemvKSplitGlobalCols(bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddSubgroup,
            [(nuint)t],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused single-token MLP block for cached decode (#672, Stage B): RMSNorm(x) feeds
    /// gate/up, SwiGLU, down-projection, plus the residual add, in one launch. Single row only.</summary>
    public static void MlpBlock(
        SilkRuntime runtime, nint x, nint gamma, nint Wgate, nint Wup, nint Wdown,
        nint outBuf, nint residual, int hidden, int intermediate, float eps)
    {
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (intermediate <= 0) throw new ArgumentOutOfRangeException(nameof(intermediate));
        if (intermediate > 5120) throw new ArgumentOutOfRangeException(nameof(intermediate), "exceeds MLP_MAX_INTERMEDIATE");
        runtime.SetBuffer(SilkKernels.MlpBlock, 0, x);
        runtime.SetBuffer(SilkKernels.MlpBlock, 1, gamma);
        runtime.SetBuffer(SilkKernels.MlpBlock, 2, Wgate);
        runtime.SetBuffer(SilkKernels.MlpBlock, 3, Wup);
        runtime.SetBuffer(SilkKernels.MlpBlock, 4, Wdown);
        runtime.SetBuffer(SilkKernels.MlpBlock, 5, outBuf);
        runtime.SetBuffer(SilkKernels.MlpBlock, 6, residual);
        runtime.SetUInt32(SilkKernels.MlpBlock, 7, (uint)hidden);
        runtime.SetUInt32(SilkKernels.MlpBlock, 8, (uint)intermediate);
        runtime.SetFloat32(SilkKernels.MlpBlock, 9, eps);
        runtime.Run(
            SilkKernels.MlpBlock,
            [(nuint)SilkKernels.LinearGroupSize],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Fused <c>RMSNorm(x)</c> followed by one to three independent projections, which share
    /// the one normalization: cached-decode Q/K/V, gate/up, or the tied head. Decode only — the
    /// kernel is the flat one-row form, so <paramref name="aRows"/> must be 1 and the prefill heads
    /// keep their individual tile kernels (#657).</summary>
    public static void RmsNormGemv(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(
                nameof(aRows), aRows, "rms_norm_gemv is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s1.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s2.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemv, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemv, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemv, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemv, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemv, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemv, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemv, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemv, 16, eps);

        // One work-group per GEMVCOLS output columns, and each slot's group count lands on a whole
        // group, so a group never straddles two slots and the kernel recovers its slot from
        // get_group_id(0) alone. A zero-width slot adds no group.
        int threads =
            SilkKernels.GemvGlobalCols(s0.Cols)
            + SilkKernels.GemvGlobalCols(s1.Cols)
            + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemv,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461).
    /// Slot 0 is Q, slot 1 is K, slot 2 is V. Saves the separate RotaryQk dispatch and Q/K read-write.</summary>
    public static void RmsNormGemvRope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads =
            SilkKernels.GemvGlobalCols(pairCols0)
            + SilkKernels.GemvGlobalCols(pairCols1)
            + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvRope,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormGemv"/> using subgroup reductions
    /// where available; falls back to <see cref="RmsNormGemv"/> otherwise.</summary>
    public static void RmsNormGemvSubgroup(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s1.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s2.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroup))
        {
            RmsNormGemv(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroup, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroup, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroup, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroup, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroup, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroup, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroup, 16, eps);

        int threads =
            SilkKernels.GemvKSplitGlobalCols(s0.Cols)
            + SilkKernels.GemvKSplitGlobalCols(s1.Cols)
            + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvSubgroup,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461),
    /// subgroup variant. Falls back to <see cref="RmsNormGemvRope"/> when subgroups unavailable.</summary>
    public static void RmsNormGemvSubgroupRope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_subgroup_rope is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupRope))
        {
            RmsNormGemvRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads =
            SilkKernels.GemvKSplitGlobalCols(pairCols0)
            + SilkKernels.GemvKSplitGlobalCols(pairCols1)
            + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvSubgroupRope,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void Conv2d(
        SilkRuntime runtime, nint input, nint weight, nint bias, nint output,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padBottom, int padLeft, int padRight,
        int groups, bool hasBias, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2d, 0, input);
        runtime.SetBuffer(SilkKernels.Conv2d, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2d, 2, bias);
        runtime.SetBuffer(SilkKernels.Conv2d, 3, output);
        runtime.SetUInt32(SilkKernels.Conv2d, 4, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2d, 5, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2d, 6, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2d, 7, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2d, 8, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2d, 9, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2d, 10, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2d, 11, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2d, 12, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2d, 13, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2d, 14, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.Conv2d, 15, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2d, 16, (uint)padRight);
        runtime.SetUInt32(SilkKernels.Conv2d, 17, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2d, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.Conv2d, 19, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2d, 20, (uint)oW);
        int total = N * outC * oH * oW;
        runtime.Run(SilkKernels.Conv2d, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>INT8-weight variant of <see cref="Conv2d"/>: block32-quantized weights dequantized on kernel read.</summary>
    public static void Conv2dInt8(
        SilkRuntime runtime, nint input, nint weight, nint wscale, nint bias, nint output,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padBottom, int padLeft, int padRight,
        int groups, bool hasBias, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dInt8, 0, input);
        runtime.SetBuffer(SilkKernels.Conv2dInt8, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dInt8, 2, wscale);
        runtime.SetBuffer(SilkKernels.Conv2dInt8, 3, bias);
        runtime.SetBuffer(SilkKernels.Conv2dInt8, 4, output);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 5, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 6, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 7, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 8, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 9, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 10, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 11, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 12, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 13, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 14, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 15, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 16, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 17, (uint)padRight);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 18, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 19, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 20, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dInt8, 21, (uint)oW);
        int total = N * outC * oH * oW;
        runtime.Run(SilkKernels.Conv2dInt8, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>INT4-weight variant of <see cref="Conv2d"/>: block32-quantized weights dequantized on kernel read.</summary>
    public static void Conv2dInt4(
        SilkRuntime runtime, nint input, nint weight, nint wscale, nint bias, nint output,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padBottom, int padLeft, int padRight,
        int groups, bool hasBias, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dInt4, 0, input);
        runtime.SetBuffer(SilkKernels.Conv2dInt4, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dInt4, 2, wscale);
        runtime.SetBuffer(SilkKernels.Conv2dInt4, 3, bias);
        runtime.SetBuffer(SilkKernels.Conv2dInt4, 4, output);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 5, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 6, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 7, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 8, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 9, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 10, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 11, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 12, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 13, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 14, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 15, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 16, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 17, (uint)padRight);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 18, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 19, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 20, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dInt4, 21, (uint)oW);
        int total = N * outC * oH * oW;
        runtime.Run(SilkKernels.Conv2dInt4, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBf16(
        SilkRuntime runtime, nint input, nint weight, nint bias, nint output,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padBottom, int padLeft, int padRight,
        int groups, bool hasBias, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBf16, 0, input);
        runtime.SetBuffer(SilkKernels.Conv2dBf16, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBf16, 2, bias);
        runtime.SetBuffer(SilkKernels.Conv2dBf16, 3, output);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 4, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 5, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 6, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 7, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 8, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 9, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 10, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 11, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 12, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 13, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 14, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 15, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 16, (uint)padRight);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 17, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 19, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBf16, 20, (uint)oW);
        int total = N * outC * oH * oW;
        runtime.Run(SilkKernels.Conv2dBf16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dF16(
        SilkRuntime runtime, nint input, nint weight, nint bias, nint output,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padBottom, int padLeft, int padRight,
        int groups, bool hasBias, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dF16, 0, input);
        runtime.SetBuffer(SilkKernels.Conv2dF16, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dF16, 2, bias);
        runtime.SetBuffer(SilkKernels.Conv2dF16, 3, output);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 4, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 5, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 6, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 7, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 8, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 9, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 10, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 11, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 12, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 13, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 14, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 15, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 16, (uint)padRight);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 17, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 19, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dF16, 20, (uint)oW);
        int total = N * outC * oH * oW;
        runtime.Run(SilkKernels.Conv2dF16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void BatchNormEval(
        SilkRuntime runtime, nint x, nint mean, nint var, nint gamma, nint beta, nint y,
        int N, int C, int H, int W, float eps, bool hasAffine)
    {
        int HW = H * W;
        runtime.SetBuffer(SilkKernels.BatchNormEval, 0, x);
        runtime.SetBuffer(SilkKernels.BatchNormEval, 1, mean);
        runtime.SetBuffer(SilkKernels.BatchNormEval, 2, var);
        runtime.SetBuffer(SilkKernels.BatchNormEval, 3, gamma);
        runtime.SetBuffer(SilkKernels.BatchNormEval, 4, beta);
        runtime.SetBuffer(SilkKernels.BatchNormEval, 5, y);
        runtime.SetUInt32(SilkKernels.BatchNormEval, 6, (uint)N);
        runtime.SetUInt32(SilkKernels.BatchNormEval, 7, (uint)C);
        runtime.SetUInt32(SilkKernels.BatchNormEval, 8, (uint)HW);
        runtime.SetFloat32(SilkKernels.BatchNormEval, 9, eps);
        runtime.SetUInt32(SilkKernels.BatchNormEval, 10, hasAffine ? 1u : 0u);
        int total = N * C * HW;
        runtime.Run(SilkKernels.BatchNormEval, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Relu(SilkRuntime runtime, nint x, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Relu, 0, x);
        runtime.SetBuffer(SilkKernels.Relu, 1, y);
        runtime.SetUInt32(SilkKernels.Relu, 2, (uint)n);
        runtime.Run(SilkKernels.Relu, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Relu6(SilkRuntime runtime, nint x, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Relu6, 0, x);
        runtime.SetBuffer(SilkKernels.Relu6, 1, y);
        runtime.SetUInt32(SilkKernels.Relu6, 2, (uint)n);
        runtime.Run(SilkKernels.Relu6, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void MaxPool2d(
        SilkRuntime runtime, nint input, nint output,
        int N, int C, int H, int W, int kH, int kW, int strideH, int strideW,
        int padTop, int padBottom, int padLeft, int padRight, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.MaxPool2d, 0, input);
        runtime.SetBuffer(SilkKernels.MaxPool2d, 1, output);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 2, (uint)N);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 3, (uint)C);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 4, (uint)H);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 5, (uint)W);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 6, (uint)kH);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 7, (uint)kW);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 8, (uint)strideH);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 9, (uint)strideW);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 10, (uint)padTop);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 11, (uint)padBottom);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 12, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 13, (uint)padRight);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 14, (uint)oH);
        runtime.SetUInt32(SilkKernels.MaxPool2d, 15, (uint)oW);
        int total = N * C * oH * oW;
        runtime.Run(SilkKernels.MaxPool2d, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void AdaptiveAvgPool2d(
        SilkRuntime runtime, nint input, nint output, int N, int C, int H, int W)
    {
        runtime.SetBuffer(SilkKernels.AdaptiveAvgPool2d, 0, input);
        runtime.SetBuffer(SilkKernels.AdaptiveAvgPool2d, 1, output);
        runtime.SetUInt32(SilkKernels.AdaptiveAvgPool2d, 2, (uint)N);
        runtime.SetUInt32(SilkKernels.AdaptiveAvgPool2d, 3, (uint)C);
        runtime.SetUInt32(SilkKernels.AdaptiveAvgPool2d, 4, (uint)H);
        runtime.SetUInt32(SilkKernels.AdaptiveAvgPool2d, 5, (uint)W);
        int total = N * C;
        runtime.Run(SilkKernels.AdaptiveAvgPool2d, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void GemmBf16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmBf16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmBf16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmBf16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmBf16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmBf16, aRows, bCols);
    }

    public static void GemmF16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmF16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmF16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmF16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmF16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmF16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmF16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmF16, aRows, bCols);
    }

    public static void GemmInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmInt8, 3, c);
        runtime.SetUInt32(SilkKernels.GemmInt8, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmInt8, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmInt8, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmInt8, 7, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmInt8, aRows, bCols);
    }

    public static void GemmQ4K(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmQ4K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmQ4K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmQ4K, 2, c);
        runtime.SetUInt32(SilkKernels.GemmQ4K, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmQ4K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmQ4K, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmQ4K, aRows, bCols);
    }

    public static void GemmQ5_0(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmQ5_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmQ5_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmQ5_0, 2, c);
        runtime.SetUInt32(SilkKernels.GemmQ5_0, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmQ5_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmQ5_0, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmQ5_0, aRows, bCols);
    }

    public static void GemmQ6K(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmQ6K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmQ6K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmQ6K, 2, c);
        runtime.SetUInt32(SilkKernels.GemmQ6K, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmQ6K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmQ6K, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmQ6K, aRows, bCols);
    }

    public static void GemmQ8_0(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmQ8_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmQ8_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmQ8_0, 2, c);
        runtime.SetUInt32(SilkKernels.GemmQ8_0, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmQ8_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmQ8_0, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmQ8_0, aRows, bCols);
    }

    public static void GemmQ4_0(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmQ4_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmQ4_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmQ4_0, 2, c);
        runtime.SetUInt32(SilkKernels.GemmQ4_0, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmQ4_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmQ4_0, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmQ4_0, aRows, bCols);
    }

    public static void GemmSwiGlu(SilkRuntime runtime, nint a, nint wGate, nint wUp, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmSwiGlu, 0, a);
        runtime.SetBuffer(SilkKernels.GemmSwiGlu, 1, wGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGlu, 2, wUp);
        runtime.SetBuffer(SilkKernels.GemmSwiGlu, 3, c);
        runtime.SetUInt32(SilkKernels.GemmSwiGlu, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmSwiGlu, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmSwiGlu, 6, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmSwiGlu, aRows, bCols);
    }

    public static void GemmSwiGluBf16(SilkRuntime runtime, nint a, nint wGate, nint wUp, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmSwiGluBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBf16, 1, wGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBf16, 2, wUp);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBf16, 3, c);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBf16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBf16, 6, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmSwiGluBf16, aRows, bCols);
    }

    public static void GemmSwiGluBackward(SilkRuntime runtime, nint dy, nint a, nint wGate, nint wUp, nint dGate, nint dUp, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 0, dy);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 1, a);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 2, wGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 3, wUp);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 4, dGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackward, 5, dUp);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackward, 6, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackward, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackward, 8, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmSwiGluBackward, aRows, bCols);
    }

    public static void GemmSwiGluBackwardBf16(SilkRuntime runtime, nint dy, nint a, nint wGate, nint wUp, nint dGate, nint dUp, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 0, dy);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 1, a);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 2, wGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 3, wUp);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 4, dGate);
        runtime.SetBuffer(SilkKernels.GemmSwiGluBackwardBf16, 5, dUp);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackwardBf16, 6, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackwardBf16, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmSwiGluBackwardBf16, 8, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmSwiGluBackwardBf16, aRows, bCols);
    }

    public static void GemmGemvAddBf16(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvAddBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddBf16, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddBf16, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddBf16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddBf16, 5, (uint)bCols);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddBf16,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+LoRA decode GEMV fusion (#1546) for BF16 base weights.</summary>
    public static void GemmGemvLoraBf16(
        SilkRuntime runtime, nint a, nint bBase, nint loraA, nint loraB, nint c, float scale,
        int aCols, int bCols, int loraRank)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvLoraBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraBf16, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraBf16, 2, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraBf16, 3, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraBf16, 4, c);
        runtime.SetFloat32(SilkKernels.GemmGemvLoraBf16, 5, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraBf16, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraBf16, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraBf16, 8, (uint)loraRank);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvLoraBf16, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+residual+LoRA decode GEMV fusion (#1546) for BF16 base weights.</summary>
    public static void GemmGemvAddLoraBf16(
        SilkRuntime runtime, nint a, nint bBase, nint loraA, nint loraB, nint c, nint residual, float scale,
        int aCols, int bCols, int loraRank)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 2, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 3, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 4, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraBf16, 5, residual);
        runtime.SetFloat32(SilkKernels.GemmGemvAddLoraBf16, 6, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraBf16, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraBf16, 8, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraBf16, 9, (uint)loraRank);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddLoraBf16, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAddBf16"/> using subgroup reductions
    /// where available; falls back to <see cref="GemmGemvAddBf16"/> otherwise.</summary>
    public static void GemmGemvAddSubgroupBf16(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddSubgroupBf16))
        {
            GemmGemvAddBf16(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupBf16, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupBf16, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupBf16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupBf16, 5, (uint)bCols);
        int t = SilkKernels.GemvKSplitGlobalCols(bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddSubgroupBf16,
            [(nuint)t],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void MlpBlockBf16(
        SilkRuntime runtime, nint x, nint gamma, nint Wgate, nint Wup, nint Wdown,
        nint outBuf, nint residual, int hidden, int intermediate, float eps)
    {
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (intermediate <= 0) throw new ArgumentOutOfRangeException(nameof(intermediate));
        if (intermediate > 5120) throw new ArgumentOutOfRangeException(nameof(intermediate), "exceeds MLP_MAX_INTERMEDIATE");
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 0, x);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 2, Wgate);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 3, Wup);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 4, Wdown);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 5, outBuf);
        runtime.SetBuffer(SilkKernels.MlpBlockBf16, 6, residual);
        runtime.SetUInt32(SilkKernels.MlpBlockBf16, 7, (uint)hidden);
        runtime.SetUInt32(SilkKernels.MlpBlockBf16, 8, (uint)intermediate);
        runtime.SetFloat32(SilkKernels.MlpBlockBf16, 9, eps);
        runtime.Run(
            SilkKernels.MlpBlockBf16,
            [(nuint)SilkKernels.LinearGroupSize],
            [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void RmsNormGemvBf16(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s1.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s2.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvBf16, 16, eps);

        int threads =
            SilkKernels.GemvGlobalCols(s0.Cols)
            + SilkKernels.GemvGlobalCols(s1.Cols)
            + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvBf16,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461), BF16 weights.</summary>
    public static void RmsNormGemvBf16Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_bf16_rope is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvBf16Rope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvBf16Rope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvBf16Rope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads =
            SilkKernels.GemvGlobalCols(pairCols0)
            + SilkKernels.GemvGlobalCols(pairCols1)
            + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvBf16Rope,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormGemvBf16"/> using subgroup reductions
    /// where available; falls back to <see cref="RmsNormGemvBf16"/> otherwise.</summary>
    public static void RmsNormGemvSubgroupBf16(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps)
    {
        if (aRows != 1)
            throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s1.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));
        if (s2.Cols < 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupBf16))
        {
            RmsNormGemvBf16(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupBf16, 16, eps);

        int threads =
            SilkKernels.GemvKSplitGlobalCols(s0.Cols)
            + SilkKernels.GemvKSplitGlobalCols(s1.Cols)
            + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvSubgroupBf16,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461), BF16 subgroup.</summary>
    public static void RmsNormGemvSubgroupBf16Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_subgroup_bf16_rope is the single-row decode shape");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupBf16Rope))
        {
            RmsNormGemvBf16Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupBf16Rope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupBf16Rope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads =
            SilkKernels.GemvKSplitGlobalCols(pairCols0)
            + SilkKernels.GemvKSplitGlobalCols(pairCols1)
            + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(
            SilkKernels.RmsNormGemvSubgroupBf16Rope,
            [(nuint)threads],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused single-row RMSNorm + gate/up GEMV + SwiGLU for cached decode (#1470, Option B).
    /// Writes only intermediate: outInter[col] = silu(dot(normed,Wgate[:,col])) * dot(normed,Wup[:,col]).</summary>
    public static void RmsNormGemvSwiGlu(
        SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter,
        int aCols, int interCols, float eps)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (interCols <= 0) throw new ArgumentOutOfRangeException(nameof(interCols));
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGlu, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGlu, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGlu, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGlu, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGlu, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGlu, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGlu, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGlu, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormGemvSwiGlu,
            [(nuint)SilkKernels.GemvGlobalCols(interCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated subgroup variant of <see cref="RmsNormGemvSwiGlu"/> (#1470).</summary>
    public static void RmsNormGemvSwiGluSubgroup(
        SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter,
        int aCols, int interCols, float eps)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (interCols <= 0) throw new ArgumentOutOfRangeException(nameof(interCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSwiGluSubgroup))
        {
            RmsNormGemvSwiGlu(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps);
            return;
        }
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroup, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroup, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroup, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroup, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroup, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluSubgroup, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormGemvSwiGluSubgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(interCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>BF16 variant of <see cref="RmsNormGemvSwiGlu"/> (#1470, Option B).</summary>
    public static void RmsNormGemvSwiGluBf16(
        SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter,
        int aCols, int interCols, float eps)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (interCols <= 0) throw new ArgumentOutOfRangeException(nameof(interCols));
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluBf16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluBf16, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluBf16, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluBf16, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluBf16, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluBf16, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormGemvSwiGluBf16,
            [(nuint)SilkKernels.GemvGlobalCols(interCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated subgroup BF16 variant of <see cref="RmsNormGemvSwiGluBf16"/> (#1470).</summary>
    public static void RmsNormGemvSwiGluSubgroupBf16(
        SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter,
        int aCols, int interCols, float eps)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (interCols <= 0) throw new ArgumentOutOfRangeException(nameof(interCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSwiGluSubgroupBf16))
        {
            RmsNormGemvSwiGluBf16(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps);
            return;
        }
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluSubgroupBf16, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormGemvSwiGluSubgroupBf16,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(interCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary><c>C[M,N] = A[M,K]·Bᵀ</c> where B is stored row-major <c>[N,K]</c> — the
    /// transposed-B backward GEMM (<c>dH = dZ·W2ᵀ</c>, <c>dPooled = dH·W1ᵀ</c>).</summary>
    public static void GemmNt(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmNt, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNt, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNt, 2, c);
        runtime.SetUInt32(SilkKernels.GemmNt, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNt, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNt, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmNt, aRows, bCols);
    }

    /// <summary><c>C[M,N] = A·Bᵀ + residual</c> — the NT backward GEMM with a residual epilogue,
    /// replacing a separate <c>add</c> pass. <paramref name="c"/> may alias <paramref name="residual"/>.</summary>
    public static void GemmNtResidual(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmNtResidual, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtResidual, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtResidual, 2, c);
        runtime.SetBuffer(SilkKernels.GemmNtResidual, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmNtResidual, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtResidual, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidual, 6, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmNtResidual, aRows, bCols);
    }

    /// <summary><c>C[M,N] = A·Bᵀ</c> where B is INT8 block-32 quantized and stored row-major <c>[N,K]</c> ([in,out] physical layout).</summary>
    public static void GemmNtInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmNtInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmNtInt8, 3, c);
        runtime.SetUInt32(SilkKernels.GemmNtInt8, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtInt8, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtInt8, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmNtInt8, 7, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmNtInt8, aRows, bCols);
    }

    /// <summary><c>C[M,N] = A·Bᵀ + residual</c> where B is INT8 block-32 quantized and stored row-major <c>[N,K]</c>.</summary>
    public static void GemmNtResidualInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt8, 3, c);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt8, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt8, 5, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt8, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt8, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt8, 8, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmNtResidualInt8, aRows, bCols);
    }

    /// <summary><c>C[M,N] = A·Bᵀ</c> where B is INT4 block-32 quantized and stored row-major <c>[N,K]</c> ([in,out] physical layout).</summary>
    public static void GemmNtInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmNtInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmNtInt4, 3, c);
        runtime.SetUInt32(SilkKernels.GemmNtInt4, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtInt4, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtInt4, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmNtInt4, 7, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmNtInt4, aRows, bCols);
    }

    /// <summary><c>C[M,N] = A·Bᵀ + residual</c> where B is INT4 block-32 quantized and stored row-major <c>[N,K]</c>.</summary>
    public static void GemmNtResidualInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt4, 3, c);
        runtime.SetBuffer(SilkKernels.GemmNtResidualInt4, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt4, 5, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt4, 6, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt4, 7, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidualInt4, 8, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmNtResidualInt4, aRows, bCols);
    }

    /// <summary><c>C[M,N] = Aᵀ·B</c> where A is stored row-major <c>[K,M]</c> — the transposed-A
    /// backward GEMM (<c>dW2 = hᵀ·dZ</c>, <c>dW1 = pooledᵀ·dH</c>).</summary>
    public static void GemmTn(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmTn, 0, a);
        runtime.SetBuffer(SilkKernels.GemmTn, 1, b);
        runtime.SetBuffer(SilkKernels.GemmTn, 2, c);
        runtime.SetUInt32(SilkKernels.GemmTn, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmTn, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmTn, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmTn, aRows, bCols);
    }

    public static void GemmNtBf16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmNtBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtBf16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmNtBf16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtBf16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtBf16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmNtBf16, aRows, bCols);
    }

    public static void GemmNtF16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmNtF16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtF16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtF16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmNtF16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtF16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtF16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmNtF16, aRows, bCols);
    }

    public static void GemmNtResidualBf16(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmNtResidualBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmNtResidualBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmNtResidualBf16, 2, c);
        runtime.SetBuffer(SilkKernels.GemmNtResidualBf16, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmNtResidualBf16, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmNtResidualBf16, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmNtResidualBf16, 6, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmNtResidualBf16, aRows, bCols);
    }

    public static void GemmTnBf16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmTnBf16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmTnBf16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmTnBf16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmTnBf16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmTnBf16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmTnBf16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmTnBf16, aRows, bCols);
    }

    public static void GemmTnF16(SilkRuntime runtime, nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmTnF16, 0, a);
        runtime.SetBuffer(SilkKernels.GemmTnF16, 1, b);
        runtime.SetBuffer(SilkKernels.GemmTnF16, 2, c);
        runtime.SetUInt32(SilkKernels.GemmTnF16, 3, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmTnF16, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmTnF16, 5, (uint)bCols);
        GemmGrid(runtime, SilkKernels.GemmTnF16, aRows, bCols);
    }

    public static void ReluBackward(SilkRuntime runtime, nint d, nint act, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.ReluBackward, 0, d);
        runtime.SetBuffer(SilkKernels.ReluBackward, 1, act);
        runtime.SetBuffer(SilkKernels.ReluBackward, 2, y);
        runtime.SetUInt32(SilkKernels.ReluBackward, 3, (uint)n);
        runtime.Run(SilkKernels.ReluBackward, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void GeluBackward(SilkRuntime runtime, nint d, nint act, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.GeluBackward, 0, d);
        runtime.SetBuffer(SilkKernels.GeluBackward, 1, act);
        runtime.SetBuffer(SilkKernels.GeluBackward, 2, y);
        runtime.SetUInt32(SilkKernels.GeluBackward, 3, (uint)n);
        runtime.Run(SilkKernels.GeluBackward, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void LayerNormBackward(SilkRuntime runtime, nint d, nint x, nint gamma, nint dx, nint dgammaAcc, nint dbetaAcc, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 0, d);
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 1, x);
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 2, gamma);
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 3, dx);
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 4, dgammaAcc);
        runtime.SetBuffer(SilkKernels.LayerNormBackward, 5, dbetaAcc);
        runtime.SetUInt32(SilkKernels.LayerNormBackward, 6, (uint)rows);
        runtime.SetUInt32(SilkKernels.LayerNormBackward, 7, (uint)cols);
        runtime.SetFloat32(SilkKernels.LayerNormBackward, 8, eps);
        runtime.Run(SilkKernels.LayerNormBackward, [(nuint)SilkKernels.LinearGlobal(rows * cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary><c>y[j] = scale·Σ_i x[i·cols + j]</c> — FC bias gradients over a batch.</summary>
    public static void ColSum(SilkRuntime runtime, nint x, nint y, int rows, int cols, float scale)
    {
        runtime.SetBuffer(SilkKernels.ColSum, 0, x);
        runtime.SetBuffer(SilkKernels.ColSum, 1, y);
        runtime.SetUInt32(SilkKernels.ColSum, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.ColSum, 3, (uint)cols);
        runtime.SetFloat32(SilkKernels.ColSum, 4, scale);
        runtime.Run(SilkKernels.ColSum, [(nuint)SilkKernels.LinearGlobal(cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void GeluBackwardBf16Act(SilkRuntime runtime, nint d, nint act, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.GeluBackwardBf16Act, 0, d);
        runtime.SetBuffer(SilkKernels.GeluBackwardBf16Act, 1, act);
        runtime.SetBuffer(SilkKernels.GeluBackwardBf16Act, 2, y);
        runtime.SetUInt32(SilkKernels.GeluBackwardBf16Act, 3, (uint)n);
        runtime.Run(SilkKernels.GeluBackwardBf16Act, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void LayerNormBackwardBf16Act(SilkRuntime runtime, nint d, nint x, nint gamma, nint dx, nint dgammaAcc, nint dbetaAcc, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 0, d);
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 1, x);
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 2, gamma);
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 3, dx);
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 4, dgammaAcc);
        runtime.SetBuffer(SilkKernels.LayerNormBackwardBf16Act, 5, dbetaAcc);
        runtime.SetUInt32(SilkKernels.LayerNormBackwardBf16Act, 6, (uint)rows);
        runtime.SetUInt32(SilkKernels.LayerNormBackwardBf16Act, 7, (uint)cols);
        runtime.SetFloat32(SilkKernels.LayerNormBackwardBf16Act, 8, eps);
        runtime.Run(SilkKernels.LayerNormBackwardBf16Act, [(nuint)SilkKernels.LinearGlobal(rows * cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void RmsNormBackward(SilkRuntime runtime, nint d, nint x, nint gamma, nint dx, nint dgammaAcc, int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormBackward, 0, d);
        runtime.SetBuffer(SilkKernels.RmsNormBackward, 1, x);
        runtime.SetBuffer(SilkKernels.RmsNormBackward, 2, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormBackward, 3, dx);
        runtime.SetBuffer(SilkKernels.RmsNormBackward, 4, dgammaAcc);
        runtime.SetUInt32(SilkKernels.RmsNormBackward, 5, (uint)rows);
        runtime.SetUInt32(SilkKernels.RmsNormBackward, 6, (uint)cols);
        runtime.SetFloat32(SilkKernels.RmsNormBackward, 7, eps);
        runtime.Run(SilkKernels.RmsNormBackward, [(nuint)SilkKernels.LinearGlobal(rows * cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Fused RMSNorm backward + residual-gradient add: <c>dx = dResidualIn + d/dx rms_norm(x)</c>.</summary>
    public static void RmsNormBackwardResidual(
        SilkRuntime runtime, nint d, nint x, nint gamma, nint dResidualIn, nint dx, nint dgammaAcc,
        int rows, int cols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 0, d);
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 1, x);
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 2, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 3, dResidualIn);
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 4, dx);
        runtime.SetBuffer(SilkKernels.RmsNormBackwardResidual, 5, dgammaAcc);
        runtime.SetUInt32(SilkKernels.RmsNormBackwardResidual, 6, (uint)rows);
        runtime.SetUInt32(SilkKernels.RmsNormBackwardResidual, 7, (uint)cols);
        runtime.SetFloat32(SilkKernels.RmsNormBackwardResidual, 8, eps);
        runtime.Run(SilkKernels.RmsNormBackwardResidual, [(nuint)SilkKernels.LinearGlobal(rows * cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void ColSumBf16Act(SilkRuntime runtime, nint x, nint y, int rows, int cols, float scale)
    {
        runtime.SetBuffer(SilkKernels.ColSumBf16Act, 0, x);
        runtime.SetBuffer(SilkKernels.ColSumBf16Act, 1, y);
        runtime.SetUInt32(SilkKernels.ColSumBf16Act, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.ColSumBf16Act, 3, (uint)cols);
        runtime.SetFloat32(SilkKernels.ColSumBf16Act, 4, scale);
        runtime.Run(SilkKernels.ColSumBf16Act, [(nuint)SilkKernels.LinearGlobal(cols)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Fill(SilkRuntime runtime, nint y, float value, int n)
    {
        runtime.SetBuffer(SilkKernels.Fill, 0, y);
        runtime.SetFloat32(SilkKernels.Fill, 1, value);
        runtime.SetUInt32(SilkKernels.Fill, 2, (uint)n);
        runtime.Run(SilkKernels.Fill, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Convolution weight gradient. Same NCHW/stride/pad/groups geometry and weight
    /// layout as <see cref="Conv2d"/>; <c>padBottom</c>/<c>padRight</c> do not enter the index
    /// math (they only shape <c>oH</c>/<c>oW</c>), so they are not kernel arguments.</summary>
    public static void Conv2dBackwardWeight(
        SilkRuntime runtime, nint dA, nint input, nint dW,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeight, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeight, 1, input);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeight, 2, dW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeight, 16, (uint)oW);
        int total = outC * (C / groups) * kH * kW;
        runtime.Run(SilkKernels.Conv2dBackwardWeight, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBackwardWeightF16(
        SilkRuntime runtime, nint dA, nint input, nint dW,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightF16, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightF16, 1, input);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightF16, 2, dW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightF16, 16, (uint)oW);
        int total = outC * (C / groups) * kH * kW;
        runtime.Run(SilkKernels.Conv2dBackwardWeightF16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBackwardWeightBf16(
        SilkRuntime runtime, nint dA, nint input, nint dW,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightBf16, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightBf16, 1, input);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardWeightBf16, 2, dW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardWeightBf16, 16, (uint)oW);
        int total = outC * (C / groups) * kH * kW;
        runtime.Run(SilkKernels.Conv2dBackwardWeightBf16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Convolution input gradient. <b>Accumulates</b> into <c>dX</c>: zero it first
    /// (<see cref="Fill"/>) when the accumulated total should start from zero — the text CNN
    /// launches it once per branch over the same <c>dX</c>.</summary>
    public static void Conv2dBackwardInput(
        SilkRuntime runtime, nint dA, nint weight, nint dX,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInput, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInput, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInput, 2, dX);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInput, 16, (uint)oW);
        int total = N * C * H * W;
        runtime.Run(SilkKernels.Conv2dBackwardInput, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>INT8-weight variant of <see cref="Conv2dBackwardInput"/>: block32-quantized weights dequantized on kernel read.</summary>
    public static void Conv2dBackwardInputInt8(
        SilkRuntime runtime, nint dA, nint weight, nint wscale, nint dX,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt8, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt8, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt8, 2, wscale);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt8, 3, dX);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 4, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 5, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 6, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 7, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 8, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 9, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 10, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 11, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 12, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 13, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 14, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 15, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 16, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt8, 17, (uint)oW);
        int total = N * C * H * W;
        runtime.Run(SilkKernels.Conv2dBackwardInputInt8, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>INT4-weight variant of <see cref="Conv2dBackwardInput"/>: block32-quantized weights dequantized on kernel read.</summary>
    public static void Conv2dBackwardInputInt4(
        SilkRuntime runtime, nint dA, nint weight, nint wscale, nint dX,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt4, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt4, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt4, 2, wscale);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputInt4, 3, dX);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 4, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 5, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 6, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 7, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 8, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 9, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 10, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 11, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 12, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 13, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 14, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 15, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 16, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputInt4, 17, (uint)oW);
        int total = N * C * H * W;
        runtime.Run(SilkKernels.Conv2dBackwardInputInt4, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBackwardInputF16(
        SilkRuntime runtime, nint dA, nint weight, nint dX,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputF16, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputF16, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputF16, 2, dX);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputF16, 16, (uint)oW);
        int total = N * C * H * W;
        runtime.Run(SilkKernels.Conv2dBackwardInputF16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBackwardInputBf16(
        SilkRuntime runtime, nint dA, nint weight, nint dX,
        int N, int C, int H, int W, int outC, int kH, int kW,
        int strideH, int strideW, int padTop, int padLeft, int groups, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputBf16, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputBf16, 1, weight);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardInputBf16, 2, dX);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 3, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 4, (uint)C);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 5, (uint)H);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 6, (uint)W);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 7, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 8, (uint)kH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 9, (uint)kW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 10, (uint)strideH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 11, (uint)strideW);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 12, (uint)padTop);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 13, (uint)padLeft);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 14, (uint)groups);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 15, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardInputBf16, 16, (uint)oW);
        int total = N * C * H * W;
        runtime.Run(SilkKernels.Conv2dBackwardInputBf16, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void Conv2dBackwardBias(SilkRuntime runtime, nint dA, nint db, int N, int outC, int oH, int oW)
    {
        runtime.SetBuffer(SilkKernels.Conv2dBackwardBias, 0, dA);
        runtime.SetBuffer(SilkKernels.Conv2dBackwardBias, 1, db);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardBias, 2, (uint)N);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardBias, 3, (uint)outC);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardBias, 4, (uint)oH);
        runtime.SetUInt32(SilkKernels.Conv2dBackwardBias, 5, (uint)oW);
        runtime.Run(SilkKernels.Conv2dBackwardBias, [(nuint)SilkKernels.LinearGlobal(outC)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Fused Adam step over <paramref name="count"/> elements; gradients are already
    /// batch-averaged and <paramref name="biasCorrection1"/>/<paramref name="biasCorrection2"/>
    /// are <c>1-β^t</c> for the shared step <c>t</c>. <paramref name="weightDecay"/> is AdamW's
    /// decoupled decay (<c>w ← w − lr·(m̂/(√v̂+ε) + wd·w)</c>); the classifiers pass <c>0</c>.
    /// </summary>
    public static void AdamUpdate(
        SilkRuntime runtime, nint weights, nint gradients, nint firstMoment, nint secondMoment,
        float learningRate, float biasCorrection1, float biasCorrection2, float epsilon,
        float weightDecay, int count)
    {
        runtime.SetBuffer(SilkKernels.AdamUpdate, 0, weights);
        runtime.SetBuffer(SilkKernels.AdamUpdate, 1, gradients);
        runtime.SetBuffer(SilkKernels.AdamUpdate, 2, firstMoment);
        runtime.SetBuffer(SilkKernels.AdamUpdate, 3, secondMoment);
        runtime.SetFloat32(SilkKernels.AdamUpdate, 4, learningRate);
        runtime.SetFloat32(SilkKernels.AdamUpdate, 5, biasCorrection1);
        runtime.SetFloat32(SilkKernels.AdamUpdate, 6, biasCorrection2);
        runtime.SetFloat32(SilkKernels.AdamUpdate, 7, epsilon);
        runtime.SetFloat32(SilkKernels.AdamUpdate, 8, weightDecay);
        runtime.SetUInt32(SilkKernels.AdamUpdate, 9, (uint)count);
        runtime.Run(SilkKernels.AdamUpdate, [(nuint)SilkKernels.LinearGlobal(count)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void AdamUpdateBf16(
        SilkRuntime runtime, nint weights, nint gradients, nint firstMoment, nint secondMoment,
        float learningRate, float biasCorrection1, float biasCorrection2, float epsilon, float weightDecay, int count)
    {
        runtime.SetBuffer(SilkKernels.AdamUpdateBf16, 0, weights);
        runtime.SetBuffer(SilkKernels.AdamUpdateBf16, 1, gradients);
        runtime.SetBuffer(SilkKernels.AdamUpdateBf16, 2, firstMoment);
        runtime.SetBuffer(SilkKernels.AdamUpdateBf16, 3, secondMoment);
        runtime.SetFloat32(SilkKernels.AdamUpdateBf16, 4, learningRate);
        runtime.SetFloat32(SilkKernels.AdamUpdateBf16, 5, biasCorrection1);
        runtime.SetFloat32(SilkKernels.AdamUpdateBf16, 6, biasCorrection2);
        runtime.SetFloat32(SilkKernels.AdamUpdateBf16, 7, epsilon);
        runtime.SetFloat32(SilkKernels.AdamUpdateBf16, 8, weightDecay);
        runtime.SetUInt32(SilkKernels.AdamUpdateBf16, 9, (uint)count);
        runtime.Run(SilkKernels.AdamUpdateBf16, [(nuint)SilkKernels.LinearGlobal(count)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void AdamUpdateF16(
        SilkRuntime runtime, nint weights, nint gradients, nint firstMoment, nint secondMoment,
        float learningRate, float biasCorrection1, float biasCorrection2, float epsilon, float weightDecay, int count)
    {
        runtime.SetBuffer(SilkKernels.AdamUpdateF16, 0, weights);
        runtime.SetBuffer(SilkKernels.AdamUpdateF16, 1, gradients);
        runtime.SetBuffer(SilkKernels.AdamUpdateF16, 2, firstMoment);
        runtime.SetBuffer(SilkKernels.AdamUpdateF16, 3, secondMoment);
        runtime.SetFloat32(SilkKernels.AdamUpdateF16, 4, learningRate);
        runtime.SetFloat32(SilkKernels.AdamUpdateF16, 5, biasCorrection1);
        runtime.SetFloat32(SilkKernels.AdamUpdateF16, 6, biasCorrection2);
        runtime.SetFloat32(SilkKernels.AdamUpdateF16, 7, epsilon);
        runtime.SetFloat32(SilkKernels.AdamUpdateF16, 8, weightDecay);
        runtime.SetUInt32(SilkKernels.AdamUpdateF16, 9, (uint)count);
        runtime.Run(SilkKernels.AdamUpdateF16, [(nuint)SilkKernels.LinearGlobal(count)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void EmbeddingGatherPool(SilkRuntime runtime, nint ids, nint table, nint output, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingGatherPool, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherPool, 1, table);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherPool, 2, output);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherPool, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherPool, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherPool, 5, (uint)embedDim);
        int total = batchSize * embedDim;
        runtime.Run(SilkKernels.EmbeddingGatherPool, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void EmbeddingGatherInput(SilkRuntime runtime, nint ids, nint table, nint output, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingGatherInput, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherInput, 1, table);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherInput, 2, output);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherInput, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherInput, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherInput, 5, (uint)embedDim);
        int total = batchSize * embedDim * seqLen;
        runtime.Run(SilkKernels.EmbeddingGatherInput, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void EmbeddingBackwardPool(SilkRuntime runtime, nint ids, nint dPooled, nint gradEmb, int batchSize, int seqLen, int embedDim, float poolScale)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardPool, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardPool, 1, dPooled);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardPool, 2, gradEmb);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardPool, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardPool, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardPool, 5, (uint)embedDim);
        runtime.SetFloat32(SilkKernels.EmbeddingBackwardPool, 6, poolScale);
        int total = embedDim;
        runtime.Run(SilkKernels.EmbeddingBackwardPool, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    public static void EmbeddingBackwardInput(SilkRuntime runtime, nint ids, nint dX, nint gradEmb, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardInput, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardInput, 1, dX);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardInput, 2, gradEmb);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardInput, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardInput, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardInput, 5, (uint)embedDim);
        int total = embedDim;
        runtime.Run(SilkKernels.EmbeddingBackwardInput, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Gathers per-token embeddings into a flat [batch * seqLen, embedDim] row-major buffer.
    /// Unlike <see cref="EmbeddingGatherInput"/>, which emits [batch, embedDim, seqLen] for conv1d.</summary>
    public static void EmbeddingGatherTokens(SilkRuntime runtime, nint ids, nint table, nint output, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingGatherTokens, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherTokens, 1, table);
        runtime.SetBuffer(SilkKernels.EmbeddingGatherTokens, 2, output);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherTokens, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherTokens, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingGatherTokens, 5, (uint)embedDim);
        int total = batchSize * seqLen * embedDim;
        runtime.Run(SilkKernels.EmbeddingGatherTokens, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary>Scatters gradients from a flat [batch * seqLen, embedDim] dX buffer into the embedding table.</summary>
    public static void EmbeddingBackwardTokens(SilkRuntime runtime, nint ids, nint dX, nint gradEmb, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardTokens, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardTokens, 1, dX);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardTokens, 2, gradEmb);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardTokens, 3, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardTokens, 4, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardTokens, 5, (uint)embedDim);
        int total = embedDim;
        runtime.Run(SilkKernels.EmbeddingBackwardTokens, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
    }

    /// <summary><c>y = gelu_exact(x)</c> elementwise - the split form of the
    /// <c>gemm_row4_gelu</c> epilogue, bit-identical to it.</summary>
    public static void Gelu(SilkRuntime runtime, nint x, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.Gelu, 0, x);
        runtime.SetBuffer(SilkKernels.Gelu, 1, y);
        runtime.SetUInt32(SilkKernels.Gelu, 2, (uint)n);
        Linear(runtime, SilkKernels.Gelu, n);
    }

    /// <summary><c>y = gelu_pytorch_tanh(x)</c> elementwise (EmbeddingGemma-2 activation).</summary>
    public static void GeluTanh(SilkRuntime runtime, nint x, nint y, int n)
    {
        runtime.SetBuffer(SilkKernels.GeluTanh, 0, x);
        runtime.SetBuffer(SilkKernels.GeluTanh, 1, y);
        runtime.SetUInt32(SilkKernels.GeluTanh, 2, (uint)n);
        Linear(runtime, SilkKernels.GeluTanh, n);
    }

    /// <summary>Row-major embedding scatter: <c>gradEmb[ids[r]] += dX[r]</c> for a
    /// <c>[rows, embedDim]</c> activation.</summary>
    public static void EmbeddingBackwardRows(SilkRuntime runtime, nint ids, nint dX, nint gradEmb, int rows, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardRows, 0, ids);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardRows, 1, dX);
        runtime.SetBuffer(SilkKernels.EmbeddingBackwardRows, 2, gradEmb);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardRows, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.EmbeddingBackwardRows, 4, (uint)embedDim);
        Linear(runtime, SilkKernels.EmbeddingBackwardRows, embedDim);
    }

    /// <summary><c>gather_rows</c> backward: writes <c>dCls[b]</c> into row <c>b * seqLen</c> of a
    /// pre-zeroed <c>[batchSize * seqLen, embedDim]</c> buffer.</summary>
    public static void ScatterRows(SilkRuntime runtime, nint dCls, nint dX, int batchSize, int seqLen, int embedDim)
    {
        runtime.SetBuffer(SilkKernels.ScatterRows, 0, dCls);
        runtime.SetBuffer(SilkKernels.ScatterRows, 1, dX);
        runtime.SetUInt32(SilkKernels.ScatterRows, 2, (uint)batchSize);
        runtime.SetUInt32(SilkKernels.ScatterRows, 3, (uint)seqLen);
        runtime.SetUInt32(SilkKernels.ScatterRows, 4, (uint)embedDim);
        Linear(runtime, SilkKernels.ScatterRows, embedDim);
    }

    /// <summary>Extracts one layer's (row,pleDim) slice from a (row,layer,pleDim) contiguous PLE buffer.</summary>
    public static void ExtractPleLayer(SilkRuntime runtime, nint src, nint dst, int rows, int pleDim, int numLayers, int layer)
    {
        runtime.SetBuffer(SilkKernels.ExtractPleLayer, 0, src);
        runtime.SetBuffer(SilkKernels.ExtractPleLayer, 1, dst);
        runtime.SetUInt32(SilkKernels.ExtractPleLayer, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.ExtractPleLayer, 3, (uint)pleDim);
        runtime.SetUInt32(SilkKernels.ExtractPleLayer, 4, (uint)numLayers);
        runtime.SetUInt32(SilkKernels.ExtractPleLayer, 5, (uint)layer);
        Linear(runtime, SilkKernels.ExtractPleLayer, rows * pleDim);
    }

    /// <summary>Masked mean pool over rows: <c>pooled[d] = sum_r(hidden[r,H+d]*mask[r]) / sum_r(mask[r])</c>.</summary>
    public static void MaskedMeanPool(SilkRuntime runtime, nint hidden, nint mask, nint pooled, int rows, int hiddenDim)
    {
        runtime.SetBuffer(SilkKernels.MaskedMeanPool, 0, hidden);
        runtime.SetBuffer(SilkKernels.MaskedMeanPool, 1, mask);
        runtime.SetBuffer(SilkKernels.MaskedMeanPool, 2, pooled);
        runtime.SetUInt32(SilkKernels.MaskedMeanPool, 3, (uint)rows);
        runtime.SetUInt32(SilkKernels.MaskedMeanPool, 4, (uint)hiddenDim);
        Linear(runtime, SilkKernels.MaskedMeanPool, hiddenDim);
    }

    /// <summary>L2-normalizes each row in place or out of place: <c>y[r,*] = x[r,*] / ||x[r,*]||</c>. Zero rows are left unchanged.</summary>
    public static void L2Normalize(SilkRuntime runtime, nint x, nint y, int rows, int cols)
    {
        runtime.SetBuffer(SilkKernels.L2Normalize, 0, x);
        runtime.SetBuffer(SilkKernels.L2Normalize, 1, y);
        runtime.SetUInt32(SilkKernels.L2Normalize, 2, (uint)rows);
        runtime.SetUInt32(SilkKernels.L2Normalize, 3, (uint)cols);
        Linear(runtime, SilkKernels.L2Normalize, rows);
    }

    public static void RmsNormGemvInt8(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvInt8, 20, eps);

        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461), INT8 weights.</summary>
    public static void RmsNormGemvInt8Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvInt8Rope, 20, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 21, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 22, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt8Rope, 23, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 24, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 25, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt8Rope, 26, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvInt8Rope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSubgroupInt8(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt8))
        {
            RmsNormGemvInt8(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupInt8, 20, eps);

        int t = SilkKernels.GemvKSplitGlobalCols(s0.Cols) + SilkKernels.GemvKSplitGlobalCols(s1.Cols) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvSubgroupInt8, [(nuint)t], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode (#1461), INT8 subgroup.</summary>
    public static void RmsNormGemvSubgroupInt8Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt8Rope))
        {
            RmsNormGemvInt8Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 20, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 21, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 22, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt8Rope, 23, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 24, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 25, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt8Rope, 26, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int tt = SilkKernels.GemvKSplitGlobalCols(pairCols0) + SilkKernels.GemvKSplitGlobalCols(pairCols1) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvSubgroupInt8Rope, [(nuint)tt], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvInt8, 3, c);
        runtime.SetUInt32(SilkKernels.GemmGemvInt8, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvInt8, 5, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvInt8, 6, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt8, 3, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt8, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt8, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt8, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt8, 7, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt4, 3, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddInt4, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt4, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt4, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddInt4, 7, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        runtime.SetBuffer(SilkKernels.GemmGemvInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvInt4, 3, c);
        runtime.SetUInt32(SilkKernels.GemmGemvInt4, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvInt4, 5, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvInt4, 6, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, int aRows, int aCols, int bCols, int numBlocks)
    {
        runtime.SetBuffer(SilkKernels.GemmInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmInt4, 3, c);
        runtime.SetUInt32(SilkKernels.GemmInt4, 4, (uint)aRows);
        runtime.SetUInt32(SilkKernels.GemmInt4, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmInt4, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmInt4, 7, (uint)numBlocks);
        GemmGrid(runtime, SilkKernels.GemmInt4, aRows, bCols);
    }

    /// <summary>True single-kernel base+LoRA decode GEMV fusion (#1546) for INT8 block-quant base weights.</summary>
    public static void GemmGemvLoraInt8(
        SilkRuntime runtime, nint a, nint bBase, nint bscale, nint loraA, nint loraB, nint c, float scale,
        int aCols, int bCols, int loraRank, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 3, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 4, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt8, 5, c);
        runtime.SetFloat32(SilkKernels.GemmGemvLoraInt8, 6, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt8, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt8, 8, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt8, 9, (uint)loraRank);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt8, 10, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvLoraInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+residual+LoRA decode GEMV fusion (#1546) for INT8 block-quant base weights.</summary>
    public static void GemmGemvAddLoraInt8(
        SilkRuntime runtime, nint a, nint bBase, nint bscale, nint loraA, nint loraB, nint c, nint residual, float scale,
        int aCols, int bCols, int loraRank, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 3, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 4, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 5, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt8, 6, residual);
        runtime.SetFloat32(SilkKernels.GemmGemvAddLoraInt8, 7, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt8, 8, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt8, 9, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt8, 10, (uint)loraRank);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt8, 11, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddLoraInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+LoRA decode GEMV fusion (#1546) for INT4 block-quant base weights.</summary>
    public static void GemmGemvLoraInt4(
        SilkRuntime runtime, nint a, nint bBase, nint bscale, nint loraA, nint loraB, nint c, float scale,
        int aCols, int bCols, int loraRank, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 3, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 4, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvLoraInt4, 5, c);
        runtime.SetFloat32(SilkKernels.GemmGemvLoraInt4, 6, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt4, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt4, 8, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt4, 9, (uint)loraRank);
        runtime.SetUInt32(SilkKernels.GemmGemvLoraInt4, 10, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvLoraInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>True single-kernel base+residual+LoRA decode GEMV fusion (#1546) for INT4 block-quant base weights.</summary>
    public static void GemmGemvAddLoraInt4(
        SilkRuntime runtime, nint a, nint bBase, nint bscale, nint loraA, nint loraB, nint c, nint residual, float scale,
        int aCols, int bCols, int loraRank, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (loraRank <= 0 || loraRank > SilkKernels.MaxLoraRank) throw new ArgumentOutOfRangeException(nameof(loraRank));
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 1, bBase);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 3, loraA);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 4, loraB);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 5, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddLoraInt4, 6, residual);
        runtime.SetFloat32(SilkKernels.GemmGemvAddLoraInt4, 7, scale);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt4, 8, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt4, 9, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt4, 10, (uint)loraRank);
        runtime.SetUInt32(SilkKernels.GemmGemvAddLoraInt4, 11, (uint)numBlocks);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddLoraInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddSubgroupInt8(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddSubgroupInt8))
        {
            GemmGemvAddInt8(runtime, a, b, bscale, c, residual, aCols, bCols, numBlocks);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt8, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt8, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt8, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt8, 3, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt8, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt8, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt8, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt8, 7, (uint)numBlocks);
        int t = SilkKernels.GemvKSplitGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddSubgroupInt8, [(nuint)t], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluInt8(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint scaleGate, nint wUp, nint scaleUp, nint outInter, int aCols, int interCols, int numBlocks, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 3, scaleGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 4, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 5, scaleUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt8, 6, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt8, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt8, 8, (uint)interCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt8, 9, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluInt8, 10, eps);
        int threads = SilkKernels.GemvGlobalCols(interCols);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluSubgroupInt8(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint scaleGate, nint wUp, nint scaleUp, nint outInter, int aCols, int interCols, int numBlocks, float eps)
    {
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSwiGluSubgroupInt8))
        {
            RmsNormGemvSwiGluInt8(runtime, x, gamma, wGate, scaleGate, wUp, scaleUp, outInter, aCols, interCols, numBlocks, eps);
            return;
        }
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 3, scaleGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 4, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 5, scaleUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 6, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 8, (uint)interCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 9, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, 10, eps);
        int threads = SilkKernels.GemvKSplitGlobalCols(interCols);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluSubgroupInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddSubgroupInt4(SilkRuntime runtime, nint a, nint b, nint bscale, nint c, nint residual, int aCols, int bCols, int numBlocks)
    {
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddSubgroupInt4))
        {
            GemmGemvAddInt4(runtime, a, b, bscale, c, residual, aCols, bCols, numBlocks);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt4, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt4, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt4, 2, bscale);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt4, 3, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddSubgroupInt4, 4, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt4, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt4, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddSubgroupInt4, 7, (uint)numBlocks);
        int t = SilkKernels.GemvKSplitGlobalCols(bCols);
        runtime.Run(SilkKernels.GemmGemvAddSubgroupInt4, [(nuint)t], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluInt4(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint scaleGate, nint wUp, nint scaleUp, nint outInter, int aCols, int interCols, int numBlocks, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 3, scaleGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 4, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 5, scaleUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluInt4, 6, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt4, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt4, 8, (uint)interCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluInt4, 9, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluInt4, 10, eps);
        int threads = SilkKernels.GemvGlobalCols(interCols);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluSubgroupInt4(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint scaleGate, nint wUp, nint scaleUp, nint outInter, int aCols, int interCols, int numBlocks, float eps)
    {
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSwiGluSubgroupInt4))
        {
            RmsNormGemvSwiGluInt4(runtime, x, gamma, wGate, scaleGate, wUp, scaleUp, outInter, aCols, interCols, numBlocks, eps);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 3, scaleGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 4, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 5, scaleUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 6, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 7, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 8, (uint)interCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 9, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, 10, eps);
        int threads = SilkKernels.GemvKSplitGlobalCols(interCols);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluSubgroupInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormLmHeadInt8(SilkRuntime runtime, nint x, nint gamma, nint w, nint wscale, nint logits, int aCols, int bCols, int numBlocks, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt8, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt8, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt8, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt8, 3, wscale);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt8, 4, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt8, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt8, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt8, 7, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadInt8, 8, eps);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.RmsNormLmHeadInt8, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }


    public static void RmsNormGemvQ8_0(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ8_0 supports up to 3 slots.");
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ8_0, 16, eps);
        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ8_0, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormGemvQ8_0"/> using a K-split subgroup
    /// per BLOCK columns (#1843). Falls back to the base kernel when subgroups are unavailable or
    /// the reduction length is not a whole number of 32-element Q8_0 blocks. Supports up to three
    /// slots, each assigned its own contiguous range of subgroups.</summary>
    public static void RmsNormGemvQ8_0Subgroup(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ8_0Subgroup supports up to 3 slots.");
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvQ8_0Subgroup))
        {
            RmsNormGemvQ8_0(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
            return;
        }
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Subgroup, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Subgroup, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Subgroup, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Subgroup, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Subgroup, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Subgroup, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ8_0Subgroup, 16, eps);
        int threads = SilkKernels.GemvKSplitGlobalCols(s0.Cols) + SilkKernels.GemvKSplitGlobalCols(s1.Cols) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        if (threads == 0) return;
        runtime.Run(SilkKernels.RmsNormGemvQ8_0Subgroup, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvQ8_0(SilkRuntime runtime, nint a, nint b, nint c, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvQ8_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvQ8_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvQ8_0, 2, c);
        runtime.SetUInt32(SilkKernels.GemmGemvQ8_0, 3, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvQ8_0, 4, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvQ8_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddQ8_0(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ8_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ8_0, 5, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvAddQ8_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAddQ8_0"/> using a K-split subgroup
    /// per BLOCK output columns (#1877). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 32-element Q8_0 blocks.</summary>
    public static void GemmGemvAddQ8_0Subgroup(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddQ8_0Subgroup))
        {
            GemmGemvAddQ8_0(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0Subgroup, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0Subgroup, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0Subgroup, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ8_0Subgroup, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ8_0Subgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ8_0Subgroup, 5, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddQ8_0Subgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(bCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluQ8_0(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ8_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ8_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ8_0, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ8_0, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ8_0, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ8_0, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ8_0, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluQ8_0, 7, eps);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluQ8_0, [(nuint)SilkKernels.GemvGlobalCols(interCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormLmHeadQ8_0(SilkRuntime runtime, nint x, nint gamma, nint w, nint logits, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ8_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ8_0, 5, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadQ8_0, 6, eps);
        runtime.Run(SilkKernels.RmsNormLmHeadQ8_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormLmHeadQ8_0"/> using a K-split
    /// subgroup per BLOCK columns (#1843). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 32-element Q8_0 blocks.</summary>
    public static void RmsNormLmHeadQ8_0Subgroup(
        SilkRuntime runtime, nint x, nint gamma, nint w, nint logits, int aCols, int bCols, float eps)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormLmHeadQ8_0Subgroup))
        {
            RmsNormLmHeadQ8_0(runtime, x, gamma, w, logits, aCols, bCols, eps);
            return;
        }
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 5, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadQ8_0Subgroup, 6, eps);
        runtime.Run(
            SilkKernels.RmsNormLmHeadQ8_0Subgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(bCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ5_0(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ5_0 supports up to 3 slots.");
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ5_0, 16, eps);
        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ5_0, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormGemvQ5_0"/> using a K-split subgroup
    /// per BLOCK columns (#1843). Falls back to the base kernel when subgroups are unavailable or
    /// the reduction length is not a whole number of 32-element Q5_0 blocks. Supports up to three
    /// slots, each assigned its own contiguous range of subgroups.</summary>
    public static void RmsNormGemvQ5_0Subgroup(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ5_0Subgroup supports up to 3 slots.");
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvQ5_0Subgroup))
        {
            RmsNormGemvQ5_0(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
            return;
        }
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Subgroup, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Subgroup, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Subgroup, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Subgroup, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Subgroup, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Subgroup, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ5_0Subgroup, 16, eps);
        int threads = SilkKernels.GemvKSplitGlobalCols(s0.Cols) + SilkKernels.GemvKSplitGlobalCols(s1.Cols) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        if (threads == 0) return;
        runtime.Run(SilkKernels.RmsNormGemvQ5_0Subgroup, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvQ5_0(SilkRuntime runtime, nint a, nint b, nint c, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvQ5_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvQ5_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvQ5_0, 2, c);
        runtime.SetUInt32(SilkKernels.GemmGemvQ5_0, 3, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvQ5_0, 4, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvQ5_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddQ5_0(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ5_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ5_0, 5, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvAddQ5_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAddQ5_0"/> using a K-split subgroup
    /// per BLOCK output columns (#1877). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 32-element Q5_0 blocks.</summary>
    public static void GemmGemvAddQ5_0Subgroup(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddQ5_0Subgroup))
        {
            GemmGemvAddQ5_0(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0Subgroup, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0Subgroup, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0Subgroup, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ5_0Subgroup, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ5_0Subgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ5_0Subgroup, 5, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddQ5_0Subgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(bCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluQ5_0(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ5_0, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ5_0, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluQ5_0, 7, eps);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluQ5_0, [(nuint)SilkKernels.GemvGlobalCols(interCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="RmsNormGemvSwiGluQ5_0"/> using a K-split
    /// subgroup per BLOCK output columns (#1843). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 32-element Q5_0 blocks.</summary>
    public static void RmsNormGemvSwiGluQ5_0Subgroup(
        SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup))
        {
            RmsNormGemvSwiGluQ5_0(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps);
            return;
        }
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup, 7, eps);
        runtime.Run(
            SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(interCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormLmHeadQ5_0(SilkRuntime runtime, nint x, nint gamma, nint w, nint logits, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ5_0, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ5_0, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ5_0, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ5_0, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ5_0, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ5_0, 5, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadQ5_0, 6, eps);
        runtime.Run(SilkKernels.RmsNormLmHeadQ5_0, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ4K(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ4K supports up to 3 slots.");
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4K, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4K, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4K, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4K, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4K, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4K, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ4K, 16, eps);
        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ4K, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvQ4K(SilkRuntime runtime, nint a, nint b, nint c, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvQ4K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvQ4K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvQ4K, 2, c);
        runtime.SetUInt32(SilkKernels.GemmGemvQ4K, 3, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvQ4K, 4, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvQ4K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddQ4K(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4K, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4K, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ4K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ4K, 5, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvAddQ4K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAddQ4K"/> using a K-split subgroup
    /// per BLOCK output columns (#1843). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 256-element Q4_K super-blocks.</summary>
    public static void GemmGemvAddQ4KSubgroup(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if ((aCols & 255) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddQ4KSubgroup))
        {
            GemmGemvAddQ4K(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4KSubgroup, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4KSubgroup, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4KSubgroup, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ4KSubgroup, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ4KSubgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ4KSubgroup, 5, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddQ4KSubgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(bCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluQ4K(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ4K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ4K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ4K, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ4K, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ4K, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ4K, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ4K, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluQ4K, 7, eps);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluQ4K, [(nuint)SilkKernels.GemvGlobalCols(interCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormLmHeadQ4K(SilkRuntime runtime, nint x, nint gamma, nint w, nint logits, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ4K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ4K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ4K, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ4K, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ4K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ4K, 5, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadQ4K, 6, eps);
        runtime.Run(SilkKernels.RmsNormLmHeadQ4K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ6K(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvQ6K supports up to 3 slots.");
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6K, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6K, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6K, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6K, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6K, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6K, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ6K, 16, eps);
        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ6K, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvQ6K(SilkRuntime runtime, nint a, nint b, nint c, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvQ6K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvQ6K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvQ6K, 2, c);
        runtime.SetUInt32(SilkKernels.GemmGemvQ6K, 3, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvQ6K, 4, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvQ6K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void GemmGemvAddQ6K(SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6K, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6K, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6K, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6K, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ6K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ6K, 5, (uint)bCols);
        runtime.Run(SilkKernels.GemmGemvAddQ6K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated variant of <see cref="GemmGemvAddQ6K"/> using a K-split subgroup
    /// per BLOCK output columns (#1843). Falls back when subgroups are unavailable or the
    /// reduction length is not a whole number of 256-element Q6_K super-blocks.</summary>
    public static void GemmGemvAddQ6KSubgroup(
        SilkRuntime runtime, nint a, nint b, nint c, nint residual, int aCols, int bCols)
    {
        if ((aCols & 255) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.GemmGemvAddQ6KSubgroup))
        {
            GemmGemvAddQ6K(runtime, a, b, c, residual, aCols, bCols);
            return;
        }
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6KSubgroup, 0, a);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6KSubgroup, 1, b);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6KSubgroup, 2, c);
        runtime.SetBuffer(SilkKernels.GemmGemvAddQ6KSubgroup, 3, residual);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ6KSubgroup, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.GemmGemvAddQ6KSubgroup, 5, (uint)bCols);
        runtime.Run(
            SilkKernels.GemmGemvAddQ6KSubgroup,
            [(nuint)SilkKernels.GemvKSplitGlobalCols(bCols)],
            [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSwiGluQ6K(SilkRuntime runtime, nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ6K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ6K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ6K, 2, wGate);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ6K, 3, wUp);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSwiGluQ6K, 4, outInter);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ6K, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSwiGluQ6K, 6, (uint)interCols);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSwiGluQ6K, 7, eps);
        runtime.Run(SilkKernels.RmsNormGemvSwiGluQ6K, [(nuint)SilkKernels.GemvGlobalCols(interCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormLmHeadQ6K(SilkRuntime runtime, nint x, nint gamma, nint w, nint logits, int aCols, int bCols, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ6K, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ6K, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ6K, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadQ6K, 3, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ6K, 4, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadQ6K, 5, (uint)bCols);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadQ6K, 6, eps);
        runtime.Run(SilkKernels.RmsNormLmHeadQ6K, [(nuint)SilkKernels.GemvGlobalCols(bCols)], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ8_0Rope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q8_0_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ8_0Rope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0Rope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0Rope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ8_0Rope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ5_0Rope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q5_0_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ5_0Rope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0Rope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0Rope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ5_0Rope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated subgroup K-split variant of <see cref="RmsNormGemvQ8_0Rope"/>.
    /// Falls back to the base rope kernel when subgroups are unavailable or reduction length is
    /// not a whole number of 32-element Q8_0 blocks.</summary>
    public static void RmsNormGemvQ8_0SubgroupRope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvQ8_0SubgroupRope))
        {
            RmsNormGemvQ8_0Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q8_0_subgroup_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ8_0SubgroupRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvKSplitGlobalCols(pairCols0) + SilkKernels.GemvKSplitGlobalCols(pairCols1) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        if (threads == 0) return;
        runtime.Run(SilkKernels.RmsNormGemvQ8_0SubgroupRope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Capability-gated subgroup K-split variant of <see cref="RmsNormGemvQ5_0Rope"/>.
    /// Falls back to the base rope kernel when subgroups are unavailable or reduction length is
    /// not a whole number of 32-element Q5_0 blocks.</summary>
    public static void RmsNormGemvQ5_0SubgroupRope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if ((aCols & 31) != 0 || !runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvQ5_0SubgroupRope))
        {
            RmsNormGemvQ5_0Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q5_0_subgroup_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ5_0SubgroupRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvKSplitGlobalCols(pairCols0) + SilkKernels.GemvKSplitGlobalCols(pairCols1) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        if (threads == 0) return;
        runtime.Run(SilkKernels.RmsNormGemvQ5_0SubgroupRope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ4KRope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q4_k_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ4KRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ4KRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ4KRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ4KRope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvQ6KRope(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_q6_k_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 3, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 4, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 5, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 6, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 7, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 8, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 9, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 10, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 11, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 12, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 13, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 14, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 15, hasBias ? 1u : 0u);
        runtime.SetFloat32(SilkKernels.RmsNormGemvQ6KRope, 16, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 17, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 18, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvQ6KRope, 19, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 20, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 21, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvQ6KRope, 22, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvQ6KRope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }
    public static void RmsNormLmHeadInt4(SilkRuntime runtime, nint x, nint gamma, nint w, nint wscale, nint logits, int aCols, int bCols, int numBlocks, float eps)
    {
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt4, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt4, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt4, 2, w);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt4, 3, wscale);
        runtime.SetBuffer(SilkKernels.RmsNormLmHeadInt4, 4, logits);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt4, 5, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt4, 6, (uint)bCols);
        runtime.SetUInt32(SilkKernels.RmsNormLmHeadInt4, 7, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormLmHeadInt4, 8, eps);
        int threads = SilkKernels.GemvGlobalCols(bCols);
        runtime.Run(SilkKernels.RmsNormLmHeadInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvInt4(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps)
    {
        if (slots.Length > 3) throw new ArgumentOutOfRangeException(nameof(slots), "RmsNormGemvInt4 supports up to 3 slots.");
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvInt4, 20, eps);
        int threads = SilkKernels.GemvGlobalCols(s0.Cols) + SilkKernels.GemvGlobalCols(s1.Cols) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvInt4Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int nHeadsQ,
        int nHeadsK,
        int hDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows), aRows, "rms_norm_gemv_int4_rope is the single-row decode shape; prefill keeps the tile kernels");
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (hDim <= 0 || (hDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(hDim));
        GemvSlot s0 = slots.Length > 0 ? slots[0] : default;
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvInt4Rope, 20, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 21, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 22, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvInt4Rope, 23, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 24, (uint)nHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 25, (uint)nHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvInt4Rope, 26, (uint)hDim);
        int halfDim = hDim / 2;
        int pairCols0 = nHeadsQ * halfDim;
        int pairCols1 = nHeadsK * halfDim;
        int threads = SilkKernels.GemvGlobalCols(pairCols0) + SilkKernels.GemvGlobalCols(pairCols1) + SilkKernels.GemvGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvInt4Rope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    public static void RmsNormGemvSubgroupInt4(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt4))
        {
            RmsNormGemvInt4(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupInt4, 20, eps);

        int threads = SilkKernels.GemvKSplitGlobalCols(s0.Cols) + SilkKernels.GemvKSplitGlobalCols(s1.Cols) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvSubgroupInt4, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>Fused RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K for cached decode, INT4 subgroup.</summary>
    public static void RmsNormGemvSubgroupInt4Rope(
        SilkRuntime runtime,
        nint x,
        nint gamma,
        ReadOnlySpan<GemvSlot> slots,
        bool hasBias,
        int aRows,
        int aCols,
        int numBlocks,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int numHeadsQ,
        int numHeadsK,
        int headDim)
    {
        if (aRows != 1) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (slots.Length is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(slots));
        if (headDim <= 0 || (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        GemvSlot s0 = slots[0];
        GemvSlot s1 = slots.Length > 1 ? slots[1] : default;
        GemvSlot s2 = slots.Length > 2 ? slots[2] : default;
        if (s0.Cols <= 0) throw new ArgumentOutOfRangeException(nameof(slots));

        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt4Rope))
        {
            RmsNormGemvInt4Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim);
            return;
        }

        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 0, x);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 1, gamma);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 2, s0.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 3, s0.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 4, s0.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 5, s0.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 6, s1.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 7, s1.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 8, s1.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 9, s1.Output);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 10, s2.Weight);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 11, s2.Scale);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 12, s2.Bias);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 13, s2.Output);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 14, (uint)aCols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 15, (uint)s0.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 16, (uint)s1.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 17, (uint)s2.Cols);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 18, hasBias ? 1u : 0u);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 19, (uint)numBlocks);
        runtime.SetFloat32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 20, eps);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 21, posIds);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 22, cosTab);
        runtime.SetBuffer(SilkKernels.RmsNormGemvSubgroupInt4Rope, 23, sinTab);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 24, (uint)numHeadsQ);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 25, (uint)numHeadsK);
        runtime.SetUInt32(SilkKernels.RmsNormGemvSubgroupInt4Rope, 26, (uint)headDim);

        int halfDim = headDim / 2;
        int pairCols0 = numHeadsQ * halfDim;
        int pairCols1 = numHeadsK * halfDim;
        int threads = SilkKernels.GemvKSplitGlobalCols(pairCols0) + SilkKernels.GemvKSplitGlobalCols(pairCols1) + SilkKernels.GemvKSplitGlobalCols(s2.Cols);
        runtime.Run(SilkKernels.RmsNormGemvSubgroupInt4Rope, [(nuint)threads], [(nuint)SilkKernels.GemvGroupSize]);
    }

    /// <summary>
    /// Runs the #1889 subgroup broadcast/shuffle semantics probe (32 lanes, local size 32). The
    /// probe simulates the reverted #1886 pattern: lane 0 supplies a per-block Q5_0 header
    /// (<paramref name="dVal"/> / <paramref name="qhVal"/>) while other lanes start with poison
    /// values; outputs record what each lane observed after broadcast/shuffle.
    /// </summary>
    public static void SubgroupBroadcastShuffleProbe(SilkRuntime runtime, nint outFloat, nint outUint, float dVal, uint qhVal)
    {
        if (!runtime.SupportsSubgroups || !runtime.HasKernel(SilkKernels.SubgroupBroadcastShuffleProbe))
            throw new NotSupportedException("Subgroup broadcast/shuffle probe requires subgroup support.");

        runtime.SetBuffer(SilkKernels.SubgroupBroadcastShuffleProbe, 0, outFloat);
        runtime.SetBuffer(SilkKernels.SubgroupBroadcastShuffleProbe, 1, outUint);
        runtime.SetFloat32(SilkKernels.SubgroupBroadcastShuffleProbe, 2, dVal);
        runtime.SetUInt32(SilkKernels.SubgroupBroadcastShuffleProbe, 3, qhVal);
        runtime.Run(SilkKernels.SubgroupBroadcastShuffleProbe, [32], [32]);
    }
}


