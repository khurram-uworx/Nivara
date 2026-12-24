using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using System.Buffers;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// A single Llama-family transformer decoder block: pre-norm self-attention with a residual
/// add, followed by a pre-norm gated SiLU feed-forward network with a second residual add.
/// This mirrors the <c>LlamaDecoderLayer</c> used by SmolLM and the Llama family. Output
/// shape equals the input shape <c>[L, hiddenSize]</c>.
/// </summary>
class LlamaDecoderBlock<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    readonly int hiddenSize;
    readonly int intermediateSize;

    // Fused-path scratch (inference-only). Plain fields not registered with the module system,
    // so they stay invisible to StateDict/serialization. Lazily sized on first fused use.
    TModel[]? norm;
    TModel[]? q;
    TModel[]? k;
    TModel[]? v;
    TModel[]? attn;
    TModel[]? h;
    TModel[]? residual;
    TModel[]? gate;
    TModel[]? gateOut;
    TModel[]? up;

    /// <summary>Gets the pre-attention RMS norm.</summary>
    public RMSNorm<TModel> InputNorm { get; }
    /// <summary>Gets the attention module.</summary>
    public LlamaCausalAttention<TModel, TWeight> Attention { get; }
    /// <summary>Gets the post-attention RMS norm.</summary>
    public RMSNorm<TModel> PostNorm { get; }
    /// <summary>Gets the SiLU gated-projection linear.</summary>
    public Linear<TModel, TWeight> GateProj { get; }
    /// <summary>Gets the up-projection linear.</summary>
    public Linear<TModel, TWeight> UpProj { get; }
    /// <summary>Gets the down-projection linear.</summary>
    public Linear<TModel, TWeight> DownProj { get; }

    public Int8Block32Weight? GateProjInt8 { get; set; }
    public Int8Block32Weight? UpProjInt8 { get; set; }
    public Int8Block32Weight? DownProjInt8 { get; set; }
    public Int4Block32Weight? GateProjInt4 { get; set; }
    public Int4Block32Weight? UpProjInt4 { get; set; }
    public Int4Block32Weight? DownProjInt4 { get; set; }
    /// <summary>Gets or sets the LoRA adapter module for the feed-forward gate projection; null routes to the plain gate projection.</summary>
    public Module<TModel>? GateAdapter { get; set; }
    /// <summary>Gets or sets the LoRA adapter module for the feed-forward up projection; null routes to the plain up projection.</summary>
    public Module<TModel>? UpAdapter { get; set; }
    /// <summary>Gets or sets the LoRA adapter module for the feed-forward down projection; null routes to the plain down projection.</summary>
    public Module<TModel>? DownAdapter { get; set; }

    /// <summary>Gets the hidden (embedding) dimension.</summary>
    public int HiddenSize => hiddenSize;

    /// <summary>Gets whether the self-attention query/key/value projections carry a bias.</summary>
    public bool QkvBias => Attention.QkvBias;
    /// <summary>Gets whether any decoder-block projection has a LoRA adapter attached.</summary>
    public bool HasAdapter =>
        Attention.HasAdapter ||
        GateAdapter is not null ||
        UpAdapter is not null ||
        DownAdapter is not null;

    /// <summary>
    /// Creates a Llama decoder block.
    /// </summary>
    /// <param name="hiddenSize">Hidden (embedding) dimension</param>
    /// <param name="numHeads">Number of query attention heads</param>
    /// <param name="numKeyValueHeads">Number of key/value attention heads</param>
    /// <param name="intermediateSize">Feed-forward hidden size</param>
    /// <param name="rmsNormEps">RMS normalization stability term</param>
    /// <param name="maxPositionEmbeddings">Maximum position for RoPE tables</param>
    /// <param name="ropeTheta">RoPE inverse-frequency base</param>
    /// <param name="qkvBias">Whether the self-attention query/key/value projections carry a bias
    /// (Qwen2-style models; backlog #384).</param>
    public LlamaDecoderBlock(
        int hiddenSize,
        int numHeads,
        int numKeyValueHeads,
        int intermediateSize,
        float rmsNormEps = 1e-5f,
        int maxPositionEmbeddings = 2048,
        float ropeTheta = 10000f,
        bool qkvBias = false)
        : this(hiddenSize, numHeads, numKeyValueHeads, intermediateSize, rmsNormEps, maxPositionEmbeddings, ropeTheta, qkvBias, false)
    {
    }

    internal LlamaDecoderBlock(
        int hiddenSize,
        int numHeads,
        int numKeyValueHeads,
        int intermediateSize,
        float rmsNormEps,
        int maxPositionEmbeddings,
        float ropeTheta,
        bool qkvBias,
        bool skipWeightInitialization)
    {
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (intermediateSize <= 0) throw new ArgumentOutOfRangeException(nameof(intermediateSize));

        this.hiddenSize = hiddenSize;
        this.intermediateSize = intermediateSize;

        InputNorm = new RMSNorm<TModel>(hiddenSize, rmsNormEps);
        Attention = new LlamaCausalAttention<TModel, TWeight>(hiddenSize, numHeads, numKeyValueHeads, maxPositionEmbeddings, ropeTheta, qkvBias, skipWeightInitialization);
        PostNorm = new RMSNorm<TModel>(hiddenSize, rmsNormEps);
        if (skipWeightInitialization)
        {
            GateProj = Linear<TModel, TWeight>.Uninitialized(hiddenSize, intermediateSize, false);
            UpProj = Linear<TModel, TWeight>.Uninitialized(hiddenSize, intermediateSize, false);
            DownProj = Linear<TModel, TWeight>.Uninitialized(intermediateSize, hiddenSize, false);
        }
        else
        {
            GateProj = new Linear<TModel, TWeight>(hiddenSize, intermediateSize, bias: false);
            UpProj = new Linear<TModel, TWeight>(hiddenSize, intermediateSize, bias: false);
            DownProj = new Linear<TModel, TWeight>(intermediateSize, hiddenSize, bias: false);
        }

        RegisterModules(InputNorm, Attention, PostNorm, GateProj, UpProj, DownProj);
    }

    /// <summary>
    /// Runs one Llama decoder block over a <c>[L, hiddenSize]</c> input.
    /// </summary>
    /// <param name="input">The input tensor (rank 2)</param>
    /// <returns>The block output with shape <c>[L, hiddenSize]</c></returns>
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 2) throw new ArgumentException($"LlamaDecoderBlock expects 2D input [L, D], got {input.Rank}D");
        if (input.shape[1] != hiddenSize)
            throw new ArgumentException($"Expected input width {hiddenSize}, got {input.shape[1]}.");

        // Pre-norm self-attention with residual add.
        var attnOut = Attention.Forward(InputNorm.Forward(input));
        var h = ReverseGradOperations.Add(input, attnOut);

        // Pre-norm gated SiLU feed-forward with residual add.
        var ffnIn = PostNorm.Forward(h);
        var gateModule = GateAdapter ?? (Module<TModel>)GateProj;
        var upModule = UpAdapter ?? (Module<TModel>)UpProj;
        var downModule = DownAdapter ?? (Module<TModel>)DownProj;
        var gate = Activation.Silu(gateModule.Forward(ffnIn));
        var up = upModule.Forward(ffnIn);
        var gated = ReverseGradOperations.Multiply(gate, up);
        var mlpOut = downModule.Forward(gated);
        return ReverseGradOperations.Add(h, mlpOut);
    }

    /// <summary>
    /// Runs one Llama decoder block over a single new token during cached inference. Mirrors
    /// <see cref="Forward(ReverseGradTensor{TModel})"/> (same residual/FFN structure) but routes the
    /// attention through <see cref="LlamaCausalAttention{TModel, TWeight}.ForwardCached"/> so projections are
    /// only computed for the one position.
    /// </summary>
    /// <param name="input">The new-token hidden state <c>[1, hiddenSize]</c></param>
    /// <param name="positionOffset">Absolute position of the new token</param>
    /// <param name="kCache">Per-layer RoPE'd key cache (row-major per-KV-head)</param>
    /// <param name="vCache">Per-layer value cache (row-major per-KV-head)</param>
    /// <param name="cacheLen">Number of tokens already cached before this call</param>
    /// <returns>The block output <c>[1, hiddenSize]</c></returns>
    public ReverseGradTensor<TModel> ForwardCached(
        ReverseGradTensor<TModel> input,
        int positionOffset,
        TModel[] kCache,
        TModel[] vCache,
        int cacheLen)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));

        var attnOut = Attention.ForwardCached(InputNorm.Forward(input), positionOffset, kCache, vCache, cacheLen);
        var h = ReverseGradOperations.Add(input, attnOut);

        var ffnIn = PostNorm.Forward(h);
        var gateModule = GateAdapter ?? (Module<TModel>)GateProj;
        var upModule = UpAdapter ?? (Module<TModel>)UpProj;
        var downModule = DownAdapter ?? (Module<TModel>)DownProj;
        var gate = Activation.Silu(gateModule.Forward(ffnIn));
        var up = upModule.Forward(ffnIn);
        var gated = ReverseGradOperations.Multiply(gate, up);
        var mlpOut = downModule.Forward(gated);
        return ReverseGradOperations.Add(h, mlpOut);
    }

    /// <summary>
    /// Runs one Llama decoder block over a batched <c>[L, hiddenSize]</c> prompt during cached
    /// inference, routing attention through <see cref="LlamaCausalAttention{TModel, TWeight}.ForwardPrefill"/>
    /// so the per-KV-head key/value rows are captured into the caches in a single pass. Mirrors
    /// <see cref="Forward(ReverseGradTensor{TModel})"/> (same residual/FFN structure).
    /// </summary>
    /// <param name="input">The prompt hidden states <c>[L, hiddenSize]</c></param>
    /// <param name="positionOffset">Absolute position of the first prompt row</param>
    /// <param name="kCache">Per-layer RoPE'd key cache (row-major per-KV-head)</param>
    /// <param name="vCache">Per-layer value cache (row-major per-KV-head)</param>
    /// <returns>The block output with shape <c>[L, hiddenSize]</c></returns>
    public ReverseGradTensor<TModel> ForwardPrefill(
        ReverseGradTensor<TModel> input,
        int positionOffset,
        TModel[] kCache,
        TModel[] vCache)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));

        var attnOut = Attention.ForwardPrefill(InputNorm.Forward(input), positionOffset, kCache, vCache);
        var h = ReverseGradOperations.Add(input, attnOut);

        var ffnIn = PostNorm.Forward(h);
        var gateModule = GateAdapter ?? (Module<TModel>)GateProj;
        var upModule = UpAdapter ?? (Module<TModel>)UpProj;
        var downModule = DownAdapter ?? (Module<TModel>)DownProj;
        var gate = Activation.Silu(gateModule.Forward(ffnIn));
        var up = upModule.Forward(ffnIn);
        var gated = ReverseGradOperations.Multiply(gate, up);
        var mlpOut = downModule.Forward(gated);
        return ReverseGradOperations.Add(h, mlpOut);
    }

    /// <summary>
    /// Runs the fused single-token decoder block for cached inference with zero steady-state
    /// heap allocations (scratch arrays are reused across calls). Replicates
    /// <see cref="ForwardCached(ReverseGradTensor{TModel}, int, TModel[], TModel[], int)"/> using the shared
    /// span kernels directly — GEMV fast-path matmuls (<see cref="GradKernels.MixedMatMulTransposedB{TModel, TWeight}"/>,
    /// which widens narrow weights in-register instead of copying them),
    /// <see cref="AttentionKernels{TModel}.DecodeAttention"/>, the per-row RMS kernel, RoPE in place,
    /// and elementwise tensor primitives — so the values match the per-op chain bit-for-bit.
    /// The block output is written to <paramref name="output"/> (length ≥ <c>hiddenSize</c>) and
    /// the new RoPE'd pre-repeat key/value rows are appended to the caches at
    /// <paramref name="cacheLen"/>. Inference-only: throws inside a
    /// <see cref="GradientUtils.Grad()"/> scope.
    /// </summary>
    /// <param name="input">The new-token hidden state, <c>[hiddenSize]</c></param>
    /// <param name="output">The block output, length at least <c>hiddenSize</c></param>
    /// <param name="positionOffset">Absolute position of the new token</param>
    /// <param name="kCache">Per-layer RoPE'd key cache (row-major per-KV-head)</param>
    /// <param name="vCache">Per-layer value cache (row-major per-KV-head)</param>
    /// <param name="cacheLen">Number of tokens already cached before this call</param>
    public void ForwardCachedFused(
        ReadOnlySpan<TModel> input,
        Span<TModel> output,
        int positionOffset,
        TModel[] kCache,
        TModel[] vCache,
        int cacheLen)
    {
        if (input.Length != hiddenSize)
            throw new ArgumentException($"Expected a single-token input of length {hiddenSize}, got {input.Length}.");
        if (output.Length < hiddenSize)
            throw new ArgumentException($"Output span (length {output.Length}) must hold {hiddenSize} elements.");
        if (positionOffset < 0) throw new ArgumentOutOfRangeException(nameof(positionOffset));
        if (cacheLen < 0) throw new ArgumentOutOfRangeException(nameof(cacheLen));
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("ForwardCachedFused is inference-only; do not call it inside GradientUtils.Grad().");

        int headDim = Attention.HeadDim;
        int numHeads = Attention.NumHeads;
        int numKvHeads = Attention.NumKeyValueHeads;
        int qWidth = numHeads * headDim;
        int kvWidth = numKvHeads * headDim;
        int newLen = cacheLen + 1;
        int needed = newLen * kvWidth;
        if (kCache.Length < needed || vCache.Length < needed)
            throw new ArgumentException("Cache buffers must have capacity for the new token row.");
        TModel scale = TModel.CreateChecked(1.0 / Math.Sqrt(headDim));

        if (norm is null) EnsureFusedScratch(qWidth, kvWidth);
        var normBuf = norm!;
        var qBuf = q!;
        var kBuf = k!;
        var vBuf = v!;
        var attnBuf = attn!;
        var hBuf = h!;
        var gateBuf = gate!;
        var gateOutBuf = gateOut!;
        var upBuf = up!;

        // InputNorm (in-place kernel then gamma multiply, same math as RMSNorm.ForwardInference).
        input.CopyTo(normBuf);
        RMSNormKernel<TModel>.PerRowRMSNormForwardKernel(normBuf, normBuf, 1, hiddenSize, double.CreateChecked(InputNorm.Eps));
        var iGamma = ParamSpan(InputNorm.Weight);
        TensorPrimitives.Multiply(normBuf.AsSpan(0, hiddenSize), iGamma, normBuf.AsSpan(0, hiddenSize));

        // Q/K/V projections (B = W^TModel for a 1-row a is the GEMV fast path) plus bias.
        if (typeof(TModel) == typeof(float) && Attention.QProjInt8 is { } qW && Attention.QAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), qW, MemoryMarshal.Cast<TModel, float>(qBuf.AsSpan()), 1, hiddenSize, qWidth); else if (typeof(TModel) == typeof(float) && Attention.QProjInt4 is { } qW4 && Attention.QAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), qW4, MemoryMarshal.Cast<TModel, float>(qBuf.AsSpan()), 1, hiddenSize, qWidth); else GradKernels.MixedMatMulTransposedB(normBuf.AsSpan(0, hiddenSize), ParamSpan(Attention.QProj.Weight), qBuf, 1, hiddenSize, qWidth);
        if (typeof(TModel) == typeof(float) && Attention.KProjInt8 is { } kW && Attention.KAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), kW, MemoryMarshal.Cast<TModel, float>(kBuf.AsSpan()), 1, hiddenSize, kvWidth); else if (typeof(TModel) == typeof(float) && Attention.KProjInt4 is { } kW4 && Attention.KAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), kW4, MemoryMarshal.Cast<TModel, float>(kBuf.AsSpan()), 1, hiddenSize, kvWidth); else GradKernels.MixedMatMulTransposedB(normBuf.AsSpan(0, hiddenSize), ParamSpan(Attention.KProj.Weight), kBuf, 1, hiddenSize, kvWidth);
        if (typeof(TModel) == typeof(float) && Attention.VProjInt8 is { } vW && Attention.VAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), vW, MemoryMarshal.Cast<TModel, float>(vBuf.AsSpan()), 1, hiddenSize, kvWidth); else if (typeof(TModel) == typeof(float) && Attention.VProjInt4 is { } vW4 && Attention.VAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(normBuf.AsSpan(0, hiddenSize)), vW4, MemoryMarshal.Cast<TModel, float>(vBuf.AsSpan()), 1, hiddenSize, kvWidth); else GradKernels.MixedMatMulTransposedB(normBuf.AsSpan(0, hiddenSize), ParamSpan(Attention.VProj.Weight), vBuf, 1, hiddenSize, kvWidth);
        if (Attention.QProj.Bias is { } qBiasParam)
        {
            var qBias = ParamSpan(qBiasParam);
            var kBias = ParamSpan(Attention.KProj.Bias);
            var vBias = ParamSpan(Attention.VProj.Bias);
            TensorPrimitives.Add(qBuf.AsSpan(0, qWidth), qBias, qBuf.AsSpan(0, qWidth));
            TensorPrimitives.Add(kBuf.AsSpan(0, kvWidth), kBias, kBuf.AsSpan(0, kvWidth));
            TensorPrimitives.Add(vBuf.AsSpan(0, kvWidth), vBias, vBuf.AsSpan(0, kvWidth));
        }

        // RoPE in place (RotaryForward reads both halves before writing, so the same head block
        // as both source and destination is safe), then cache the pre-repeat K/V rows.
        Attention.Rotary.GetPositionTables(positionOffset, 1, out var cos, out var sin);
        int half = headDim / 2;
        for (int b = 0; b < numHeads; b++)
            GradKernels.RotaryForward(qBuf.AsSpan(b * headDim, headDim), cos, sin, qBuf.AsSpan(b * headDim, headDim));
        for (int b = 0; b < numKvHeads; b++)
            GradKernels.RotaryForward(kBuf.AsSpan(b * headDim, headDim), cos, sin, kBuf.AsSpan(b * headDim, headDim));
        kBuf.AsSpan(0, kvWidth).CopyTo(kCache.AsSpan(cacheLen * kvWidth, kvWidth));
        vBuf.AsSpan(0, kvWidth).CopyTo(vCache.AsSpan(cacheLen * kvWidth, kvWidth));

        // GQA decode attention over the full cached prefix (inclusive of the new row).
        AttentionKernels<TModel>.DecodeAttention(
            qBuf.AsSpan(0, qWidth), kCache.AsSpan(0, needed), vCache.AsSpan(0, needed),
            attnBuf.AsSpan(0, qWidth), newLen, numHeads, numKvHeads, headDim, scale);

        // Output projection into h, then the attention residual in place; the residual is also
        // preserved for the final output add because PostNorm below writes h in place.
        if (typeof(TModel) == typeof(float) && Attention.OProjInt8 is { } oW && Attention.OAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(attnBuf.AsSpan(0, qWidth)), oW, MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan()), 1, qWidth, hiddenSize); else if (typeof(TModel) == typeof(float) && Attention.OProjInt4 is { } oW4 && Attention.OAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(attnBuf.AsSpan(0, qWidth)), oW4, MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan()), 1, qWidth, hiddenSize); else GradKernels.MixedMatMulTransposedB(attnBuf.AsSpan(0, qWidth), ParamSpan(Attention.OProj.Weight), hBuf, 1, qWidth, hiddenSize);
        TensorPrimitives.Add(input, hBuf.AsSpan(0, hiddenSize), hBuf.AsSpan(0, hiddenSize));
        if (residual is not null) hBuf.AsSpan(0, hiddenSize).CopyTo(residual);

        // PostNorm (in place), then the gated SiLU feed-forward.
        RMSNormKernel<TModel>.PerRowRMSNormForwardKernel(hBuf, hBuf, 1, hiddenSize, double.CreateChecked(PostNorm.Eps));
        var pGamma = ParamSpan(PostNorm.Weight);
        TensorPrimitives.Multiply(hBuf.AsSpan(0, hiddenSize), pGamma, hBuf.AsSpan(0, hiddenSize));

        if (typeof(TModel) == typeof(float) && GateProjInt8 is { } gW && GateAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan(0, hiddenSize)), gW, MemoryMarshal.Cast<TModel, float>(gateBuf.AsSpan()), 1, hiddenSize, intermediateSize); else if (typeof(TModel) == typeof(float) && GateProjInt4 is { } gW4 && GateAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan(0, hiddenSize)), gW4, MemoryMarshal.Cast<TModel, float>(gateBuf.AsSpan()), 1, hiddenSize, intermediateSize); else GradKernels.MixedMatMulTransposedB(hBuf.AsSpan(0, hiddenSize), ParamSpan(GateProj.Weight), gateBuf, 1, hiddenSize, intermediateSize);
        GradKernels.Silu(gateBuf.AsSpan(0, intermediateSize), gateOutBuf.AsSpan(0, intermediateSize));
        if (typeof(TModel) == typeof(float) && UpProjInt8 is { } uW && UpAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan(0, hiddenSize)), uW, MemoryMarshal.Cast<TModel, float>(upBuf.AsSpan()), 1, hiddenSize, intermediateSize); else if (typeof(TModel) == typeof(float) && UpProjInt4 is { } uW4 && UpAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hBuf.AsSpan(0, hiddenSize)), uW4, MemoryMarshal.Cast<TModel, float>(upBuf.AsSpan()), 1, hiddenSize, intermediateSize); else GradKernels.MixedMatMulTransposedB(hBuf.AsSpan(0, hiddenSize), ParamSpan(UpProj.Weight), upBuf, 1, hiddenSize, intermediateSize);
        TensorPrimitives.Multiply(gateOutBuf.AsSpan(0, intermediateSize), upBuf.AsSpan(0, intermediateSize), upBuf.AsSpan(0, intermediateSize));

        // Down projection (into the spent attn buffer) + residual from the preserved buffer into
        // the caller's output.
        if (typeof(TModel) == typeof(float) && DownProjInt8 is { } dW && DownAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(upBuf.AsSpan(0, intermediateSize)), dW, MemoryMarshal.Cast<TModel, float>(attnBuf.AsSpan()), 1, intermediateSize, hiddenSize); else if (typeof(TModel) == typeof(float) && DownProjInt4 is { } dW4 && DownAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(upBuf.AsSpan(0, intermediateSize)), dW4, MemoryMarshal.Cast<TModel, float>(attnBuf.AsSpan()), 1, intermediateSize, hiddenSize); else GradKernels.MixedMatMulTransposedB(upBuf.AsSpan(0, intermediateSize), ParamSpan(DownProj.Weight), attnBuf, 1, intermediateSize, hiddenSize);
        TensorPrimitives.Add(residual!.AsSpan(0, hiddenSize), attnBuf.AsSpan(0, hiddenSize), output);
    }

    /// <summary>
    /// Runs the fused batched decoder block for cached-inference prefill, replicating
    /// <see cref="ForwardPrefill(ReverseGradTensor{TModel}, int, TModel[], TModel[])"/> with the same span
    /// kernels as <see cref="ForwardCachedFused"/> over <c>[qLen, hiddenSize]</c> rows. The
    /// per-layer workspace is ArrayPool-rented for the call (zero steady-state allocations past
    /// pool warm-up), so an L-token prefill builds no per-op tensors on the row chain. The
    /// block output is written to <paramref name="output"/> (length ≥ <c>qLen * hiddenSize</c>)
    /// and the RoPE'd pre-repeat key/value rows are captured into cache rows
    /// <c>[positionOffset, positionOffset + qLen)</c>. Inference-only: throws inside a
    /// <see cref="GradientUtils.Grad()"/> scope.
    /// </summary>
    /// <param name="input">The prompt hidden states, <c>[qLen * hiddenSize]</c></param>
    /// <param name="output">The block output, length at least <c>qLen * hiddenSize</c></param>
    /// <param name="positionOffset">Absolute position of the first prompt row</param>
    /// <param name="kCache">Per-layer RoPE'd key cache (row-major per-KV-head)</param>
    /// <param name="vCache">Per-layer value cache (row-major per-KV-head)</param>
    public void ForwardPrefillFused(
        ReadOnlySpan<TModel> input,
        Span<TModel> output,
        int positionOffset,
        TModel[] kCache,
        TModel[] vCache)
    {
        if (input.Length == 0 || input.Length % hiddenSize != 0)
            throw new ArgumentException($"Input length {input.Length} must be a positive multiple of the hidden size {hiddenSize}.");
        int qLen = input.Length / hiddenSize;
        if (output.Length < qLen * hiddenSize)
            throw new ArgumentException($"Output span (length {output.Length}) must hold {qLen * hiddenSize} elements.");
        if (positionOffset < 0) throw new ArgumentOutOfRangeException(nameof(positionOffset));
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("ForwardPrefillFused is inference-only; do not call it inside GradientUtils.Grad().");

        int headDim = Attention.HeadDim;
        int numHeads = Attention.NumHeads;
        int numKvHeads = Attention.NumKeyValueHeads;
        int qWidth = numHeads * headDim;
        int kvWidth = numKvHeads * headDim;
        int needed = (positionOffset + qLen) * kvWidth;
        if (kCache.Length < needed || vCache.Length < needed)
            throw new ArgumentException("Cache buffers must have capacity for the prefill rows.");
        TModel scale = TModel.CreateChecked(1.0 / Math.Sqrt(headDim));

        var normArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * hiddenSize, 1));
        var qArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * qWidth, 1));
        var kArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * kvWidth, 1));
        var vArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * kvWidth, 1));
        var attnArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * qWidth, 1));
        var hArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * hiddenSize, 1));
        var residualArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * hiddenSize, 1));
        var gateArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * intermediateSize, 1));
        var gateOutArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * intermediateSize, 1));
        var upArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * intermediateSize, 1));
        var mlpArr = ArrayPool<TModel>.Shared.Rent(Math.Max(qLen * hiddenSize, 1));
        try
        {
            // InputNorm over the whole chunk.
            input.CopyTo(normArr);
            RMSNormKernel<TModel>.PerRowRMSNormForwardKernel(normArr, normArr, qLen, hiddenSize, double.CreateChecked(InputNorm.Eps));
            var iGamma = ParamSpan(InputNorm.Weight);
            for (int r = 0; r < qLen; r++)
                TensorPrimitives.Multiply(normArr.AsSpan(r * hiddenSize, hiddenSize), iGamma, normArr.AsSpan(r * hiddenSize, hiddenSize));

            // Q/K/V projections + per-row bias broadcast.
            var rowSpan = normArr.AsSpan(0, qLen * hiddenSize);
            if (typeof(TModel) == typeof(float) && Attention.QProjInt8 is { } qW && Attention.QAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), qW, MemoryMarshal.Cast<TModel, float>(qArr.AsSpan()), qLen, hiddenSize, qWidth); else if (typeof(TModel) == typeof(float) && Attention.QProjInt4 is { } qW4 && Attention.QAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), qW4, MemoryMarshal.Cast<TModel, float>(qArr.AsSpan()), qLen, hiddenSize, qWidth); else GradKernels.MixedMatMulTransposedB(rowSpan, ParamSpan(Attention.QProj.Weight), qArr, qLen, hiddenSize, qWidth);
            if (typeof(TModel) == typeof(float) && Attention.KProjInt8 is { } kW && Attention.KAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), kW, MemoryMarshal.Cast<TModel, float>(kArr.AsSpan()), qLen, hiddenSize, kvWidth); else if (typeof(TModel) == typeof(float) && Attention.KProjInt4 is { } kW4 && Attention.KAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), kW4, MemoryMarshal.Cast<TModel, float>(kArr.AsSpan()), qLen, hiddenSize, kvWidth); else GradKernels.MixedMatMulTransposedB(rowSpan, ParamSpan(Attention.KProj.Weight), kArr, qLen, hiddenSize, kvWidth);
            if (typeof(TModel) == typeof(float) && Attention.VProjInt8 is { } vW && Attention.VAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), vW, MemoryMarshal.Cast<TModel, float>(vArr.AsSpan()), qLen, hiddenSize, kvWidth); else if (typeof(TModel) == typeof(float) && Attention.VProjInt4 is { } vW4 && Attention.VAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(rowSpan), vW4, MemoryMarshal.Cast<TModel, float>(vArr.AsSpan()), qLen, hiddenSize, kvWidth); else GradKernels.MixedMatMulTransposedB(rowSpan, ParamSpan(Attention.VProj.Weight), vArr, qLen, hiddenSize, kvWidth);
            if (Attention.QProj.Bias is { } qBiasParam)
            {
                var qBias = ParamSpan(qBiasParam);
                var kBias = ParamSpan(Attention.KProj.Bias);
                var vBias = ParamSpan(Attention.VProj.Bias);
                for (int r = 0; r < qLen; r++)
                {
                    TensorPrimitives.Add(qArr.AsSpan(r * qWidth, qWidth), qBias, qArr.AsSpan(r * qWidth, qWidth));
                    TensorPrimitives.Add(kArr.AsSpan(r * kvWidth, kvWidth), kBias, kArr.AsSpan(r * kvWidth, kvWidth));
                    TensorPrimitives.Add(vArr.AsSpan(r * kvWidth, kvWidth), vBias, vArr.AsSpan(r * kvWidth, kvWidth));
                }
            }

            // RoPE at absolute positions [positionOffset, positionOffset + qLen), then cache.
            Attention.Rotary.GetPositionTables(positionOffset, qLen, out var cos, out var sin);
            int half = headDim / 2;
            for (int r = 0; r < qLen; r++)
            {
                var rowC = cos.Slice(r * half, half);
                var rowS = sin.Slice(r * half, half);
                for (int b = 0; b < numHeads; b++)
                    GradKernels.RotaryForward(qArr.AsSpan(r * qWidth + b * headDim, headDim), rowC, rowS, qArr.AsSpan(r * qWidth + b * headDim, headDim));
                for (int b = 0; b < numKvHeads; b++)
                    GradKernels.RotaryForward(kArr.AsSpan(r * kvWidth + b * headDim, headDim), rowC, rowS, kArr.AsSpan(r * kvWidth + b * headDim, headDim));
            }
            int rowBytes = qLen * kvWidth;
            kArr.AsSpan(0, rowBytes).CopyTo(kCache.AsSpan(positionOffset * kvWidth, rowBytes));
            vArr.AsSpan(0, rowBytes).CopyTo(vCache.AsSpan(positionOffset * kvWidth, rowBytes));

            // Batched GQA attention over this chunk, then OProj + residual in place.
            AttentionKernels<TModel>.BatchedAttention(
                qArr.AsSpan(0, qLen * qWidth),
                kCache.AsSpan(positionOffset * kvWidth, rowBytes),
                vCache.AsSpan(positionOffset * kvWidth, rowBytes),
                attnArr.AsSpan(0, qLen * qWidth), qLen, numHeads, numKvHeads, headDim, scale);
            if (typeof(TModel) == typeof(float) && Attention.OProjInt8 is { } oW && Attention.OAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(attnArr.AsSpan(0, qLen * qWidth)), oW, MemoryMarshal.Cast<TModel, float>(hArr.AsSpan()), qLen, qWidth, hiddenSize); else if (typeof(TModel) == typeof(float) && Attention.OProjInt4 is { } oW4 && Attention.OAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(attnArr.AsSpan(0, qLen * qWidth)), oW4, MemoryMarshal.Cast<TModel, float>(hArr.AsSpan()), qLen, qWidth, hiddenSize); else GradKernels.MixedMatMulTransposedB(attnArr.AsSpan(0, qLen * qWidth), ParamSpan(Attention.OProj.Weight), hArr, qLen, qWidth, hiddenSize);
            TensorPrimitives.Add(input, hArr.AsSpan(0, qLen * hiddenSize), hArr.AsSpan(0, qLen * hiddenSize));
            // Preserve the residual for the final output add (PostNorm below writes hArr in place).
            hArr.AsSpan(0, qLen * hiddenSize).CopyTo(residualArr);

            // PostNorm, then the gated SiLU feed-forward.
            RMSNormKernel<TModel>.PerRowRMSNormForwardKernel(hArr, hArr, qLen, hiddenSize, double.CreateChecked(PostNorm.Eps));
            var pGamma = ParamSpan(PostNorm.Weight);
            for (int r = 0; r < qLen; r++)
                TensorPrimitives.Multiply(hArr.AsSpan(r * hiddenSize, hiddenSize), pGamma, hArr.AsSpan(r * hiddenSize, hiddenSize));

            var hSpan = hArr.AsSpan(0, qLen * hiddenSize);
            if (typeof(TModel) == typeof(float) && GateProjInt8 is { } gW && GateAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hSpan), gW, MemoryMarshal.Cast<TModel, float>(gateArr.AsSpan()), qLen, hiddenSize, intermediateSize); else if (typeof(TModel) == typeof(float) && GateProjInt4 is { } gW4 && GateAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hSpan), gW4, MemoryMarshal.Cast<TModel, float>(gateArr.AsSpan()), qLen, hiddenSize, intermediateSize); else GradKernels.MixedMatMulTransposedB(hSpan, ParamSpan(GateProj.Weight), gateArr, qLen, hiddenSize, intermediateSize);
            GradKernels.Silu(gateArr.AsSpan(0, qLen * intermediateSize), gateOutArr.AsSpan(0, qLen * intermediateSize));
            if (typeof(TModel) == typeof(float) && UpProjInt8 is { } uW && UpAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hSpan), uW, MemoryMarshal.Cast<TModel, float>(upArr.AsSpan()), qLen, hiddenSize, intermediateSize); else if (typeof(TModel) == typeof(float) && UpProjInt4 is { } uW4 && UpAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(hSpan), uW4, MemoryMarshal.Cast<TModel, float>(upArr.AsSpan()), qLen, hiddenSize, intermediateSize); else GradKernels.MixedMatMulTransposedB(hSpan, ParamSpan(UpProj.Weight), upArr, qLen, hiddenSize, intermediateSize);
            TensorPrimitives.Multiply(gateOutArr.AsSpan(0, qLen * intermediateSize), upArr.AsSpan(0, qLen * intermediateSize), upArr.AsSpan(0, qLen * intermediateSize));

            // Down projection into the spent attn buffer + residual from the preserved buffer into
            // the caller's output.
            if (typeof(TModel) == typeof(float) && DownProjInt8 is { } dW && DownAdapter is null && !GradientUtils.IsGradEnabled) Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(upArr.AsSpan(0, qLen * intermediateSize)), dW, MemoryMarshal.Cast<TModel, float>(mlpArr.AsSpan()), qLen, intermediateSize, hiddenSize); else if (typeof(TModel) == typeof(float) && DownProjInt4 is { } dW4 && DownAdapter is null && !GradientUtils.IsGradEnabled) Int4Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(upArr.AsSpan(0, qLen * intermediateSize)), dW4, MemoryMarshal.Cast<TModel, float>(mlpArr.AsSpan()), qLen, intermediateSize, hiddenSize); else GradKernels.MixedMatMulTransposedB(upArr.AsSpan(0, qLen * intermediateSize), ParamSpan(DownProj.Weight), mlpArr, qLen, intermediateSize, hiddenSize);
            TensorPrimitives.Add(residualArr.AsSpan(0, qLen * hiddenSize), mlpArr.AsSpan(0, qLen * hiddenSize), output);
        }
        finally
        {
            ArrayPool<TModel>.Shared.Return(normArr);
            ArrayPool<TModel>.Shared.Return(qArr);
            ArrayPool<TModel>.Shared.Return(kArr);
            ArrayPool<TModel>.Shared.Return(vArr);
            ArrayPool<TModel>.Shared.Return(attnArr);
            ArrayPool<TModel>.Shared.Return(hArr);
            ArrayPool<TModel>.Shared.Return(residualArr);
            ArrayPool<TModel>.Shared.Return(gateArr);
            ArrayPool<TModel>.Shared.Return(gateOutArr);
            ArrayPool<TModel>.Shared.Return(upArr);
            ArrayPool<TModel>.Shared.Return(mlpArr);
        }
    }

    void EnsureFusedScratch(int qWidth, int kvWidth)
    {
        norm = new TModel[hiddenSize];
        q = new TModel[qWidth];
        k = new TModel[kvWidth];
        v = new TModel[kvWidth];
        attn = new TModel[qWidth];
        h = new TModel[hiddenSize];
        residual = new TModel[hiddenSize];
        gate = new TModel[intermediateSize];
        gateOut = new TModel[intermediateSize];
        up = new TModel[intermediateSize];
    }

    static ReadOnlySpan<TValue> ParamSpan<TValue>(Parameter<TValue>? parameter) where TValue : struct, IFloatingPointIeee754<TValue>
    {
        if (parameter is null) throw new InvalidOperationException("Expected a non-null parameter.");
        if (!parameter.Tensor.Data.TryGetSpan(out var span))
            throw new InvalidOperationException("Parameter data must be null-free.");
        return span;
    }
}
