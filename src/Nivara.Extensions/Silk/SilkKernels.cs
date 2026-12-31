namespace Nivara.Silk;

/// <summary>
/// The OpenCL C kernels the BERT-family encoder needs, authored once and shared by the Silk
/// runners and the performance gate that compares them to ILGPU. The host side lives
/// in <see cref="SilkRuntime"/>; this type is pure data and arithmetic-free geometry so it can
/// be unit-checked without a device.
///
/// <para>
/// Each kernel is a port of the ILGPU kernel of the same shape
/// (<c>GemmKernels</c>, <c>AttentionKernels</c>, <c>ElementwiseKernels</c>)
/// with the operation order preserved: same K-reduction order (strictly ascending), same tile
/// geometry, same fused epilogues, so the gate can compare the two backends elementwise.
/// </para>
///
/// <para>
/// <b>Bit-identity.</b> The Row4 GEMM family shares one accumulation body — the
/// <c>GEMM_ROW4_ACCUMULATE</c> macro — so their f32 accumulation text cannot diverge.
/// <c>gemm_row4</c> stores that accumulator and adds no bias; the epilogues add theirs
/// after the macro. A zero bias passed to an epilogue would be <c>acc + 0.0f</c>, which
/// is not the plain store. Its inner
/// product is a plain <c>acc += a * b</c>, and <c>#pragma OPENCL FP_CONTRACT OFF</c> (uppercase;
/// the lowercase spelling the spec also admits is not honoured here) keeps it from being fused,
/// because that is what ILGPU produces: the gate replays each dot product on the host as
/// <c>mul+add</c>, <c>fma</c> and <c>f64</c> in the same ascending-K order, and ILGPU matches
/// <c>mul+add</c> on 100% of elements and <c>fma</c> on ~19%. The OpenCL driver contracts by
/// default, so without the pragma this side computes the fma model and diverges from ILGPU on
/// ~81% of outputs at rounding scale — systematically wrong, and invisible to any tolerance.
/// The pragma also makes the softmax and layer-norm reductions bit-identical. Transcendentals
/// (<c>exp</c> in the softmax and the GELU erf) are not assumed identical to ILGPU's
/// <c>XMath.Exp</c>; those kernels gate on the model's numeric bound instead.
/// </para>
/// </summary>
internal static class SilkKernels
{
    /// <summary>Output tile edge (one thread covers one row of a 16×64 tile).</summary>
    public const int GemmTileSize = 16;

    /// <summary>Output columns per thread in the register-blocked GEMM.</summary>
    public const int GemmBlockCols = 4;

    /// <summary>Output columns per group (<c>TileSize * BlockCols</c>).</summary>
    public const int GemmTileCols = GemmTileSize * GemmBlockCols;

    /// <summary>Column extent of the shared GEMM tile (A in [0, GemmTileSize), B in
    /// [GemmTileSize, GemmRowStride)). The tile is <c>GemmTileSize * GemmRowStride</c> floats; the
    /// kernel indexes it <c>i + j * GemmTileSize</c>.</summary>
    public const int GemmRowStride = GemmTileSize + GemmTileCols;

    /// <summary>Group size for the flat elementwise / row-reduce launches.</summary>
    public const int LinearGroupSize = 256;

    /// <summary>Group size for the fused attention launch (one work item per (b, h, q)).</summary>
    public const int AttentionGroupSize = 64;

    /// <summary>Group size for the fused decode GEMV (one work item per <see cref="GemvBlockCols"/>
    /// consecutive output columns, one row).</summary>
    public const int GemvGroupSize = 32;

    /// <summary>Output columns per thread in the fused decode GEMV. The same value the tile kernels
    /// use (<see cref="GemmBlockCols"/>, the single <c>#define BLOCK</c> in the source); declared
    /// separately because the two geometries are independent even though they share the macro.</summary>
    public const int GemvBlockCols = 4;

    /// <summary>Output columns covered by one decode work-group
    /// (<c>GemvGroupSize * GemvBlockCols</c>). Every modelled width — 896, 128, 4864, 151936 —
    /// is a whole number of these, so the decode shape launches no idle lane there; SmolLM's 576
    /// and 192 are not, and that tail is what the kernel's <c>col &gt;= bCols</c> guard is for.</summary>
    public const int GemvGroupCols = GemvGroupSize * GemvBlockCols;

    /// <summary>Compile-time bound on the attention kernel's per-thread accumulator tile.</summary>
    public const int MaxHeadDim = 128;

    /// <summary>Compile-time element budget for the fused decode O-proj context tile (<c>numHeads * headDim</c>).
    /// Kept independent of <see cref="MaxHeadDim"/> so raising the per-lane headDim cap does not inflate the
    /// per-head ctx allocation past 64 KB local-memory budgets (see ADR-014).</summary>
    public const int MaxFusedCtxElements = 4096;

    /// <summary>Compile-time upper bound for fused LoRA GEMV local loraTmp array (#1546).</summary>
    public const int MaxLoraRank = 64;

    /// <summary>Band sentinel meaning "attend to every non-suppressed key" (global attention).</summary>
    public const int GlobalAttentionBand = -1;

    public const int SlidingAttentionBandMax = 128;

    public const int SlidingAttentionCacheSize = 2 * SlidingAttentionBandMax + 1;

    public const string EmbedSum = "embed_sum";
    public const string GatherRows = "gather_rows";
    public const string GatherRowsBf16 = "gather_rows_bf16";
    public const string GatherRowsF16 = "gather_rows_f16";
    public const string GatherRowsScale = "gather_rows_scale";
    public const string EmbeddingGatherPool = "embedding_gather_pool";
    public const string EmbeddingGatherInput = "embedding_gather_input";
    public const string EmbeddingGatherTokens = "embedding_gather_tokens";
    public const string EmbeddingBackwardPool = "embedding_backward_pool";
    public const string EmbeddingBackwardInput = "embedding_backward_input";
    public const string EmbeddingBackwardTokens = "embedding_backward_tokens";
    public const string LayerNormResidual = "layer_norm_residual";
    public const string LayerNorm = "layer_norm";
    public const string Add = "add";
    public const string AddBias = "add_bias";
    // Activation-level BF16 (issue #1102): elementwise kernels over BF16 storage.
    public const string LayerNormBf16Act = "layer_norm_bf16_act";
    public const string AddBf16Act = "add_bf16_act";
    public const string AddBiasBf16Act = "add_bias_bf16_act";
    public const string GatherRowsBf16Act = "gather_rows_bf16_act";
    public const string AttentionBf16Act = "batched_attention_bf16_act";
    public const string SplitColumns = "split_columns";
    public const string Rotary = "rotary";
    public const string RotaryBackward = "rotary_backward";
    public const string RotaryQk = "rotary_qk";
    public const string RotaryQkBias = "rotary_qk_bias";
    public const string GeGlu = "geglu";
    public const string Gemm = "gemm_row4"; public const string GemmBf16 = "gemm_row4_bf16"; public const string GemmF16 = "gemm_row4_f16";
    public const string GemmBias = "gemm_row4_bias";
    public const string GemmBiasInt8 = "gemm_row4_bias_int8";
    public const string GemmBiasInt4 = "gemm_row4_bias_int4";
    public const string GemmRelu = "gemm_row4_relu";
    public const string GemmReluInt8 = "gemm_row4_relu_int8";
    public const string GemmReluInt4 = "gemm_row4_relu_int4";
    public const string GemmGelu = "gemm_row4_gelu";
    public const string GemmQkv = "gemm_row4_qkv";
    public const string GemmBiasBf16 = "gemm_row4_bias_bf16";
    public const string GemmBiasF16 = "gemm_row4_bias_f16";
    public const string GemmBiasRope = "gemm_row4_bias_rope";
    public const string GemmBiasRopeBf16 = "gemm_row4_bias_rope_bf16";
    public const string GemmBiasRopeF16 = "gemm_row4_bias_rope_f16";
    public const string GemmReluBf16 = "gemm_row4_relu_bf16";
    public const string GemmReluF16 = "gemm_row4_relu_f16";
    public const string GemmGeluBf16 = "gemm_row4_gelu_bf16";
    public const string GemmGeluF16 = "gemm_row4_gelu_f16";
    public const string GemmSwiGlu = "gemm_row4_swiglu";
    public const string GemmSwiGluBf16 = "gemm_row4_swiglu_bf16";
    public const string GemmSwiGluBackward = "gemm_row4_swiglu_backward";
    public const string GemmSwiGluBackwardBf16 = "gemm_row4_swiglu_backward_bf16";
    public const string GemmQkvBf16 = "gemm_row4_qkv_bf16";
    public const string GemmQkvF16 = "gemm_row4_qkv_f16";
    // Activation-level BF16 (issue #1102): A and C are BF16 storage, B (weights) BF16.
    public const string GemmBiasBf16Act = "gemm_row4_bias_bf16_act";
    public const string GemmBiasRopeBf16Act = "gemm_row4_bias_rope_bf16_act";
    public const string GemmGeluBf16Act = "gemm_row4_gelu_bf16_act";
    public const string GemmReluBf16Act = "gemm_row4_relu_bf16_act";
    public const string GemmQkvBf16Act = "gemm_row4_qkv_bf16_act";

    // Measured candidate geometries (issue #784) — not routed by any runner yet.
    public const string GemmReg2x4 = "gemm_reg2x4";
    public const string GemmReg4x4 = "gemm_reg4x4";
    public const string Attention = "batched_attention";
    public const string AttentionSliding = "batched_attention_sliding";

    // SmolLM (Llama-family causal LM) kernels.
    public const string RmsNorm = "rms_norm";
    public const string RmsNormResidual = "rms_norm_residual";
    public const string RmsNormLmHead = "rms_norm_lm_head";
    public const string RmsNormLmHeadBf16 = "rms_norm_lm_head_bf16";
    public const string RmsNormLmHeadF16 = "rms_norm_lm_head_f16";
    public const string RmsNormGemv = "rms_norm_gemv";
    public const string RmsNormGemvBf16 = "rms_norm_gemv_bf16";
    // Fused decode QKV dispatch (#1461): RMSNorm + Q/K/V GEMV + RoPE on Q/K in one dispatch.
    public const string RmsNormGemvRope = "rms_norm_gemv_rope";
    public const string RmsNormGemvBf16Rope = "rms_norm_gemv_bf16_rope";
    // Fused decode MLP dispatch 1 (Option B, #1470): RMSNorm + gate+up + SwiGLU -> intermediate.
    public const string RmsNormGemvSwiGlu = "rms_norm_gemv_swiglu";
    public const string RmsNormGemvSwiGluBf16 = "rms_norm_gemv_swiglu_bf16";
    public const string Silu = "silu";
    public const string SwiGlu = "swiglu";
    public const string SwiGluBackward = "swiglu_backward";
    public const string CausalGqaAttention = "causal_gqa_attention";
    public const string BatchedGqaAttention = "batched_gqa_attention";
    public const string DecodeGqaAttention = "decode_gqa_attention";
    // Flash-decoding (kv-split + reduction) for long-context decode attention (#1497).
    public const string DecodeGqaAttentionSplitKvPartial = "decode_gqa_attention_splitkv_partial";
    public const string DecodeGqaAttentionSplitKvReduce = "decode_gqa_attention_splitkv_reduce";

    // Fused multi-op helpers (#657).
    public const string GemmAdd = "gemm_row4_add";
    public const string GemmAddInt8 = "gemm_row4_add_int8";
    public const string GemmAddInt4 = "gemm_row4_add_int4";
    public const string GemmAddBf16 = "gemm_row4_add_bf16";
    public const string GemmAddF16 = "gemm_row4_add_f16";
    public const string GemmScaledAdd = "gemm_row4_scaled_add";

    // Flat single-row GEMV + residual for cached decode O-projection (#672, Stage A1).
    public const string GemmGemvAdd = "gemm_gemv_add";
    public const string GemmGemvScaledAdd = "gemm_gemv_scaled_add";
    public const string GemmGemvAddBf16 = "gemm_gemv_add_bf16";
    // True single-kernel base+LoRA GEMV fusion (#1546): base dot + loraA tmp (local) + scaled loraB accumulate in one launch.
    public const string GemmGemvLora = "gemm_gemv_lora";
    public const string GemmGemvAddLora = "gemm_gemv_add_lora";
    public const string GemmGemvLoraBf16 = "gemm_gemv_lora_bf16";
    public const string GemmGemvAddLoraBf16 = "gemm_gemv_add_lora_bf16";
    public const string GemmGemvLoraInt8 = "gemm_gemv_lora_int8";
    public const string GemmGemvAddLoraInt8 = "gemm_gemv_add_lora_int8";
    public const string GemmGemvLoraInt4 = "gemm_gemv_lora_int4";
    public const string GemmGemvAddLoraInt4 = "gemm_gemv_add_lora_int4";
    // INT8 block-32 quantized decode kernels (issue #1469): in-kernel dequant, F32 accumulators.
    public const string RmsNormGemvInt8 = "rms_norm_gemv_int8";
    public const string RmsNormGemvInt8Rope = "rms_norm_gemv_int8_rope";
    public const string RmsNormGemvInt4 = "rms_norm_gemv_int4";
    public const string RmsNormGemvInt4Rope = "rms_norm_gemv_int4_rope";
    public const string RmsNormGemvSwiGluInt8 = "rms_norm_gemv_swiglu_int8";
    public const string RmsNormGemvSwiGluInt4 = "rms_norm_gemv_swiglu_int4";
    public const string GemmGemvAddInt8 = "gemm_gemv_add_int8";
    public const string GemmGemvAddInt4 = "gemm_gemv_add_int4";
    public const string GemmGemvInt8 = "gemm_gemv_int8";
    public const string GemmInt8 = "gemm_int8";
    public const string RmsNormLmHeadInt8 = "rms_norm_lm_head_int8";
    public const string GemmGemvInt4 = "gemm_gemv_int4";
    public const string GemmInt4 = "gemm_int4";
    public const string RmsNormLmHeadInt4 = "rms_norm_lm_head_int4";

    // GGUF native quantized decode kernels (issue #1816)
    public const string RmsNormGemvQ8_0 = "rms_norm_gemv_q8_0";
    public const string GemmGemvQ8_0 = "gemm_gemv_q8_0";
    public const string GemmGemvAddQ8_0 = "gemm_gemv_add_q8_0";
    public const string RmsNormGemvSwiGluQ8_0 = "rms_norm_gemv_swiglu_q8_0";
    public const string RmsNormLmHeadQ8_0 = "rms_norm_lm_head_q8_0";
    public const string GemmQ8_0 = "gemm_q8_0";
    public const string GemmQ4_0 = "gemm_q4_0";

    public const string RmsNormGemvQ5_0 = "rms_norm_gemv_q5_0";
    public const string GemmGemvQ5_0 = "gemm_gemv_q5_0";
    public const string GemmGemvAddQ5_0 = "gemm_gemv_add_q5_0";
    public const string RmsNormGemvSwiGluQ5_0 = "rms_norm_gemv_swiglu_q5_0";
    public const string RmsNormLmHeadQ5_0 = "rms_norm_lm_head_q5_0";
    public const string GemmQ5_0 = "gemm_q5_0";

    public const string RmsNormGemvQ4K = "rms_norm_gemv_q4_k";
    public const string GemmGemvQ4K = "gemm_gemv_q4_k";
    public const string GemmGemvAddQ4K = "gemm_gemv_add_q4_k";
    public const string RmsNormGemvSwiGluQ4K = "rms_norm_gemv_swiglu_q4_k";
    public const string RmsNormLmHeadQ4K = "rms_norm_lm_head_q4_k";
    public const string GemmQ4K = "gemm_q4_k";

    public const string RmsNormGemvQ6K = "rms_norm_gemv_q6_k";
    public const string GemmGemvQ6K = "gemm_gemv_q6_k";
    public const string GemmGemvAddQ6K = "gemm_gemv_add_q6_k";
    public const string RmsNormGemvSwiGluQ6K = "rms_norm_gemv_swiglu_q6_k";
    public const string RmsNormLmHeadQ6K = "rms_norm_lm_head_q6_k";
    public const string GemmQ6K = "gemm_q6_k";

    // GGUF fused QKV + RoPE decode GEMV kernels (issue #1825)
    public const string RmsNormGemvQ8_0Rope = "rms_norm_gemv_q8_0_rope";
    public const string RmsNormGemvQ5_0Rope = "rms_norm_gemv_q5_0_rope";
    public const string RmsNormGemvQ4KRope = "rms_norm_gemv_q4_k_rope";
    public const string RmsNormGemvQ6KRope = "rms_norm_gemv_q6_k_rope";

    // True single-work-group fused decode attention + O-projection (#691). Only usable
    // when the device exposes at least numHeads * AttentionGroupSize work-items per group.
    public const string DecodeGqaAttentionOprojFused = "decode_gqa_attention_oproj_fused";
    // Fused single-token MLP block for cached decode (#672, Stage B): norm + gate/up + SwiGLU + down + residual.
    public const string MlpBlock = "mlp_block";
    public const string MlpBlockBf16 = "mlp_block_bf16";

    // Device-side reduction for causal-LM greedy decode (#663).
    public const string ArgMax = "argmax";
    public const string KnnKthSquaredEuclideanFromGram = "knn_kth_sqeuclid_from_gram";
    public const string KnnKthCosineDistanceFromGram = "knn_kth_cosine_from_gram";

    // Analytics (incident) kernels.
    public const string GroupedHashReducePartial = "grouped_hash_reduce_partial";
    public const string GroupedMultiStatReducePartial = "grouped_multistat_reduce_partial";

    // Analytics (incident) kernels, phase B.
    public const string RollingMean = "rolling_mean";

    // Analytics (incident) kernels, phase C.
    public const string RollingMax = "rolling_max";
    public const string RollingMin = "rolling_min";

    // Vision (conv) kernels.
    public const string Conv2d = "conv2d";
    public const string Conv2dInt8 = "conv2d_int8";
    public const string Conv2dInt4 = "conv2d_int4";
    public const string Conv2dBf16 = "conv2d_bf16";
    public const string Conv2dF16 = "conv2d_f16";
    public const string BatchNormEval = "batchnorm_eval";
    public const string Relu = "relu";
    public const string Relu6 = "relu6";
    public const string MaxPool2d = "maxpool2d";
    public const string AdaptiveAvgPool2d = "adaptive_avgpool2d";

    // Text-classifier backward kernels (#900): transposed-operand GEMMs, elementwise backward,
    // reductions, and the fused Adam step.
    public const string GemmNt = "gemm_row4_nt";
    public const string GemmNtBf16 = "gemm_row4_nt_bf16";
    public const string GemmNtInt8 = "gemm_row4_nt_int8";
    public const string GemmNtInt4 = "gemm_row4_nt_int4";
    public const string GemmNtResidual = "gemm_row4_nt_residual";
    public const string GemmNtResidualBf16 = "gemm_row4_nt_residual_bf16";
    public const string GemmNtResidualInt8 = "gemm_row4_nt_residual_int8";
    public const string GemmNtResidualInt4 = "gemm_row4_nt_residual_int4";
    public const string GemmTn = "gemm_row4_tn";
    public const string GemmTnBf16 = "gemm_row4_tn_bf16";
    public const string ReluBackward = "relu_backward";
    public const string GeluBackward = "gelu_backward";
    public const string GeluBackwardBf16Act = "gelu_backward_bf16_act";
    public const string LayerNormBackward = "layer_norm_backward";
    public const string LayerNormBackwardBf16Act = "layer_norm_backward_bf16_act";
    public const string RmsNormBackward = "rms_norm_backward";
    public const string RmsNormBackwardResidual = "rms_norm_backward_residual";
    public const string ColSum = "col_sum";
    public const string ColSumBf16Act = "col_sum_bf16_act";
    public const string Fill = "fill";
    public const string Conv2dBackwardWeight = "conv2d_backward_weight";
    public const string Conv2dBackwardInput = "conv2d_backward_input";
    public const string Conv2dBackwardInputInt8 = "conv2d_backward_input_int8";
    public const string Conv2dBackwardInputInt4 = "conv2d_backward_input_int4";
    public const string Conv2dBackwardWeightBf16 = "conv2d_backward_weight_bf16";
    public const string Conv2dBackwardWeightF16 = "conv2d_backward_weight_f16";
    public const string Conv2dBackwardInputBf16 = "conv2d_backward_input_bf16";
    public const string Conv2dBackwardInputF16 = "conv2d_backward_input_f16";
    public const string Conv2dBackwardBias = "conv2d_backward_bias";
    public const string AdamUpdate = "adam_update";
    public const string AdamUpdateBf16 = "adam_update_bf16";
    public const string AdamUpdateF16 = "adam_update_f16";
    public const string SgdUpdate = "sgd_update";
    public const string SgdUpdateBf16 = "sgd_update_bf16";
    public const string SgdUpdateF16 = "sgd_update_f16";
    public const string RowSum = "row_sum";
    public const string RowSumBf16 = "row_sum_bf16";
    public const string RowSumF16 = "row_sum_f16";
    public const string RowSubAvg = "row_sub_avg";
    public const string RowSubAvgBf16 = "row_sub_avg_bf16";
    public const string RowSubAvgF16 = "row_sub_avg_f16";
    public const string ReluBackwardBf16 = "relu_backward_bf16";
    public const string ReluBackwardF16 = "relu_backward_f16";
    public const string EmbedSumBf16 = "embed_sum_bf16";
    public const string EmbedSumF16 = "embed_sum_f16";
    public const string EmbedGatherTokensBf16 = "embed_gather_tokens_bf16";
    public const string EmbedGatherTokensF16 = "embed_gather_tokens_f16";
    public const string EmbedGatherInputBf16 = "embed_gather_input_bf16";
    public const string EmbedGatherInputF16 = "embed_gather_input_f16";
    public const string EmbScatterAdd = "emb_scatter_add";
    public const string EmbScatterAddBf16 = "emb_scatter_add_bf16";
    public const string EmbScatterAddF16 = "emb_scatter_add_f16";
    public const string EmbZero = "emb_zero";
    public const string GemmTnF16 = "gemm_row4_tn_f16";
    public const string GemmNtF16 = "gemm_row4_nt_f16";
    public const string SoftmaxCrossEntropyBackward = "softmax_cross_entropy_backward";
    public const string ChunkedCrossEntropyMaxSumExp = "chunked_cross_entropy_max_sumexp";
    public const string ChunkedCrossEntropyBackwardChunk = "chunked_cross_entropy_backward_chunk";
    public const string ChunkedCrossEntropyLossChunk = "chunked_cross_entropy_loss_chunk";
    public const string Scale = "scale";
    public const string Mul = "mul";
    public const string AddScaled = "add_scaled";

    // Rag-learn fused late-fusion helpers (#915 follow-up).
    public const string FusionForward = "fusion_forward";
    public const string FusionWgrad = "fusion_wgrad";

    // Transformer-training backward kernels (#956): the multi-head attention gradient, split into
    // three deterministic launches so each output element has one writer and an ascending loop.
    public const string AttentionBackwardPrep = "attention_backward_prep";
    public const string CausalAttentionBackwardPrep = "causal_attention_backward_prep";
    public const string CausalGqaAttentionBackwardPrep = "causal_gqa_attention_backward_prep";
    public const string CausalGqaAttentionBackwardDq = "causal_gqa_attention_backward_dq";
    public const string CausalGqaAttentionBackwardDkv = "causal_gqa_attention_backward_dkv";
    public const string AttentionBackwardDq = "attention_backward_dq";
    public const string AttentionBackwardDkv = "attention_backward_dkv";

    // Training glue (#956): the split GELU (keeps the pre-activation), the row-major embedding
    // scatter, and the gather_rows backward.
    public const string Gelu = "gelu";
    public const string GeluTanh = "gelu_tanh";
    public const string EmbeddingBackwardRows = "embedding_backward_rows";
    public const string ScatterRows = "scatter_rows";
    public const string ExtractPleLayer = "extract_ple_layer";
    public const string MaskedMeanPool = "masked_mean_pool";
    public const string L2Normalize = "l2_normalize";

    /// <summary>Every kernel the translation unit defines, in build order.</summary>
    public static readonly string[] KernelNames =
    [
         EmbedSum, GatherRows, GatherRowsBf16, GatherRowsF16, GatherRowsScale, GatherRowsBf16Act, LayerNormResidual, LayerNorm, LayerNormBf16Act, Add, AddBias, AddBf16Act, AddBiasBf16Act, SplitColumns, Rotary, RotaryBackward, RotaryQk, RotaryQkBias, GeGlu,        Gemm, GemmF16, GemmBias, GemmBiasBf16, GemmBiasF16, GemmBiasInt8, GemmBiasInt4, GemmBiasRope, GemmBiasRopeBf16, GemmBiasRopeF16, GemmBiasBf16Act, GemmBiasRopeBf16Act, GemmRelu, GemmReluBf16, GemmReluF16, GemmReluInt8, GemmReluInt4, GemmReluBf16Act, GemmGelu, GemmGeluBf16, GemmGeluF16, GemmGeluBf16Act, GemmSwiGlu, GemmSwiGluBf16, GemmSwiGluBackward, GemmSwiGluBackwardBf16, GemmQkv, GemmQkvBf16, GemmQkvF16, GemmQkvBf16Act, GemmReg2x4, GemmReg4x4, Attention, AttentionSliding, AttentionBf16Act,        RmsNorm, RmsNormResidual, RmsNormLmHead, RmsNormLmHeadBf16, RmsNormLmHeadF16, RmsNormGemv, RmsNormGemvRope, Silu, SwiGlu, SwiGluBackward, CausalGqaAttention, BatchedGqaAttention, DecodeGqaAttention, DecodeGqaAttentionSplitKvPartial, DecodeGqaAttentionSplitKvReduce, ArgMax, KnnKthSquaredEuclideanFromGram, KnnKthCosineDistanceFromGram,        GemmAdd, GemmAddBf16, GemmAddF16, GemmAddInt8, GemmAddInt4, GemmScaledAdd, GemmGemvAdd, GemmGemvScaledAdd, GemmGemvAddBf16, GemmGemvLora, GemmGemvAddLora, GemmGemvLoraBf16, GemmGemvAddLoraBf16, GemmGemvLoraInt8, GemmGemvAddLoraInt8, GemmGemvLoraInt4, GemmGemvAddLoraInt4, GemmGemvAddInt8, GemmGemvAddInt4, GemmGemvInt8, GemmInt8, GemmGemvInt4, GemmInt4, MlpBlock, MlpBlockBf16, RmsNormGemvBf16, RmsNormGemvBf16Rope, RmsNormGemvInt8, RmsNormGemvInt8Rope, RmsNormGemvInt4, RmsNormGemvInt4Rope, RmsNormGemvSwiGlu, RmsNormGemvSwiGluBf16, RmsNormGemvSwiGluInt8, RmsNormGemvSwiGluInt4, GemmBf16, RmsNormLmHeadInt8, RmsNormLmHeadInt4, RmsNormGemvQ8_0, GemmGemvQ8_0, GemmGemvAddQ8_0, RmsNormGemvSwiGluQ8_0, RmsNormLmHeadQ8_0, GemmQ8_0, GemmQ4_0, RmsNormGemvQ5_0, GemmGemvQ5_0, GemmGemvAddQ5_0, RmsNormGemvSwiGluQ5_0, RmsNormLmHeadQ5_0, GemmQ5_0, RmsNormGemvQ4K, GemmGemvQ4K, GemmGemvAddQ4K, RmsNormGemvSwiGluQ4K, RmsNormLmHeadQ4K, GemmQ4K, RmsNormGemvQ6K, GemmGemvQ6K, GemmGemvAddQ6K, RmsNormGemvSwiGluQ6K, RmsNormLmHeadQ6K, GemmQ6K, RmsNormGemvQ8_0Rope, RmsNormGemvQ5_0Rope, RmsNormGemvQ4KRope, RmsNormGemvQ6KRope,
        DecodeGqaAttentionOprojFused,
        Conv2d, Conv2dBf16, Conv2dF16, Conv2dInt8, Conv2dInt4, Conv2dBackwardWeightBf16, Conv2dBackwardWeightF16, Conv2dBackwardInputBf16, Conv2dBackwardInputF16, BatchNormEval, Relu, Relu6, MaxPool2d, AdaptiveAvgPool2d,
         GemmTnF16, GemmNtF16, AdamUpdateF16, SgdUpdate, SgdUpdateBf16, SgdUpdateF16, RowSum, RowSumBf16, RowSumF16, RowSubAvg, RowSubAvgBf16, RowSubAvgF16, ReluBackwardBf16, ReluBackwardF16, EmbedSumBf16, EmbedSumF16, EmbScatterAdd, EmbScatterAddBf16, EmbScatterAddF16, EmbZero,
        GroupedHashReducePartial, GroupedMultiStatReducePartial, RollingMean, RollingMax, RollingMin,
        GemmNt, GemmNtBf16, GemmNtInt8, GemmNtInt4, GemmNtResidual, GemmNtResidualBf16, GemmNtResidualInt8, GemmNtResidualInt4, GemmTn, GemmTnBf16, ReluBackward, GeluBackward, GeluBackwardBf16Act, LayerNormBackward, LayerNormBackwardBf16Act, RmsNormBackward, RmsNormBackwardResidual, ColSum, ColSumBf16Act, Fill,
        SoftmaxCrossEntropyBackward,
        ChunkedCrossEntropyMaxSumExp,
        ChunkedCrossEntropyBackwardChunk,
        ChunkedCrossEntropyLossChunk,
        Scale,
        Mul,
        AddScaled,
        Conv2dBackwardWeight, Conv2dBackwardInput, Conv2dBackwardInputInt8, Conv2dBackwardInputInt4, Conv2dBackwardBias, AdamUpdate, AdamUpdateBf16,
        FusionForward, FusionWgrad,
        AttentionBackwardPrep, CausalAttentionBackwardPrep, CausalGqaAttentionBackwardPrep, CausalGqaAttentionBackwardDq, CausalGqaAttentionBackwardDkv, AttentionBackwardDq, AttentionBackwardDkv,
        Gelu, GeluTanh, EmbeddingBackwardRows, ScatterRows, ExtractPleLayer, MaskedMeanPool, L2Normalize,
        EmbeddingGatherPool, EmbeddingGatherInput, EmbeddingGatherTokens, EmbeddingBackwardPool, EmbeddingBackwardInput, EmbeddingBackwardTokens,
        EmbedGatherTokensBf16, EmbedGatherTokensF16, EmbedGatherInputBf16, EmbedGatherInputF16,
    ];

    /// <summary>Kernel names that only exist when the device supports OpenCL subgroups
    /// (compiled under <c>SILK_SUBGROUPS</c>). Created by <see cref="SilkRuntime"/> only when
    /// <see cref="SilkRuntime.SupportsSubgroups"/> is true.</summary>
    public static readonly string[] SubgroupKernelNames =
    [
        RmsNormGemvSubgroup,
        RmsNormGemvSubgroupRope,
        RmsNormGemvSubgroupBf16,
        RmsNormGemvSubgroupBf16Rope,
        RmsNormGemvSubgroupInt8,
        RmsNormGemvSubgroupInt8Rope,
        RmsNormGemvSubgroupInt4,
        RmsNormGemvSubgroupInt4Rope,
        RmsNormGemvSwiGluSubgroup,
        RmsNormGemvSwiGluSubgroupBf16,
        RmsNormGemvSwiGluSubgroupInt8,
        RmsNormGemvSwiGluSubgroupInt4,
        GemmGemvAddSubgroup,
        GemmGemvAddSubgroupBf16,
        GemmGemvAddSubgroupInt8,
        GemmGemvAddSubgroupInt4,
        RmsNormLmHeadQ8_0Subgroup,
        RmsNormGemvSwiGluQ5_0Subgroup,
        RmsNormGemvQ8_0Subgroup,
        RmsNormGemvQ5_0Subgroup,
        RmsNormGemvQ8_0SubgroupRope,
        RmsNormGemvQ5_0SubgroupRope,
        GemmGemvAddQ8_0Subgroup,
        GemmGemvAddQ5_0Subgroup,
        GemmGemvAddQ4KSubgroup,
        GemmGemvAddQ6KSubgroup,
        SubgroupBroadcastShuffleProbe,
    ];

    public const string RmsNormGemvSubgroup = "rms_norm_gemv_subgroup";
    public const string RmsNormGemvSubgroupRope = "rms_norm_gemv_subgroup_rope";
    public const string RmsNormGemvSubgroupBf16 = "rms_norm_gemv_subgroup_bf16";
    public const string RmsNormGemvSubgroupBf16Rope = "rms_norm_gemv_subgroup_bf16_rope";
    public const string RmsNormGemvSwiGluSubgroup = "rms_norm_gemv_swiglu_subgroup";
    public const string RmsNormGemvSwiGluSubgroupBf16 = "rms_norm_gemv_swiglu_subgroup_bf16";
    public const string GemmGemvAddSubgroup = "gemm_gemv_add_subgroup";
    public const string GemmGemvAddSubgroupBf16 = "gemm_gemv_add_subgroup_bf16";
    public const string RmsNormGemvSubgroupInt8 = "rms_norm_gemv_subgroup_int8";
    public const string RmsNormGemvSubgroupInt8Rope = "rms_norm_gemv_subgroup_int8_rope";
    public const string RmsNormGemvSwiGluSubgroupInt8 = "rms_norm_gemv_swiglu_subgroup_int8";
    public const string RmsNormGemvSubgroupInt4 = "rms_norm_gemv_subgroup_int4";
    public const string RmsNormGemvSubgroupInt4Rope = "rms_norm_gemv_subgroup_int4_rope";
    public const string RmsNormGemvSwiGluSubgroupInt4 = "rms_norm_gemv_swiglu_subgroup_int4";
    public const string GemmGemvAddSubgroupInt8 = "gemm_gemv_add_subgroup_int8";
    public const string GemmGemvAddSubgroupInt4 = "gemm_gemv_add_subgroup_int4";

    // GGUF k-quant subgroup (K-split) decode variants (#1843). Only defined under SILK_SUBGROUPS.
    public const string RmsNormLmHeadQ8_0Subgroup = "rms_norm_lm_head_q8_0_subgroup";
    public const string RmsNormGemvSwiGluQ5_0Subgroup = "rms_norm_gemv_swiglu_q5_0_subgroup";
    public const string RmsNormGemvQ8_0Subgroup = "rms_norm_gemv_q8_0_subgroup";
    public const string RmsNormGemvQ5_0Subgroup = "rms_norm_gemv_q5_0_subgroup";
    public const string RmsNormGemvQ8_0SubgroupRope = "rms_norm_gemv_q8_0_subgroup_rope";
    public const string RmsNormGemvQ5_0SubgroupRope = "rms_norm_gemv_q5_0_subgroup_rope";
    public const string GemmGemvAddQ8_0Subgroup = "gemm_gemv_add_q8_0_subgroup";
    public const string GemmGemvAddQ5_0Subgroup = "gemm_gemv_add_q5_0_subgroup";
    public const string GemmGemvAddQ4KSubgroup = "gemm_gemv_add_q4_k_subgroup";
    public const string GemmGemvAddQ6KSubgroup = "gemm_gemv_add_q6_k_subgroup";

    // Probe kernel (#1889): validates subgroup broadcast/shuffle semantics for the 32-lane shape
    // used by GGUF decode kernels on the locked benchmark driver.
    public const string SubgroupBroadcastShuffleProbe = "subgroup_broadcast_shuffle_probe";

    /// <summary>Global work size (dim 0) for a GEMM producing <paramref name="aRows"/> rows.</summary>
    public static int GemmGlobalRows(int aRows) => RoundUp(aRows, GemmTileSize);

    /// <summary>Global work size (dim 0) for the measured 2×4 geometry (32-row tile, 16 threads).</summary>
    public static int GemmGlobalRowsReg2x4(int aRows) => RoundUp(aRows, GemmTileSize * 2) / 2;

    /// <summary>Global work size (dim 0) for the measured 4×4 geometry (64-row tile, 16 threads).</summary>
    public static int GemmGlobalRowsReg4x4(int aRows) => RoundUp(aRows, GemmTileSize * 4) / 4;

    /// <summary>Global work size (dim 1) for a GEMM producing <paramref name="bCols"/> columns.
    /// A work-group is 16 threads wide here but covers <see cref="GemmTileCols"/> output columns
    /// (each thread takes <see cref="GemmBlockCols"/> of them), so the group count is
    /// <c>ceil(bCols / GemmTileCols)</c> and the thread count is that times
    /// <see cref="GemmTileSize"/>. Returning <c>RoundUp(bCols, GemmTileCols)</c> instead
    /// over-launches by <see cref="GemmBlockCols"/>×: the surplus groups run the whole K-loop and
    /// then discard every result (the <c>outCol &lt; bCols</c> guard), which is pure waste.</summary>
    public static int GemmGlobalCols(int bCols) => RoundUp(bCols, GemmTileCols) / GemmBlockCols;

    /// <summary>Global work size (dim 0) for the fused decode GEMV over <paramref name="cols"/>
    /// output columns. The launch is flat — one row, so there is no row dimension — and the group
    /// count is <c>ceil(cols / GemvGroupCols)</c>, giving
    /// <c>RoundUp(cols, GemvGroupCols) / GemvBlockCols</c> threads. A zero width contributes no
    /// group, which is how a trailing slot is omitted; the group count the kernel recomputes from
    /// the slot column counts is the same arithmetic.</summary>
    public static int GemvGlobalCols(int cols) => RoundUp(cols, GemvGroupCols) / GemvBlockCols;

    /// <summary>Global work size (thread count) for the K-split decode GEMV geometry
    /// (#1486): one subgroup (GEMVLANES threads) per BLOCK (4) output columns, so
    /// <c>ceil(cols / 4) * GEMVLANES</c> threads. Used by the subgroup (K-split) variants only.</summary>
    public static int GemvKSplitGlobalCols(int cols) => cols <= 0 ? 0 : ((cols + 3) / 4) * GemvGroupSize;

    /// <summary>Global work size for a flat 1-D launch guarded by an <c>idx &gt;= n</c> early return.</summary>
    public static int LinearGlobal(int total) => RoundUp(Math.Max(1, total), LinearGroupSize);

    /// <summary>Global work size for the attention launch (rounded to whole work-groups).</summary>
    public static int AttentionGlobal(int total) => RoundUp(Math.Max(1, total), AttentionGroupSize);

    static int RoundUp(int value, int multiple) => ((value + multiple - 1) / multiple) * multiple;

    public const string Source = """
        #pragma OPENCL FP_CONTRACT OFF
        #pragma OPENCL EXTENSION cl_khr_fp16 : enable
        #ifdef SILK_SUBGROUPS
        #ifdef SILK_SUBGROUP_INTEL
        #pragma OPENCL EXTENSION cl_intel_subgroups : enable
        #endif
        #ifdef SILK_SUBGROUP_KHR
        #pragma OPENCL EXTENSION cl_khr_subgroups : enable
        #endif
        #endif

        #define TILE 16
        #define BLOCK 4
        #define TILECOLS 64
        #define ROWSTRIDE 80
        #define MAXHEADDIM 128
        #define ATTNGROUP 64
        #define FUSED_MAX_CTX 4096
        #define GEMVLANES 32
        #define GEMVCOLS 128
        #define STAGED_NORM_MAX 4096
        #define BF16_TO_F32(x) as_float(((uint)(x)) << 16)
        #define F32_TO_BF16(x) ((ushort)(as_uint(x) >> 16))
        #define F16_TO_F32(x) (float)as_half((ushort)(x))

        inline float gelu_exact(float v)
        {
            float z = v * 0.7071067811865475f;
            float az = fabs(z);
            float t = 1.0f / (1.0f + 0.3275911f * az);
            float p = 1.061405429f * t - 1.453152027f;
            p = p * t + 1.421413741f;
            p = p * t - 0.284496736f;
            p = p * t + 0.254829592f;
            float e = 1.0f - p * t * exp(-az * az);
            if (z < 0.0f)
                e = -e;
            return 0.5f * v * (1.0f + e);
        }

        __kernel void embed_sum(
            __global const int* ids,
            __global const int* posIds,
            __global const float* wordEmb,
            __global const float* posEmb,
            __global const float* tokenType,
            __global float* y,
            const uint n,
            const uint hidden,
            const uint includeTt)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            float v = wordEmb[(uint)ids[row] * hidden + col] + posEmb[(uint)posIds[row] * hidden + col];
            if (includeTt != 0u)
                v += tokenType[col];
            y[idx] = v;
        }

        __kernel void gather_rows(
            __global const float* table,
            __global const int* ids,
            __global float* y,
            const uint n,
            const uint hidden)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            y[idx] = table[(uint)ids[row] * hidden + col];
        }

        /* Fused gather+scale (issue #2006): avoids a separate scale pass over y. */
        __kernel void gather_rows_scale(
            __global const float* table,
            __global const int* ids,
            __global float* y,
            const float s,
            const uint n,
            const uint hidden)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            y[idx] = table[(uint)ids[row] * hidden + col] * s;
        }

        __kernel void gather_rows_bf16(
            __global const ushort* table,
            __global const int* ids,
            __global float* y,
            const uint n,
            const uint hidden)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            y[idx] = BF16_TO_F32(table[(uint)ids[row] * hidden + col]);
        }

        __kernel void gather_rows_f16(
            __global const ushort* table,
            __global const int* ids,
            __global float* y,
            const uint n,
            const uint hidden)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            y[idx] = F16_TO_F32(table[(uint)ids[row] * hidden + col]);
        }

        __kernel void layer_norm_residual(
            __global const float* a,
            __global const float* b,
            __global const float* gamma,
            __global const float* beta,
            __global float* y,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sum = 0.0f;
            for (uint c = 0; c < cols; ++c)
                sum += a[off + c] + b[off + c];
            float mean = sum / (float)cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float d = a[off + c] + b[off + c] - mean;
                sumSq += d * d;
            }
            float invStd = 1.0f / sqrt(sumSq / (float)cols + eps);
            for (uint c = 0; c < cols; ++c)
                y[off + c] = (a[off + c] + b[off + c] - mean) * invStd * gamma[c] + beta[c];
        }

        /* LayerNorm over x, not over a+b. A zero partner in layer_norm_residual is a different
           reduction (a[c]+b[c]) and is not this kernel. y may alias x: the owning work item
           finishes both reductions before it writes the row. */
        __kernel void layer_norm(
            __global const float* x,
            __global const float* gamma,
            __global const float* beta,
            __global float* y,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sum = 0.0f;
            for (uint c = 0; c < cols; ++c)
                sum += x[off + c];
            float mean = sum / (float)cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float d = x[off + c] - mean;
                sumSq += d * d;
            }
            float invStd = 1.0f / sqrt(sumSq / (float)cols + eps);
            for (uint c = 0; c < cols; ++c)
                y[off + c] = (x[off + c] - mean) * invStd * gamma[c] + beta[c];
        }

        /* y may alias a. Each work item reads both inputs before it writes its one element. */
        __kernel void add(
            __global const float* a,
            __global const float* b,
            __global float* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = a[idx] + b[idx];
        }

        __kernel void add_bias(
            __global const float* x,
            __global const float* bias,
            __global float* y,
            const uint rows,
            const uint cols)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * cols) return;
            y[idx] = x[idx] + bias[idx % cols];
        }

        /* Row-interleaved [parts] blocks to a dense block. A contiguous sub-view of the source
           is right for row 0 and wrong for every row after it. */
        __kernel void split_columns(
            __global const float* src,
            __global float* dst,
            const uint rows,
            const uint blockCols,
            const uint parts,
            const uint part)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * blockCols) return;
            uint row = idx / blockCols;
            uint col = idx - row * blockCols;
            dst[idx] = src[row * blockCols * parts + part * blockCols + col];
        }

        /* Half-split RoPE. One work item owns both halves of one pair, so y may alias x.
           cosTab/sinTab are not named cos/sin, and the pair width is not named half:
           those are OpenCL builtins or type names, and this driver rejects the program. */
        __kernel void rotary(
            __global const float* x,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            __global float* y,
            const uint rows,
            const uint numHeads,
            const uint headDim)
        {
            uint pair = headDim / 2u;
            uint idx = get_global_id(0);
            if (idx >= rows * numHeads * pair) return;
            uint i = idx % pair;
            uint rem = idx / pair;
            uint h = rem % numHeads;
            uint row = rem / numHeads;
            uint t = (uint)posIds[row] * pair + i;
            float c = cosTab[t];
            float s = sinTab[t];
            uint b = row * (numHeads * headDim) + h * headDim;
            float x0 = x[b + i];
            float x1 = x[b + i + pair];
            y[b + i] = x0 * c - x1 * s;
            y[b + i + pair] = x0 * s + x1 * c;
        }

        /* Backward through half-split RoPE: inverse rotation. */
        __kernel void rotary_backward(
            __global const float* dy,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            __global float* dx,
            const uint rows,
            const uint numHeads,
            const uint headDim)
        {
            uint pair = headDim / 2u;
            uint idx = get_global_id(0);
            if (idx >= rows * numHeads * pair) return;
            uint i = idx % pair;
            uint rem = idx / pair;
            uint h = rem % numHeads;
            uint row = rem / numHeads;
            uint t = (uint)posIds[row] * pair + i;
            float c = cosTab[t];
            float s = sinTab[t];
            uint b = row * (numHeads * headDim) + h * headDim;
            float dy0 = dy[b + i];
            float dy1 = dy[b + i + pair];
            dx[b + i] = dy0 * c + dy1 * s;
            dx[b + i + pair] = -dy0 * s + dy1 * c;
        }

        /* Fused Q+K half-split RoPE: applies the same rotary embedding to Q and K in one dispatch.
           The first rows*numHeadsQ*pair work items process Q, the rest process K. Saves one kernel
           dispatch per decode layer over two separate rotary launches. */
        __kernel void rotary_qk(
            __global const float* q,
            __global const float* k,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            __global float* qOut,
            __global float* kOut,
            const uint rows,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint pair = headDim / 2u;
            uint idx = get_global_id(0);
            uint qTotal = rows * numHeadsQ * pair;
            uint kTotal = rows * numHeadsK * pair;
            if (idx >= qTotal + kTotal) return;
            int inQ = idx < qTotal;
            uint baseIdx = inQ ? idx : (idx - qTotal);
            uint nHeads = inQ ? numHeadsQ : numHeadsK;
            __global const float* src = inQ ? q : k;
            __global float* dst = inQ ? qOut : kOut;
            uint i = baseIdx % pair;
            uint rem = baseIdx / pair;
            uint h = rem % nHeads;
            uint row = rem / nHeads;
            uint t = (uint)posIds[row] * pair + i;
            float c = cosTab[t];
            float s = sinTab[t];
            uint b = row * (nHeads * headDim) + h * headDim;
            float x0 = src[b + i];
            float x1 = src[b + i + pair];
            dst[b + i] = x0 * c - x1 * s;
            dst[b + i + pair] = x0 * s + x1 * c;
        }

        /* Fused Q+K bias add + half-split RoPE in one dispatch (#1461 prefill path). */
        __kernel void rotary_qk_bias(
            __global const float* q,
            __global const float* k,
            __global const float* biasQ,
            __global const float* biasK,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            __global float* qOut,
            __global float* kOut,
            const uint rows,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim,
            const uint hasBias)
        {
            uint pair = headDim / 2u;
            uint idx = get_global_id(0);
            uint qTotal = rows * numHeadsQ * pair;
            uint kTotal = rows * numHeadsK * pair;
            if (idx >= qTotal + kTotal) return;
            int inQ = idx < qTotal;
            uint baseIdx = inQ ? idx : (idx - qTotal);
            uint nHeads = inQ ? numHeadsQ : numHeadsK;
            __global const float* src = inQ ? q : k;
            __global const float* b = inQ ? biasQ : biasK;
            __global float* dst = inQ ? qOut : kOut;
            uint i = baseIdx % pair;
            uint rem = baseIdx / pair;
            uint h = rem % nHeads;
            uint row = rem / nHeads;
            uint t = (uint)posIds[row] * pair + i;
            float c = cosTab[t];
            float s = sinTab[t];
            uint bIdx = row * (nHeads * headDim) + h * headDim;
            uint biasIdx = h * headDim + i;
            float x0 = src[bIdx + i];
            float x1 = src[bIdx + i + pair];
            if (hasBias != 0u) { x0 += b[biasIdx]; x1 += b[biasIdx + pair]; }
            dst[bIdx + i] = x0 * c - x1 * s;
            dst[bIdx + i + pair] = x0 * s + x1 * c;
        }

        /* First half is the GELU, second half is the gate. Reversing them still looks plausible. */
        __kernel void geglu(
            __global const float* x,
            __global float* y,
            const uint rows,
            const uint intermediate)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * intermediate) return;
            uint col = idx % intermediate;
            uint row = idx / intermediate;
            uint xBase = row * 2u * intermediate;
            y[idx] = gelu_exact(x[xBase + col]) * x[xBase + intermediate + col];
        }

        /* The accumulation core every f32 Row4 GEMM variant shares: the K-loop's barrier, the
           unrolled ascending-K mul+add body and the c0..c3 column bases. Deliberately one
           macro — the byte-identity claim rests on every variant adding the same f32 values
           to the same accumulator in the same order, so this text lives in exactly one place
           and cannot drift between the forward, BF16 and NT/TN backward variants. The tile
           loads before it and the store after it are the only per-variant differences. */
        #define GEMM_ACCUMULATE_CORE \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) { \
                float av = smem[x + k * TILE]; \
                uint bBase = TILE + y * BLOCK; \
                a0 += av * smem[k + (bBase + 0) * TILE]; \
                a1 += av * smem[k + (bBase + 1) * TILE]; \
                a2 += av * smem[k + (bBase + 2) * TILE]; \
                a3 += av * smem[k + (bBase + 3) * TILE]; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            } \
            uint c0 = colBase + y * BLOCK + 0; \
            uint c1 = colBase + y * BLOCK + 1; \
            uint c2 = colBase + y * BLOCK + 2; \
            uint c3 = colBase + y * BLOCK + 3;

        /* Shared tile loads and accumulation for the forward Row4 GEMM family, including the
           bias-free store. The accumulation body is `GEMM_ACCUMULATE_CORE`; the loads above
           it and the store after the macro are the only per-variant differences.

           The scratch tile is a private layout: element [i, j] lives at i + j*TILE, so the
           first index is the contiguous one. Only the store/load pairs have to agree on it, and
           the values are identical whichever way it is laid out — this way is simply the one
           that makes a warp's A-tile read (`smem[x + k*TILE]` is x + 16k) land on 16 consecutive
           banks rather than eight lanes per bank. It still fits the TILE*ROWSTRIDE floats
           exactly: the largest index is 15 + 79*16 = 1279.

           The inner product is a plain mul-then-add, deliberately not fma(). ILGPU does not fuse
           `acc += a * b`; the gate replays each dot product on the host as mul+add, fma and f64
           in the same ascending-K order and ILGPU matches mul+add on 100% of elements and fma on
           only ~19% (the ones where fusing happens not to change the rounding). The OpenCL driver
           fuses by default, so `#pragma OPENCL FP_CONTRACT OFF` at the top of the translation
           unit is load-bearing — and an explicit fma() here would defeat it, which is exactly
           what a fused inner product does: it diverges from ILGPU on ~81% of outputs at rounding
           scale, systematically wrong and invisible to any tolerance.

           Leaves a0..a3, outRow, colBase, y and c0..c3 in scope. */
        #define GEMM_ROW4_ACCUMULATE \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        float4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0; \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1; \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2; \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3; \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? b[bRow * bCols + outCol] : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE



        #define GEMM_ROW4_ACCUMULATE_BF16 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        ushort4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0); \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1); \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2); \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3); \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? BF16_TO_F32(b[bRow * bCols + outCol]) : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_F16 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        ushort bv0 = b[bBase]; \
                        ushort bv1 = b[bBase + 1]; \
                        ushort bv2 = b[bBase + 2]; \
                        ushort bv3 = b[bBase + 3]; \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = F16_TO_F32(bv0); \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = F16_TO_F32(bv1); \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = F16_TO_F32(bv2); \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = F16_TO_F32(bv3); \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? F16_TO_F32(b[bRow * bCols + outCol]) : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_INT8 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    uint bi = bRow >> 5; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        char4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = (float)bv.s0 * bscale[outCol0 * numBlocks + bi]; \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = (float)bv.s1 * bscale[(outCol0 + 1u) * numBlocks + bi]; \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = (float)bv.s2 * bscale[(outCol0 + 2u) * numBlocks + bi]; \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = (float)bv.s3 * bscale[(outCol0 + 3u) * numBlocks + bi]; \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? (float)b[bRow * bCols + outCol] * bscale[outCol * numBlocks + bi] : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        inline float read_int4_scaled(__global const uchar* b, __global const float* sc, uint row, uint col, uint bCols, uint numBlocks) {
            uint idx = row * bCols + col;
            uchar byteVal = b[idx >> 1];
            uint nib = ((idx & 1u) == 0u) ? (byteVal & 0xFu) : ((byteVal >> 4) & 0xFu);
            int q = (nib >= 8u) ? ((int)nib - 16) : (int)nib;
            uint block = row / 32u;
            return (float)q * sc[col * numBlocks + block];
        }

        inline void read_int4x4_scaled(
            __global const uchar* b,
            __global const float* sc,
            uint row,
            uint col,
            uint bCols,
            uint numBlocks,
            float* o0,
            float* o1,
            float* o2,
            float* o3)
        {
            uint base = row * bCols + col;
            uint block = row / 32u;
            float s0 = sc[col * numBlocks + block];
            float s1 = sc[(col + 1u) * numBlocks + block];
            float s2 = sc[(col + 2u) * numBlocks + block];
            float s3 = sc[(col + 3u) * numBlocks + block];

            if ((base & 1u) == 0u)
            {
                uchar b0 = b[base >> 1];
                uchar b1 = b[(base >> 1) + 1u];
                int q0 = (int)(b0 & 0xFu); q0 = (q0 >= 8) ? (q0 - 16) : q0;
                int q1 = (int)((b0 >> 4) & 0xFu); q1 = (q1 >= 8) ? (q1 - 16) : q1;
                int q2 = (int)(b1 & 0xFu); q2 = (q2 >= 8) ? (q2 - 16) : q2;
                int q3 = (int)((b1 >> 4) & 0xFu); q3 = (q3 >= 8) ? (q3 - 16) : q3;
                *o0 = (float)q0 * s0;
                *o1 = (float)q1 * s1;
                *o2 = (float)q2 * s2;
                *o3 = (float)q3 * s3;
            }
            else
            {
                *o0 = read_int4_scaled(b, sc, row, col, bCols, numBlocks);
                *o1 = read_int4_scaled(b, sc, row, col + 1u, bCols, numBlocks);
                *o2 = read_int4_scaled(b, sc, row, col + 2u, bCols, numBlocks);
                *o3 = read_int4_scaled(b, sc, row, col + 3u, bCols, numBlocks);
            }
        }

        #define GEMM_ROW4_ACCUMULATE_INT4 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                { \
                    uint bRow = k0 + x; \
                    uint outCol0 = colBase + y * BLOCK; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        float wv0, wv1, wv2, wv3; \
                        read_int4x4_scaled(b, bscale, bRow, outCol0, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = wv0; \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = wv1; \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = wv2; \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = wv3; \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) \
                                    ? read_int4_scaled(b, bscale, bRow, outCol, bCols, numBlocks) \
                                    : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE


        /* Backward GEMM variants. Same `GEMM_ACCUMULATE_CORE` accumulation as the forward
           Row4 GEMMs (ascending-K mul + add, no contraction), so a host replay of the same
           order is byte-identical; only the tile LOADS change. gemm_row4_nt takes B stored row-major [bCols, aCols] and
           transposes it in the load (dH = dZ·W2ᵀ, dPooled = dH·W1ᵀ, dA = dH·W1ᵀ(branch));
           gemm_row4_tn takes A stored row-major [aCols, aRows] and transposes it in the load
           (dW2 = hᵀ·dZ, dW1 = pooledᵀ·dH). The transposed loads are scalar — the vload4 path
           needs elements contiguous along the load direction, which a transposed operand
           destroys — but the load is a small fraction of the MAC loop. */
        #define GEMM_NT_ACCUMULATE \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint w = 0; w < BLOCK; ++w) { \
                        uint outCol = outCol0 + w; \
                        smem[x + (TILE + y * BLOCK + w) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? b[outCol * aCols + bRow] : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_NT_ACCUMULATE_INT8 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint w = 0; w < BLOCK; ++w) { \
                        uint outCol = outCol0 + w; \
                        uint bi = outCol >> 5; \
                        smem[x + (TILE + y * BLOCK + w) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? (float)b[outCol * aCols + bRow] * bscale[bRow * numBlocks + bi] : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_NT_ACCUMULATE_INT4 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint w = 0; w < BLOCK; ++w) { \
                        uint outCol = outCol0 + w; \
                        smem[x + (TILE + y * BLOCK + w) * TILE] = \
                            (bRow < aCols && outCol < bCols) \
                                ? read_int4_scaled(b, bscale, outCol, bRow, aCols, numBlocks) \
                                : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_TN_ACCUMULATE \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    for (uint aw = 0u; aw < 4u; ++aw) { \
                        uint aCol = aColBase + aw; \
                        smem[x + (y * 4u + aw) * TILE] = \
                            (outRow < aRows && aCol < aCols) ? a[aCol * aRows + outRow] : 0.0f; \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        float4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0; \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1; \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2; \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3; \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? b[bRow * bCols + outCol] : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_NT_ACCUMULATE_BF16 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint w = 0; w < BLOCK; ++w) { \
                        uint outCol = outCol0 + w; \
                        smem[x + (TILE + y * BLOCK + w) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? BF16_TO_F32(b[outCol * aCols + bRow]) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_TN_ACCUMULATE_BF16 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    for (uint aw = 0u; aw < 4u; ++aw) { \
                        uint aCol = aColBase + aw; \
                        smem[x + (y * 4u + aw) * TILE] = \
                            (outRow < aRows && aCol < aCols) ? a[aCol * aRows + outRow] : 0.0f; \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        ushort4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0); \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1); \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2); \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3); \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? BF16_TO_F32(b[bRow * bCols + outCol]) : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        inline uint qkv_dest(uint j, uint outRow, uint aRows, uint blockWidth)
        {
            uint block = j / blockWidth;
            uint colInBlock = j - block * blockWidth;
            return block * aRows * blockWidth + outRow * blockWidth + colInBlock;
        }

        /* Bias-free store. Not gemm_row4_bias with a zero bias: acc + 0.0f canonicalizes -0. */
        __kernel void gemm_row4(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_bias_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + b0;
                if (c1 < bCols) c[rowBase + 1] = a1 + b1;
                if (c2 < bCols) c[rowBase + 2] = a2 + b2;
                if (c3 < bCols) c[rowBase + 3] = a3 + b3;
            }
        }

        __kernel void gemm_row4_relu_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = r0;
                if (c1 < bCols) c[rowBase + 1] = r1;
                if (c2 < bCols) c[rowBase + 2] = r2;
                if (c3 < bCols) c[rowBase + 3] = r3;
            }
        }

        __kernel void gemm_row4_add_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + residual[rowBase + 0];
                if (c1 < bCols) c[rowBase + 1] = a1 + residual[rowBase + 1];
                if (c2 < bCols) c[rowBase + 2] = a2 + residual[rowBase + 2];
                if (c3 < bCols) c[rowBase + 3] = a3 + residual[rowBase + 3];
            }
        }

        __kernel void gemm_row4_bias_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bscale,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT4
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + b0;
                if (c1 < bCols) c[rowBase + 1] = a1 + b1;
                if (c2 < bCols) c[rowBase + 2] = a2 + b2;
                if (c3 < bCols) c[rowBase + 3] = a3 + b3;
            }
        }

        __kernel void gemm_row4_relu_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bscale,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT4
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = r0;
                if (c1 < bCols) c[rowBase + 1] = r1;
                if (c2 < bCols) c[rowBase + 2] = r2;
                if (c3 < bCols) c[rowBase + 3] = r3;
            }
        }

        __kernel void gemm_row4_add_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_ROW4_ACCUMULATE_INT4
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + residual[rowBase + 0];
                if (c1 < bCols) c[rowBase + 1] = a1 + residual[rowBase + 1];
                if (c2 < bCols) c[rowBase + 2] = a2 + residual[rowBase + 2];
                if (c3 < bCols) c[rowBase + 3] = a3 + residual[rowBase + 3];
            }
        }


        __kernel void gemm_row4_bias(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + b0;
                if (c1 < bCols) c[rowBase + 1] = a1 + b1;
                if (c2 < bCols) c[rowBase + 2] = a2 + b2;
                if (c3 < bCols) c[rowBase + 3] = a3 + b3;
            }
        }

        __kernel void gemm_row4_bias_f16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_F16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + b0;
                if (c1 < bCols) c[rowBase + 1] = a1 + b1;
                if (c2 < bCols) c[rowBase + 2] = a2 + b2;
                if (c3 < bCols) c[rowBase + 3] = a3 + b3;
            }
        }


        __kernel void gemm_row4_bias_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + b0;
                if (c1 < bCols) c[rowBase + 1] = a1 + b1;
                if (c2 < bCols) c[rowBase + 2] = a2 + b2;
                if (c3 < bCols) c[rowBase + 3] = a3 + b3;
            }
        }


        /* Fused GEMM + bias + half-split RoPE epilogue (#1542). Same GEMM accumulation as
           gemm_row4_bias, then stages biased outputs in local memory and applies pairwise RoPE.
           Assumes headDim == TILECOLS (64) and group columns align to head boundaries; caller
           must guard and fall back to gemm_row4_bias + rotary_qk_bias when not aligned. */
        __kernel void gemm_row4_bias_rope(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* bias,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numHeads,
            const uint headDim,
            const uint hasBias)
        {
            __local float sout[TILE * TILECOLS];
            GEMM_ROW4_ACCUMULATE
            uint ropeHalf = headDim >> 1;
            uint colInTile0 = y * BLOCK;
            float v0 = (c0 < bCols) ? a0 + (hasBias != 0u ? bias[c0] : 0.0f) : 0.0f;
            float v1 = (c1 < bCols) ? a1 + (hasBias != 0u ? bias[c1] : 0.0f) : 0.0f;
            float v2 = (c2 < bCols) ? a2 + (hasBias != 0u ? bias[c2] : 0.0f) : 0.0f;
            float v3 = (c3 < bCols) ? a3 + (hasBias != 0u ? bias[c3] : 0.0f) : 0.0f;
            sout[x + (colInTile0 + 0u) * TILE] = v0;
            sout[x + (colInTile0 + 1u) * TILE] = v1;
            sout[x + (colInTile0 + 2u) * TILE] = v2;
            sout[x + (colInTile0 + 3u) * TILE] = v3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (outRow < aRows && colInTile0 < ropeHalf) {
                uint pos = (uint)posIds[outRow];
                uint base = pos * ropeHalf;
                uint rowBase = outRow * bCols + colBase;
                for (uint w = 0u; w < 4u; ++w) {
                    uint ci = colInTile0 + w;
                    uint loCol = colBase + ci;
                    uint hiCol = loCol + ropeHalf;
                    if (loCol < bCols && hiCol < bCols) {
                        float lo = sout[x + ci * TILE];
                        float hi = sout[x + (ci + ropeHalf) * TILE];
                        float co = cosTab[base + ci];
                        float si = sinTab[base + ci];
                        c[rowBase + ci] = lo * co - hi * si;
                        c[rowBase + ci + ropeHalf] = lo * si + hi * co;
                    } else if (loCol < bCols) {
                        c[rowBase + ci] = sout[x + ci * TILE];
                    }
                }
            }
        }

        __kernel void gemm_row4_bias_rope_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numHeads,
            const uint headDim,
            const uint hasBias)
        {
            __local float sout[TILE * TILECOLS];
            GEMM_ROW4_ACCUMULATE_BF16
            uint ropeHalf = headDim >> 1;
            uint colInTile0 = y * BLOCK;
            float v0 = (c0 < bCols) ? a0 + (hasBias != 0u ? bias[c0] : 0.0f) : 0.0f;
            float v1 = (c1 < bCols) ? a1 + (hasBias != 0u ? bias[c1] : 0.0f) : 0.0f;
            float v2 = (c2 < bCols) ? a2 + (hasBias != 0u ? bias[c2] : 0.0f) : 0.0f;
            float v3 = (c3 < bCols) ? a3 + (hasBias != 0u ? bias[c3] : 0.0f) : 0.0f;
            sout[x + (colInTile0 + 0u) * TILE] = v0;
            sout[x + (colInTile0 + 1u) * TILE] = v1;
            sout[x + (colInTile0 + 2u) * TILE] = v2;
            sout[x + (colInTile0 + 3u) * TILE] = v3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (outRow < aRows && colInTile0 < ropeHalf) {
                uint pos = (uint)posIds[outRow];
                uint base = pos * ropeHalf;
                uint rowBase = outRow * bCols + colBase;
                for (uint w = 0u; w < 4u; ++w) {
                    uint ci = colInTile0 + w;
                    uint loCol = colBase + ci;
                    uint hiCol = loCol + ropeHalf;
                    if (loCol < bCols && hiCol < bCols) {
                        float lo = sout[x + ci * TILE];
                        float hi = sout[x + (ci + ropeHalf) * TILE];
                        float co = cosTab[base + ci];
                        float si = sinTab[base + ci];
                        c[rowBase + ci] = lo * co - hi * si;
                        c[rowBase + ci + ropeHalf] = lo * si + hi * co;
                    } else if (loCol < bCols) {
                        c[rowBase + ci] = sout[x + ci * TILE];
                    }
                }
            }
        }

        __kernel void gemm_row4_bias_rope_f16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numHeads,
            const uint headDim,
            const uint hasBias)
        {
            __local float sout[TILE * TILECOLS];
            GEMM_ROW4_ACCUMULATE_F16
            uint ropeHalf = headDim >> 1;
            uint colInTile0 = y * BLOCK;
            float v0 = (c0 < bCols) ? a0 + (hasBias != 0u ? bias[c0] : 0.0f) : 0.0f;
            float v1 = (c1 < bCols) ? a1 + (hasBias != 0u ? bias[c1] : 0.0f) : 0.0f;
            float v2 = (c2 < bCols) ? a2 + (hasBias != 0u ? bias[c2] : 0.0f) : 0.0f;
            float v3 = (c3 < bCols) ? a3 + (hasBias != 0u ? bias[c3] : 0.0f) : 0.0f;
            sout[x + (colInTile0 + 0u) * TILE] = v0;
            sout[x + (colInTile0 + 1u) * TILE] = v1;
            sout[x + (colInTile0 + 2u) * TILE] = v2;
            sout[x + (colInTile0 + 3u) * TILE] = v3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (outRow < aRows && colInTile0 < ropeHalf) {
                uint pos = (uint)posIds[outRow];
                uint base = pos * ropeHalf;
                uint rowBase = outRow * bCols + colBase;
                for (uint w = 0u; w < 4u; ++w) {
                    uint ci = colInTile0 + w;
                    uint loCol = colBase + ci;
                    uint hiCol = loCol + ropeHalf;
                    if (loCol < bCols && hiCol < bCols) {
                        float lo = sout[x + ci * TILE];
                        float hi = sout[x + (ci + ropeHalf) * TILE];
                        float co = cosTab[base + ci];
                        float si = sinTab[base + ci];
                        c[rowBase + ci] = lo * co - hi * si;
                        c[rowBase + ci + ropeHalf] = lo * si + hi * co;
                    } else if (loCol < bCols) {
                        c[rowBase + ci] = sout[x + ci * TILE];
                    }
                }
            }
        }


        __kernel void gemm_row4_gelu(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = gelu_exact(a0 + b0);
                if (c1 < bCols) c[rowBase + 1] = gelu_exact(a1 + b1);
                if (c2 < bCols) c[rowBase + 2] = gelu_exact(a2 + b2);
                if (c3 < bCols) c[rowBase + 3] = gelu_exact(a3 + b3);
            }
        }

        __kernel void gemm_row4_gelu_f16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_F16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = gelu_exact(a0 + b0);
                if (c1 < bCols) c[rowBase + 1] = gelu_exact(a1 + b1);
                if (c2 < bCols) c[rowBase + 2] = gelu_exact(a2 + b2);
                if (c3 < bCols) c[rowBase + 3] = gelu_exact(a3 + b3);
            }
        }


        __kernel void gemm_row4_gelu_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = gelu_exact(a0 + b0);
                if (c1 < bCols) c[rowBase + 1] = gelu_exact(a1 + b1);
                if (c2 < bCols) c[rowBase + 2] = gelu_exact(a2 + b2);
                if (c3 < bCols) c[rowBase + 3] = gelu_exact(a3 + b3);
            }
        }


        /* As gemm_row4_bias with a fused ReLU epilogue — the DistilBERT classifier head's
           pre_classifier projection. The clamp is written as the same conditional ILGPU's Row4
           ReLU kernel uses (r < 0 ? 0 : r), not fmax(), so a NaN-bearing input would round the
           same way on both backends; the epilogue is otherwise a pure add, so this stays
           byte-identical to ILGPU. */
        __kernel void gemm_row4_relu(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = r0;
                if (c1 < bCols) c[rowBase + 1] = r1;
                if (c2 < bCols) c[rowBase + 2] = r2;
                if (c3 < bCols) c[rowBase + 3] = r3;
            }
        }

        __kernel void gemm_row4_relu_f16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_F16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = r0;
                if (c1 < bCols) c[rowBase + 1] = r1;
                if (c2 < bCols) c[rowBase + 2] = r2;
                if (c3 < bCols) c[rowBase + 3] = r3;
            }
        }


        __kernel void gemm_row4_relu_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = r0;
                if (c1 < bCols) c[rowBase + 1] = r1;
                if (c2 < bCols) c[rowBase + 2] = r2;
                if (c3 < bCols) c[rowBase + 3] = r3;
            }
        }


        /* Fused gate+up GEMM + SwiGLU: out = silu(a @ wGate) * (a @ wUp). Avoids materializing
           gate/up intermediates. Same Row4 tiled layout as gemm_row4; loads A once per k-tile,
           then accumulates gate and up by swapping the B tile in shared memory. */
        __kernel void gemm_row4_swiglu(
            __global const float* a,
            __global const float* wGate,
            __global const float* wUp,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            __local float smem[TILE * ROWSTRIDE];
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint k0 = 0; k0 < aCols; k0 += TILE) {
                if (y < 4u) {
                    uint aColBase = k0 + y * 4u;
                    uint aBase = outRow * aCols + aColBase;
                    if (outRow < aRows && (aColBase + 3u) < aCols) {
                        float4 av = vload4(0, a + aBase);
                        smem[x + (y * 4u + 0u) * TILE] = av.s0;
                        smem[x + (y * 4u + 1u) * TILE] = av.s1;
                        smem[x + (y * 4u + 2u) * TILE] = av.s2;
                        smem[x + (y * 4u + 3u) * TILE] = av.s3;
                    } else {
                        for (uint aw = 0u; aw < 4u; ++aw) {
                            uint aCol = aColBase + aw;
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f;
                        }
                    }
                }
                uint bRow = k0 + x;
                uint outCol0 = colBase + y * BLOCK;
                uint bBase = bRow * bCols + outCol0;
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    float4 bv = vload4(0, wGate + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0;
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1;
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2;
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3;
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? wGate[bRow * bCols + outCol] : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    g0 += av * smem[k + (bb + 0) * TILE];
                    g1 += av * smem[k + (bb + 1) * TILE];
                    g2 += av * smem[k + (bb + 2) * TILE];
                    g3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    float4 bv = vload4(0, wUp + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0;
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1;
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2;
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3;
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? wUp[bRow * bCols + outCol] : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    u0 += av * smem[k + (bb + 0) * TILE];
                    u1 += av * smem[k + (bb + 1) * TILE];
                    u2 += av * smem[k + (bb + 2) * TILE];
                    u3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            uint c0 = colBase + y * BLOCK + 0;
            uint c1 = colBase + y * BLOCK + 1;
            uint c2 = colBase + y * BLOCK + 2;
            uint c3 = colBase + y * BLOCK + 3;
            if (outRow < aRows) {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = (g0 / (1.0f + exp(-g0))) * u0;
                if (c1 < bCols) c[rowBase + 1] = (g1 / (1.0f + exp(-g1))) * u1;
                if (c2 < bCols) c[rowBase + 2] = (g2 / (1.0f + exp(-g2))) * u2;
                if (c3 < bCols) c[rowBase + 3] = (g3 / (1.0f + exp(-g3))) * u3;
            }
        }

        __kernel void gemm_row4_swiglu_bf16(
            __global const float* a,
            __global const ushort* wGate,
            __global const ushort* wUp,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            __local float smem[TILE * ROWSTRIDE];
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint k0 = 0; k0 < aCols; k0 += TILE) {
                if (y < 4u) {
                    uint aColBase = k0 + y * 4u;
                    uint aBase = outRow * aCols + aColBase;
                    if (outRow < aRows && (aColBase + 3u) < aCols) {
                        float4 av = vload4(0, a + aBase);
                        smem[x + (y * 4u + 0u) * TILE] = av.s0;
                        smem[x + (y * 4u + 1u) * TILE] = av.s1;
                        smem[x + (y * 4u + 2u) * TILE] = av.s2;
                        smem[x + (y * 4u + 3u) * TILE] = av.s3;
                    } else {
                        for (uint aw = 0u; aw < 4u; ++aw) {
                            uint aCol = aColBase + aw;
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f;
                        }
                    }
                }
                uint bRow = k0 + x;
                uint outCol0 = colBase + y * BLOCK;
                uint bBase = bRow * bCols + outCol0;
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    ushort4 bv = vload4(0, wGate + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0);
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1);
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2);
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3);
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? BF16_TO_F32(wGate[bRow * bCols + outCol]) : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    g0 += av * smem[k + (bb + 0) * TILE];
                    g1 += av * smem[k + (bb + 1) * TILE];
                    g2 += av * smem[k + (bb + 2) * TILE];
                    g3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    ushort4 bv = vload4(0, wUp + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0);
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1);
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2);
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3);
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? BF16_TO_F32(wUp[bRow * bCols + outCol]) : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    u0 += av * smem[k + (bb + 0) * TILE];
                    u1 += av * smem[k + (bb + 1) * TILE];
                    u2 += av * smem[k + (bb + 2) * TILE];
                    u3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            uint c0 = colBase + y * BLOCK + 0;
            uint c1 = colBase + y * BLOCK + 1;
            uint c2 = colBase + y * BLOCK + 2;
            uint c3 = colBase + y * BLOCK + 3;
            if (outRow < aRows) {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = (g0 / (1.0f + exp(-g0))) * u0;
                if (c1 < bCols) c[rowBase + 1] = (g1 / (1.0f + exp(-g1))) * u1;
                if (c2 < bCols) c[rowBase + 2] = (g2 / (1.0f + exp(-g2))) * u2;
                if (c3 < bCols) c[rowBase + 3] = (g3 / (1.0f + exp(-g3))) * u3;
            }
        }

        /* Fused SwiGLU backward with gate/up recomputation: recompute gate=a@wGate, up=a@wUp
           per output element, then emit dGate/dUp. Avoids persisting gate/up activations. */
        __kernel void gemm_row4_swiglu_backward(
            __global const float* dy,
            __global const float* a,
            __global const float* wGate,
            __global const float* wUp,
            __global float* dGateOut,
            __global float* dUpOut,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            __local float smem[TILE * ROWSTRIDE];
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint k0 = 0; k0 < aCols; k0 += TILE) {
                if (y < 4u) {
                    uint aColBase = k0 + y * 4u;
                    uint aBase = outRow * aCols + aColBase;
                    if (outRow < aRows && (aColBase + 3u) < aCols) {
                        float4 av = vload4(0, a + aBase);
                        smem[x + (y * 4u + 0u) * TILE] = av.s0;
                        smem[x + (y * 4u + 1u) * TILE] = av.s1;
                        smem[x + (y * 4u + 2u) * TILE] = av.s2;
                        smem[x + (y * 4u + 3u) * TILE] = av.s3;
                    } else {
                        for (uint aw = 0u; aw < 4u; ++aw) {
                            uint aCol = aColBase + aw;
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f;
                        }
                    }
                }
                uint bRow = k0 + x;
                uint outCol0 = colBase + y * BLOCK;
                uint bBase = bRow * bCols + outCol0;
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    float4 bv = vload4(0, wGate + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0;
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1;
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2;
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3;
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? wGate[bRow * bCols + outCol] : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    g0 += av * smem[k + (bb + 0) * TILE];
                    g1 += av * smem[k + (bb + 1) * TILE];
                    g2 += av * smem[k + (bb + 2) * TILE];
                    g3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    float4 bv = vload4(0, wUp + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = bv.s0;
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = bv.s1;
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = bv.s2;
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = bv.s3;
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? wUp[bRow * bCols + outCol] : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    u0 += av * smem[k + (bb + 0) * TILE];
                    u1 += av * smem[k + (bb + 1) * TILE];
                    u2 += av * smem[k + (bb + 2) * TILE];
                    u3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            uint c0 = colBase + y * BLOCK + 0;
            uint c1 = colBase + y * BLOCK + 1;
            uint c2 = colBase + y * BLOCK + 2;
            uint c3 = colBase + y * BLOCK + 3;
            if (outRow < aRows) {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) {
                    float dOut = dy[rowBase + 0];
                    float sig = 1.0f / (1.0f + exp(-g0));
                    float siluGate = g0 * sig;
                    float dSilu = sig * (1.0f + g0 * (1.0f - sig));
                    dGateOut[rowBase + 0] = dOut * u0 * dSilu;
                    dUpOut[rowBase + 0] = dOut * siluGate;
                }
                if (c1 < bCols) {
                    float dOut = dy[rowBase + 1];
                    float sig = 1.0f / (1.0f + exp(-g1));
                    float siluGate = g1 * sig;
                    float dSilu = sig * (1.0f + g1 * (1.0f - sig));
                    dGateOut[rowBase + 1] = dOut * u1 * dSilu;
                    dUpOut[rowBase + 1] = dOut * siluGate;
                }
                if (c2 < bCols) {
                    float dOut = dy[rowBase + 2];
                    float sig = 1.0f / (1.0f + exp(-g2));
                    float siluGate = g2 * sig;
                    float dSilu = sig * (1.0f + g2 * (1.0f - sig));
                    dGateOut[rowBase + 2] = dOut * u2 * dSilu;
                    dUpOut[rowBase + 2] = dOut * siluGate;
                }
                if (c3 < bCols) {
                    float dOut = dy[rowBase + 3];
                    float sig = 1.0f / (1.0f + exp(-g3));
                    float siluGate = g3 * sig;
                    float dSilu = sig * (1.0f + g3 * (1.0f - sig));
                    dGateOut[rowBase + 3] = dOut * u3 * dSilu;
                    dUpOut[rowBase + 3] = dOut * siluGate;
                }
            }
        }

        __kernel void gemm_row4_swiglu_backward_bf16(
            __global const float* dy,
            __global const float* a,
            __global const ushort* wGate,
            __global const ushort* wUp,
            __global float* dGateOut,
            __global float* dUpOut,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            __local float smem[TILE * ROWSTRIDE];
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint k0 = 0; k0 < aCols; k0 += TILE) {
                if (y < 4u) {
                    uint aColBase = k0 + y * 4u;
                    uint aBase = outRow * aCols + aColBase;
                    if (outRow < aRows && (aColBase + 3u) < aCols) {
                        float4 av = vload4(0, a + aBase);
                        smem[x + (y * 4u + 0u) * TILE] = av.s0;
                        smem[x + (y * 4u + 1u) * TILE] = av.s1;
                        smem[x + (y * 4u + 2u) * TILE] = av.s2;
                        smem[x + (y * 4u + 3u) * TILE] = av.s3;
                    } else {
                        for (uint aw = 0u; aw < 4u; ++aw) {
                            uint aCol = aColBase + aw;
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f;
                        }
                    }
                }
                uint bRow = k0 + x;
                uint outCol0 = colBase + y * BLOCK;
                uint bBase = bRow * bCols + outCol0;
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    ushort4 bv = vload4(0, wGate + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0);
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1);
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2);
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3);
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? BF16_TO_F32(wGate[bRow * bCols + outCol]) : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    g0 += av * smem[k + (bb + 0) * TILE];
                    g1 += av * smem[k + (bb + 1) * TILE];
                    g2 += av * smem[k + (bb + 2) * TILE];
                    g3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (bRow < aCols && (outCol0 + 3u) < bCols) {
                    ushort4 bv = vload4(0, wUp + bBase);
                    smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0);
                    smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1);
                    smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2);
                    smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3);
                } else {
                    for (uint w = 0; w < BLOCK; ++w) {
                        uint outCol = outCol0 + w;
                        smem[x + (TILE + y * BLOCK + w) * TILE] =
                            (bRow < aCols && outCol < bCols) ? BF16_TO_F32(wUp[bRow * bCols + outCol]) : 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                _Pragma("unroll 16") for (uint k = 0; k < TILE; ++k) {
                    float av = smem[x + k * TILE];
                    uint bb = TILE + y * BLOCK;
                    u0 += av * smem[k + (bb + 0) * TILE];
                    u1 += av * smem[k + (bb + 1) * TILE];
                    u2 += av * smem[k + (bb + 2) * TILE];
                    u3 += av * smem[k + (bb + 3) * TILE];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            uint c0 = colBase + y * BLOCK + 0;
            uint c1 = colBase + y * BLOCK + 1;
            uint c2 = colBase + y * BLOCK + 2;
            uint c3 = colBase + y * BLOCK + 3;
            if (outRow < aRows) {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) {
                    float dOut = dy[rowBase + 0];
                    float sig = 1.0f / (1.0f + exp(-g0));
                    float siluGate = g0 * sig;
                    float dSilu = sig * (1.0f + g0 * (1.0f - sig));
                    dGateOut[rowBase + 0] = dOut * u0 * dSilu;
                    dUpOut[rowBase + 0] = dOut * siluGate;
                }
                if (c1 < bCols) {
                    float dOut = dy[rowBase + 1];
                    float sig = 1.0f / (1.0f + exp(-g1));
                    float siluGate = g1 * sig;
                    float dSilu = sig * (1.0f + g1 * (1.0f - sig));
                    dGateOut[rowBase + 1] = dOut * u1 * dSilu;
                    dUpOut[rowBase + 1] = dOut * siluGate;
                }
                if (c2 < bCols) {
                    float dOut = dy[rowBase + 2];
                    float sig = 1.0f / (1.0f + exp(-g2));
                    float siluGate = g2 * sig;
                    float dSilu = sig * (1.0f + g2 * (1.0f - sig));
                    dGateOut[rowBase + 2] = dOut * u2 * dSilu;
                    dUpOut[rowBase + 2] = dOut * siluGate;
                }
                if (c3 < bCols) {
                    float dOut = dy[rowBase + 3];
                    float sig = 1.0f / (1.0f + exp(-g3));
                    float siluGate = g3 * sig;
                    float dSilu = sig * (1.0f + g3 * (1.0f - sig));
                    dGateOut[rowBase + 3] = dOut * u3 * dSilu;
                    dUpOut[rowBase + 3] = dOut * siluGate;
                }
            }
        }

        __kernel void gemm_row4_qkv(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint blockWidth)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                if (c0 < bCols) c[qkv_dest(c0, outRow, aRows, blockWidth)] = a0 + b0;
                if (c1 < bCols) c[qkv_dest(c1, outRow, aRows, blockWidth)] = a1 + b1;
                if (c2 < bCols) c[qkv_dest(c2, outRow, aRows, blockWidth)] = a2 + b2;
                if (c3 < bCols) c[qkv_dest(c3, outRow, aRows, blockWidth)] = a3 + b3;
            }
        }

        inline bool attn_keep(__global const float* mask, uint maskBase, int qPos, int j, int band)
        {
            return mask[maskBase + (uint)j] >= 0.5f && (band < 0 || abs(qPos - j) <= band);
        }

        inline float attn_score(
            __global const float* q,
            __global const float* k,
            uint qRow,
            uint jRow,
            uint dOffset,
            uint D,
            uint headDim,
            float scale)
        {
            uint qBase = qRow * D + dOffset;
            uint kBase = jRow * D + dOffset;
            float acc = 0.0f;
            for (uint d = 0; d < headDim; ++d)
                acc += q[qBase + d] * k[kBase + d];
            return acc * scale;
        }

        __kernel void gemm_row4_qkv_f16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint blockWidth)
        {
            GEMM_ROW4_ACCUMULATE_F16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                if (c0 < bCols) c[qkv_dest(c0, outRow, aRows, blockWidth)] = a0 + b0;
                if (c1 < bCols) c[qkv_dest(c1, outRow, aRows, blockWidth)] = a1 + b1;
                if (c2 < bCols) c[qkv_dest(c2, outRow, aRows, blockWidth)] = a2 + b2;
                if (c3 < bCols) c[qkv_dest(c3, outRow, aRows, blockWidth)] = a3 + b3;
            }
        }

        __kernel void gemm_row4_qkv_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint blockWidth)
        {
            GEMM_ROW4_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                if (c0 < bCols) c[qkv_dest(c0, outRow, aRows, blockWidth)] = a0 + b0;
                if (c1 < bCols) c[qkv_dest(c1, outRow, aRows, blockWidth)] = a1 + b1;
                if (c2 < bCols) c[qkv_dest(c2, outRow, aRows, blockWidth)] = a2 + b2;
                if (c3 < bCols) c[qkv_dest(c3, outRow, aRows, blockWidth)] = a3 + b3;
            }
        }


        __kernel void batched_attention(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* mask,
            __global float* attnOut,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const int band,
            const float scale)
        {
            __local float acc[MAXHEADDIM * ATTNGROUP];
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint maskBase = b * seqLen;
            uint outBase = qRow * D;

            int qp = (int)qPos;
            int sl = (int)seqLen;
            int jFirst = band < 0 ? 0 : max(0, qp - band);
            int jLast = band < 0 ? sl - 1 : min(sl - 1, qp + band);

            // seqLen <= 512 covers the attention shapes this backend is benchmarked on; higher values keep
            // the original recompute path to avoid fixed-size local bounds.
            float scoreCache[512];
            int cacheReady = sl <= 512 ? 1 : 0;
            int range = jLast - jFirst + 1;

            float mx = -INFINITY;
            if (cacheReady)
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    scoreCache[j - jFirst] = s;
                    if (s > mx) mx = s;
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    if (s > mx) mx = s;
                }
            }

            if (mx == -INFINITY)
            {
                for (uint d = 0; d < headDim; ++d)
                    attnOut[outBase + dOffset + d] = 0.0f;
                return;
            }

            float sum = 0.0f;
            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                    sum += exp(scoreCache[j] - mx);
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    sum += exp(s - mx);
                }
            }

            uint lane = get_local_id(0);
            for (uint d = 0; d < headDim; ++d)
                acc[lane * MAXHEADDIM + d] = 0.0f;

            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                {
                    float s = scoreCache[j];
                    float p = exp(s - mx) / sum;
                    int jGlobal = jFirst + j;
                    uint vBase = (b * seqLen + (uint)jGlobal) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * v[vBase + d];
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    float p = exp(s - mx) / sum;
                    uint vBase = (b * seqLen + (uint)j) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * v[vBase + d];
                }
            }

            for (uint d = 0; d < headDim; ++d)
                attnOut[outBase + dOffset + d] = acc[lane * MAXHEADDIM + d];
        }


        inline float attn_score_bf16(
            __global const ushort* q,
            __global const ushort* k,
            uint qRow,
            uint jRow,
            uint dOffset,
            uint D,
            uint headDim,
            float scale)
        {
            uint qBase = qRow * D + dOffset;
            uint kBase = jRow * D + dOffset;
            float acc = 0.0f;
            for (uint d = 0; d < headDim; ++d)
                acc += BF16_TO_F32(q[qBase + d]) * BF16_TO_F32(k[kBase + d]);
            return acc * scale;
        }

        __kernel void batched_attention_bf16_act(
            __global const ushort* q,
            __global const ushort* k,
            __global const ushort* v,
            __global const float* mask,
            __global ushort* attnOut,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const int band,
            const float scale)
        {
            __local float acc[MAXHEADDIM * ATTNGROUP];
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint maskBase = b * seqLen;
            uint outBase = qRow * D;

            int qp = (int)qPos;
            int sl = (int)seqLen;
            int jFirst = band < 0 ? 0 : max(0, qp - band);
            int jLast = band < 0 ? sl - 1 : min(sl - 1, qp + band);

            // seqLen <= 512 covers the attention shapes this backend is benchmarked on; higher values keep
            // the original recompute path to avoid fixed-size local bounds.
            float scoreCache[512];
            int cacheReady = sl <= 512 ? 1 : 0;
            int range = jLast - jFirst + 1;

            float mx = -INFINITY;
            if (cacheReady)
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score_bf16(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    scoreCache[j - jFirst] = s;
                    if (s > mx) mx = s;
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score_bf16(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    if (s > mx) mx = s;
                }
            }

            if (mx == -INFINITY)
            {
                for (uint d = 0; d < headDim; ++d)
                    attnOut[outBase + dOffset + d] = (ushort)(as_uint(0.0f) >> 16);
                return;
            }

            float sum = 0.0f;
            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                    sum += exp(scoreCache[j] - mx);
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score_bf16(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    sum += exp(s - mx);
                }
            }

            uint lane = get_local_id(0);
            for (uint d = 0; d < headDim; ++d)
                acc[lane * MAXHEADDIM + d] = 0.0f;

            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                {
                    float s = scoreCache[j];
                    float p = exp(s - mx) / sum;
                    int jGlobal = jFirst + j;
                    uint vBase = (b * seqLen + (uint)jGlobal) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * BF16_TO_F32(v[vBase + d]);
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score_bf16(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    float p = exp(s - mx) / sum;
                    uint vBase = (b * seqLen + (uint)j) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * BF16_TO_F32(v[vBase + d]);
                }
            }

            for (uint d = 0; d < headDim; ++d)
                attnOut[outBase + dOffset + d] = (ushort)(as_uint(acc[lane * MAXHEADDIM + d]) >> 16);
        }


        __kernel void batched_attention_sliding(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* mask,
            __global float* attnOut,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const int band,
            const float scale)
        {
            __local float acc[MAXHEADDIM * ATTNGROUP];
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint maskBase = b * seqLen;
            uint outBase = qRow * D;

            int qp = (int)qPos;
            int sl = (int)seqLen;
            int jFirst = band < 0 ? 0 : max(0, qp - band);
            int jLast = band < 0 ? sl - 1 : min(sl - 1, qp + band);

            // Sliding-window path: the attended span is at most 2*band+1 (<=257), so cache only that.
            // Out-of-range bands fall back to the global kernel, which recomputes above 512 keys.
            float scoreCache[257];
            int range = jLast - jFirst + 1;
            int cacheReady = range <= 257 ? 1 : 0;

            float mx = -INFINITY;
            if (cacheReady)
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    scoreCache[j - jFirst] = s;
                    if (s > mx) mx = s;
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    if (s > mx) mx = s;
                }
            }

            if (mx == -INFINITY)
            {
                for (uint d = 0; d < headDim; ++d)
                    attnOut[outBase + dOffset + d] = 0.0f;
                return;
            }

            float sum = 0.0f;
            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                    sum += exp(scoreCache[j] - mx);
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    sum += exp(s - mx);
                }
            }

            uint lane = get_local_id(0);
            for (uint d = 0; d < headDim; ++d)
                acc[lane * MAXHEADDIM + d] = 0.0f;

            if (cacheReady)
            {
                for (int j = 0; j < range; ++j)
                {
                    float s = scoreCache[j];
                    float p = exp(s - mx) / sum;
                    int jGlobal = jFirst + j;
                    uint vBase = (b * seqLen + (uint)jGlobal) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * v[vBase + d];
                }
            }
            else
            {
                for (int j = jFirst; j <= jLast; ++j)
                {
                    float s = attn_score(q, k, qRow, b * seqLen + (uint)j, dOffset, D, headDim, scale);
                    if (!attn_keep(mask, maskBase, qp, j, band)) s = -INFINITY;
                    float p = exp(s - mx) / sum;
                    uint vBase = (b * seqLen + (uint)j) * D + dOffset;
                    for (uint d = 0; d < headDim; ++d)
                        acc[lane * MAXHEADDIM + d] += p * v[vBase + d];
                }
            }

            for (uint d = 0; d < headDim; ++d)
                attnOut[outBase + dOffset + d] = acc[lane * MAXHEADDIM + d];
        }


        /* RMSNorm: no mean subtraction, affine gamma only. One work item per row. y may alias x. */
        __kernel void rms_norm(
            __global const float* x,
            __global const float* gamma,
            __global float* y,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float v = x[off + c];
                sumSq += v * v;
            }
            float rms = sqrt(sumSq / (float)cols + eps);
            float inv = 1.0f / rms;
            for (uint c = 0; c < cols; ++c)
                y[off + c] = x[off + c] * inv * gamma[c];
        }

        /* Fused residual add + RMSNorm for pre-norm transformers: residualOut = residual + delta,
           normedOut = rmsnorm(residualOut) * gamma. residualOut may alias residual. Two passes
           over cols keep bandwidth lower than separate Add + RmsNorm launches. */
        __kernel void rms_norm_residual(
            __global const float* residual,
            __global const float* delta,
            __global const float* gamma,
            __global float* residualOut,
            __global float* normedOut,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float s = residual[off + c] + delta[off + c];
                residualOut[off + c] = s;
                sumSq += s * s;
            }
            float invRms = 1.0f / sqrt(sumSq / (float)cols + eps);
            for (uint c = 0; c < cols; ++c)
                normedOut[off + c] = residualOut[off + c] * invRms * gamma[c];
        }

        /* Elementwise SiLU. */
        __kernel void silu(
            __global const float* x,
            __global float* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float v = x[idx];
            y[idx] = v / (1.0f + exp(-v));
        }

        /* Fused SwiGLU: y = silu(gate) * up. */
        __kernel void swiglu(
            __global const float* gate,
            __global const float* up,
            __global float* y,
            const uint rows,
            const uint intermediate)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * intermediate) return;
            float g = gate[idx];
            float siluGate = g / (1.0f + exp(-g));
            y[idx] = siluGate * up[idx];
        }

        /* SwiGLU backward: y = silu(gate) * up. */
        __kernel void swiglu_backward(
            __global const float* dy,
            __global const float* gate,
            __global const float* up,
            __global float* dGate,
            __global float* dUp,
            const uint rows,
            const uint intermediate)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * intermediate) return;
            float g = gate[idx];
            float sig = 1.0f / (1.0f + exp(-g));
            float siluGate = g * sig;
            float dSilu = sig * (1.0f + g * (1.0f - sig));
            float dOut = dy[idx];
            dGate[idx] = dOut * up[idx] * dSilu;
            dUp[idx] = dOut * siluGate;
        }

        /* Causal GQA attention. q: [seq, numHeads*headDim], k/v: [seq, numKvHeads*headDim].
           One work item per (qPos, head). Attends j=0..qPos with KV-repeat. */
        __kernel void causal_gqa_attention(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global float* out,
            const uint seqLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale,
            const uint slidingWindow)
        {
            uint idx = get_global_id(0);
            uint total = seqLen * numHeads;
            if (idx >= total) return;

            uint qPos = idx / numHeads;
            uint h = idx % numHeads;
            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dq = numHeads * headDim;
            uint Dkv = numKvHeads * headDim;
            uint qBase = qPos * Dq + h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;

            // Fused online-softmax attention: each q*k is computed once; running max
            // (mx) and unnormalised accumulators (sum, accv[]) are rescaled in place.
            float accv[64];
            for (uint d = 0; d < headDim; ++d)
                accv[d] = 0.0f;

            float mx = -INFINITY;
            float sum = 0.0f;
            uint jStart = 0;
            if (slidingWindow > 0 && qPos + 1 > slidingWindow)
                jStart = qPos + 1 - slidingWindow;
            for (uint j = jStart; j <= qPos; ++j)
            {
                float acc = 0.0f;
                uint kBase = j * Dkv + kBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    acc += q[qBase + d] * k[kBase + d];
                float s = acc * scale;

                if (s > mx)
                {
                    if (mx != -INFINITY)
                    {
                        float corr = exp(mx - s);
                        sum *= corr;
                        for (uint d = 0; d < headDim; ++d)
                            accv[d] *= corr;
                    }
                    mx = s;
                }

                float w = exp(s - mx);
                sum += w;
                uint vBase = j * Dkv + vBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    accv[d] += w * v[vBase + d];
            }

            if (mx == -INFINITY)
            {
                for (uint d = 0; d < headDim; ++d)
                    out[qBase + d] = 0.0f;
                return;
            }

            float invSum = 1.0f / sum;
            for (uint d = 0; d < headDim; ++d)
                out[qBase + d] = accv[d] * invSum;
        }

        /* Bidirectional GQA attention (EmbeddingGemma-2 encoder): supports grouped KV heads,
           optional sliding-window band, and additive/presence mask [batch, seqLen] (>=0.5 keeps). */
        __kernel void batched_gqa_attention(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* mask,
            __global float* out,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const int band,
            const float scale)
        {
            uint idx = get_global_id(0);
            uint total = batch * seqLen * numHeads;
            if (idx >= total) return;

            uint b = idx / (seqLen * numHeads);
            uint rem = idx - b * (seqLen * numHeads);
            uint qPos = rem / numHeads;
            uint h = rem % numHeads;
            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dq = numHeads * headDim;
            uint Dkv = numKvHeads * headDim;
            uint qBase = (b * seqLen + qPos) * Dq + h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;
            uint maskBase = b * seqLen;

            int qp = (int)qPos;
            int sl = (int)seqLen;
            int jFirst = band < 0 ? 0 : max(0, qp - band);
            int jLast = band < 0 ? sl - 1 : min(sl - 1, qp + band);

            float accv[512];
            for (uint d = 0; d < headDim; ++d) accv[d] = 0.0f;
            float mx = -INFINITY;
            float sum = 0.0f;
            for (int j = jFirst; j <= jLast; ++j)
            {
                if (mask[maskBase + (uint)j] < 0.5f) continue;
                float acc = 0.0f;
                uint kBase = (b * seqLen + (uint)j) * Dkv + kBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    acc += q[qBase + d] * k[kBase + d];
                float s = acc * scale;
                if (s > mx)
                {
                    if (mx != -INFINITY)
                    {
                        float corr = exp(mx - s);
                        sum *= corr;
                        for (uint d = 0; d < headDim; ++d) accv[d] *= corr;
                    }
                    mx = s;
                }
                float w = exp(s - mx);
                sum += w;
                uint vBase = (b * seqLen + (uint)j) * Dkv + vBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    accv[d] += w * v[vBase + d];
            }

            if (mx == -INFINITY || sum == 0.0f)
            {
                for (uint d = 0; d < headDim; ++d) out[qBase + d] = 0.0f;
                return;
            }
            float invSum = 1.0f / sum;
            for (uint d = 0; d < headDim; ++d)
                out[qBase + d] = accv[d] * invSum;
        }

        __kernel void conv2d(
            __global const float* input,
            __global const float* weight,
            __global const float* bias,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint groups, const uint hasBias,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * outC * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint oc = tmp % outC;
            uint n = tmp / outC;

            uint inC = C;
            uint inCperGroup = inC / groups;
            uint outCperGroup = outC / groups;
            uint g = oc / outCperGroup;

            float acc = 0.0f;
            for (uint icg = 0; icg < inCperGroup; ++icg)
            {
                uint ic = g * inCperGroup + icg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ih = (int)(oh * strideH + kh) - (int)padTop;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int iw = (int)(ow * strideW + kw) - (int)padLeft;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint inIdx = ((n * inC + ic) * H + (uint)ih) * W + (uint)iw;
                        uint wIdx = ((oc * inCperGroup + icg) * kH + kh) * kW + kw;
                        acc += input[inIdx] * weight[wIdx];
                    }
                }
            }
            if (hasBias != 0u)
                acc += bias[oc];
            uint outIdx = ((n * outC + oc) * oH + oh) * oW + ow;
            output[outIdx] = acc;
        }

        __kernel void conv2d_bf16(
            __global const float* input,
            __global const ushort* weight,
            __global const float* bias,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint groups, const uint hasBias,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * outC * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint oc = tmp % outC;
            uint n = tmp / outC;

            uint inC = C;
            uint inCperGroup = inC / groups;
            uint outCperGroup = outC / groups;
            uint g = oc / outCperGroup;

            float acc = 0.0f;
            for (uint icg = 0; icg < inCperGroup; ++icg)
            {
                uint ic = g * inCperGroup + icg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ih = (int)(oh * strideH + kh) - (int)padTop;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int iw = (int)(ow * strideW + kw) - (int)padLeft;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint inIdx = ((n * inC + ic) * H + (uint)ih) * W + (uint)iw;
                        uint wIdx = ((oc * inCperGroup + icg) * kH + kh) * kW + kw;
                        acc += input[inIdx] * BF16_TO_F32(weight[wIdx]);
                    }
                }
            }
            if (hasBias != 0u)
                acc += bias[oc];
            uint outIdx = ((n * outC + oc) * oH + oh) * oW + ow;
            output[outIdx] = acc;
        }

        __kernel void conv2d_f16(
            __global const float* input,
            __global const ushort* weight,
            __global const float* bias,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint groups, const uint hasBias,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * outC * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint oc = tmp % outC;
            uint n = tmp / outC;

            uint inC = C;
            uint inCperGroup = inC / groups;
            uint outCperGroup = outC / groups;
            uint g = oc / outCperGroup;

            float acc = 0.0f;
            for (uint icg = 0; icg < inCperGroup; ++icg)
            {
                uint ic = g * inCperGroup + icg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ih = (int)(oh * strideH + kh) - (int)padTop;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int iw = (int)(ow * strideW + kw) - (int)padLeft;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint inIdx = ((n * inC + ic) * H + (uint)ih) * W + (uint)iw;
                        uint wIdx = ((oc * inCperGroup + icg) * kH + kh) * kW + kw;
                        acc += input[inIdx] * F16_TO_F32(weight[wIdx]);
                    }
                }
            }
            if (hasBias != 0u)
                acc += bias[oc];
            uint outIdx = ((n * outC + oc) * oH + oh) * oW + ow;
            output[outIdx] = acc;
        }

        __kernel void batchnorm_eval(
            __global const float* x,
            __global const float* mean,
            __global const float* var,
            __global const float* gamma,
            __global const float* beta,
            __global float* y,
            const uint N, const uint C, const uint HW,
            const float eps, const uint hasAffine)
        {
            uint idx = get_global_id(0);
            uint total = N * C * HW;
            if (idx >= total) return;
            uint c = (idx / HW) % C;
            float invStd = 1.0f / sqrt(var[c] + eps);
            float g = (hasAffine != 0u) ? gamma[c] : 1.0f;
            float b = (hasAffine != 0u) ? beta[c] : 0.0f;
            y[idx] = (x[idx] - mean[c]) * invStd * g + b;
        }

        __kernel void relu(__global const float* x, __global float* y, const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float v = x[idx];
            y[idx] = v > 0.0f ? v : 0.0f;
        }

        __kernel void relu6(__global const float* x, __global float* y, const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float v = x[idx];
            if (v < 0.0f) v = 0.0f;
            if (v > 6.0f) v = 6.0f;
            y[idx] = v;
        }

        __kernel void maxpool2d(
            __global const float* input,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint c = tmp % C;
            uint n = tmp / C;

            float mx = -INFINITY;
            for (uint kh = 0; kh < kH; ++kh)
            {
                int ih = (int)(oh * strideH + kh) - (int)padTop;
                if (ih < 0 || ih >= (int)H) continue;
                for (uint kw = 0; kw < kW; ++kw)
                {
                    int iw = (int)(ow * strideW + kw) - (int)padLeft;
                    if (iw < 0 || iw >= (int)W) continue;
                    uint inIdx = ((n * C + c) * H + (uint)ih) * W + (uint)iw;
                    float v = input[inIdx];
                    if (v > mx) mx = v;
                }
            }
            if (mx == -INFINITY) mx = 0.0f;
            output[idx] = mx;
        }

        __kernel void adaptive_avgpool2d(
            __global const float* input,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W)
        {
            uint idx = get_global_id(0);
            uint total = N * C;
            if (idx >= total) return;
            uint c = idx % C;
            uint n = idx / C;
            float sum = 0.0f;
            for (uint h = 0; h < H; ++h)
                for (uint w = 0; w < W; ++w)
                {
                    uint inIdx = ((n * C + c) * H + h) * W + w;
                    sum += input[inIdx];
                }
            output[idx] = sum / (float)(H * W);
        }

        /* ---- Text-classifier backward (#900). The GEMM-shaped pieces are the NT/TN row4
           variants above; the rest are the small elementwise/reduction kernels the two
           classifier training loops need. All reductions accumulate in one ascending order so
           a host replay of the same order is byte-identical (file-scope FP_CONTRACT OFF). ---- */

        __kernel void gemm_row4_nt(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_NT_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_tn(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_TN_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        /* gemm_row4_nt with residual epilogue: like gemm_row4_nt but each output cell adds
           the matching residual value before storing. Exact under FP_CONTRACT OFF. */
        __kernel void gemm_row4_nt_residual(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_NT_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) { float r = residual[rowBase + 0]; c[rowBase + 0] = a0 + r; }
                if (c1 < bCols) { float r = residual[rowBase + 1]; c[rowBase + 1] = a1 + r; }
                if (c2 < bCols) { float r = residual[rowBase + 2]; c[rowBase + 2] = a2 + r; }
                if (c3 < bCols) { float r = residual[rowBase + 3]; c[rowBase + 3] = a3 + r; }
            }
        }

        __kernel void gemm_row4_nt_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_NT_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_nt_residual_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_NT_ACCUMULATE_INT8
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) { float r = residual[rowBase + 0]; c[rowBase + 0] = a0 + r; }
                if (c1 < bCols) { float r = residual[rowBase + 1]; c[rowBase + 1] = a1 + r; }
                if (c2 < bCols) { float r = residual[rowBase + 2]; c[rowBase + 2] = a2 + r; }
                if (c3 < bCols) { float r = residual[rowBase + 3]; c[rowBase + 3] = a3 + r; }
            }
        }

        __kernel void gemm_row4_nt_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bscale,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_NT_ACCUMULATE_INT4
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_nt_residual_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            GEMM_NT_ACCUMULATE_INT4
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) { float r = residual[rowBase + 0]; c[rowBase + 0] = a0 + r; }
                if (c1 < bCols) { float r = residual[rowBase + 1]; c[rowBase + 1] = a1 + r; }
                if (c2 < bCols) { float r = residual[rowBase + 2]; c[rowBase + 2] = a2 + r; }
                if (c3 < bCols) { float r = residual[rowBase + 3]; c[rowBase + 3] = a3 + r; }
            }
        }

        __kernel void gemm_row4_nt_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_NT_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_tn_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_TN_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_row4_nt_residual_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_NT_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) { float r = residual[rowBase + 0]; c[rowBase + 0] = a0 + r; }
                if (c1 < bCols) { float r = residual[rowBase + 1]; c[rowBase + 1] = a1 + r; }
                if (c2 < bCols) { float r = residual[rowBase + 2]; c[rowBase + 2] = a2 + r; }
                if (c3 < bCols) { float r = residual[rowBase + 3]; c[rowBase + 3] = a3 + r; }
            }
        }

        /* d flows back only where the forward activation was positive; act is the POST-activation
           buffer (ReLU(x) > 0 iff x > 0), which both classifiers already keep device-resident. */
        __kernel void relu_backward(
            __global const float* d,
            __global const float* act,
            __global float* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = act[idx] > 0.0f ? d[idx] : 0.0f;
        }

        /* ---------------------------------------------------------------------------------------
           batched_attention backward (#956). The forward keeps no softmax, so the backward
           re-derives it in three deterministic launches, each with one work item per output
           element and an ascending inner loop (the property the CPU-replay test pins):

             prep  — per (b, h, query): p_ij and delta_i = sum_j p_ij (dO_i . V_j)
             dq    — per (b, h, query): dQ_i[d] = scale * sum_j p_ij (dotV_ij - delta_i) K_j[d]
             dkv   — per (b, h, key):   dV_j = sum_i p_ij dO_i
                                        dK_j = scale * sum_i p_ij (dotV_ij - delta_i) Q_i

           qkv is gemm_row4_qkv's BLOCK-MAJOR output — [Q (rows x D)][K][V], the same layout the
           forward attention consumes through three sub-buffer views — so a READ base is
           <block offset> + row * D + dOffset. dQkv is a GRADIENT buffer with no reader but the
           qkv backward GEMMs, so it is written row-major [rows, 3*D] in q|k|v column order: the
           layout WeightLayout.QkvPacked gives the weight, which lets dW/dB/dX reuse the plain
           GemmTn/GemmNt/col_sum path with no unpacking pass.

           probs is [batch * heads * seqLen, seqLen] and delta is [batch * heads * seqLen]. A
           fully masked query row writes zeros rather than evaluating exp(-inf - -inf).

           dS_ij is the gradient with respect to the SCALED score (q.k * scale is the forward's
           contraction), so the scale multiplies the K and Q terms below, not p. */

        inline float attn_backward_score(
            __global const float* qkv, uint qBase, uint kBase, uint headDim, float scale)
        {
            float acc = 0.0f;
            for (uint d = 0; d < headDim; ++d)
                acc += qkv[qBase + d] * qkv[kBase + d];
            return acc * scale;
        }

        /* dO_i . V_j — the one contraction every attention-gradient kernel needs and none can
           cache. Kept ahead of its callers because OpenCL C has no hoisted declarations. */
        inline float attn_backward_dotv(
            __global const float* qkv,
            __global const float* dAttn,
            uint vBase,
            uint dAttnBase,
            uint headDim)
        {
            float acc = 0.0f;
            for (uint d = 0; d < headDim; ++d)
                acc += dAttn[dAttnBase + d] * qkv[vBase + d];
            return acc;
        }

        __kernel void attention_backward_prep(
            __global const float* qkv,
            __global const float* mask,
            __global const float* dAttn,
            __global float* probs,
            __global float* delta,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const int band,
            const float scale)
        {
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint rows = batch * seqLen;
            uint kOff = rows * D;
            uint vOff = 2u * rows * D;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint maskBase = b * seqLen;
            uint probsBase = idx * seqLen;
            uint qBase = qRow * D + dOffset;
            uint dAttnBase = qRow * D + dOffset;

            float qrow[MAXHEADDIM];
            float drow[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
            {
                qrow[d] = qkv[qBase + d];
                drow[d] = dAttn[dAttnBase + d];
            }

            int qp = (int)qPos;
            int sl = (int)seqLen;

            float mx = -INFINITY;
            for (int j = 0; j < sl; ++j)
                if (attn_keep(mask, maskBase, qp, j, band))
                {
                    uint kBase = kOff + (b * seqLen + (uint)j) * D + dOffset;
                    prefetch(qkv + kBase, (size_t)headDim);
                    float score = 0.0f;
                    for (uint d = 0; d < headDim; ++d)
                        score += qrow[d] * qkv[kBase + d];
                    score *= scale;
                    probs[probsBase + (uint)j] = score;
                    mx = fmax(mx, score);
                }
                else
                    probs[probsBase + (uint)j] = -INFINITY;

            if (mx == -INFINITY)
            {
                for (uint j = 0; j < seqLen; ++j) probs[probsBase + j] = 0.0f;
                delta[idx] = 0.0f;
                return;
            }

            float sum = 0.0f;
            for (int j = 0; j < sl; ++j)
                if (probs[probsBase + (uint)j] != -INFINITY)
                    sum += exp(probs[probsBase + (uint)j] - mx);

            float acc = 0.0f;
            for (int j = 0; j < sl; ++j)
            {
                float p;
                if (probs[probsBase + (uint)j] != -INFINITY)
                    p = exp(probs[probsBase + (uint)j] - mx) / sum;
                else
                    p = 0.0f;
                probs[probsBase + (uint)j] = p;
                if (p != 0.0f)
                {
                    uint vBase = vOff + (b * seqLen + (uint)j) * D + dOffset;
                    prefetch(qkv + vBase, (size_t)headDim);
                    float dotv = 0.0f;
                    for (uint d = 0; d < headDim; ++d)
                        dotv += drow[d] * qkv[vBase + d];
                    acc += p * dotv;
                }
            }
            delta[idx] = acc;
        }

        __kernel void causal_attention_backward_prep(
            __global const float* qkv,
            __global const float* dAttn,
            __global float* probs,
            __global float* delta,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const float scale)
        {
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint rows = batch * seqLen;
            uint kOff = rows * D;
            uint vOff = 2u * rows * D;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint probsBase = idx * seqLen;
            uint qBase = qRow * D + dOffset;
            uint dAttnBase = qRow * D + dOffset;

            float qrow[MAXHEADDIM];
            float drow[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
            {
                qrow[d] = qkv[qBase + d];
                drow[d] = dAttn[dAttnBase + d];
            }

            int qp = (int)qPos;
            int sl = (int)seqLen;

            float mx = -INFINITY;
            for (int j = 0; j <= qp && j < sl; ++j)
            {
                uint kBase = kOff + (b * seqLen + (uint)j) * D + dOffset;
                prefetch(qkv + kBase, (size_t)headDim);
                float score = 0.0f;
                for (uint d = 0; d < headDim; ++d)
                    score += qrow[d] * qkv[kBase + d];
                score *= scale;
                probs[probsBase + (uint)j] = score;
                mx = fmax(mx, score);
            }
            for (int j = qp + 1; j < sl; ++j)
                probs[probsBase + (uint)j] = -INFINITY;

            if (mx == -INFINITY)
            {
                for (uint j = 0; j < seqLen; ++j) probs[probsBase + j] = 0.0f;
                delta[idx] = 0.0f;
                return;
            }

            float sum = 0.0f;
            for (int j = 0; j <= qp && j < sl; ++j)
                sum += exp(probs[probsBase + (uint)j] - mx);

            float acc = 0.0f;
            for (int j = 0; j <= qp && j < sl; ++j)
            {
                float p = exp(probs[probsBase + (uint)j] - mx) / sum;
                probs[probsBase + (uint)j] = p;
                if (p != 0.0f)
                {
                    uint vBase = vOff + (b * seqLen + (uint)j) * D + dOffset;
                    prefetch(qkv + vBase, (size_t)headDim);
                    float dotv = 0.0f;
                    for (uint d = 0; d < headDim; ++d)
                        dotv += drow[d] * qkv[vBase + d];
                    acc += p * dotv;
                }
            }
            for (int j = qp + 1; j < sl; ++j)
                probs[probsBase + (uint)j] = 0.0f;

            delta[idx] = acc;
        }

        __kernel void attention_backward_dq(
            __global const float* qkv,
            __global const float* probs,
            __global const float* delta,
            __global const float* dAttn,
            __global float* dQkv,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const float scale)
        {
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint qPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint rows = batch * seqLen;
            uint kOff = rows * D;
            uint vOff = 2u * rows * D;
            uint dOffset = h * headDim;
            uint qRow = b * seqLen + qPos;
            uint probsBase = idx * seqLen;
            uint qOutBase = qRow * (3u * D) + dOffset;
            uint dAttnBase = qRow * D + dOffset;

            /* Ascending j per accumulated component: dS_ij is one scalar per (query, key), so it is
               derived once and fanned out to the headDim accumulators rather than recomputing the
               V contraction per component. */
            float dq[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d) dq[d] = 0.0f;

            float dl = delta[idx];
            for (uint j = 0; j < seqLen; ++j)
            {
                float ds = probs[probsBase + j]
                    * (attn_backward_dotv(qkv, dAttn, vOff + (b * seqLen + j) * D + dOffset, dAttnBase, headDim)
                        - dl);
                if (ds == 0.0f) continue;
                uint kBase = kOff + (b * seqLen + j) * D + dOffset;
                for (uint d = 0; d < headDim; ++d)
                    dq[d] += ds * qkv[kBase + d];
            }

            for (uint d = 0; d < headDim; ++d)
                dQkv[qOutBase + d] = dq[d] * scale;
        }

        __kernel void attention_backward_dkv(
            __global const float* qkv,
            __global const float* probs,
            __global const float* delta,
            __global const float* dAttn,
            __global float* dQkv,
            const uint batch,
            const uint seqLen,
            const uint numHeads,
            const uint headDim,
            const float scale)
        {
            uint total = batch * numHeads * seqLen;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint b = idx / (numHeads * seqLen);
            uint rem = idx - b * (numHeads * seqLen);
            uint h = rem / seqLen;
            uint jPos = rem - h * seqLen;

            uint D = numHeads * headDim;
            uint dOffset = h * headDim;
            uint jRow = b * seqLen + jPos;
            uint rows = batch * seqLen;
            uint vOff = 2u * rows * D;
            uint kOutBase = jRow * (3u * D) + D + dOffset;
            uint vOutBase = jRow * (3u * D) + 2u * D + dOffset;

            float dk[MAXHEADDIM];
            float dv[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d) { dk[d] = 0.0f; dv[d] = 0.0f; }

            for (uint i = 0; i < seqLen; ++i)
            {
                uint rowIdx = (b * numHeads + h) * seqLen + i;
                uint dAttnBase = (b * seqLen + i) * D + dOffset;
                float p = probs[rowIdx * seqLen + jPos];
                if (p == 0.0f) continue;
                float ds = p * (attn_backward_dotv(qkv, dAttn, vOff + jRow * D + dOffset, dAttnBase, headDim) - delta[rowIdx]);
                uint qBase = (b * seqLen + i) * D + dOffset;
                for (uint d = 0; d < headDim; ++d)
                {
                    dv[d] += p * dAttn[dAttnBase + d];
                    dk[d] += ds * qkv[qBase + d];
                }
            }

            for (uint d = 0; d < headDim; ++d)
            {
                dQkv[kOutBase + d] = dk[d] * scale;
                dQkv[vOutBase + d] = dv[d];
            }
        }

        /* GQA causal attention backward prep (flash-style): separate q/k/v/dAttn buffers.
           q: [seq, numHeads*headDim], k/v: [seq, numKvHeads*headDim], dAttn: [seq, numHeads*headDim].
           lse: [seqLen*numHeads], delta: [seqLen*numHeads]. Recomputes scores on the fly to avoid
           materializing the seqLen x seqLen probability matrix. */
        __kernel void causal_gqa_attention_backward_prep(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* dAttn,
            __global float* lse,
            __global float* delta,
            const uint seqLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale)
        {
            uint total = seqLen * numHeads;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint qPos = idx / numHeads;
            uint h = idx % numHeads;
            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dq = numHeads * headDim;
            uint Dkv = numKvHeads * headDim;
            uint qBase = qPos * Dq + h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;
            uint dAttnBase = qPos * Dq + h * headDim;

            float qrow[MAXHEADDIM];
            float drow[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
            {
                qrow[d] = q[qBase + d];
                drow[d] = dAttn[dAttnBase + d];
            }

            float mx = -INFINITY;
            float sum = 0.0f;
            for (uint j = 0; j <= qPos; ++j)
            {
                uint kBase = j * Dkv + kBaseHead;
                float score = 0.0f;
                for (uint d = 0; d < headDim; ++d)
                    score += qrow[d] * k[kBase + d];
                score *= scale;
                if (score > mx)
                {
                    if (mx != -INFINITY)
                        sum *= exp(mx - score);
                    mx = score;
                }
                sum += exp(score - mx);
            }

            if (mx == -INFINITY)
            {
                lse[idx] = -INFINITY;
                delta[idx] = 0.0f;
                return;
            }

            float lseVal = mx + log(sum);
            lse[idx] = lseVal;

            float acc = 0.0f;
            for (uint j = 0; j <= qPos; ++j)
            {
                uint kBase = j * Dkv + kBaseHead;
                float score = 0.0f;
                for (uint d = 0; d < headDim; ++d)
                    score += qrow[d] * k[kBase + d];
                score *= scale;
                float p = exp(score - lseVal);
                if (p != 0.0f)
                {
                    uint vBase = j * Dkv + vBaseHead;
                    float dotv = 0.0f;
                    for (uint d = 0; d < headDim; ++d)
                        dotv += drow[d] * v[vBase + d];
                    acc += p * dotv;
                }
            }
            delta[idx] = acc;
        }

        __kernel void causal_gqa_attention_backward_dq(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* dAttn,
            __global const float* lse,
            __global const float* delta,
            __global float* dQ,
            const uint seqLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale)
        {
            uint total = seqLen * numHeads;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint qPos = idx / numHeads;
            uint h = idx % numHeads;
            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dq = numHeads * headDim;
            uint Dkv = numKvHeads * headDim;
            uint qBase = qPos * Dq + h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;
            uint dAttnBase = qPos * Dq + h * headDim;

            float qrow[MAXHEADDIM];
            float dq[MAXHEADDIM];
            float drow[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
            {
                qrow[d] = q[qBase + d];
                dq[d] = 0.0f;
                drow[d] = dAttn[dAttnBase + d];
            }

            float lseVal = lse[idx];
            float dl = delta[idx];
            if (lseVal == -INFINITY)
            {
                uint qOutBase = qPos * Dq + h * headDim;
                for (uint d = 0; d < headDim; ++d)
                    dQ[qOutBase + d] = 0.0f;
                return;
            }

            for (uint j = 0; j <= qPos; ++j)
            {
                uint kBase = j * Dkv + kBaseHead;
                uint vBase = j * Dkv + vBaseHead;
                float score = 0.0f;
                float dotv = 0.0f;
                for (uint d = 0; d < headDim; ++d)
                {
                    score += qrow[d] * k[kBase + d];
                    dotv += drow[d] * v[vBase + d];
                }
                score *= scale;
                float p = exp(score - lseVal);
                if (p == 0.0f) continue;
                float ds = p * (dotv - dl);
                if (ds == 0.0f) continue;
                for (uint d = 0; d < headDim; ++d)
                    dq[d] += ds * k[kBase + d];
            }

            uint qOutBase = qPos * Dq + h * headDim;
            for (uint d = 0; d < headDim; ++d)
                dQ[qOutBase + d] = dq[d] * scale;
        }

        __kernel void causal_gqa_attention_backward_dkv(
            __global const float* q,
            __global const float* k,
            __global const float* v,
            __global const float* dAttn,
            __global const float* lse,
            __global const float* delta,
            __global float* dK,
            __global float* dV,
            const uint seqLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale)
        {
            uint total = seqLen * numKvHeads;
            uint idx = get_global_id(0);
            if (idx >= total) return;

            uint jPos = idx / numKvHeads;
            uint kvHead = idx % numKvHeads;
            uint repeat = numHeads / numKvHeads;

            uint Dq = numHeads * headDim;
            uint Dkv = numKvHeads * headDim;
            uint kvBaseHead = kvHead * headDim;
            uint kBaseJ = jPos * Dkv + kvBaseHead;
            uint vBaseJ = jPos * Dkv + kvBaseHead;

            float dk[MAXHEADDIM];
            float dv[MAXHEADDIM];
            float kj[MAXHEADDIM];
            float vj[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
            {
                dk[d] = 0.0f;
                dv[d] = 0.0f;
                kj[d] = k[kBaseJ + d];
                vj[d] = v[vBaseJ + d];
            }

            for (uint r = 0; r < repeat; ++r)
            {
                uint h = kvHead * repeat + r;
                uint hOff = h * headDim;
                for (uint i = jPos; i < seqLen; ++i)
                {
                    uint rowIdx = i * numHeads + h;
                    float lseVal = lse[rowIdx];
                    if (lseVal == -INFINITY) continue;
                    uint dAttnBase = i * Dq + hOff;
                    uint qBase = i * Dq + hOff;
                    float score = 0.0f;
                    float dotv = 0.0f;
                    for (uint d = 0; d < headDim; ++d)
                    {
                        score += q[qBase + d] * kj[d];
                        dotv += dAttn[dAttnBase + d] * vj[d];
                    }
                    score *= scale;
                    float p = exp(score - lseVal);
                    if (p == 0.0f) continue;
                    float ds = p * (dotv - delta[rowIdx]);
                    for (uint d = 0; d < headDim; ++d)
                    {
                        dv[d] += p * dAttn[dAttnBase + d];
                        dk[d] += ds * q[qBase + d];
                    }
                }
            }

            uint outBase = jPos * Dkv + kvBaseHead;
            for (uint d = 0; d < headDim; ++d)
            {
                dK[outBase + d] = dk[d] * scale;
                dV[outBase + d] = dv[d];
            }
        }

        /* gelu_backward: d flows back through the GELU exact derivative. act is the PRE-activation
           buffer (the input to GELU), since the derivative depends on x, not on GELU(x). */
        __kernel void gelu_backward(
            __global const float* d,
            __global const float* act,
            __global float* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float v = act[idx];
            float invSqrt2 = 0.7071067811865475f;
            float invSqrt2Pi = 0.3989422804014327f;
            float cdf = 0.5f * (1.0f + erf(v * invSqrt2));
            float pdf = exp(-0.5f * v * v) * invSqrt2Pi;
            y[idx] = (cdf + v * pdf) * d[idx];
        }

        /* layer_norm_backward: backward through LayerNorm (no residual). Inputs: d (grad of
           normed output), x (pre-norm input), gamma. Outputs: dx (grad input), dgammaAcc and
           dbetaAcc (per-element products to be reduced with col_sum). eps matches forward. */
        __kernel void layer_norm_backward(
            __global const float* d,
            __global const float* x,
            __global const float* gamma,
            __global float* dx,
            __global float* dgammaAcc,
            __global float* dbetaAcc,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint idx = get_global_id(0);
            uint total = rows * cols;
            if (idx >= total) return;
            uint row = idx / cols;
            uint col = idx % cols;
            uint base = row * cols;

            float mean = 0.0f;
            for (uint c = 0; c < cols; ++c) mean += x[base + c];
            mean /= (float)cols;
            float var = 0.0f;
            for (uint c = 0; c < cols; ++c) {
                float diff = x[base + c] - mean;
                var += diff * diff;
            }
            var /= (float)cols;
            float invStd = 1.0f / sqrt(var + eps);

            float normalized = (x[idx] - mean) * invStd;
            dgammaAcc[idx] = d[idx] * normalized;
            dbetaAcc[idx] = d[idx];

            float meanD = 0.0f;
            float meanDNorm = 0.0f;
            for (uint c = 0; c < cols; ++c) {
                float nrm = (x[base + c] - mean) * invStd;
                meanD += d[base + c];
                meanDNorm += d[base + c] * nrm;
            }
            meanD /= (float)cols;
            meanDNorm /= (float)cols;

            dx[idx] = (gamma[col] * invStd) * (d[idx] - meanD - normalized * meanDNorm);
        }

        /* rms_norm_backward: backward through RMSNorm (no mean, no beta). Inputs: d (grad of
           normed output), x (pre-norm input), gamma. Outputs: dx (grad input), dgammaAcc
           (per-element products to be reduced with col_sum). */
        __kernel void rms_norm_backward(
            __global const float* d,
            __global const float* x,
            __global const float* gamma,
            __global float* dx,
            __global float* dgammaAcc,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint idx = get_global_id(0);
            uint total = rows * cols;
            if (idx >= total) return;
            uint row = idx / cols;
            uint col = idx % cols;
            uint base = row * cols;

            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float v = x[base + c];
                sumSq += v * v;
            }
            float invRms = 1.0f / sqrt(sumSq / (float)cols + eps);

            float normalized = x[idx] * invRms;
            dgammaAcc[idx] = d[idx] * normalized;

            float dot = 0.0f;
            for (uint c = 0; c < cols; ++c)
                dot += d[base + c] * gamma[c] * x[base + c];

            float invRms3 = invRms * invRms * invRms;
            dx[idx] = invRms * d[idx] * gamma[col] - x[idx] * invRms3 * dot / (float)cols;
        }

        /* Fused RMSNorm backward + residual-gradient add: dx = dResidualIn + d/dx rms_norm(x).
           Replaces separate RmsNormBackward + Add when the upstream residual gradient is known. */
        __kernel void rms_norm_backward_residual(
            __global const float* d,
            __global const float* x,
            __global const float* gamma,
            __global const float* dResidualIn,
            __global float* dx,
            __global float* dgammaAcc,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint idx = get_global_id(0);
            uint total = rows * cols;
            if (idx >= total) return;
            uint row = idx / cols;
            uint col = idx % cols;
            uint base = row * cols;

            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float v = x[base + c];
                sumSq += v * v;
            }
            float invRms = 1.0f / sqrt(sumSq / (float)cols + eps);

            float normalized = x[idx] * invRms;
            dgammaAcc[idx] = d[idx] * normalized;

            float dot = 0.0f;
            for (uint c = 0; c < cols; ++c)
                dot += d[base + c] * gamma[c] * x[base + c];

            float invRms3 = invRms * invRms * invRms;
            dx[idx] = dResidualIn[idx] + invRms * d[idx] * gamma[col] - x[idx] * invRms3 * dot / (float)cols;
        }

        /* y[j] = scale * sum_i x[i*cols + j] — FC bias gradients. The scale is applied once at
           the end, so the host replay is: accumulate ascending, then multiply. */
        __kernel void col_sum(
            __global const float* x,
            __global float* y,
            const uint rows,
            const uint cols,
            const float scale)
        {
            uint col = get_global_id(0);
            if (col >= cols) return;
            float acc = 0.0f;
            for (uint r = 0; r < rows; ++r)
                acc += x[r * cols + col];
            y[col] = acc * scale;
        }

        /* Activation-level BF16 variants of the three backward kernels (#1149): storage is
           BF16 (ushort), accumulation stays F32. Opt-in only; not the default lane. */
        __kernel void gelu_backward_bf16_act(
            __global const ushort* d,
            __global const ushort* act,
            __global ushort* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float dv = BF16_TO_F32(d[idx]);
            float v = BF16_TO_F32(act[idx]);
            float invSqrt2 = 0.7071067811865475f;
            float invSqrt2Pi = 0.3989422804014327f;
            float cdf = 0.5f * (1.0f + erf(v * invSqrt2));
            float pdf = exp(-0.5f * v * v) * invSqrt2Pi;
            float out = (cdf + v * pdf) * dv;
            y[idx] = (ushort)(as_uint(out) >> 16);
        }

        __kernel void layer_norm_backward_bf16_act(
            __global const ushort* d,
            __global const ushort* x,
            __global const float* gamma,
            __global ushort* dx,
            __global float* dgammaAcc,
            __global float* dbetaAcc,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint idx = get_global_id(0);
            uint total = rows * cols;
            if (idx >= total) return;
            uint row = idx / cols;
            uint col = idx % cols;
            uint base = row * cols;

            float mean = 0.0f;
            for (uint c = 0; c < cols; ++c) mean += BF16_TO_F32(x[base + c]);
            mean /= (float)cols;
            float var = 0.0f;
            for (uint c = 0; c < cols; ++c) {
                float diff = BF16_TO_F32(x[base + c]) - mean;
                var += diff * diff;
            }
            var /= (float)cols;
            float invStd = 1.0f / sqrt(var + eps);

            float normalized = (BF16_TO_F32(x[idx]) - mean) * invStd;
            float dv = BF16_TO_F32(d[idx]);
            dgammaAcc[idx] = dv * normalized;
            dbetaAcc[idx] = dv;

            float meanD = 0.0f;
            float meanDNorm = 0.0f;
            for (uint c = 0; c < cols; ++c) {
                float nrm = (BF16_TO_F32(x[base + c]) - mean) * invStd;
                float dd = BF16_TO_F32(d[base + c]);
                meanD += dd;
                meanDNorm += dd * nrm;
            }
            meanD /= (float)cols;
            meanDNorm /= (float)cols;

            float out = (gamma[col] * invStd) * (dv - meanD - normalized * meanDNorm);
            dx[idx] = (ushort)(as_uint(out) >> 16);
        }

        __kernel void col_sum_bf16_act(
            __global const ushort* x,
            __global float* y,
            const uint rows,
            const uint cols,
            const float scale)
        {
            uint col = get_global_id(0);
            if (col >= cols) return;
            float acc = 0.0f;
            for (uint r = 0; r < rows; ++r)
                acc += BF16_TO_F32(x[r * cols + col]);
            y[col] = acc * scale;
        }

        /* y[i] = value — zeroing the dX workspace before the three branch launches of
           conv2d_backward_input accumulate into it. */
        __kernel void fill(
            __global float* y,
            const float value,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = value;
        }

        /* y[i] = x[i] * scale. Used for LoRA delta scaling. */
        __kernel void scale(
            __global const float* x,
            __global float* y,
            const float s,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = x[idx] * s;
        }

        /* y[i] = a[i] * b[i]. Elementwise multiply. */
        __kernel void mul(
            __global const float* a,
            __global const float* b,
            __global float* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = a[idx] * b[idx];
        }

        /* y[i] += x[i] * scale. Fused LoRA epilogue (issue #1462): replaces Scale+Add. */
        __kernel void add_scaled(
            __global const float* x,
            __global float* y,
            const float s,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] += x[idx] * s;
        }

        /* Softmax cross-entropy input gradient: dZ[i,c] = (p[i,c] - onehot[i,c]) * scale,
           with the row maximum subtracted before exponentiation (matches SilkLoss.InputGradient
           and CrossEntropyLoss's mean reduction). One work item per sample row. */
        __kernel void softmax_cross_entropy_backward(
            __global const float* logits,
            __global const int* labels,
            __global float* dZ,
            const uint n,
            const uint numClasses,
            const float scale,
            const int ignoreIndex)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            uint base = i * numClasses;
            int label = labels[i];
            if (label == ignoreIndex)
            {
                for (uint c = 0u; c < numClasses; ++c)
                    dZ[base + c] = 0.0f;
                return;
            }
            float mx = logits[base];
            for (uint c = 1u; c < numClasses; ++c)
                mx = fmax(mx, logits[base + c]);
            float sum = 0.0f;
            for (uint c = 0u; c < numClasses; ++c)
                sum += exp(logits[base + c] - mx);
            for (uint c = 0u; c < numClasses; ++c)
            {
                float p = exp(logits[base + c] - mx) / sum;
                float onehot = (c == (uint)label) ? 1.0f : 0.0f;
                dZ[base + c] = (p - onehot) * scale;
            }
        }

        /* Chunked cross-entropy pass 1: merge this vocab chunk's local max/sumexp into per-row
           global accumulators (online log-sum-exp merge). Caller initializes rowMax to -INFINITY
           and rowSumExp to 0 before the first chunk. One work item per sample row. */
        __kernel void chunked_cross_entropy_max_sumexp(
            __global const float* logitsChunk,
            __global const int* labels,
            __global float* rowMax,
            __global float* rowSumExp,
            const uint n,
            const uint chunkSize,
            const int ignoreIndex)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            int label = labels[i];
            if (label == ignoreIndex) return;
            uint base = i * chunkSize;

            float localMax = -INFINITY;
            for (uint c = 0u; c < chunkSize; ++c)
                localMax = fmax(localMax, logitsChunk[base + c]);

            float localSum = 0.0f;
            for (uint c = 0u; c < chunkSize; ++c)
                localSum += exp(logitsChunk[base + c] - localMax);

            float globalMax = rowMax[i];
            float globalSum = rowSumExp[i];
            float newMax = fmax(globalMax, localMax);
            float merged = globalSum * exp(globalMax - newMax) + localSum * exp(localMax - newMax);
            rowMax[i] = newMax;
            rowSumExp[i] = merged;
        }

        /* Chunked cross-entropy pass 2: write dZ chunk and the per-row loss contribution using
           finalized global max/sumexp. Only the chunk containing the label writes rowLoss[i].
           Ignored rows get zero dZ and zero loss. One work item per sample row. */
        __kernel void chunked_cross_entropy_backward_chunk(
            __global const float* logitsChunk,
            __global const int* labels,
            __global float* dZChunk,
            __global const float* rowMax,
            __global const float* rowSumExp,
            __global float* rowLoss,
            const uint n,
            const uint chunkStart,
            const uint chunkSize,
            const float scale,
            const int ignoreIndex)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            uint base = i * chunkSize;
            int label = labels[i];
            if (label == ignoreIndex)
            {
                for (uint c = 0u; c < chunkSize; ++c)
                    dZChunk[base + c] = 0.0f;
                rowLoss[i] = 0.0f;
                return;
            }

            float mx = rowMax[i];
            float sum = rowSumExp[i];
            int labelInChunk = (label >= (int)chunkStart && label < (int)(chunkStart + chunkSize)) ? 1 : 0;
            uint labelOffset = (uint)(label - (int)chunkStart);

            for (uint c = 0u; c < chunkSize; ++c)
            {
                float p = exp(logitsChunk[base + c] - mx) / sum;
                float onehot = (labelInChunk == 1 && c == labelOffset) ? 1.0f : 0.0f;
                dZChunk[base + c] = (p - onehot) * scale;
            }

            if (labelInChunk == 1)
                rowLoss[i] = -(logitsChunk[base + labelOffset] - mx - log(sum));
        }

        /* Chunked cross-entropy loss-only pass 2: accumulates per-row loss for the chunk
           containing the label using finalized global max/sumexp. Unlike the backward-chunk
           kernel, this does not write dZ/dLogits and does no softmax-gradient work. Caller
           initializes rowMax/rowSumExp via pass 1 and rowLoss to 0 before the first chunk.
           One work item per sample row. */
        __kernel void chunked_cross_entropy_loss_chunk(
            __global const float* logitsChunk,
            __global const int* labels,
            __global const float* rowMax,
            __global const float* rowSumExp,
            __global float* rowLoss,
            const uint n,
            const uint chunkStart,
            const uint chunkSize,
            const int ignoreIndex)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            int label = labels[i];
            if (label == ignoreIndex)
            {
                rowLoss[i] = 0.0f;
                return;
            }

            int labelInChunk = (label >= (int)chunkStart && label < (int)(chunkStart + chunkSize)) ? 1 : 0;
            if (labelInChunk == 0) return;

            uint base = i * chunkSize;
            uint labelOffset = (uint)(label - (int)chunkStart);
            float mx = rowMax[i];
            float sum = rowSumExp[i];
            rowLoss[i] = -(logitsChunk[base + labelOffset] - mx - log(sum));
        }

        /* dW[oc, ic, kh, kw] = sum over (n, oh, ow) of dA[n, oc, oh, ow] * X[n, ic, ih, iw],
           ih = oh*strideH - padTop + kh, iw = ow*strideW - padLeft + kw. Same NCHW layout,
           stride/pad/groups geometry and weight layout ((oc*inCperGroup + icg)*kH*kW + ...) as
           the forward conv2d. Not a GEMM — the reduction domain shifts per kernel position —
           so it is a direct kernel; one work-item per weight element. */
        __kernel void conv2d_backward_weight(
            __global const float* dA,
            __global const float* input,
            __global float* dW,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint idx = get_global_id(0);
            uint total = outC * inCperGroup * kH * kW;
            if (idx >= total) return;
            uint kw2 = idx % kW;
            uint tmp = idx / kW;
            uint kh2 = tmp % kH;
            tmp = tmp / kH;
            uint icg = tmp % inCperGroup;
            tmp = tmp / inCperGroup;
            uint oc = tmp;
            uint g = oc / outCperGroup;
            uint ic = g * inCperGroup + icg;
            uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh2 * kW + kw2;

            float acc = 0.0f;
            for (uint n = 0; n < N; ++n)
            {
                for (uint oh = 0; oh < oH; ++oh)
                {
                    int ih = (int)(oh * strideH) - (int)padTop + (int)kh2;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint ow = 0; ow < oW; ++ow)
                    {
                        int iw = (int)(ow * strideW) - (int)padLeft + (int)kw2;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint iIdx = ((n * C + ic) * H + (uint)ih) * W + (uint)iw;
                        acc += dA[dIdx] * input[iIdx];
                    }
                }
            }
            dW[wIdx] = acc;
        }

        /* dX[n, ic, ih, iw] = sum over (oc of ic's group, kh, kw) of dA[n, oc, oh, ow] *
           W[oc, icg, kh, kw], where oh is the output position that maps back to ih: oh*strideH
           - padTop + kh == ih, i.e. oh = (ih + padTop - kh) / strideH when it divides evenly.
           ACCUMULATES: the text CNN launches it once per branch, so the caller zeroes dX
           first (fill) and the three launches sum. */
        __kernel void conv2d_int8(
            __global const float* input,
            __global const char* weight,
            __global const float* wscale,
            __global const float* bias,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint groups, const uint hasBias,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * outC * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint oc = tmp % outC;
            uint n = tmp / outC;

            uint inC = C;
            uint inCperGroup = inC / groups;
            uint outCperGroup = outC / groups;
            uint g = oc / outCperGroup;

            float acc = 0.0f;
            for (uint icg = 0; icg < inCperGroup; ++icg)
            {
                uint ic = g * inCperGroup + icg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ih = (int)(oh * strideH + kh) - (int)padTop;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int iw = (int)(ow * strideW + kw) - (int)padLeft;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint inIdx = ((n * inC + ic) * H + (uint)ih) * W + (uint)iw;
                        uint wIdx = ((oc * inCperGroup + icg) * kH + kh) * kW + kw;
                        acc += input[inIdx] * ((float)weight[wIdx]) * wscale[wIdx >> 5];
                    }
                }
            }
            if (hasBias != 0u)
                acc += bias[oc];
            uint outIdx = ((n * outC + oc) * oH + oh) * oW + ow;
            output[outIdx] = acc;
        }

        __kernel void conv2d_int4(
            __global const float* input,
            __global const uchar* weight,
            __global const float* wscale,
            __global const float* bias,
            __global float* output,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padBottom, const uint padLeft, const uint padRight,
            const uint groups, const uint hasBias,
            const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * outC * oH * oW;
            if (idx >= total) return;
            uint ow = idx % oW;
            uint tmp = idx / oW;
            uint oh = tmp % oH;
            tmp = tmp / oH;
            uint oc = tmp % outC;
            uint n = tmp / outC;

            uint inC = C;
            uint inCperGroup = inC / groups;
            uint outCperGroup = outC / groups;
            uint g = oc / outCperGroup;

            float acc = 0.0f;
            for (uint icg = 0; icg < inCperGroup; ++icg)
            {
                uint ic = g * inCperGroup + icg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ih = (int)(oh * strideH + kh) - (int)padTop;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int iw = (int)(ow * strideW + kw) - (int)padLeft;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint inIdx = ((n * inC + ic) * H + (uint)ih) * W + (uint)iw;
                        uint wIdx = ((oc * inCperGroup + icg) * kH + kh) * kW + kw;
                        uchar byteVal = weight[wIdx >> 1];
                        uint nib = ((wIdx & 1u) == 0u) ? (byteVal & 0xFu) : ((byteVal >> 4) & 0xFu);
                        int q = (nib >= 8u) ? ((int)nib - 16) : (int)nib;
                        acc += input[inIdx] * ((float)q * wscale[wIdx >> 5]);
                    }
                }
            }
            if (hasBias != 0u)
                acc += bias[oc];
            uint outIdx = ((n * outC + oc) * oH + oh) * oW + ow;
            output[outIdx] = acc;
        }

        __kernel void conv2d_backward_input(
            __global const float* dA,
            __global const float* weight,
            __global float* dX,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * H * W;
            if (idx >= total) return;
            uint iw = idx % W;
            uint tmp = idx / W;
            uint ih = tmp % H;
            tmp = tmp / H;
            uint ic = tmp % C;
            tmp = tmp / C;
            uint n = tmp;

            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint g = ic / inCperGroup;
            uint icg = ic - g * inCperGroup;

            float acc = 0.0f;
            for (uint ocg = 0; ocg < outCperGroup; ++ocg)
            {
                uint oc = g * outCperGroup + ocg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ohRaw = (int)ih + (int)padTop - (int)kh;
                    if (ohRaw < 0 || ohRaw % strideH != 0) continue;
                    uint oh = (uint)ohRaw / strideH;
                    if (oh >= oH) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int owRaw = (int)iw + (int)padLeft - (int)kw;
                        if (owRaw < 0 || owRaw % strideW != 0) continue;
                        uint ow = (uint)owRaw / strideW;
                        if (ow >= oW) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh * kW + kw;
                        acc += dA[dIdx] * weight[wIdx];
                    }
                }
            }
            dX[idx] += acc;
        }

        __kernel void conv2d_backward_input_int8(
            __global const float* dA,
            __global const char* weight,
            __global const float* wscale,
            __global float* dX,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * H * W;
            if (idx >= total) return;
            uint iw = idx % W;
            uint tmp = idx / W;
            uint ih = tmp % H;
            tmp = tmp / H;
            uint ic = tmp % C;
            tmp = tmp / C;
            uint n = tmp;

            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint g = ic / inCperGroup;
            uint icg = ic - g * inCperGroup;

            float acc = 0.0f;
            for (uint ocg = 0; ocg < outCperGroup; ++ocg)
            {
                uint oc = g * outCperGroup + ocg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ohRaw = (int)ih + (int)padTop - (int)kh;
                    if (ohRaw < 0 || ohRaw % strideH != 0) continue;
                    uint oh = (uint)ohRaw / strideH;
                    if (oh >= oH) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int owRaw = (int)iw + (int)padLeft - (int)kw;
                        if (owRaw < 0 || owRaw % strideW != 0) continue;
                        uint ow = (uint)owRaw / strideW;
                        if (ow >= oW) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh * kW + kw;
                        acc += dA[dIdx] * ((float)weight[wIdx]) * wscale[wIdx >> 5];
                    }
                }
            }
            dX[idx] += acc;
        }

        __kernel void conv2d_backward_input_int4(
            __global const float* dA,
            __global const uchar* weight,
            __global const float* wscale,
            __global float* dX,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * H * W;
            if (idx >= total) return;
            uint iw = idx % W;
            uint tmp = idx / W;
            uint ih = tmp % H;
            tmp = tmp / H;
            uint ic = tmp % C;
            tmp = tmp / C;
            uint n = tmp;

            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint g = ic / inCperGroup;
            uint icg = ic - g * inCperGroup;

            float acc = 0.0f;
            for (uint ocg = 0; ocg < outCperGroup; ++ocg)
            {
                uint oc = g * outCperGroup + ocg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ohRaw = (int)ih + (int)padTop - (int)kh;
                    if (ohRaw < 0 || ohRaw % strideH != 0) continue;
                    uint oh = (uint)ohRaw / strideH;
                    if (oh >= oH) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int owRaw = (int)iw + (int)padLeft - (int)kw;
                        if (owRaw < 0 || owRaw % strideW != 0) continue;
                        uint ow = (uint)owRaw / strideW;
                        if (ow >= oW) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh * kW + kw;
                        uchar byteVal = weight[wIdx >> 1];
                        uint nib = ((wIdx & 1u) == 0u) ? (byteVal & 0xFu) : ((byteVal >> 4) & 0xFu);
                        int q = (nib >= 8u) ? ((int)nib - 16) : (int)nib;
                        acc += dA[dIdx] * ((float)q * wscale[wIdx >> 5]);
                    }
                }
            }
            dX[idx] += acc;
        }

        /* BF16 weight variants for conv backward: dW accumulated in F32, weights stored BF16/F16. */
        __kernel void conv2d_backward_weight_bf16(
            __global const float* dA,
            __global const float* input,
            __global float* dW,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint idx = get_global_id(0);
            uint total = outC * inCperGroup * kH * kW;
            if (idx >= total) return;
            uint kw2 = idx % kW;
            uint tmp = idx / kW;
            uint kh2 = tmp % kH;
            tmp = tmp / kH;
            uint icg = tmp % inCperGroup;
            tmp = tmp / inCperGroup;
            uint oc = tmp;
            uint g = oc / outCperGroup;
            uint ic = g * inCperGroup + icg;
            uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh2 * kW + kw2;
            float acc = 0.0f;
            for (uint n = 0; n < N; ++n)
            {
                for (uint oh = 0; oh < oH; ++oh)
                {
                    int ih = (int)(oh * strideH) - (int)padTop + (int)kh2;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint ow = 0; ow < oW; ++ow)
                    {
                        int iw = (int)(ow * strideW) - (int)padLeft + (int)kw2;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint iIdx = ((n * C + ic) * H + (uint)ih) * W + (uint)iw;
                        acc += dA[dIdx] * input[iIdx];
                    }
                }
            }
            dW[wIdx] = acc;
        }

        __kernel void conv2d_backward_weight_f16(
            __global const float* dA,
            __global const float* input,
            __global float* dW,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint idx = get_global_id(0);
            uint total = outC * inCperGroup * kH * kW;
            if (idx >= total) return;
            uint kw2 = idx % kW;
            uint tmp = idx / kW;
            uint kh2 = tmp % kH;
            tmp = tmp / kH;
            uint icg = tmp % inCperGroup;
            tmp = tmp / inCperGroup;
            uint oc = tmp;
            uint g = oc / outCperGroup;
            uint ic = g * inCperGroup + icg;
            uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh2 * kW + kw2;
            float acc = 0.0f;
            for (uint n = 0; n < N; ++n)
            {
                for (uint oh = 0; oh < oH; ++oh)
                {
                    int ih = (int)(oh * strideH) - (int)padTop + (int)kh2;
                    if (ih < 0 || ih >= (int)H) continue;
                    for (uint ow = 0; ow < oW; ++ow)
                    {
                        int iw = (int)(ow * strideW) - (int)padLeft + (int)kw2;
                        if (iw < 0 || iw >= (int)W) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint iIdx = ((n * C + ic) * H + (uint)ih) * W + (uint)iw;
                        acc += dA[dIdx] * input[iIdx];
                    }
                }
            }
            dW[wIdx] = acc;
        }

        __kernel void conv2d_backward_input_bf16(
            __global const float* dA,
            __global const ushort* weight,
            __global float* dX,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * H * W;
            if (idx >= total) return;
            uint iw = idx % W;
            uint tmp = idx / W;
            uint ih = tmp % H;
            tmp = tmp / H;
            uint ic = tmp % C;
            tmp = tmp / C;
            uint n = tmp;
            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint g = ic / inCperGroup;
            uint icg = ic - g * inCperGroup;
            float acc = 0.0f;
            for (uint ocg = 0; ocg < outCperGroup; ++ocg)
            {
                uint oc = g * outCperGroup + ocg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ohRaw = (int)ih + (int)padTop - (int)kh;
                    if (ohRaw < 0 || ohRaw % strideH != 0) continue;
                    uint oh = (uint)ohRaw / strideH;
                    if (oh >= oH) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int owRaw = (int)iw + (int)padLeft - (int)kw;
                        if (owRaw < 0 || owRaw % strideW != 0) continue;
                        uint ow = (uint)owRaw / strideW;
                        if (ow >= oW) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh * kW + kw;
                        acc += dA[dIdx] * BF16_TO_F32(weight[wIdx]);
                    }
                }
            }
            dX[idx] += acc;
        }

        __kernel void conv2d_backward_input_f16(
            __global const float* dA,
            __global const half* weight,
            __global float* dX,
            const uint N, const uint C, const uint H, const uint W,
            const uint outC, const uint kH, const uint kW,
            const uint strideH, const uint strideW,
            const uint padTop, const uint padLeft,
            const uint groups, const uint oH, const uint oW)
        {
            uint idx = get_global_id(0);
            uint total = N * C * H * W;
            if (idx >= total) return;
            uint iw = idx % W;
            uint tmp = idx / W;
            uint ih = tmp % H;
            tmp = tmp / H;
            uint ic = tmp % C;
            tmp = tmp / C;
            uint n = tmp;
            uint inCperGroup = C / groups;
            uint outCperGroup = outC / groups;
            uint g = ic / inCperGroup;
            uint icg = ic - g * inCperGroup;
            float acc = 0.0f;
            for (uint ocg = 0; ocg < outCperGroup; ++ocg)
            {
                uint oc = g * outCperGroup + ocg;
                for (uint kh = 0; kh < kH; ++kh)
                {
                    int ohRaw = (int)ih + (int)padTop - (int)kh;
                    if (ohRaw < 0 || ohRaw % strideH != 0) continue;
                    uint oh = (uint)ohRaw / strideH;
                    if (oh >= oH) continue;
                    for (uint kw = 0; kw < kW; ++kw)
                    {
                        int owRaw = (int)iw + (int)padLeft - (int)kw;
                        if (owRaw < 0 || owRaw % strideW != 0) continue;
                        uint ow = (uint)owRaw / strideW;
                        if (ow >= oW) continue;
                        uint dIdx = ((n * outC + oc) * oH + oh) * oW + ow;
                        uint wIdx = ((oc * inCperGroup) + icg) * kH * kW + kh * kW + kw;
                        acc += dA[dIdx] * vload_half((size_t)wIdx, (__global const half*)weight);
                    }
                }
            }
            dX[idx] += acc;
        }
        /* db[oc] = sum over (n, oh, ow) of dA[n, oc, oh, ow]. */
        __kernel void conv2d_backward_bias(
            __global const float* dA,
            __global float* db,
            const uint N, const uint outC, const uint oH, const uint oW)
        {
            uint oc = get_global_id(0);
            if (oc >= outC) return;
            float acc = 0.0f;
            for (uint n = 0; n < N; ++n)
                for (uint i = 0; i < oH * oW; ++i)
                    acc += dA[(n * outC + oc) * oH * oW + i];
            db[oc] = acc;
        }

        /* Fused Adam step (beta1 = 0.9, beta2 = 0.999, eps = 1e-8 — the constants the host
           AdamState uses). bc1/bc2 are the bias corrections 1-beta^t, precomputed host-side so
           the kernel stays elementwise. Gradients arrive already batch-averaged. */
        __kernel void adam_update(
            __global float* w,
            __global const float* g,
            __global float* m,
            __global float* v,
            const float lr,
            const float bc1,
            const float bc2,
            const float eps,
            const float weightDecay,
            const uint n)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            float grad = g[i];
            float m1 = 0.9f * m[i] + 0.1f * grad;
            float v1 = 0.999f * v[i] + 0.001f * grad * grad;
            m[i] = m1;
            v[i] = v1;
            /* The zero-decay branch repeats the pre-#956 expression verbatim: an unconditional
               `update + 0 * w` would reassociate the lr multiply and move every classifier weight
               by an ulp. */
            if (weightDecay != 0.0f)
                w[i] -= lr * ((m1 / bc1) / (sqrt(v1 / bc2) + eps) + weightDecay * w[i]);
            else
                w[i] -= lr * (m1 / bc1) / (sqrt(v1 / bc2) + eps);
        }

        /* BF16 in-place Adam step: weights are BF16 storage, gradients/moments F32. */
        __kernel void adam_update_bf16(
            __global ushort* w,
            __global const float* g,
            __global float* m,
            __global float* v,
            const float lr,
            const float bc1,
            const float bc2,
            const float eps,
            const float weightDecay,
            const uint n)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            float wi = BF16_TO_F32(w[i]);
            float grad = g[i];
            float m1 = 0.9f * m[i] + 0.1f * grad;
            float v1 = 0.999f * v[i] + 0.001f * grad * grad;
            m[i] = m1;
            v[i] = v1;
            float newW;
            if (weightDecay != 0.0f)
                newW = wi - lr * ((m1 / bc1) / (sqrt(v1 / bc2) + eps) + weightDecay * wi);
            else
                newW = wi - lr * (m1 / bc1) / (sqrt(v1 / bc2) + eps);
            w[i] = F32_TO_BF16(newW);
        }

        /* Decode (single-query) GQA attention. q: [numHeads*headDim], kCache/vCache: [kvLen, numKvHeads*headDim].
           One work-group per query head; kvLen is split across the group's lanes and the per-lane
           online-softmax partials (mx, sum, accv[]) are merged with the associative combination, so
           the device is no longer limited to one thread per head. */
        __kernel void decode_gqa_attention(
            __global const float* q,
            __global const float* kCache,
            __global const float* vCache,
            __global float* out,
            const uint kvLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale,
            const uint kvStart)
        {
            uint h = get_group_id(0);
            if (h >= numHeads) return;

            uint lid = get_local_id(0);
            uint gsize = get_local_size(0);

            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dkv = numKvHeads * headDim;
            uint qBase = h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;

            __local float lmx[ATTNGROUP];
            __local float lsum[ATTNGROUP];
            __local float laccv[ATTNGROUP * MAXHEADDIM];

            // Per-lane online-softmax partial (same ascending-j / ascending-d order as before).
            float mx = -INFINITY;
            float sum = 0.0f;
            float accv[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
                accv[d] = 0.0f;

            for (uint j = kvStart + lid; j < kvLen; j += gsize)
            {
                float acc = 0.0f;
                uint kBase = j * Dkv + kBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    acc += q[qBase + d] * kCache[kBase + d];
                float s = acc * scale;

                if (s > mx)
                {
                    if (mx != -INFINITY)
                    {
                        float corr = exp(mx - s);
                        sum *= corr;
                        for (uint d = 0; d < headDim; ++d)
                            accv[d] *= corr;
                    }
                    mx = s;
                }

                float w = exp(s - mx);
                sum += w;
                uint vBase = j * Dkv + vBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    accv[d] += w * vCache[vBase + d];
            }

            lmx[lid] = mx;
            lsum[lid] = sum;
            for (uint d = 0; d < headDim; ++d)
                laccv[lid * MAXHEADDIM + d] = accv[d];
            barrier(CLK_LOCAL_MEM_FENCE);

            // Merge partials: associative online-softmax combination.
            for (uint stride = gsize / 2; stride > 0; stride >>= 1)
            {
                if (lid < stride)
                {
                    uint other = lid + stride;
                    float mx_a = lmx[lid];
                    float mx_b = lmx[other];
                    float mx_new = mx_a > mx_b ? mx_a : mx_b;

                    float corr_a = (mx_a == -INFINITY) ? 0.0f : exp(mx_a - mx_new);
                    float corr_b = (mx_b == -INFINITY) ? 0.0f : exp(mx_b - mx_new);

                    float sum_new = lsum[lid] * corr_a + lsum[other] * corr_b;
                    for (uint d = 0; d < headDim; ++d)
                        laccv[lid * MAXHEADDIM + d] =
                            laccv[lid * MAXHEADDIM + d] * corr_a +
                            laccv[other * MAXHEADDIM + d] * corr_b;

                    lmx[lid] = mx_new;
                    lsum[lid] = sum_new;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (lid == 0)
            {
                float mx_final = lmx[0];
                float sum_final = lsum[0];
                if (mx_final == -INFINITY || sum_final == 0.0f)
                {
                    for (uint d = 0; d < headDim; ++d)
                        out[qBase + d] = 0.0f;
                }
                else
                {
                    float invSum = 1.0f / sum_final;
                    for (uint d = 0; d < headDim; ++d)
                        out[qBase + d] = laccv[0 * MAXHEADDIM + d] * invSum;
                }
            }
        }

        /* Flash-decoding (kv-split + reduction) for long-context decode attention (#1497).
           Split kvLen into numChunks across work-groups per head. Each work-group computes a
           partial online-softmax (mx, sum, accv[]) over its chunk; a separate reduction kernel
           merges partials into the final normalized context. Partial+reduce may differ by a few
           ULP from the single-pass decode_gqa_attention due to floating-point reduction order. */
        __kernel void decode_gqa_attention_splitkv_partial(
            __global const float* q,
            __global const float* kCache,
            __global const float* vCache,
            __global float* partialMx,
            __global float* partialSum,
            __global float* partialAccv,
            const uint kvLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const float scale,
            const uint kvChunkSize,
            const uint numChunks,
            const uint kvStart)
        {
            uint gid = get_group_id(0);
            uint h = gid / numChunks;
            uint cIdx = gid % numChunks;
            if (h >= numHeads) return;

            uint lid = get_local_id(0);
            uint gsize = get_local_size(0);

            uint repeat = numHeads / numKvHeads;
            uint kvHead = h / repeat;

            uint Dkv = numKvHeads * headDim;
            uint qBase = h * headDim;
            uint kBaseHead = kvHead * headDim;
            uint vBaseHead = kvHead * headDim;
            uint partialBase = h * numChunks + cIdx;
            uint partialAccvBase = partialBase * MAXHEADDIM;

            __local float lmx[ATTNGROUP];
            __local float lsum[ATTNGROUP];
            __local float laccv[ATTNGROUP * MAXHEADDIM];

            float mx = -INFINITY;
            float sum = 0.0f;
            float accv[MAXHEADDIM];
            for (uint d = 0; d < headDim; ++d)
                accv[d] = 0.0f;

            uint chunkStart = cIdx * kvChunkSize;
            if (chunkStart < kvStart) chunkStart = kvStart;
            uint chunkEnd = cIdx * kvChunkSize + kvChunkSize;
            if (chunkEnd > kvLen) chunkEnd = kvLen;

            for (uint j = chunkStart + lid; j < chunkEnd; j += gsize)
            {
                float acc = 0.0f;
                uint kBase = j * Dkv + kBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    acc += q[qBase + d] * kCache[kBase + d];
                float s = acc * scale;

                if (s > mx)
                {
                    if (mx != -INFINITY)
                    {
                        float corr = exp(mx - s);
                        sum *= corr;
                        for (uint d = 0; d < headDim; ++d)
                            accv[d] *= corr;
                    }
                    mx = s;
                }

                float w = exp(s - mx);
                sum += w;
                uint vBase = j * Dkv + vBaseHead;
                for (uint d = 0; d < headDim; ++d)
                    accv[d] += w * vCache[vBase + d];
            }

            lmx[lid] = mx;
            lsum[lid] = sum;
            for (uint d = 0; d < headDim; ++d)
                laccv[lid * MAXHEADDIM + d] = accv[d];
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint stride = gsize / 2; stride > 0; stride >>= 1)
            {
                if (lid < stride)
                {
                    uint other = lid + stride;
                    float mx_a = lmx[lid];
                    float mx_b = lmx[other];
                    float mx_new = mx_a > mx_b ? mx_a : mx_b;

                    float corr_a = (mx_a == -INFINITY) ? 0.0f : exp(mx_a - mx_new);
                    float corr_b = (mx_b == -INFINITY) ? 0.0f : exp(mx_b - mx_new);

                    float sum_new = lsum[lid] * corr_a + lsum[other] * corr_b;
                    for (uint d = 0; d < headDim; ++d)
                        laccv[lid * MAXHEADDIM + d] =
                            laccv[lid * MAXHEADDIM + d] * corr_a +
                            laccv[other * MAXHEADDIM + d] * corr_b;

                    lmx[lid] = mx_new;
                    lsum[lid] = sum_new;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (lid == 0)
            {
                partialMx[partialBase] = lmx[0];
                partialSum[partialBase] = lsum[0];
                for (uint d = 0; d < headDim; ++d)
                    partialAccv[partialAccvBase + d] = laccv[0 * MAXHEADDIM + d];
            }
        }

        __kernel void decode_gqa_attention_splitkv_reduce(
            __global const float* partialMx,
            __global const float* partialSum,
            __global const float* partialAccv,
            __global float* out,
            const uint numHeads,
            const uint headDim,
            const uint numChunks)
        {
            uint h = get_group_id(0);
            if (h >= numHeads) return;
            uint lid = get_local_id(0);
            uint gsize = get_local_size(0);

            for (uint d = lid; d < headDim; d += gsize)
            {
                float mx = -INFINITY;
                float sum = 0.0f;
                float accv_d = 0.0f;

                for (uint cIdx = 0; cIdx < numChunks; ++cIdx)
                {
                    uint partialBase = h * numChunks + cIdx;
                    float mx_b = partialMx[partialBase];
                    float sum_b = partialSum[partialBase];
                    if (mx_b == -INFINITY || sum_b == 0.0f)
                        continue;

                    float mx_new = mx > mx_b ? mx : mx_b;
                    float corr_a = (mx == -INFINITY) ? 0.0f : exp(mx - mx_new);
                    float corr_b = exp(mx_b - mx_new);

                    sum = sum * corr_a + sum_b * corr_b;
                    accv_d = accv_d * corr_a + partialAccv[partialBase * MAXHEADDIM + d] * corr_b;
                    mx = mx_new;
                }

                uint outBase = h * headDim;
                out[outBase + d] = (mx == -INFINITY || sum == 0.0f) ? 0.0f : accv_d / sum;
            }
        }

        /* SpaceOps (#1903): per-row k-th nearest squared Euclidean distance from a row-major Gram matrix.
           One work-item per row. Heap buffer is [n*k] floats (global). */
        __kernel void knn_kth_sqeuclid_from_gram(
            __global const float* gram,
            __global float* out,
            __global float* heap,
            const uint n,
            const uint k)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            uint base = i * k;
            uint count = 0;
            float gii = gram[i * n + i];
            for (uint j = 0; j < n; j++)
            {
                if (j == i) continue;
                float gjj = gram[j * n + j];
                float gij = gram[i * n + j];
                float v = gii + gjj - 2.0f * gij;
                if (v < 0.0f) v = 0.0f;
                if (count < k)
                {
                    uint idx = count++;
                    heap[base + idx] = v;
                    while (idx > 0)
                    {
                        uint parent = (idx - 1) / 2;
                        float a = heap[base + idx];
                        float b = heap[base + parent];
                        if (a <= b) break;
                        heap[base + idx] = b;
                        heap[base + parent] = a;
                        idx = parent;
                    }
                }
                else if (v < heap[base])
                {
                    heap[base] = v;
                    uint idx = 0;
                    while (1)
                    {
                        uint left = idx * 2 + 1;
                        if (left >= k) break;
                        uint largest = left;
                        uint right = left + 1;
                        if (right < k && heap[base + right] > heap[base + left]) largest = right;
                        if (heap[base + idx] >= heap[base + largest]) break;
                        float tmp = heap[base + idx];
                        heap[base + idx] = heap[base + largest];
                        heap[base + largest] = tmp;
                        idx = largest;
                    }
                }
            }
            out[i] = (count == k) ? heap[base] : 0.0f;
        }

        /* SpaceOps (#1903): per-row k-th nearest cosine distance from a row-major Gram matrix.
           One work-item per row. Heap buffer is [n*k] floats (global). */
        __kernel void knn_kth_cosine_from_gram(
            __global const float* gram,
            __global float* out,
            __global float* heap,
            const uint n,
            const uint k)
        {
            uint i = get_global_id(0);
            if (i >= n) return;
            uint base = i * k;
            uint count = 0;
            float normI = sqrt(fmax(gram[i * n + i], 0.0f));
            for (uint j = 0; j < n; j++)
            {
                if (j == i) continue;
                float normJ = sqrt(fmax(gram[j * n + j], 0.0f));
                float denom = normI * normJ;
                float cosine = denom <= 1e-24f ? 0.0f : (gram[i * n + j] / denom);
                float v = 1.0f - cosine;
                if (v < 0.0f) v = 0.0f;
                if (count < k)
                {
                    uint idx = count++;
                    heap[base + idx] = v;
                    while (idx > 0)
                    {
                        uint parent = (idx - 1) / 2;
                        float a = heap[base + idx];
                        float b = heap[base + parent];
                        if (a <= b) break;
                        heap[base + idx] = b;
                        heap[base + parent] = a;
                        idx = parent;
                    }
                }
                else if (v < heap[base])
                {
                    heap[base] = v;
                    uint idx = 0;
                    while (1)
                    {
                        uint left = idx * 2 + 1;
                        if (left >= k) break;
                        uint largest = left;
                        uint right = left + 1;
                        if (right < k && heap[base + right] > heap[base + left]) largest = right;
                        if (heap[base + idx] >= heap[base + largest]) break;
                        float tmp = heap[base + idx];
                        heap[base + idx] = heap[base + largest];
                        heap[base + largest] = tmp;
                        idx = largest;
                    }
                }
            }
            out[i] = (count == k) ? heap[base] : 0.0f;
        }
        /* Partial reduction for device-side argmax (#663). Each work-group reduces up to
           256 contiguous elements to one (index, value) pair; the host walks the partials. */
        __kernel void argmax(
            __global const float* input,
            __global int* partialIndex,
            __global float* partialValue,
            const uint n)
        {
            __local float lval[256];
            __local int lidx[256];
            uint lid = get_local_id(0);
            uint gid = get_global_id(0);
            uint lsize = get_local_size(0);

            float bestVal = -INFINITY;
            int bestIdx = -1;
            if (gid < n)
            {
                bestVal = input[gid];
                bestIdx = (int)gid;
            }

            lval[lid] = bestVal;
            lidx[lid] = bestIdx;
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint stride = lsize / 2; stride > 0; stride >>= 1)
            {
                if (lid < stride)
                {
                    if (lval[lid + stride] > lval[lid])
                    {
                        lval[lid] = lval[lid + stride];
                        lidx[lid] = lidx[lid + stride];
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (lid == 0)
            {
                uint gi = get_group_id(0);
                partialIndex[gi] = lidx[0];
                partialValue[gi] = lval[0];
            }
        }

        /* Fused RMSNorm + tied LM head: computes the normalized activation in-place
           into the Row4 GEMV against tokEmbTransposed, using the same RMSNorm
           reduction order as rms_norm and the same Row4 accumulation as gemm_row4. */
                __kernel void rms_norm_lm_head(
            __global const float* x,
            __global const float* gamma,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint lid0 = get_local_id(0);
            uint lid1 = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;

            float normScale = 0.0f;
            if (outRow < aRows)
            {
                uint rbase = outRow * aCols;
                float ssq = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float v = x[rbase + k];
                    ssq += v * v;
                }
                normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            }

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            __local float smem[TILE * ROWSTRIDE];
            for (uint k0 = 0; k0 < aCols; k0 += TILE)
            {
                uint aCol = k0 + lid1;
                uint bRow = k0 + lid0;
                smem[lid0 + lid1 * TILE] =
                    (outRow < aRows && aCol < aCols)
                    ? (x[outRow * aCols + aCol] * normScale * gamma[aCol])
                    : 0.0f;
                for (uint w = 0; w < BLOCK; ++w)
                {
                    uint outCol = colBase + lid1 * BLOCK + w;
                    smem[lid0 + (TILE + lid1 * BLOCK + w) * TILE] =
                        (bRow < aCols && outCol < bCols)
                        ? b[bRow * bCols + outCol]
                        : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                { float av = smem[lid0 + 0 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[0 + (bBase + 0) * TILE]; a1 += av * smem[0 + (bBase + 1) * TILE]; a2 += av * smem[0 + (bBase + 2) * TILE]; a3 += av * smem[0 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 1 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[1 + (bBase + 0) * TILE]; a1 += av * smem[1 + (bBase + 1) * TILE]; a2 += av * smem[1 + (bBase + 2) * TILE]; a3 += av * smem[1 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 2 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[2 + (bBase + 0) * TILE]; a1 += av * smem[2 + (bBase + 1) * TILE]; a2 += av * smem[2 + (bBase + 2) * TILE]; a3 += av * smem[2 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 3 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[3 + (bBase + 0) * TILE]; a1 += av * smem[3 + (bBase + 1) * TILE]; a2 += av * smem[3 + (bBase + 2) * TILE]; a3 += av * smem[3 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 4 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[4 + (bBase + 0) * TILE]; a1 += av * smem[4 + (bBase + 1) * TILE]; a2 += av * smem[4 + (bBase + 2) * TILE]; a3 += av * smem[4 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 5 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[5 + (bBase + 0) * TILE]; a1 += av * smem[5 + (bBase + 1) * TILE]; a2 += av * smem[5 + (bBase + 2) * TILE]; a3 += av * smem[5 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 6 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[6 + (bBase + 0) * TILE]; a1 += av * smem[6 + (bBase + 1) * TILE]; a2 += av * smem[6 + (bBase + 2) * TILE]; a3 += av * smem[6 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 7 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[7 + (bBase + 0) * TILE]; a1 += av * smem[7 + (bBase + 1) * TILE]; a2 += av * smem[7 + (bBase + 2) * TILE]; a3 += av * smem[7 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 8 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[8 + (bBase + 0) * TILE]; a1 += av * smem[8 + (bBase + 1) * TILE]; a2 += av * smem[8 + (bBase + 2) * TILE]; a3 += av * smem[8 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 9 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[9 + (bBase + 0) * TILE]; a1 += av * smem[9 + (bBase + 1) * TILE]; a2 += av * smem[9 + (bBase + 2) * TILE]; a3 += av * smem[9 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 10 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[10 + (bBase + 0) * TILE]; a1 += av * smem[10 + (bBase + 1) * TILE]; a2 += av * smem[10 + (bBase + 2) * TILE]; a3 += av * smem[10 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 11 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[11 + (bBase + 0) * TILE]; a1 += av * smem[11 + (bBase + 1) * TILE]; a2 += av * smem[11 + (bBase + 2) * TILE]; a3 += av * smem[11 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 12 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[12 + (bBase + 0) * TILE]; a1 += av * smem[12 + (bBase + 1) * TILE]; a2 += av * smem[12 + (bBase + 2) * TILE]; a3 += av * smem[12 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 13 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[13 + (bBase + 0) * TILE]; a1 += av * smem[13 + (bBase + 1) * TILE]; a2 += av * smem[13 + (bBase + 2) * TILE]; a3 += av * smem[13 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 14 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[14 + (bBase + 0) * TILE]; a1 += av * smem[14 + (bBase + 1) * TILE]; a2 += av * smem[14 + (bBase + 2) * TILE]; a3 += av * smem[14 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 15 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[15 + (bBase + 0) * TILE]; a1 += av * smem[15 + (bBase + 1) * TILE]; a2 += av * smem[15 + (bBase + 2) * TILE]; a3 += av * smem[15 + (bBase + 3) * TILE]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            uint c0 = colBase + lid1 * BLOCK + 0;
            uint c1 = colBase + lid1 * BLOCK + 1;
            uint c2 = colBase + lid1 * BLOCK + 2;
            uint c3 = colBase + lid1 * BLOCK + 3;
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + lid1 * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        /* Fused GEMM + residual add: row4 GEMM store adds the residual row in place. */

        __kernel void rms_norm_lm_head_bf16(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint lid0 = get_local_id(0);
            uint lid1 = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;

            float normScale = 0.0f;
            if (outRow < aRows)
            {
                uint rbase = outRow * aCols;
                float ssq = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float v = x[rbase + k];
                    ssq += v * v;
                }
                normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            }

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            __local float smem[TILE * ROWSTRIDE];
            for (uint k0 = 0; k0 < aCols; k0 += TILE)
            {
                uint aCol = k0 + lid1;
                uint bRow = k0 + lid0;
                smem[lid0 + lid1 * TILE] =
                    (outRow < aRows && aCol < aCols)
                    ? (x[outRow * aCols + aCol] * normScale * gamma[aCol])
                    : 0.0f;
                for (uint w = 0; w < BLOCK; ++w)
                {
                    uint outCol = colBase + lid1 * BLOCK + w;
                    smem[lid0 + (TILE + lid1 * BLOCK + w) * TILE] =
                        (bRow < aCols && outCol < bCols)
                        ? BF16_TO_F32(b[bRow * bCols + outCol])
                        : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                { float av = smem[lid0 + 0 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[0 + (bBase + 0) * TILE]; a1 += av * smem[0 + (bBase + 1) * TILE]; a2 += av * smem[0 + (bBase + 2) * TILE]; a3 += av * smem[0 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 1 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[1 + (bBase + 0) * TILE]; a1 += av * smem[1 + (bBase + 1) * TILE]; a2 += av * smem[1 + (bBase + 2) * TILE]; a3 += av * smem[1 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 2 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[2 + (bBase + 0) * TILE]; a1 += av * smem[2 + (bBase + 1) * TILE]; a2 += av * smem[2 + (bBase + 2) * TILE]; a3 += av * smem[2 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 3 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[3 + (bBase + 0) * TILE]; a1 += av * smem[3 + (bBase + 1) * TILE]; a2 += av * smem[3 + (bBase + 2) * TILE]; a3 += av * smem[3 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 4 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[4 + (bBase + 0) * TILE]; a1 += av * smem[4 + (bBase + 1) * TILE]; a2 += av * smem[4 + (bBase + 2) * TILE]; a3 += av * smem[4 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 5 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[5 + (bBase + 0) * TILE]; a1 += av * smem[5 + (bBase + 1) * TILE]; a2 += av * smem[5 + (bBase + 2) * TILE]; a3 += av * smem[5 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 6 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[6 + (bBase + 0) * TILE]; a1 += av * smem[6 + (bBase + 1) * TILE]; a2 += av * smem[6 + (bBase + 2) * TILE]; a3 += av * smem[6 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 7 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[7 + (bBase + 0) * TILE]; a1 += av * smem[7 + (bBase + 1) * TILE]; a2 += av * smem[7 + (bBase + 2) * TILE]; a3 += av * smem[7 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 8 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[8 + (bBase + 0) * TILE]; a1 += av * smem[8 + (bBase + 1) * TILE]; a2 += av * smem[8 + (bBase + 2) * TILE]; a3 += av * smem[8 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 9 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[9 + (bBase + 0) * TILE]; a1 += av * smem[9 + (bBase + 1) * TILE]; a2 += av * smem[9 + (bBase + 2) * TILE]; a3 += av * smem[9 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 10 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[10 + (bBase + 0) * TILE]; a1 += av * smem[10 + (bBase + 1) * TILE]; a2 += av * smem[10 + (bBase + 2) * TILE]; a3 += av * smem[10 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 11 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[11 + (bBase + 0) * TILE]; a1 += av * smem[11 + (bBase + 1) * TILE]; a2 += av * smem[11 + (bBase + 2) * TILE]; a3 += av * smem[11 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 12 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[12 + (bBase + 0) * TILE]; a1 += av * smem[12 + (bBase + 1) * TILE]; a2 += av * smem[12 + (bBase + 2) * TILE]; a3 += av * smem[12 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 13 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[13 + (bBase + 0) * TILE]; a1 += av * smem[13 + (bBase + 1) * TILE]; a2 += av * smem[13 + (bBase + 2) * TILE]; a3 += av * smem[13 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 14 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[14 + (bBase + 0) * TILE]; a1 += av * smem[14 + (bBase + 1) * TILE]; a2 += av * smem[14 + (bBase + 2) * TILE]; a3 += av * smem[14 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 15 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[15 + (bBase + 0) * TILE]; a1 += av * smem[15 + (bBase + 1) * TILE]; a2 += av * smem[15 + (bBase + 2) * TILE]; a3 += av * smem[15 + (bBase + 3) * TILE]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            uint c0 = colBase + lid1 * BLOCK + 0;
            uint c1 = colBase + lid1 * BLOCK + 1;
            uint c2 = colBase + lid1 * BLOCK + 2;
            uint c3 = colBase + lid1 * BLOCK + 3;
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + lid1 * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        /* Fused GEMM + residual add: row4 GEMM store adds the residual row in place. */

        __kernel void rms_norm_lm_head_f16(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint lid0 = get_local_id(0);
            uint lid1 = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;

            float normScale = 0.0f;
            if (outRow < aRows)
            {
                uint rbase = outRow * aCols;
                float ssq = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float v = x[rbase + k];
                    ssq += v * v;
                }
                normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            }

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            __local float smem[TILE * ROWSTRIDE];
            for (uint k0 = 0; k0 < aCols; k0 += TILE)
            {
                uint aCol = k0 + lid1;
                uint bRow = k0 + lid0;
                smem[lid0 + lid1 * TILE] =
                    (outRow < aRows && aCol < aCols)
                    ? (x[outRow * aCols + aCol] * normScale * gamma[aCol])
                    : 0.0f;
                for (uint w = 0; w < BLOCK; ++w)
                {
                    uint outCol = colBase + lid1 * BLOCK + w;
                    smem[lid0 + (TILE + lid1 * BLOCK + w) * TILE] =
                        (bRow < aCols && outCol < bCols)
                        ? F16_TO_F32(b[bRow * bCols + outCol])
                        : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                { float av = smem[lid0 + 0 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[0 + (bBase + 0) * TILE]; a1 += av * smem[0 + (bBase + 1) * TILE]; a2 += av * smem[0 + (bBase + 2) * TILE]; a3 += av * smem[0 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 1 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[1 + (bBase + 0) * TILE]; a1 += av * smem[1 + (bBase + 1) * TILE]; a2 += av * smem[1 + (bBase + 2) * TILE]; a3 += av * smem[1 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 2 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[2 + (bBase + 0) * TILE]; a1 += av * smem[2 + (bBase + 1) * TILE]; a2 += av * smem[2 + (bBase + 2) * TILE]; a3 += av * smem[2 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 3 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[3 + (bBase + 0) * TILE]; a1 += av * smem[3 + (bBase + 1) * TILE]; a2 += av * smem[3 + (bBase + 2) * TILE]; a3 += av * smem[3 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 4 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[4 + (bBase + 0) * TILE]; a1 += av * smem[4 + (bBase + 1) * TILE]; a2 += av * smem[4 + (bBase + 2) * TILE]; a3 += av * smem[4 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 5 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[5 + (bBase + 0) * TILE]; a1 += av * smem[5 + (bBase + 1) * TILE]; a2 += av * smem[5 + (bBase + 2) * TILE]; a3 += av * smem[5 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 6 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[6 + (bBase + 0) * TILE]; a1 += av * smem[6 + (bBase + 1) * TILE]; a2 += av * smem[6 + (bBase + 2) * TILE]; a3 += av * smem[6 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 7 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[7 + (bBase + 0) * TILE]; a1 += av * smem[7 + (bBase + 1) * TILE]; a2 += av * smem[7 + (bBase + 2) * TILE]; a3 += av * smem[7 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 8 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[8 + (bBase + 0) * TILE]; a1 += av * smem[8 + (bBase + 1) * TILE]; a2 += av * smem[8 + (bBase + 2) * TILE]; a3 += av * smem[8 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 9 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[9 + (bBase + 0) * TILE]; a1 += av * smem[9 + (bBase + 1) * TILE]; a2 += av * smem[9 + (bBase + 2) * TILE]; a3 += av * smem[9 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 10 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[10 + (bBase + 0) * TILE]; a1 += av * smem[10 + (bBase + 1) * TILE]; a2 += av * smem[10 + (bBase + 2) * TILE]; a3 += av * smem[10 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 11 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[11 + (bBase + 0) * TILE]; a1 += av * smem[11 + (bBase + 1) * TILE]; a2 += av * smem[11 + (bBase + 2) * TILE]; a3 += av * smem[11 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 12 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[12 + (bBase + 0) * TILE]; a1 += av * smem[12 + (bBase + 1) * TILE]; a2 += av * smem[12 + (bBase + 2) * TILE]; a3 += av * smem[12 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 13 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[13 + (bBase + 0) * TILE]; a1 += av * smem[13 + (bBase + 1) * TILE]; a2 += av * smem[13 + (bBase + 2) * TILE]; a3 += av * smem[13 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 14 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[14 + (bBase + 0) * TILE]; a1 += av * smem[14 + (bBase + 1) * TILE]; a2 += av * smem[14 + (bBase + 2) * TILE]; a3 += av * smem[14 + (bBase + 3) * TILE]; }
                { float av = smem[lid0 + 15 * TILE]; uint bBase = TILE + lid1 * BLOCK; a0 += av * smem[15 + (bBase + 0) * TILE]; a1 += av * smem[15 + (bBase + 1) * TILE]; a2 += av * smem[15 + (bBase + 2) * TILE]; a3 += av * smem[15 + (bBase + 3) * TILE]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            uint c0 = colBase + lid1 * BLOCK + 0;
            uint c1 = colBase + lid1 * BLOCK + 1;
            uint c2 = colBase + lid1 * BLOCK + 2;
            uint c3 = colBase + lid1 * BLOCK + 3;
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + lid1 * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        /* Fused GEMM + residual add: row4 GEMM store adds the residual row in place. */

        __kernel void gemm_row4_add(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + residual[rowBase + 0];
                if (c1 < bCols) c[rowBase + 1] = a1 + residual[rowBase + 1];
                if (c2 < bCols) c[rowBase + 2] = a2 + residual[rowBase + 2];
                if (c3 < bCols) c[rowBase + 3] = a3 + residual[rowBase + 3];
            }
        }

        __kernel void gemm_row4_add_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + residual[rowBase + 0];
                if (c1 < bCols) c[rowBase + 1] = a1 + residual[rowBase + 1];
                if (c2 < bCols) c[rowBase + 2] = a2 + residual[rowBase + 2];
                if (c3 < bCols) c[rowBase + 3] = a3 + residual[rowBase + 3];
            }
        }

        __kernel void gemm_row4_add_f16(
            __global const float* a,
            __global const half* b,
            __global float* c,
            __global const float* residual,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_F16
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0 + residual[rowBase + 0];
                if (c1 < bCols) c[rowBase + 1] = a1 + residual[rowBase + 1];
                if (c2 < bCols) c[rowBase + 2] = a2 + residual[rowBase + 2];
                if (c3 < bCols) c[rowBase + 3] = a3 + residual[rowBase + 3];
            }
        }

        /* Fused LoRA epilogue (issue #1462): GEMM with scaled accumulate into output.
           Computes c[row,col] += scale * (a*b)[row,col]. */
        __kernel void gemm_row4_scaled_add(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const float scale,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] += scale * a0;
                if (c1 < bCols) c[rowBase + 1] += scale * a1;
                if (c2 < bCols) c[rowBase + 2] += scale * a2;
                if (c3 < bCols) c[rowBase + 3] += scale * a3;
            }
        }

        /* Fused RMSNorm + multi-output GEMV for single-token decode: one row, and up to three
           projections that share its one normalization (cached-decode Q/K/V, gate/up, or the tied
           head). The launch is flat - there is no row dimension to leave idle, which is the whole
           point: the tile form launched TILE rows for a one-row problem and ran 16/256 threads
           useful. A group holds GEMVLANES threads, each owning BLOCK consecutive output columns,
           so the group covers GEMVCOLS columns and consecutive lanes read consecutive spans of b -
           coalesced, with no shared-memory staging needed. Every result column keeps a single
           accumulator summed over k ascending, and the normalized activation is the same
           expression the tile form staged (x * normScale * gamma), so a column's sum is the same
           sequence of float multiplies and adds the tile form performed.

           A slot whose column count is zero contributes no group, so an unused slot needs no
           buffers. hasBias == 0 stores the plain accumulator: a zero bias with hasBias != 0 would
           be acc + 0.0f, which canonicalizes -0.0f and is a different store.

           The staged path (aCols <= STAGED_NORM_MAX) uses a barrier; its early return is
           placed after the barrier so every thread participates. The fallback path has no
           barrier and keeps the original early-return discipline. */
        __kernel void rms_norm_gemv(
            __global const float* x,
            __global const float* gamma,
            __global const float* w0,
            __global const float* bias0,
            __global float* out0,
            __global const float* w1,
            __global const float* bias1,
            __global float* out1,
            __global const float* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;

            __global const float* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0)
            {
                b = w0;
                bias = bias0;
                c = out0;
                bCols = cols0;
                colBase = g * GEMVCOLS;
            }
            else if (g < groups0 + groups1)
            {
                b = w1;
                bias = bias1;
                c = out1;
                bCols = cols1;
                colBase = (g - groups0) * GEMVCOLS;
            }
            else
            {
                b = w2;
                bias = bias2;
                c = out2;
                bCols = cols2;
                colBase = (g - groups0 - groups1) * GEMVCOLS;
            }

            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];


            if (aCols <= STAGED_NORM_MAX)
            {
                /* Stage normed[k] in local memory so the 32 lanes share one normalized
                   vector instead of re-reading x/gamma per lane in the dot loop. Every
                   thread participates in the cooperative fill and the barrier, including
                   lanes whose col >= bCols, so the barrier cannot deadlock. */
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= bCols)
                    return;

                /* A lane's last columns run past bCols when the width is not a whole number of
                   BLOCK-wide lanes, which is what bounds every b and c access below to [col, bCols). */
                uint avail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        a0 += av * bv.s0;
                        a1 += av * bv.s1;
                        a2 += av * bv.s2;
                        a3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        a0 += av * b[bBase];
                        if (avail > 1u) a1 += av * b[bBase + 1u];
                        if (avail > 2u) a2 += av * b[bBase + 2u];
                        if (avail > 3u) a3 += av * b[bBase + 3u];
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (avail > 1u) c[col + 1u] = a1;
                    if (avail > 2u) c[col + 2u] = a2;
                    if (avail > 3u) c[col + 3u] = a3;
                }
                return;
            }
            else
            {
                /* Fallback (aCols > STAGED_NORM_MAX): current non-staged computation, no barrier. */
                if (col >= bCols)
                    return;

                /* A lane's last columns run past bCols when the width is not a whole number of
                   BLOCK-wide lanes, which is what bounds every b and c access below to [col, bCols). */
                uint avail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        a0 += av * bv.s0;
                        a1 += av * bv.s1;
                        a2 += av * bv.s2;
                        a3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        a0 += av * b[bBase];
                        if (avail > 1u) a1 += av * b[bBase + 1u];
                        if (avail > 2u) a2 += av * b[bBase + 2u];
                        if (avail > 3u) a3 += av * b[bBase + 3u];
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (avail > 1u) c[col + 1u] = a1;
                    if (avail > 2u) c[col + 2u] = a2;
                    if (avail > 3u) c[col + 3u] = a3;
                }
            }
        }

        /* Fused single-row RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461). Same staged-norm
           decode shape as rms_norm_gemv (aRows == 1). Slot 0 is Q (numHeadsQ heads), slot 1 is K
           (numHeadsK heads), slot 2 is V (no RoPE). Q/K lanes compute pair outputs (i, i+halfDim)
           sharing the normed[k] dot-product load, then apply RoPE and write both halves, saving the
           separate RotaryQk dispatch and Q/K read-write pass. headDim==0 disables RoPE. */
        __kernel void rms_norm_gemv_rope(
            __global const float* x,
            __global const float* gamma,
            __global const float* w0,
            __global const float* bias0,
            __global float* out0,
            __global const float* w1,
            __global const float* bias1,
            __global float* out1,
            __global const float* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups2 = (cols2 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const float* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0)
            {
                b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u;
            }
            else
            {
                b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u;
            }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;

                    float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                    float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                    if (avail >= 4u)
                    {
                        uint h0 = pairCol / halfDim; uint i0 = pairCol - h0 * halfDim;
                        uint h1 = (pairCol + 1u) / halfDim; uint i1 = (pairCol + 1u) - h1 * halfDim;
                        uint h2 = (pairCol + 2u) / halfDim; uint i2 = (pairCol + 2u) - h2 * halfDim;
                        uint h3 = (pairCol + 3u) / halfDim; uint i3 = (pairCol + 3u) - h3 * halfDim;
                        uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            uint bRow = k * bCols;
                            lo0 += av * b[bRow + ac0]; hi0 += av * b[bRow + uc0];
                            lo1 += av * b[bRow + ac1]; hi1 += av * b[bRow + uc1];
                            lo2 += av * b[bRow + ac2]; hi2 += av * b[bRow + uc2];
                            lo3 += av * b[bRow + ac3]; hi3 += av * b[bRow + uc3];
                        }
                        if (hasBias != 0u)
                        {
                            lo0 += bias[ac0]; hi0 += bias[uc0];
                            lo1 += bias[ac1]; hi1 += bias[uc1];
                            lo2 += bias[ac2]; hi2 += bias[uc2];
                            lo3 += bias[ac3]; hi3 += bias[uc3];
                        }
                        uint pos = (uint)posIds[0] * halfDim;
                        float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                        float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                        float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                        float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                        c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                        c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                        c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                        c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol = pairCol + j;
                            uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i; uint uc = ac + halfDim;
                            float lo = 0.0f, hi = 0.0f;
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = normed[k];
                                uint bRow = k * bCols;
                                lo += av * b[bRow + ac];
                                hi += av * b[bRow + uc];
                            }
                            if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                            uint t = (uint)posIds[0] * halfDim + i;
                            float cc = cosTab[t]; float ss = sinTab[t];
                            c[ac] = lo * cc - hi * ss;
                            c[uc] = lo * ss + hi * cc;
                        }
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        a0 += av * bv.s0;
                        a1 += av * bv.s1;
                        a2 += av * bv.s2;
                        a3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        a0 += av * b[bBase];
                        if (colAvail > 1u) a1 += av * b[bBase + 1u];
                        if (colAvail > 2u) a2 += av * b[bBase + 2u];
                        if (colAvail > 3u) a3 += av * b[bBase + 3u];
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (colAvail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (colAvail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (colAvail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (colAvail > 1u) c[col + 1u] = a1;
                    if (colAvail > 2u) c[col + 2u] = a2;
                    if (colAvail > 3u) c[col + 3u] = a3;
                }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            uint bRow = k * bCols;
                            lo += av * b[bRow + ac];
                            hi += av * b[bRow + uc];
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        a0 += av * bv.s0;
                        a1 += av * bv.s1;
                        a2 += av * bv.s2;
                        a3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        a0 += av * b[bBase];
                        if (colAvail > 1u) a1 += av * b[bBase + 1u];
                        if (colAvail > 2u) a2 += av * b[bBase + 2u];
                        if (colAvail > 3u) a3 += av * b[bBase + 3u];
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (colAvail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (colAvail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (colAvail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (colAvail > 1u) c[col + 1u] = a1;
                    if (colAvail > 2u) c[col + 2u] = a2;
                    if (colAvail > 3u) c[col + 3u] = a3;
                }
            }
        }

        /* Fused single-row RMSNorm + gate/up GEMV + SwiGLU for cached decode (#1470, Option B).
           Computes normed = RMSNorm(x,gamma), then for each intermediate column computes
           gate = dot(normed, Wgate[:,col]), up = dot(normed, Wup[:,col]), out[col] = silu(gate)*up.
           Single output (intermediate), no bias, no multi-slot. Same GEMVCOLS/GEMVLANES/BLOCK
           tiling and staged-norm path as rms_norm_gemv. */
        __kernel void rms_norm_gemv_swiglu(
            __global const float* x,
            __global const float* gamma,
            __global const float* wGate,
            __global const float* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint colBase = get_group_id(0) * GEMVCOLS;
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        float4 gv = vload4(0, wGate + bBase);
                        float4 uv = vload4(0, wUp + bBase);
                        g0 += av * gv.s0; g1 += av * gv.s1; g2 += av * gv.s2; g3 += av * gv.s3;
                        u0 += av * uv.s0; u1 += av * uv.s1; u2 += av * uv.s2; u3 += av * uv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        g0 += av * wGate[bBase]; u0 += av * wUp[bBase];
                        if (avail > 1u) { g1 += av * wGate[bBase + 1u]; u1 += av * wUp[bBase + 1u]; }
                        if (avail > 2u) { g2 += av * wGate[bBase + 2u]; u2 += av * wUp[bBase + 2u]; }
                        if (avail > 3u) { g3 += av * wGate[bBase + 3u]; u3 += av * wUp[bBase + 3u]; }
                    }
                }

                outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                return;
            }
            else
            {
                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        float4 gv = vload4(0, wGate + bBase);
                        float4 uv = vload4(0, wUp + bBase);
                        g0 += av * gv.s0; g1 += av * gv.s1; g2 += av * gv.s2; g3 += av * gv.s3;
                        u0 += av * uv.s0; u1 += av * uv.s1; u2 += av * uv.s2; u3 += av * uv.s3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        g0 += av * wGate[bBase]; u0 += av * wUp[bBase];
                        if (avail > 1u) { g1 += av * wGate[bBase + 1u]; u1 += av * wUp[bBase + 1u]; }
                        if (avail > 2u) { g2 += av * wGate[bBase + 2u]; u2 += av * wUp[bBase + 2u]; }
                        if (avail > 3u) { g3 += av * wGate[bBase + 3u]; u3 += av * wUp[bBase + 3u]; }
                    }
                }

                outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
            }
        }

        /* Flat single-row GEMV + residual add for cached-decode O-projection (#672, Stage A1).
           a is [aCols], b is [aCols * bCols] row-major (B[k, outCol]), result c[outCol] =
           sum_k a[k]*b[k*bCols+outCol] + residual[outCol]. One work item per BLOCK output
           columns, single accumulator over k ascending, no shared-memory staging. */
        __kernel void gemm_gemv_add(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;

            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    float4 bv = vload4(0, b + bBase);
                    a0 += av * bv.s0;
                    a1 += av * bv.s1;
                    a2 += av * bv.s2;
                    a3 += av * bv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    a0 += av * b[bBase];
                    if (avail > 1u) a1 += av * b[bBase + 1u];
                    if (avail > 2u) a2 += av * b[bBase + 2u];
                    if (avail > 3u) a3 += av * b[bBase + 3u];
                }
            }

            c[col] = a0 + residual[col];
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
        }

        /* Fused LoRA decode epilogue (issue #1462): single-row GEMV with scaled accumulate.
           Computes c[col] += scale * dot(a, b[:,col]). */
        __kernel void gemm_gemv_scaled_add(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const float scale,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;

            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    float4 bv = vload4(0, b + bBase);
                    a0 += av * bv.s0;
                    a1 += av * bv.s1;
                    a2 += av * bv.s2;
                    a3 += av * bv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    a0 += av * b[bBase];
                    if (avail > 1u) a1 += av * b[bBase + 1u];
                    if (avail > 2u) a2 += av * b[bBase + 2u];
                    if (avail > 3u) a3 += av * b[bBase + 3u];
                }
            }

            c[col] += scale * a0;
            if (avail > 1u) c[col + 1u] += scale * a1;
            if (avail > 2u) c[col + 2u] += scale * a2;
            if (avail > 3u) c[col + 3u] += scale * a3;
        }

        #define MAX_LORA_RANK 64

        /* True single-kernel base+LoRA GEMV fusion (#1546).
           Computes loraTmp[r] = dot(a, loraA[:,r]) cooperatively in local memory, then
           output = base(a,bBase) [+ residual] + scale * dot(loraTmp, loraB[:,col]) in one launch.
           All work-group threads must participate in the barrier, so the early return is after
           the barrier (same discipline as rms_norm_gemv staged path). MAX_LORA_RANK guards the
           local array; launcher falls back to unfused path for larger ranks. */
        __kernel void gemm_gemv_lora(
            __global const float* a,
            __global const float* bBase,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    float4 bv = vload4(0, bBase + bOff);
                    a0 += av * bv.s0; a1 += av * bv.s1; a2 += av * bv.s2; a3 += av * bv.s3;
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    a0 += av * bBase[bOff];
                    if (avail > 1u) a1 += av * bBase[bOff + 1u];
                    if (avail > 2u) a2 += av * bBase[bOff + 2u];
                    if (avail > 3u) a3 += av * bBase[bOff + 3u];
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + scale * l3;
        }

        __kernel void gemm_gemv_add_lora(
            __global const float* a,
            __global const float* bBase,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            __global const float* residual,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    float4 bv = vload4(0, bBase + bOff);
                    a0 += av * bv.s0; a1 += av * bv.s1; a2 += av * bv.s2; a3 += av * bv.s3;
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    a0 += av * bBase[bOff];
                    if (avail > 1u) a1 += av * bBase[bOff + 1u];
                    if (avail > 2u) a2 += av * bBase[bOff + 2u];
                    if (avail > 3u) a3 += av * bBase[bOff + 3u];
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + residual[col] + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u] + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u] + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u] + scale * l3;
        }

        __kernel void gemm_gemv_lora_bf16(
            __global const float* a,
            __global const ushort* bBase,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    ushort4 bv4 = vload4(0, bBase + bOff);
                    a0 += av * BF16_TO_F32(bv4.s0); a1 += av * BF16_TO_F32(bv4.s1);
                    a2 += av * BF16_TO_F32(bv4.s2); a3 += av * BF16_TO_F32(bv4.s3);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    a0 += av * BF16_TO_F32(bBase[bOff]);
                    if (avail > 1u) a1 += av * BF16_TO_F32(bBase[bOff + 1u]);
                    if (avail > 2u) a2 += av * BF16_TO_F32(bBase[bOff + 2u]);
                    if (avail > 3u) a3 += av * BF16_TO_F32(bBase[bOff + 3u]);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + scale * l3;
        }

        __kernel void gemm_gemv_add_lora_bf16(
            __global const float* a,
            __global const ushort* bBase,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            __global const float* residual,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    ushort4 bv4 = vload4(0, bBase + bOff);
                    a0 += av * BF16_TO_F32(bv4.s0); a1 += av * BF16_TO_F32(bv4.s1);
                    a2 += av * BF16_TO_F32(bv4.s2); a3 += av * BF16_TO_F32(bv4.s3);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    a0 += av * BF16_TO_F32(bBase[bOff]);
                    if (avail > 1u) a1 += av * BF16_TO_F32(bBase[bOff + 1u]);
                    if (avail > 2u) a2 += av * BF16_TO_F32(bBase[bOff + 2u]);
                    if (avail > 3u) a3 += av * BF16_TO_F32(bBase[bOff + 3u]);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + residual[col] + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u] + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u] + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u] + scale * l3;
        }

        __kernel void gemm_gemv_lora_int8(
            __global const float* a,
            __global const char* bBase,
            __global const float* bscale,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank,
            const uint numBlocks)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    char4 cv4 = vload4(0, bBase + bOff);
                    uint bi = k >> 5;
                    float s0 = bscale[col * numBlocks + bi];
                    float s1 = bscale[(col + 1u) * numBlocks + bi];
                    float s2 = bscale[(col + 2u) * numBlocks + bi];
                    float s3 = bscale[(col + 3u) * numBlocks + bi];
                    a0 += av * ((float)cv4.s0 * s0); a1 += av * ((float)cv4.s1 * s1);
                    a2 += av * ((float)cv4.s2 * s2); a3 += av * ((float)cv4.s3 * s3);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    uint bi = k >> 5;
                    a0 += av * ((float)bBase[bOff] * bscale[col * numBlocks + bi]);
                    if (avail > 1u) a1 += av * ((float)bBase[bOff + 1u] * bscale[(col + 1u) * numBlocks + bi]);
                    if (avail > 2u) a2 += av * ((float)bBase[bOff + 2u] * bscale[(col + 2u) * numBlocks + bi]);
                    if (avail > 3u) a3 += av * ((float)bBase[bOff + 3u] * bscale[(col + 3u) * numBlocks + bi]);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + scale * l3;
        }

        __kernel void gemm_gemv_add_lora_int8(
            __global const float* a,
            __global const char* bBase,
            __global const float* bscale,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            __global const float* residual,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank,
            const uint numBlocks)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    char4 cv4 = vload4(0, bBase + bOff);
                    uint bi = k >> 5;
                    float s0 = bscale[col * numBlocks + bi];
                    float s1 = bscale[(col + 1u) * numBlocks + bi];
                    float s2 = bscale[(col + 2u) * numBlocks + bi];
                    float s3 = bscale[(col + 3u) * numBlocks + bi];
                    a0 += av * ((float)cv4.s0 * s0); a1 += av * ((float)cv4.s1 * s1);
                    a2 += av * ((float)cv4.s2 * s2); a3 += av * ((float)cv4.s3 * s3);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bOff = k * bCols + col;
                    uint bi = k >> 5;
                    a0 += av * ((float)bBase[bOff] * bscale[col * numBlocks + bi]);
                    if (avail > 1u) a1 += av * ((float)bBase[bOff + 1u] * bscale[(col + 1u) * numBlocks + bi]);
                    if (avail > 2u) a2 += av * ((float)bBase[bOff + 2u] * bscale[(col + 2u) * numBlocks + bi]);
                    if (avail > 3u) a3 += av * ((float)bBase[bOff + 3u] * bscale[(col + 3u) * numBlocks + bi]);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + residual[col] + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u] + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u] + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u] + scale * l3;
        }

        __kernel void gemm_gemv_lora_int4(
            __global const float* a,
            __global const uchar* bBase,
            __global const float* bscale,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank,
            const uint numBlocks)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    float wv0, wv1, wv2, wv3;
                    read_int4x4_scaled(bBase, bscale, k, col, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                    a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    a0 += av * read_int4_scaled(bBase, bscale, k, col, bCols, numBlocks);
                    if (avail > 1u) a1 += av * read_int4_scaled(bBase, bscale, k, col + 1u, bCols, numBlocks);
                    if (avail > 2u) a2 += av * read_int4_scaled(bBase, bscale, k, col + 2u, bCols, numBlocks);
                    if (avail > 3u) a3 += av * read_int4_scaled(bBase, bscale, k, col + 3u, bCols, numBlocks);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + scale * l3;
        }

        __kernel void gemm_gemv_add_lora_int4(
            __global const float* a,
            __global const uchar* bBase,
            __global const float* bscale,
            __global const float* loraA,
            __global const float* loraB,
            __global float* c,
            __global const float* residual,
            const float scale,
            const uint aCols,
            const uint bCols,
            const uint loraRank,
            const uint numBlocks)
        {
            __local float loraTmp[MAX_LORA_RANK];
            uint lid = get_local_id(0);
            uint lsize = get_local_size(0);
            uint col = get_global_id(0) * BLOCK;

            for (uint r = lid; r < loraRank; r += lsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                    acc += a[k] * loraA[k * loraRank + r];
                if (r < MAX_LORA_RANK) loraTmp[r] = acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    float wv0, wv1, wv2, wv3;
                    read_int4x4_scaled(bBase, bscale, k, col, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                    a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    float4 lv = vload4(0, loraB + lb);
                    l0 += t * lv.s0; l1 += t * lv.s1; l2 += t * lv.s2; l3 += t * lv.s3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    a0 += av * read_int4_scaled(bBase, bscale, k, col, bCols, numBlocks);
                    if (avail > 1u) a1 += av * read_int4_scaled(bBase, bscale, k, col + 1u, bCols, numBlocks);
                    if (avail > 2u) a2 += av * read_int4_scaled(bBase, bscale, k, col + 2u, bCols, numBlocks);
                    if (avail > 3u) a3 += av * read_int4_scaled(bBase, bscale, k, col + 3u, bCols, numBlocks);
                }
                for (uint r = 0; r < loraRank && r < MAX_LORA_RANK; ++r)
                {
                    float t = loraTmp[r];
                    uint lb = r * bCols + col;
                    l0 += t * loraB[lb];
                    if (avail > 1u) l1 += t * loraB[lb + 1u];
                    if (avail > 2u) l2 += t * loraB[lb + 2u];
                    if (avail > 3u) l3 += t * loraB[lb + 3u];
                }
            }

            c[col] = a0 + residual[col] + scale * l0;
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u] + scale * l1;
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u] + scale * l2;
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u] + scale * l3;
        }

        /* Fused single-token MLP block for cached decode (#672, Stage B): RMSNorm(x) feeds
           gate/up, SwiGLU, down-projection, plus the residual add, in one launch. Shared memory
           holds the intermediate swiglu vector (max 5120 columns). One work-group of 256 lanes. */
        #define MLP_MAX_INTERMEDIATE 5120
        __kernel void mlp_block(
            __global const float* x,
            __global const float* gamma,
            __global const float* Wgate,
            __global const float* Wup,
            __global const float* Wdown,
            __global float* out,
            __global const float* residual,
            const uint hidden,
            const uint intermediate,
            const float eps)
        {
            uint lid = get_local_id(0);
            uint gsize = get_local_size(0);

            __local float swiglu[MLP_MAX_INTERMEDIATE];

            // norm scale (each lane computes identically; cheap relative to the GEMVs)
            float ssq = 0.0f;
            for (uint k = 0; k < hidden; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)hidden + eps);

            // phase 1: gate/up/swiglu into shared memory
            for (uint i = lid; i < intermediate; i += gsize)
            {
                float g = 0.0f, u = 0.0f;
                for (uint k = 0; k < hidden; ++k)
                {
                    float nk = x[k] * normScale * gamma[k];
                    g += nk * Wgate[k * intermediate + i];
                    u += nk * Wup[k * intermediate + i];
                }
                float siluGate = g / (1.0f + exp(-g));
                swiglu[i] = siluGate * u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // phase 2: down projection + residual
            for (uint j = lid; j < hidden; j += gsize)
            {
                float acc = 0.0f;
                for (uint i = 0; i < intermediate; ++i)
                    acc += swiglu[i] * Wdown[i * hidden + j];
                out[j] = acc + residual[j];
            }
        }
        /* Fused single-work-group decode attention + O-projection (#691). One work-group of
           numHeads * ATTNGROUP threads computes every head's attention context into the shared
           ctx[] array, barriers, then does the O-projection (GEMV + residual) over hiddenDim
           output columns. No global context buffer is written. Only usable when the device
           exposes at least numHeads * ATTNGROUP work-items per group. */
        __kernel void decode_gqa_attention_oproj_fused(
            __global const float* q,
            __global const float* kCache,
            __global const float* vCache,
            __global const float* Wo,
            __global const float* residual,
            __global float* out,
            const uint kvLen,
            const uint numHeads,
            const uint numKvHeads,
            const uint headDim,
            const uint hiddenDim,
            const float scale)
        {
            uint lid = get_local_id(0);
            uint gsize = get_local_size(0);
            const uint groupSizePerHead = ATTNGROUP;

            uint head = lid / groupSizePerHead;
            uint lane = lid % groupSizePerHead;

            __local float ctx[FUSED_MAX_CTX];
            __local float lmx[ATTNGROUP];
            __local float lsum[ATTNGROUP];
            __local float laccv[ATTNGROUP * MAXHEADDIM];

            uint repeat = numHeads / numKvHeads;
            uint qDim = numHeads * headDim;

            for (uint curHead = 0; curHead < numHeads; ++curHead)
            {
                if (head == curHead)
                {
                    uint kvHead = curHead / repeat;
                    uint qBase = curHead * headDim;
                    uint kBaseHead = kvHead * headDim;
                    uint vBaseHead = kvHead * headDim;
                    uint Dkv = numKvHeads * headDim;

                    float mx = -INFINITY;
                    float sum = 0.0f;
                    float accv[MAXHEADDIM];
                    for (uint d = 0; d < headDim; ++d) accv[d] = 0.0f;

                    for (uint j = lane; j < kvLen; j += groupSizePerHead)
                    {
                        float acc = 0.0f;
                        uint kBase = j * Dkv + kBaseHead;
                        for (uint d = 0; d < headDim; ++d)
                            acc += q[qBase + d] * kCache[kBase + d];
                        float s = acc * scale;

                        if (s > mx)
                        {
                            if (mx != -INFINITY)
                            {
                                float corr = exp(mx - s);
                                sum *= corr;
                                for (uint d = 0; d < headDim; ++d)
                                    accv[d] *= corr;
                            }
                            mx = s;
                        }

                        float w = exp(s - mx);
                        sum += w;
                        uint vBase = j * Dkv + vBaseHead;
                        for (uint d = 0; d < headDim; ++d)
                            accv[d] += w * vCache[vBase + d];
                    }

                    lmx[lane] = mx;
                    lsum[lane] = sum;
                    for (uint d = 0; d < headDim; ++d)
                        laccv[lane * MAXHEADDIM + d] = accv[d];
                }

                barrier(CLK_LOCAL_MEM_FENCE);

                // Tree reduction across the head's lanes (matches decode_gqa_attention order).
                if (head == curHead)
                {
                    for (uint stride = groupSizePerHead / 2; stride > 0; stride >>= 1)
                    {
                        if (lane < stride)
                        {
                            uint other = lane + stride;
                            float mx_a = lmx[lane];
                            float mx_b = lmx[other];
                            float mx_new = mx_a > mx_b ? mx_a : mx_b;

                            float corr_a = (mx_a == -INFINITY) ? 0.0f : exp(mx_a - mx_new);
                            float corr_b = (mx_b == -INFINITY) ? 0.0f : exp(mx_b - mx_new);

                            float sum_new = lsum[lane] * corr_a + lsum[other] * corr_b;
                            for (uint d = 0; d < headDim; ++d)
                                laccv[lane * MAXHEADDIM + d] =
                                    laccv[lane * MAXHEADDIM + d] * corr_a +
                                    laccv[other * MAXHEADDIM + d] * corr_b;

                            lmx[lane] = mx_new;
                            lsum[lane] = sum_new;
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                }
                else
                {
                    // Non-participating threads still reach the barriers inside the loop.
                    for (uint stride = groupSizePerHead / 2; stride > 0; stride >>= 1)
                    {
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                }

                if (head == curHead && lane == 0)
                {
                    float mx_final = lmx[0];
                    float sum_final = lsum[0];
                    if (mx_final == -INFINITY || sum_final == 0.0f)
                    {
                        for (uint d = 0; d < headDim; ++d)
                            ctx[curHead * headDim + d] = 0.0f;
                    }
                    else
                    {
                        float invSum = 1.0f / sum_final;
                        for (uint d = 0; d < headDim; ++d)
                            ctx[curHead * headDim + d] = laccv[0 * MAXHEADDIM + d] * invSum;
                    }
                }

                barrier(CLK_LOCAL_MEM_FENCE);
            }

            // O-projection pass (all threads).
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint col = lid; col < hiddenDim; col += gsize)
            {
                float acc = 0.0f;
                for (uint k = 0; k < qDim; ++k)
                    acc += ctx[k] * Wo[k * hiddenDim + col];
                out[col] = acc + residual[col];
            }
        }

        __kernel void grouped_hash_reduce_partial(
            __global const int* serviceIds,
            __global const int* statusCodes,
            __global const float* durations,
            __global int* partialCounts,
            __global int* partialErrors,
            __global float* partialSums,
            const uint n,
            const uint groupCount)
        {
            uint gid = get_global_id(0);
            uint globalSize = get_global_size(0);
            uint wg = get_group_id(0);

            int localCounts[64];
            int localErrors[64];
            float localSums[64];
            for (uint g = 0; g < groupCount; ++g)
            {
                localCounts[g] = 0;
                localErrors[g] = 0;
                localSums[g] = 0.0f;
            }

            for (uint i = gid; i < n; i += globalSize)
            {
                uint g = (uint)serviceIds[i];
                localCounts[g]++;
                if (statusCodes[i] >= 500)
                    localErrors[g]++;
                localSums[g] += durations[i];
            }

            uint baseOffset = wg * groupCount;
            for (uint g = 0; g < groupCount; ++g)
            {
                partialCounts[baseOffset + g] = localCounts[g];
                partialErrors[baseOffset + g] = localErrors[g];
                partialSums[baseOffset + g] = localSums[g];
            }
        }

        __kernel void rolling_min(
            __global const float* input,
            __global float* output,
            __global int* valid,
            const int n,
            const int windowSize,
            const int minPeriods)
        {
            int globalSize = get_global_size(0);
            for (int i = get_global_id(0); i < n; i += globalSize)
            {
                int start = i - windowSize + 1;
                if (start < 0)
                    start = 0;

                float minValue = input[start];
                int count = 0;
                for (int j = start; j <= i; ++j)
                {
                    if (j == start)
                        minValue = input[j];
                    else if (input[j] < minValue)
                        minValue = input[j];
                    ++count;
                }

                if (count >= minPeriods)
                {
                    output[i] = minValue;
                    valid[i] = 1;
                }
                else
                {
                    output[i] = 0.0f;
                    valid[i] = 0;
                }
            }
        }
        __kernel void rolling_max(
            __global const float* input,
            __global float* output,
            __global int* valid,
            const int n,
            const int windowSize,
            const int minPeriods)
        {
            int globalSize = get_global_size(0);
            for (int i = get_global_id(0); i < n; i += globalSize)
            {
                int start = i - windowSize + 1;
                if (start < 0)
                    start = 0;

                float maxValue = input[start];
                int count = 0;
                for (int j = start; j <= i; ++j)
                {
                    if (j == start)
                        maxValue = input[j];
                    else if (input[j] > maxValue)
                        maxValue = input[j];
                    ++count;
                }

                if (count >= minPeriods)
                {
                    output[i] = maxValue;
                    valid[i] = 1;
                }
                else
                {
                    output[i] = 0.0f;
                    valid[i] = 0;
                }
            }
        }

        __kernel void grouped_multistat_reduce_partial(
            __global const int* serviceIds,
            __global const int* statusCodes,
            __global const float* durations,
            __global int* partialCounts,
            __global int* partialErrors,
            __global float* partialSums,
            __global float* partialSumsq,
            __global float* partialMins,
            __global float* partialMaxs,
            const uint n,
            const uint groupCount)
        {
            uint gid = get_global_id(0);
            uint globalSize = get_global_size(0);
            uint wg = get_group_id(0);

            int localCounts[64];
            int localErrors[64];
            float localSums[64];
            float localSumsq[64];
            float localMins[64];
            float localMaxs[64];
            for (uint g = 0; g < groupCount; ++g)
            {
                localCounts[g] = 0;
                localErrors[g] = 0;
                localSums[g] = 0.0f;
                localSumsq[g] = 0.0f;
                localMins[g] = 3.40282346638528860e+38f;
                localMaxs[g] = -3.40282346638528860e+38f;
            }

            for (uint i = gid; i < n; i += globalSize)
            {
                uint g = (uint)serviceIds[i];
                localCounts[g]++;
                if (statusCodes[i] >= 500)
                    localErrors[g]++;
                float d = durations[i];
                localSums[g] += d;
                localSumsq[g] += d * d;
                if (d < localMins[g]) localMins[g] = d;
                if (d > localMaxs[g]) localMaxs[g] = d;
            }

            uint baseOffset = wg * groupCount;
            for (uint g = 0; g < groupCount; ++g)
            {
                partialCounts[baseOffset + g] = localCounts[g];
                partialErrors[baseOffset + g] = localErrors[g];
                partialSums[baseOffset + g] = localSums[g];
                partialSumsq[baseOffset + g] = localSumsq[g];
                partialMins[baseOffset + g] = localMins[g];
                partialMaxs[baseOffset + g] = localMaxs[g];
            }
        }
        __kernel void rolling_mean(
            __global const float* input,
            __global float* output,
            __global int* valid,
            const int n,
            const int windowSize,
            const int minPeriods)
        {
            int globalSize = get_global_size(0);
            for (int i = get_global_id(0); i < n; i += globalSize)
            {
            int start = i - windowSize + 1;
            if (start < 0)
                start = 0;

            float sum = 0.0f;
            int count = 0;
            for (int j = start; j <= i; ++j)
            {
                sum += input[j];
                ++count;
            }

            if (count >= minPeriods)
            {
                output[i] = sum / (float)count;
                valid[i] = 1;
            }
            else
            {
                output[i] = 0.0f;
                valid[i] = 0;
            }
            }
        }
        __kernel void gemm_row4_bf16(
                    __global const float* a,
                    __global const ushort* b,
                    __global float* c,
                    const uint aRows,
                    const uint aCols,
                    const uint bCols)
                {
                    GEMM_ROW4_ACCUMULATE_BF16
                    if (outRow < aRows)
                    {
                        uint rowBase = outRow * bCols + colBase + y * BLOCK;
                        if (c0 < bCols) c[rowBase + 0] = a0;
                        if (c1 < bCols) c[rowBase + 1] = a1;
                        if (c2 < bCols) c[rowBase + 2] = a2;
                        if (c3 < bCols) c[rowBase + 3] = a3;
                    }
                }

        __kernel void gemm_row4_f16(
                    __global const float* a,
                    __global const ushort* b,
                    __global float* c,
                    const uint aRows,
                    const uint aCols,
                    const uint bCols)
                {
                    GEMM_ROW4_ACCUMULATE_F16
                    if (outRow < aRows)
                    {
                        uint rowBase = outRow * bCols + colBase + y * BLOCK;
                        if (c0 < bCols) c[rowBase + 0] = a0;
                        if (c1 < bCols) c[rowBase + 1] = a1;
                        if (c2 < bCols) c[rowBase + 2] = a2;
                        if (c3 < bCols) c[rowBase + 3] = a3;
                    }
                }


        __kernel void gemm_gemv_add_bf16(
                    __global const float* a,
                    __global const ushort* b,
                    __global float* c,
                    __global const float* residual,
                    const uint aCols,
                    const uint bCols)
                {
                    uint col = get_global_id(0) * BLOCK;
                    if (col >= bCols) return;

                    uint avail = bCols - col;

                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    if (avail >= 4u)
                    {
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = a[k];
                            uint bBase = k * bCols + col;
                            ushort4 bv4 = vload4(0, b + bBase);
                            a0 += av * BF16_TO_F32(bv4.s0);
                            a1 += av * BF16_TO_F32(bv4.s1);
                            a2 += av * BF16_TO_F32(bv4.s2);
                            a3 += av * BF16_TO_F32(bv4.s3);
                        }
                    }
                    else
                    {
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = a[k];
                            uint bBase = k * bCols + col;
                            a0 += av * BF16_TO_F32(b[bBase]);
                            if (avail > 1u) a1 += av * BF16_TO_F32(b[bBase + 1u]);
                            if (avail > 2u) a2 += av * BF16_TO_F32(b[bBase + 2u]);
                            if (avail > 3u) a3 += av * BF16_TO_F32(b[bBase + 3u]);
                        }
                    }

                    c[col] = a0 + residual[col];
                    if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
                }

                /* Fused single-token MLP block for cached decode (#672, Stage B): RMSNorm(x) feeds
                   gate/up, SwiGLU, down-projection, plus the residual add, in one launch. Shared memory
                   holds the intermediate swiglu vector (max 5120 columns). One work-group of 256 lanes. */

        __kernel void rms_norm_gemv_bf16(
                    __global const float* x,
                    __global const float* gamma,
                    __global const ushort* w0,
                    __global const float* bias0,
                    __global float* out0,
                    __global const ushort* w1,
                    __global const float* bias1,
                    __global float* out1,
                    __global const ushort* w2,
                    __global const float* bias2,
                    __global float* out2,
                    const uint aCols,
                    const uint cols0,
                    const uint cols1,
                    const uint cols2,
                    const uint hasBias,
                    const float eps)
                {
                    uint g = get_group_id(0);
                    uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
                    uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;

                    __global const ushort* b;
                    __global const float* bias;
                    __global float* c;
                    uint bCols;
                    uint colBase;
                    if (g < groups0)
                    {
                        b = w0;
                        bias = bias0;
                        c = out0;
                        bCols = cols0;
                        colBase = g * GEMVCOLS;
                    }
                    else if (g < groups0 + groups1)
                    {
                        b = w1;
                        bias = bias1;
                        c = out1;
                        bCols = cols1;
                        colBase = (g - groups0) * GEMVCOLS;
                    }
                    else
                    {
                        b = w2;
                        bias = bias2;
                        c = out2;
                        bCols = cols2;
                        colBase = (g - groups0 - groups1) * GEMVCOLS;
                    }

                    uint col = colBase + get_local_id(0) * BLOCK;
                    uint lid = get_local_id(0);

                    float ssq = 0.0f;
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float v = x[k];
                        ssq += v * v;
                    }
                    float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

                    __local float normed[STAGED_NORM_MAX];


                    if (aCols <= STAGED_NORM_MAX)
                    {
                        /* Stage normed[k] in local memory so the 32 lanes share one normalized
                           vector instead of re-reading x/gamma per lane in the dot loop. Every
                           thread participates in the cooperative fill and the barrier, including
                           lanes whose col >= bCols, so the barrier cannot deadlock. */
                        for (uint k = lid; k < aCols; k += GEMVLANES)
                            normed[k] = x[k] * normScale * gamma[k];
                        barrier(CLK_LOCAL_MEM_FENCE);

                        if (col >= bCols)
                            return;

                        /* A lane's last columns run past bCols when the width is not a whole number of
                           BLOCK-wide lanes, which is what bounds every b and c access below to [col, bCols). */
                        uint avail = bCols - col;

                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        if (avail >= 4u)
                        {
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = normed[k];
                                uint bBase = k * bCols + col;
                                ushort4 bv4 = vload4(0, b + bBase);
                                a0 += av * BF16_TO_F32(bv4.s0);
                                a1 += av * BF16_TO_F32(bv4.s1);
                                a2 += av * BF16_TO_F32(bv4.s2);
                                a3 += av * BF16_TO_F32(bv4.s3);
                            }
                        }
                        else
                        {
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = normed[k];
                                uint bBase = k * bCols + col;
                                a0 += av * BF16_TO_F32(b[bBase]);
                                if (avail > 1u) a1 += av * BF16_TO_F32(b[bBase + 1u]);
                                if (avail > 2u) a2 += av * BF16_TO_F32(b[bBase + 2u]);
                                if (avail > 3u) a3 += av * BF16_TO_F32(b[bBase + 3u]);
                            }
                        }

                        if (hasBias != 0u)
                        {
                            c[col] = a0 + bias[col];
                            if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                            if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                            if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                        }
                        else
                        {
                            c[col] = a0;
                            if (avail > 1u) c[col + 1u] = a1;
                            if (avail > 2u) c[col + 2u] = a2;
                            if (avail > 3u) c[col + 3u] = a3;
                        }
                        return;
                    }
                    else
                    {
                        /* Fallback (aCols > STAGED_NORM_MAX): current non-staged computation, no barrier. */
                        if (col >= bCols)
                            return;

                        /* A lane's last columns run past bCols when the width is not a whole number of
                           BLOCK-wide lanes, which is what bounds every b and c access below to [col, bCols). */
                        uint avail = bCols - col;

                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        if (avail >= 4u)
                        {
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = x[k] * normScale * gamma[k];
                                uint bBase = k * bCols + col;
                                ushort4 bv4 = vload4(0, b + bBase);
                                a0 += av * BF16_TO_F32(bv4.s0);
                                a1 += av * BF16_TO_F32(bv4.s1);
                                a2 += av * BF16_TO_F32(bv4.s2);
                                a3 += av * BF16_TO_F32(bv4.s3);
                            }
                        }
                        else
                        {
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = x[k] * normScale * gamma[k];
                                uint bBase = k * bCols + col;
                                a0 += av * BF16_TO_F32(b[bBase]);
                                if (avail > 1u) a1 += av * BF16_TO_F32(b[bBase + 1u]);
                                if (avail > 2u) a2 += av * BF16_TO_F32(b[bBase + 2u]);
                                if (avail > 3u) a3 += av * BF16_TO_F32(b[bBase + 3u]);
                            }
                        }

                        if (hasBias != 0u)
                        {
                            c[col] = a0 + bias[col];
                            if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                            if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                            if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                        }
                        else
                        {
                            c[col] = a0;
                            if (avail > 1u) c[col + 1u] = a1;
                            if (avail > 2u) c[col + 2u] = a2;
                            if (avail > 3u) c[col + 3u] = a3;
                        }
                    }
                }

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461), BF16 weights. */
        __kernel void rms_norm_gemv_bf16_rope(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* w0,
            __global const float* bias0,
            __global float* out0,
            __global const ushort* w1,
            __global const float* bias1,
            __global float* out1,
            __global const ushort* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const ushort* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                    float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                    if (avail >= 4u)
                    {
                        uint h0 = pairCol / halfDim; uint i0 = pairCol - h0 * halfDim;
                        uint h1 = (pairCol + 1u) / halfDim; uint i1 = (pairCol + 1u) - h1 * halfDim;
                        uint h2 = (pairCol + 2u) / halfDim; uint i2 = (pairCol + 2u) - h2 * halfDim;
                        uint h3 = (pairCol + 3u) / halfDim; uint i3 = (pairCol + 3u) - h3 * halfDim;
                        uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k]; uint bRow = k * bCols;
                            lo0 += av * BF16_TO_F32(b[bRow + ac0]); hi0 += av * BF16_TO_F32(b[bRow + uc0]);
                            lo1 += av * BF16_TO_F32(b[bRow + ac1]); hi1 += av * BF16_TO_F32(b[bRow + uc1]);
                            lo2 += av * BF16_TO_F32(b[bRow + ac2]); hi2 += av * BF16_TO_F32(b[bRow + uc2]);
                            lo3 += av * BF16_TO_F32(b[bRow + ac3]); hi3 += av * BF16_TO_F32(b[bRow + uc3]);
                        }
                        if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                        uint pos = (uint)posIds[0] * halfDim;
                        float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                        float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                        float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                        float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                        c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                        c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                        c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                        c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol = pairCol + j;
                            uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i; uint uc = ac + halfDim;
                            float lo = 0.0f, hi = 0.0f;
                            for (uint k = 0; k < aCols; ++k) { float av = normed[k]; uint bRow = k * bCols; lo += av * BF16_TO_F32(b[bRow+ac]); hi += av * BF16_TO_F32(b[bRow+uc]); }
                            if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                            uint t = (uint)posIds[0] * halfDim + i; float cc = cosTab[t]; float ss = sinTab[t];
                            c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                        }
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k]; uint bBase = k * bCols + col;
                        ushort4 bv = vload4(0, b + bBase);
                        a0 += av * BF16_TO_F32(bv.s0); a1 += av * BF16_TO_F32(bv.s1); a2 += av * BF16_TO_F32(bv.s2); a3 += av * BF16_TO_F32(bv.s3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k]; uint bBase = k * bCols + col;
                        a0 += av * BF16_TO_F32(b[bBase]);
                        if (colAvail > 1u) a1 += av * BF16_TO_F32(b[bBase + 1u]);
                        if (colAvail > 2u) a2 += av * BF16_TO_F32(b[bBase + 2u]);
                        if (colAvail > 3u) a3 += av * BF16_TO_F32(b[bBase + 3u]);
                    }
                }
                if (hasBias != 0u) { c[col] = a0 + bias[col]; if (colAvail>1u) c[col+1u]=a1+bias[col+1u]; if (colAvail>2u) c[col+2u]=a2+bias[col+2u]; if (colAvail>3u) c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if (colAvail>1u) c[col+1u]=a1; if (colAvail>2u) c[col+2u]=a2; if (colAvail>3u) c[col+3u]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k) { float av = x[k] * normScale * gamma[k]; uint bRow = k * bCols; lo += av * BF16_TO_F32(b[bRow+ac]); hi += av * BF16_TO_F32(b[bRow+uc]); }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i; float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k]; uint bBase = k * bCols + col;
                        ushort4 bv = vload4(0, b + bBase);
                        a0 += av * BF16_TO_F32(bv.s0); a1 += av * BF16_TO_F32(bv.s1); a2 += av * BF16_TO_F32(bv.s2); a3 += av * BF16_TO_F32(bv.s3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k]; uint bBase = k * bCols + col;
                        a0 += av * BF16_TO_F32(b[bBase]);
                        if (colAvail > 1u) a1 += av * BF16_TO_F32(b[bBase + 1u]);
                        if (colAvail > 2u) a2 += av * BF16_TO_F32(b[bBase + 2u]);
                        if (colAvail > 3u) a3 += av * BF16_TO_F32(b[bBase + 3u]);
                    }
                }
                if (hasBias != 0u) { c[col] = a0 + bias[col]; if (colAvail>1u) c[col+1u]=a1+bias[col+1u]; if (colAvail>2u) c[col+2u]=a2+bias[col+2u]; if (colAvail>3u) c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if (colAvail>1u) c[col+1u]=a1; if (colAvail>2u) c[col+2u]=a2; if (colAvail>3u) c[col+3u]=a3; }
            }
        }

        /* Fused single-row RMSNorm + gate/up GEMV + SwiGLU for cached decode (#1470, Option B), BF16 weights. */
        __kernel void rms_norm_gemv_swiglu_bf16(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* wGate,
            __global const ushort* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint colBase = get_group_id(0) * GEMVCOLS;
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        ushort4 gv4 = vload4(0, wGate + bBase);
                        ushort4 uv4 = vload4(0, wUp + bBase);
                        g0 += av * BF16_TO_F32(gv4.s0); g1 += av * BF16_TO_F32(gv4.s1); g2 += av * BF16_TO_F32(gv4.s2); g3 += av * BF16_TO_F32(gv4.s3);
                        u0 += av * BF16_TO_F32(uv4.s0); u1 += av * BF16_TO_F32(uv4.s1); u2 += av * BF16_TO_F32(uv4.s2); u3 += av * BF16_TO_F32(uv4.s3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        g0 += av * BF16_TO_F32(wGate[bBase]); u0 += av * BF16_TO_F32(wUp[bBase]);
                        if (avail > 1u) { g1 += av * BF16_TO_F32(wGate[bBase + 1u]); u1 += av * BF16_TO_F32(wUp[bBase + 1u]); }
                        if (avail > 2u) { g2 += av * BF16_TO_F32(wGate[bBase + 2u]); u2 += av * BF16_TO_F32(wUp[bBase + 2u]); }
                        if (avail > 3u) { g3 += av * BF16_TO_F32(wGate[bBase + 3u]); u3 += av * BF16_TO_F32(wUp[bBase + 3u]); }
                    }
                }

                outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                return;
            }
            else
            {
                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        ushort4 gv4 = vload4(0, wGate + bBase);
                        ushort4 uv4 = vload4(0, wUp + bBase);
                        g0 += av * BF16_TO_F32(gv4.s0); g1 += av * BF16_TO_F32(gv4.s1); g2 += av * BF16_TO_F32(gv4.s2); g3 += av * BF16_TO_F32(gv4.s3);
                        u0 += av * BF16_TO_F32(uv4.s0); u1 += av * BF16_TO_F32(uv4.s1); u2 += av * BF16_TO_F32(uv4.s2); u3 += av * BF16_TO_F32(uv4.s3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        g0 += av * BF16_TO_F32(wGate[bBase]); u0 += av * BF16_TO_F32(wUp[bBase]);
                        if (avail > 1u) { g1 += av * BF16_TO_F32(wGate[bBase + 1u]); u1 += av * BF16_TO_F32(wUp[bBase + 1u]); }
                        if (avail > 2u) { g2 += av * BF16_TO_F32(wGate[bBase + 2u]); u2 += av * BF16_TO_F32(wUp[bBase + 2u]); }
                        if (avail > 3u) { g3 += av * BF16_TO_F32(wGate[bBase + 3u]); u3 += av * BF16_TO_F32(wUp[bBase + 3u]); }
                    }
                }

                outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
            }
        }

                /* Flat single-row GEMV + residual add for cached-decode O-projection (#672, Stage A1).
                   a is [aCols], b is [aCols * bCols] row-major (B[k, outCol]), result c[outCol] =
                   sum_k a[k]*b[k*bCols+outCol] + residual[outCol]. One work item per BLOCK output
                   columns, single accumulator over k ascending, no shared-memory staging. */

        __kernel void mlp_block_bf16(
                    __global const float* x,
                    __global const float* gamma,
                    __global const ushort* Wgate,
                    __global const ushort* Wup,
                    __global const ushort* Wdown,
                    __global float* out,
                    __global const float* residual,
                    const uint hidden,
                    const uint intermediate,
                    const float eps)
                {
                    uint lid = get_local_id(0);
                    uint gsize = get_local_size(0);

                    __local float swiglu[MLP_MAX_INTERMEDIATE];

                    // norm scale (each lane computes identically; cheap relative to the GEMVs)
                    float ssq = 0.0f;
                    for (uint k = 0; k < hidden; ++k)
                    {
                        float v = x[k];
                        ssq += v * v;
                    }
                    float normScale = 1.0f / sqrt(ssq / (float)hidden + eps);

                    // phase 1: gate/up/swiglu into shared memory
                    for (uint i = lid; i < intermediate; i += gsize)
                    {
                        float g = 0.0f, u = 0.0f;
                        for (uint k = 0; k < hidden; ++k)
                        {
                            float nk = x[k] * normScale * gamma[k];
                            g += nk * BF16_TO_F32(Wgate[k * intermediate + i]);
                            u += nk * BF16_TO_F32(Wup[k * intermediate + i]);
                        }
                        float siluGate = g / (1.0f + exp(-g));
                        swiglu[i] = siluGate * u;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);

                    // phase 2: down projection + residual
                    for (uint j = lid; j < hidden; j += gsize)
                    {
                        float acc = 0.0f;
                        for (uint i = 0; i < intermediate; ++i)
                            acc += swiglu[i] * BF16_TO_F32(Wdown[i * hidden + j]);
                        out[j] = acc + residual[j];
                    }
                }

        /* Measured candidate geometry: 2x4 @ K16 (issue #784). Plain GEMM, ascending K. */
        __kernel void gemm_reg2x4(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            const uint BR = 2, BC = 4, KT = 16, TILE_K = 16;
            const uint TileRows = TILE_K * BR, TileCols = TILE_K * BC;
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRowBase = get_group_id(0) * TileRows;
            uint colBase = get_group_id(1) * TileCols;
            __local float smem[TILE_K * (KT + TileCols)];
            float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
            float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;

            for (uint k0 = 0; k0 < aCols; k0 += KT)
            {
                uint stripOfThread = (x * BR) / KT;
                for (uint s = 0; s < (TileRows / KT); ++s)
                {
                    if (s == stripOfThread)
                    {
                        if (y < 4u)
                        {
                            for (uint r = 0; r < BR; ++r)
                            {
                                uint srcRow = outRowBase + x * BR + r;
                                uint slot = x * BR + r - s * KT;
                                for (uint kk = 0; kk < KT; kk += TILE_K)
                                {
                                    uint aColBase = k0 + kk + y * 4u;
                                    uint aBase = srcRow * aCols + aColBase;
                                    if (srcRow < aRows && (aColBase + 3u) < aCols)
                                    {
                                        float4 av = vload4(0, a + aBase);
                                        smem[slot + (kk + y * 4u + 0u) * (KT + TileCols)] = av.s0;
                                        smem[slot + (kk + y * 4u + 1u) * (KT + TileCols)] = av.s1;
                                        smem[slot + (kk + y * 4u + 2u) * (KT + TileCols)] = av.s2;
                                        smem[slot + (kk + y * 4u + 3u) * (KT + TileCols)] = av.s3;
                                    }
                                    else
                                    {
                                        for (uint aw = 0u; aw < 4u; ++aw)
                                        {
                                            uint aCol = aColBase + aw;
                                            smem[slot + (kk + y * 4u + aw) * (KT + TileCols)] = (srcRow < aRows && aCol < aCols) ? a[srcRow * aCols + aCol] : 0.0f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (uint kk = 0; kk < KT; kk += TILE_K)
                        for (uint cc = 0; cc < TileCols; cc += TILE_K)
                        {
                            uint srcRow = k0 + kk + x;
                            uint srcCol = colBase + cc + y;
                            smem[(kk + x) + (KT + cc + y) * (KT + TileCols)] = (srcRow < aCols && srcCol < bCols) ? b[srcRow * bCols + srcCol] : 0.0f;
                        }
                    barrier(CLK_LOCAL_MEM_FENCE);
                    if (s == stripOfThread)
                    {
                        for (uint k = 0; k < KT; ++k)
                        {
                            float a0 = smem[(x * BR + 0 - s * KT) + k * (KT + TileCols)];
                            float a1 = smem[(x * BR + 1 - s * KT) + k * (KT + TileCols)];
                            uint cb = y * BC;
                            acc00 += a0 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc01 += a0 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc02 += a0 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc03 += a0 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                            acc10 += a1 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc11 += a1 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc12 += a1 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc13 += a1 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }

            uint d = colBase + y * BC;
            {
                uint outRow = outRowBase + x * BR + 0;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc00; if (d + 1 < bCols) c[dst + 1] = acc01; if (d + 2 < bCols) c[dst + 2] = acc02; if (d + 3 < bCols) c[dst + 3] = acc03; }
            }
            {
                uint outRow = outRowBase + x * BR + 1;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc10; if (d + 1 < bCols) c[dst + 1] = acc11; if (d + 2 < bCols) c[dst + 2] = acc12; if (d + 3 < bCols) c[dst + 3] = acc13; }
            }
        }

        /* Measured candidate geometry: 4x4 @ K16 (issue #784). Plain GEMM, ascending K. */
        __kernel void gemm_reg4x4(
            __global const float* a,
            __global const float* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            const uint BR = 4, BC = 4, KT = 16, TILE_K = 16;
            const uint TileRows = TILE_K * BR, TileCols = TILE_K * BC;
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRowBase = get_group_id(0) * TileRows;
            uint colBase = get_group_id(1) * TileCols;
            __local float smem[TILE_K * (KT + TileCols)];
            float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
            float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
            float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
            float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

            for (uint k0 = 0; k0 < aCols; k0 += KT)
            {
                uint stripOfThread = (x * BR) / KT;
                for (uint s = 0; s < (TileRows / KT); ++s)
                {
                    if (s == stripOfThread)
                    {
                        if (y < 4u)
                        {
                            for (uint r = 0; r < BR; ++r)
                            {
                                uint srcRow = outRowBase + x * BR + r;
                                uint slot = x * BR + r - s * KT;
                                for (uint kk = 0; kk < KT; kk += TILE_K)
                                {
                                    uint aColBase = k0 + kk + y * 4u;
                                    uint aBase = srcRow * aCols + aColBase;
                                    if (srcRow < aRows && (aColBase + 3u) < aCols)
                                    {
                                        float4 av = vload4(0, a + aBase);
                                        smem[slot + (kk + y * 4u + 0u) * (KT + TileCols)] = av.s0;
                                        smem[slot + (kk + y * 4u + 1u) * (KT + TileCols)] = av.s1;
                                        smem[slot + (kk + y * 4u + 2u) * (KT + TileCols)] = av.s2;
                                        smem[slot + (kk + y * 4u + 3u) * (KT + TileCols)] = av.s3;
                                    }
                                    else
                                    {
                                        for (uint aw = 0u; aw < 4u; ++aw)
                                        {
                                            uint aCol = aColBase + aw;
                                            smem[slot + (kk + y * 4u + aw) * (KT + TileCols)] = (srcRow < aRows && aCol < aCols) ? a[srcRow * aCols + aCol] : 0.0f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (uint kk = 0; kk < KT; kk += TILE_K)
                        for (uint cc = 0; cc < TileCols; cc += TILE_K)
                        {
                            uint srcRow = k0 + kk + x;
                            uint srcCol = colBase + cc + y;
                            smem[(kk + x) + (KT + cc + y) * (KT + TileCols)] = (srcRow < aCols && srcCol < bCols) ? b[srcRow * bCols + srcCol] : 0.0f;
                        }
                    barrier(CLK_LOCAL_MEM_FENCE);
                    if (s == stripOfThread)
                    {
                        for (uint k = 0; k < KT; ++k)
                        {
                            float a0 = smem[(x * BR + 0 - s * KT) + k * (KT + TileCols)];
                            float a1 = smem[(x * BR + 1 - s * KT) + k * (KT + TileCols)];
                            float a2 = smem[(x * BR + 2 - s * KT) + k * (KT + TileCols)];
                            float a3 = smem[(x * BR + 3 - s * KT) + k * (KT + TileCols)];
                            uint cb = y * BC;
                            acc00 += a0 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc01 += a0 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc02 += a0 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc03 += a0 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                            acc10 += a1 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc11 += a1 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc12 += a1 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc13 += a1 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                            acc20 += a2 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc21 += a2 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc22 += a2 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc23 += a2 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                            acc30 += a3 * smem[k + (KT + cb + 0) * (KT + TileCols)];
                            acc31 += a3 * smem[k + (KT + cb + 1) * (KT + TileCols)];
                            acc32 += a3 * smem[k + (KT + cb + 2) * (KT + TileCols)];
                            acc33 += a3 * smem[k + (KT + cb + 3) * (KT + TileCols)];
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }

            uint d = colBase + y * BC;
            {
                uint outRow = outRowBase + x * BR + 0;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc00; if (d + 1 < bCols) c[dst + 1] = acc01; if (d + 2 < bCols) c[dst + 2] = acc02; if (d + 3 < bCols) c[dst + 3] = acc03; }
            }
            {
                uint outRow = outRowBase + x * BR + 1;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc10; if (d + 1 < bCols) c[dst + 1] = acc11; if (d + 2 < bCols) c[dst + 2] = acc12; if (d + 3 < bCols) c[dst + 3] = acc13; }
            }
            {
                uint outRow = outRowBase + x * BR + 2;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc20; if (d + 1 < bCols) c[dst + 1] = acc21; if (d + 2 < bCols) c[dst + 2] = acc22; if (d + 3 < bCols) c[dst + 3] = acc23; }
            }
            {
                uint outRow = outRowBase + x * BR + 3;
                if (outRow < aRows) { uint dst = outRow * bCols + d; if (d + 0 < bCols) c[dst + 0] = acc30; if (d + 1 < bCols) c[dst + 1] = acc31; if (d + 2 < bCols) c[dst + 2] = acc32; if (d + 3 < bCols) c[dst + 3] = acc33; }
            }
        }

        __kernel void embedding_gather_pool(
            __global const int* ids, __global const float* table, __global float* out,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batchSize * embedDim;
            if (idx >= total) return;
            uint b = idx / embedDim;
            uint e = idx % embedDim;
            float acc = 0.0f;
            for (uint s = 0; s < seqLen; ++s) {
                int tid = ids[b * seqLen + s];
                acc += table[(uint)tid * embedDim + e];
            }
            float denom = seqLen > 0u ? (float)seqLen : 1.0f;
            out[idx] = acc / denom;
        }

        __kernel void embedding_gather_input(
            __global const int* ids, __global const float* table, __global float* out,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batchSize * embedDim * seqLen;
            if (idx >= total) return;
            uint s = idx % seqLen;
            uint tmp = idx / seqLen;
            uint e = tmp % embedDim;
            uint b = tmp / embedDim;
            int tid = ids[b * seqLen + s];
            out[idx] = table[(uint)tid * embedDim + e];
        }

        __kernel void embedding_backward_pool(
            __global const int* ids, __global const float* dPooled, __global float* gradEmb,
            const uint batchSize, const uint seqLen, const uint embedDim,
            const float poolScale)
        {
            uint e = get_global_id(0);
            if (e >= embedDim) return;
            for (uint b = 0; b < batchSize; ++b)
                for (uint s = 0; s < seqLen; ++s)
                {
                    uint tid = (uint)ids[b * seqLen + s];
                    gradEmb[tid * embedDim + e] += poolScale * dPooled[b * embedDim + e];
                }
        }

        __kernel void embedding_backward_input(
            __global const int* ids, __global const float* dX, __global float* gradEmb,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint e = get_global_id(0);
            if (e >= embedDim) return;
            for (uint b = 0; b < batchSize; ++b)
                for (uint s = 0; s < seqLen; ++s)
                {
                    uint tid = (uint)ids[b * seqLen + s];
                    uint dIdx = b * embedDim * seqLen + e * seqLen + s;
                    gradEmb[tid * embedDim + e] += dX[dIdx];
                }
        }

        __kernel void embedding_gather_tokens(
            __global const int* ids, __global const float* table, __global float* out,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batchSize * seqLen * embedDim;
            if (idx >= total) return;
            uint t = idx / embedDim;
            uint e = idx % embedDim;
            int tid = ids[t];
            out[idx] = table[(uint)tid * embedDim + e];
        }

        __kernel void embedding_backward_tokens(
            __global const int* ids, __global const float* dX, __global float* gradEmb,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint e = get_global_id(0);
            if (e >= embedDim) return;
            uint n = batchSize * seqLen;
            for (uint t = 0; t < n; ++t)
            {
                uint tid = (uint)ids[t];
                gradEmb[tid * embedDim + e] += dX[t * embedDim + e];
            }
        }

        /* The split half of gemm_row4_gelu: same gelu_exact() text, so running
           gemm_row4_bias -> gelu reproduces the fused epilogue bit for bit while keeping the
           pre-activation that gelu_backward needs. */
        __kernel void gelu(__global const float* x, __global float* y, const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            y[idx] = gelu_exact(x[idx]);
        }

        /* PyTorch tanh-approx GELU used by EmbeddingGemma-2 (gelu_pytorch_tanh):
           0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))). */
        __kernel void gelu_tanh(__global const float* x, __global float* y, const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float v = x[idx];
            float v3 = v * v * v;
            float inner = 0.7978845608028654f * (v + 0.044715f * v3);
            y[idx] = 0.5f * v * (1.0f + tanh(inner));
        }

        /* Row-major embedding scatter for a [rows, hidden] activation: ids[row] picks the table
           row, one work item per embedding column, rows ascending and deterministic.
           embedding_backward_input is the pooled classifier's column-major sibling and cannot
           address this layout. */
        __kernel void embedding_backward_rows(
            __global const int* ids, __global const float* dX, __global float* gradEmb,
            const uint rows, const uint embedDim)
        {
            uint e = get_global_id(0);
            if (e >= embedDim) return;
            for (uint r = 0; r < rows; ++r)
                gradEmb[(uint)ids[r] * embedDim + e] += dX[r * embedDim + e];
        }

        /* gather_rows backward (the CLS pick): dX is a pre-zeroed [rows, hidden] buffer whose row
           b * seqLen receives dCls[b]. One work item per column, batch ascending. */
        __kernel void scatter_rows(
            __global const float* dCls, __global float* dX,
            const uint batchSize, const uint seqLen, const uint embedDim)
        {
            uint e = get_global_id(0);
            if (e >= embedDim) return;
            for (uint b = 0; b < batchSize; ++b)
                dX[(b * seqLen) * embedDim + e] = dCls[b * embedDim + e];
        }

        /* Extract one layer slice from a (row, layer, pleDim) contiguous PLE buffer into a
           (row, pleDim) contiguous per-layer buffer. One work item per output element. */
        __kernel void extract_ple_layer(
            __global const float* src,
            __global float* dst,
            const uint rows,
            const uint pleDim,
            const uint numLayers,
            const uint layer)
        {
            uint idx = get_global_id(0);
            uint total = rows * pleDim;
            if (idx >= total) return;
            uint r = idx / pleDim;
            uint d = idx % pleDim;
            dst[idx] = src[r * numLayers * pleDim + layer * pleDim + d];
        }

        /* Masked mean pool over rows: pooled[d] = sum_r(hidden[r,H+d] * mask[r]) / sum_r(mask[r]).
           One work item per hidden dimension. */
        __kernel void masked_mean_pool(
            __global const float* hidden,
            __global const float* mask,
            __global float* pooled,
            const uint rows,
            const uint hiddenDim)
        {
            uint d = get_global_id(0);
            if (d >= hiddenDim) return;
            float sum = 0.0f;
            float denom = 0.0f;
            for (uint r = 0; r < rows; ++r)
            {
                float m = mask[r];
                sum += hidden[r * hiddenDim + d] * m;
                denom += m;
            }
            pooled[d] = denom > 0.0f ? (sum / denom) : 0.0f;
        }

        /* L2-normalize each row: y[r,c] = x[r,c] / sqrt(sum_c x[r,c]^2). If norm is zero, row is left unchanged.
           One work item per row. */
        __kernel void l2_normalize(
            __global const float* x,
            __global float* y,
            const uint rows,
            const uint cols)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float v = x[off + c];
                sumSq += v * v;
            }
            if (sumSq <= 0.0f)
            {
                if (x == y) return;
                for (uint c = 0; c < cols; ++c)
                    y[off + c] = x[off + c];
                return;
            }
            float inv = 1.0f / sqrt(sumSq);
            for (uint c = 0; c < cols; ++c)
                y[off + c] = x[off + c] * inv;
        }


        __kernel void fusion_forward(
            __global const float* S,
            __global const float* P,
            __global const float* W,
            __global float* F,
            __global float* D,
            const uint rows)
        {
            uint i = get_global_id(0);
            if (i >= rows) return;
            float num = 0.0f;
            float den = 0.0f;
            for (int k = 0; k < 4; k++) {
                float p = P[i * 4 + k];
                if (p == 0.0f) continue;
                float s = S[i * 4 + k];
                float w = W[k];
                num += p * s * w;
                den += p * w;
            }
            if (den == 0.0f) {
                F[i] = 0.0f;
                D[i] = 0.0f;
                return;
            }
            F[i] = num / den;
            D[i] = den;
        }

        __kernel void fusion_wgrad(
            __global const float* S,
            __global const float* P,
            __global const float* G,
            __global const float* F,
            __global const float* D,
            __global float* dW,
            const uint rows)
        {
            uint k = get_global_id(0);
            if (k >= 4) return;
            float acc = 0.0f;
            for (uint i = 0; i < rows; i++) {
                float p = P[i * 4 + k];
                if (p == 0.0f) continue;
                float s = S[i * 4 + k];
                acc += G[i] * p * (s - F[i]) / D[i];
            }
            dW[k] = acc;
        }


        /* Activation-level BF16 elementwise kernels (issue #1102). Activations are stored as
           BF16 (ushort) and converted to f32 in-register; reductions stay f32. */
        __kernel void layer_norm_bf16_act(
            __global const ushort* x,
            __global const float* gamma,
            __global const float* beta,
            __global ushort* y,
            const uint rows,
            const uint cols,
            const float eps)
        {
            uint r = get_global_id(0);
            if (r >= rows) return;
            uint off = r * cols;
            float sum = 0.0f;
            for (uint c = 0; c < cols; ++c)
                sum += BF16_TO_F32(x[off + c]);
            float mean = sum / (float)cols;
            float sumSq = 0.0f;
            for (uint c = 0; c < cols; ++c)
            {
                float d = BF16_TO_F32(x[off + c]) - mean;
                sumSq += d * d;
            }
            float invStd = 1.0f / sqrt(sumSq / (float)cols + eps);
            for (uint c = 0; c < cols; ++c)
            {
                float v = (BF16_TO_F32(x[off + c]) - mean) * invStd * gamma[c] + beta[c];
                y[off + c] = (ushort)(as_uint(v) >> 16);
            }
        }

        __kernel void add_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* y,
            const uint n)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            float va = BF16_TO_F32(a[idx]);
            float vb = BF16_TO_F32(b[idx]);
            y[idx] = (ushort)(as_uint(va + vb) >> 16);
        }

        __kernel void add_bias_bf16_act(
            __global const ushort* x,
            __global const float* bias,
            __global ushort* y,
            const uint rows,
            const uint cols)
        {
            uint idx = get_global_id(0);
            if (idx >= rows * cols) return;
            float v = BF16_TO_F32(x[idx]) + bias[idx % cols];
            y[idx] = (ushort)(as_uint(v) >> 16);
        }

        __kernel void gather_rows_bf16_act(
            __global const ushort* table,
            __global const int* ids,
            __global ushort* y,
            const uint n,
            const uint hidden)
        {
            uint idx = get_global_id(0);
            if (idx >= n) return;
            uint row = idx / hidden;
            uint col = idx - row * hidden;
            y[idx] = table[(uint)ids[row] * hidden + col];
        }


        #define GEMM_ROW4_ACCUMULATE_BF16_ACT \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        ushort4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = BF16_TO_F32(av.s0); \
                        smem[x + (y * 4u + 1u) * TILE] = BF16_TO_F32(av.s1); \
                        smem[x + (y * 4u + 2u) * TILE] = BF16_TO_F32(av.s2); \
                        smem[x + (y * 4u + 3u) * TILE] = BF16_TO_F32(av.s3); \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? BF16_TO_F32(a[outRow * aCols + aCol]) : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    uint bBase = bRow * bCols + outCol0; \
                    if (bRow < aCols && (outCol0 + 3u) < bCols) { \
                        ushort4 bv = vload4(0, b + bBase); \
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = BF16_TO_F32(bv.s0); \
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = BF16_TO_F32(bv.s1); \
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = BF16_TO_F32(bv.s2); \
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = BF16_TO_F32(bv.s3); \
                    } else { \
                        for (uint w = 0; w < BLOCK; ++w) { \
                            uint outCol = outCol0 + w; \
                            smem[x + (TILE + y * BLOCK + w) * TILE] = \
                                (bRow < aCols && outCol < bCols) ? BF16_TO_F32(b[bRow * bCols + outCol]) : 0.0f; \
                        } \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        __kernel void gemm_row4_bias_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16_ACT
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = (ushort)(as_uint(a0 + b0) >> 16);
                if (c1 < bCols) c[rowBase + 1] = (ushort)(as_uint(a1 + b1) >> 16);
                if (c2 < bCols) c[rowBase + 2] = (ushort)(as_uint(a2 + b2) >> 16);
                if (c3 < bCols) c[rowBase + 3] = (ushort)(as_uint(a3 + b3) >> 16);
            }
        }

        __kernel void gemm_row4_bias_rope_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* c,
            __global const float* bias,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numHeads,
            const uint headDim,
            const uint hasBias)
        {
            __local float sout[TILE * TILECOLS];
            GEMM_ROW4_ACCUMULATE_BF16_ACT
            uint ropeHalf = headDim >> 1;
            uint colInTile0 = y * BLOCK;
            float v0 = (c0 < bCols) ? a0 + (hasBias != 0u ? bias[c0] : 0.0f) : 0.0f;
            float v1 = (c1 < bCols) ? a1 + (hasBias != 0u ? bias[c1] : 0.0f) : 0.0f;
            float v2 = (c2 < bCols) ? a2 + (hasBias != 0u ? bias[c2] : 0.0f) : 0.0f;
            float v3 = (c3 < bCols) ? a3 + (hasBias != 0u ? bias[c3] : 0.0f) : 0.0f;
            sout[x + (colInTile0 + 0u) * TILE] = v0;
            sout[x + (colInTile0 + 1u) * TILE] = v1;
            sout[x + (colInTile0 + 2u) * TILE] = v2;
            sout[x + (colInTile0 + 3u) * TILE] = v3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (outRow < aRows && colInTile0 < ropeHalf) {
                uint pos = (uint)posIds[outRow];
                uint base = pos * ropeHalf;
                uint rowBase = outRow * bCols + colBase;
                for (uint w = 0u; w < 4u; ++w) {
                    uint ci = colInTile0 + w;
                    uint loCol = colBase + ci;
                    uint hiCol = loCol + ropeHalf;
                    if (loCol < bCols && hiCol < bCols) {
                        float lo = sout[x + ci * TILE];
                        float hi = sout[x + (ci + ropeHalf) * TILE];
                        float co = cosTab[base + ci];
                        float si = sinTab[base + ci];
                        c[rowBase + ci] = (ushort)(as_uint(lo * co - hi * si) >> 16);
                        c[rowBase + ci + ropeHalf] = (ushort)(as_uint(lo * si + hi * co) >> 16);
                    } else if (loCol < bCols) {
                        c[rowBase + ci] = (ushort)(as_uint(sout[x + ci * TILE]) >> 16);
                    }
                }
            }
        }

        __kernel void gemm_row4_gelu_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16_ACT
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = (ushort)(as_uint(gelu_exact(a0 + b0)) >> 16);
                if (c1 < bCols) c[rowBase + 1] = (ushort)(as_uint(gelu_exact(a1 + b1)) >> 16);
                if (c2 < bCols) c[rowBase + 2] = (ushort)(as_uint(gelu_exact(a2 + b2)) >> 16);
                if (c3 < bCols) c[rowBase + 3] = (ushort)(as_uint(gelu_exact(a3 + b3)) >> 16);
            }
        }

        __kernel void gemm_row4_relu_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_BF16_ACT
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                float r0 = a0 + b0; if (r0 < 0.0f) r0 = 0.0f;
                float r1 = a1 + b1; if (r1 < 0.0f) r1 = 0.0f;
                float r2 = a2 + b2; if (r2 < 0.0f) r2 = 0.0f;
                float r3 = a3 + b3; if (r3 < 0.0f) r3 = 0.0f;
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = (ushort)(as_uint(r0) >> 16);
                if (c1 < bCols) c[rowBase + 1] = (ushort)(as_uint(r1) >> 16);
                if (c2 < bCols) c[rowBase + 2] = (ushort)(as_uint(r2) >> 16);
                if (c3 < bCols) c[rowBase + 3] = (ushort)(as_uint(r3) >> 16);
            }
        }

        __kernel void gemm_row4_qkv_bf16_act(
            __global const ushort* a,
            __global const ushort* b,
            __global ushort* c,
            __global const float* bias,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint blockWidth)
        {
            GEMM_ROW4_ACCUMULATE_BF16_ACT
            if (outRow < aRows)
            {
                float b0 = c0 < bCols ? bias[c0] : 0.0f;
                float b1 = c1 < bCols ? bias[c1] : 0.0f;
                float b2 = c2 < bCols ? bias[c2] : 0.0f;
                float b3 = c3 < bCols ? bias[c3] : 0.0f;
                if (c0 < bCols) c[qkv_dest(c0, outRow, aRows, blockWidth)] = (ushort)(as_uint(a0 + b0) >> 16);
                if (c1 < bCols) c[qkv_dest(c1, outRow, aRows, blockWidth)] = (ushort)(as_uint(a1 + b1) >> 16);
                if (c2 < bCols) c[qkv_dest(c2, outRow, aRows, blockWidth)] = (ushort)(as_uint(a2 + b2) >> 16);
                if (c3 < bCols) c[qkv_dest(c3, outRow, aRows, blockWidth)] = (ushort)(as_uint(a3 + b3) >> 16);
            }
        }

        #ifdef SILK_SUBGROUPS
        /* K-split subgroup variant of rms_norm_gemv (#1486): the RMS-norm sum of squares is
           reduced across the subgroup (as before), AND the per-output-column contraction over k
           is split across subgroup lanes (k = sgLocal; k += sgSize) with partial dot products
           combined via sub_group_reduce_add. Accumulation order is strided, so results differ
           from the base kernel by a few ULP; parity is tolerance-based. Geometry: one subgroup
           per BLOCK (4) output columns, so the launch uses GemvKSplitGlobalCols. */
        __kernel void rms_norm_gemv_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const float* w0,
            __global const float* bias0,
            __global float* out0,
            __global const float* w1,
            __global const float* bias1,
            __global float* out1,
            __global const float* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + 3u) / 4u;
            uint groups1 = (cols1 + 3u) / 4u;

            __global const float* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0)
            {
                b = w0; bias = bias0; c = out0; bCols = cols0; colBase = g * 4u;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; bias = bias1; c = out1; bCols = cols1; colBase = (g - groups0) * 4u;
            }
            else
            {
                b = w2; bias = bias2; c = out2; bCols = cols2; colBase = (g - groups0 - groups1) * 4u;
            }

            uint col = colBase;
            uint lid = get_local_id(0);

            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize)
            {
                float v = x[k];
                partial += v * v;
            }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= bCols)
                    return;

                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        pa0 += av * bv.s0;
                        pa1 += av * bv.s1;
                        pa2 += av * bv.s2;
                        pa3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * b[bBase];
                        if (avail > 1u) pa1 += av * b[bBase + 1u];
                        if (avail > 2u) pa2 += av * b[bBase + 2u];
                        if (avail > 3u) pa3 += av * b[bBase + 3u];
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);

                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
                return;
            }
            else
            {
                if (col >= bCols)
                    return;

                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        pa0 += av * bv.s0;
                        pa1 += av * bv.s1;
                        pa2 += av * bv.s2;
                        pa3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * b[bBase];
                        if (avail > 1u) pa1 += av * b[bBase + 1u];
                        if (avail > 2u) pa2 += av * b[bBase + 2u];
                        if (avail > 3u) pa3 += av * b[bBase + 3u];
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);

                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
            }
        }

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461), subgroup variant.
           One subgroup cooperates on 4 pair outputs (Q/K) or 4 contiguous outputs (V). */
        __kernel void rms_norm_gemv_subgroup_rope(
            __global const float* x,
            __global const float* gamma,
            __global const float* w0,
            __global const float* bias0,
            __global float* out0,
            __global const float* w1,
            __global const float* bias1,
            __global float* out1,
            __global const float* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + 3u) / 4u;
            uint groups1 = (pairCols1 + 3u) / 4u;

            uint g = get_group_id(0);
            __global const float* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint base;
            uint slot;
            if (g < groups0)
            {
                b = w0; bias = bias0; c = out0; bCols = cols0; base = g * 4u; slot = 0u;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; bias = bias1; c = out1; bCols = cols1; base = (g - groups0) * 4u; slot = 1u;
            }
            else
            {
                b = w2; bias = bias2; c = out2; bCols = cols2; base = (g - groups0 - groups1) * 4u; slot = 2u;
            }

            uint lid = get_local_id(0);
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize)
            {
                float v = x[k];
                partial += v * v;
            }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    float plo0 = 0.0f, plo1 = 0.0f, plo2 = 0.0f, plo3 = 0.0f;
                    float phi0 = 0.0f, phi1 = 0.0f, phi2 = 0.0f, phi3 = 0.0f;
                    if (avail >= 4u)
                    {
                        uint h0 = base / halfDim; uint i0 = base - h0 * halfDim;
                        uint h1 = (base + 1u) / halfDim; uint i1 = (base + 1u) - h1 * halfDim;
                        uint h2 = (base + 2u) / halfDim; uint i2 = (base + 2u) - h2 * halfDim;
                        uint h3 = (base + 3u) / halfDim; uint i3 = (base + 3u) - h3 * halfDim;
                        uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        for (uint k = sgLocal; k < aCols; k += sgSize)
                        {
                            float av = normed[k];
                            uint bRow = k * bCols;
                            plo0 += av * b[bRow + ac0]; phi0 += av * b[bRow + uc0];
                            plo1 += av * b[bRow + ac1]; phi1 += av * b[bRow + uc1];
                            plo2 += av * b[bRow + ac2]; phi2 += av * b[bRow + uc2];
                            plo3 += av * b[bRow + ac3]; phi3 += av * b[bRow + uc3];
                        }
                        float lo0 = sub_group_reduce_add(plo0); float hi0 = sub_group_reduce_add(phi0);
                        float lo1 = sub_group_reduce_add(plo1); float hi1 = sub_group_reduce_add(phi1);
                        float lo2 = sub_group_reduce_add(plo2); float hi2 = sub_group_reduce_add(phi2);
                        float lo3 = sub_group_reduce_add(plo3); float hi3 = sub_group_reduce_add(phi3);
                        if (sgLocal == 0u)
                        {
                            if (hasBias != 0u)
                            {
                                lo0 += bias[ac0]; hi0 += bias[uc0];
                                lo1 += bias[ac1]; hi1 += bias[uc1];
                                lo2 += bias[ac2]; hi2 += bias[uc2];
                                lo3 += bias[ac3]; hi3 += bias[uc3];
                            }
                            uint pos = (uint)posIds[0] * halfDim;
                            float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                            float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                            float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                            float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                            c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                            c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                            c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                            c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                        }
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol = base + j;
                            uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i; uint uc = ac + halfDim;
                            float plo = 0.0f, phi = 0.0f;
                            for (uint k = sgLocal; k < aCols; k += sgSize)
                            {
                                float av = normed[k];
                                uint bRow = k * bCols;
                                plo += av * b[bRow + ac];
                                phi += av * b[bRow + uc];
                            }
                            float lo = sub_group_reduce_add(plo);
                            float hi = sub_group_reduce_add(phi);
                            if (sgLocal == 0u)
                            {
                                if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                                uint t = (uint)posIds[0] * halfDim + i;
                                float cc = cosTab[t]; float ss = sinTab[t];
                                c[ac] = lo * cc - hi * ss;
                                c[uc] = lo * ss + hi * cc;
                            }
                        }
                    }
                    return;
                }

                uint col = base;
                if (col >= bCols) return;
                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        pa0 += av * bv.s0; pa1 += av * bv.s1; pa2 += av * bv.s2; pa3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * b[bBase];
                        if (avail > 1u) pa1 += av * b[bBase + 1u];
                        if (avail > 2u) pa2 += av * b[bBase + 2u];
                        if (avail > 3u) pa3 += av * b[bBase + 3u];
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);
                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = base + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float plo = 0.0f, phi = 0.0f;
                        for (uint k = sgLocal; k < aCols; k += sgSize)
                        {
                            float av = x[k] * normScale * gamma[k];
                            uint bRow = k * bCols;
                            plo += av * b[bRow + ac];
                            phi += av * b[bRow + uc];
                        }
                        float lo = sub_group_reduce_add(plo);
                        float hi = sub_group_reduce_add(phi);
                        if (sgLocal == 0u)
                        {
                            if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                            uint t = (uint)posIds[0] * halfDim + i;
                            float cc = cosTab[t]; float ss = sinTab[t];
                            c[ac] = lo * cc - hi * ss;
                            c[uc] = lo * ss + hi * cc;
                        }
                    }
                    return;
                }

                uint col = base;
                if (col >= bCols) return;
                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        float4 bv = vload4(0, b + bBase);
                        pa0 += av * bv.s0; pa1 += av * bv.s1; pa2 += av * bv.s2; pa3 += av * bv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * b[bBase];
                        if (avail > 1u) pa1 += av * b[bBase + 1u];
                        if (avail > 2u) pa2 += av * b[bBase + 2u];
                        if (avail > 3u) pa3 += av * b[bBase + 3u];
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);
                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
            }
        }

        __kernel void rms_norm_gemv_swiglu_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const float* wGate,
            __global const float* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * 4u;
            uint lid = get_local_id(0);

            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize)
            {
                float v = x[k];
                partial += v * v;
            }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        float4 gv = vload4(0, wGate + bBase);
                        float4 uv = vload4(0, wUp + bBase);
                        pg0 += av * gv.s0; pg1 += av * gv.s1; pg2 += av * gv.s2; pg3 += av * gv.s3;
                        pu0 += av * uv.s0; pu1 += av * uv.s1; pu2 += av * uv.s2; pu3 += av * uv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        pg0 += av * wGate[bBase]; pu0 += av * wUp[bBase];
                        if (avail > 1u) { pg1 += av * wGate[bBase + 1u]; pu1 += av * wUp[bBase + 1u]; }
                        if (avail > 2u) { pg2 += av * wGate[bBase + 2u]; pu2 += av * wUp[bBase + 2u]; }
                        if (avail > 3u) { pg3 += av * wGate[bBase + 3u]; pu3 += av * wUp[bBase + 3u]; }
                    }
                }
                float g0 = sub_group_reduce_add(pg0); float g1 = sub_group_reduce_add(pg1); float g2 = sub_group_reduce_add(pg2); float g3 = sub_group_reduce_add(pg3);
                float u0 = sub_group_reduce_add(pu0); float u1 = sub_group_reduce_add(pu1); float u2 = sub_group_reduce_add(pu2); float u3 = sub_group_reduce_add(pu3);
                if (sgLocal == 0u)
                {
                    outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                    if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                    if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                    if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                }
                return;
            }
            else
            {
                if (col >= interCols)
                    return;
                uint avail = interCols - col;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        float4 gv = vload4(0, wGate + bBase);
                        float4 uv = vload4(0, wUp + bBase);
                        pg0 += av * gv.s0; pg1 += av * gv.s1; pg2 += av * gv.s2; pg3 += av * gv.s3;
                        pu0 += av * uv.s0; pu1 += av * uv.s1; pu2 += av * uv.s2; pu3 += av * uv.s3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        pg0 += av * wGate[bBase]; pu0 += av * wUp[bBase];
                        if (avail > 1u) { pg1 += av * wGate[bBase + 1u]; pu1 += av * wUp[bBase + 1u]; }
                        if (avail > 2u) { pg2 += av * wGate[bBase + 2u]; pu2 += av * wUp[bBase + 2u]; }
                        if (avail > 3u) { pg3 += av * wGate[bBase + 3u]; pu3 += av * wUp[bBase + 3u]; }
                    }
                }
                float g0 = sub_group_reduce_add(pg0); float g1 = sub_group_reduce_add(pg1); float g2 = sub_group_reduce_add(pg2); float g3 = sub_group_reduce_add(pg3);
                float u0 = sub_group_reduce_add(pu0); float u1 = sub_group_reduce_add(pu1); float u2 = sub_group_reduce_add(pu2); float u3 = sub_group_reduce_add(pu3);
                if (sgLocal == 0u)
                {
                    outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                    if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                    if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                    if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                }
            }
        }

        __kernel void rms_norm_gemv_subgroup_bf16(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* w0,
            __global const float* bias0,
            __global float* out0,
            __global const ushort* w1,
            __global const float* bias1,
            __global float* out1,
            __global const ushort* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + 3u) / 4u;
            uint groups1 = (cols1 + 3u) / 4u;

            __global const ushort* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0)
            {
                b = w0; bias = bias0; c = out0; bCols = cols0; colBase = g * 4u;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; bias = bias1; c = out1; bCols = cols1; colBase = (g - groups0) * 4u;
            }
            else
            {
                b = w2; bias = bias2; c = out2; bCols = cols2; colBase = (g - groups0 - groups1) * 4u;
            }

            uint col = colBase;
            uint lid = get_local_id(0);

            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize)
            {
                float v = x[k];
                partial += v * v;
            }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= bCols)
                    return;

                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        ushort4 bv4 = vload4(0, b + bBase);
                        pa0 += av * BF16_TO_F32(bv4.s0);
                        pa1 += av * BF16_TO_F32(bv4.s1);
                        pa2 += av * BF16_TO_F32(bv4.s2);
                        pa3 += av * BF16_TO_F32(bv4.s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * BF16_TO_F32(b[bBase]);
                        if (avail > 1u) pa1 += av * BF16_TO_F32(b[bBase + 1u]);
                        if (avail > 2u) pa2 += av * BF16_TO_F32(b[bBase + 2u]);
                        if (avail > 3u) pa3 += av * BF16_TO_F32(b[bBase + 3u]);
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);

                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
                return;
            }
            else
            {
                if (col >= bCols)
                    return;

                uint avail = bCols - col;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        ushort4 bv4 = vload4(0, b + bBase);
                        pa0 += av * BF16_TO_F32(bv4.s0);
                        pa1 += av * BF16_TO_F32(bv4.s1);
                        pa2 += av * BF16_TO_F32(bv4.s2);
                        pa3 += av * BF16_TO_F32(bv4.s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        pa0 += av * BF16_TO_F32(b[bBase]);
                        if (avail > 1u) pa1 += av * BF16_TO_F32(b[bBase + 1u]);
                        if (avail > 2u) pa2 += av * BF16_TO_F32(b[bBase + 2u]);
                        if (avail > 3u) pa3 += av * BF16_TO_F32(b[bBase + 3u]);
                    }
                }
                float a0 = sub_group_reduce_add(pa0);
                float a1 = sub_group_reduce_add(pa1);
                float a2 = sub_group_reduce_add(pa2);
                float a3 = sub_group_reduce_add(pa3);

                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[col] = a0 + bias[col];
                        if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                        if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                        if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                    }
                    else
                    {
                        c[col] = a0;
                        if (avail > 1u) c[col + 1u] = a1;
                        if (avail > 2u) c[col + 2u] = a2;
                        if (avail > 3u) c[col + 3u] = a3;
                    }
                }
            }
        }

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461), BF16 subgroup. */
        __kernel void rms_norm_gemv_subgroup_bf16_rope(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* w0,
            __global const float* bias0,
            __global float* out0,
            __global const ushort* w1,
            __global const float* bias1,
            __global float* out1,
            __global const ushort* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + 3u) / 4u;
            uint groups1 = (pairCols1 + 3u) / 4u;

            uint g = get_group_id(0);
            __global const ushort* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint base;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; base = g * 4u; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; base = (g - groups0) * 4u; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; base = (g - groups0 - groups1) * 4u; slot = 2u; }

            uint lid = get_local_id(0);
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    float plo0=0,plo1=0,plo2=0,plo3=0,phi0=0,phi1=0,phi2=0,phi3=0;
                    if (avail >= 4u)
                    {
                        uint h0=base/halfDim; uint i0=base-h0*halfDim; uint ac0=h0*headDim+i0; uint uc0=ac0+halfDim;
                        uint h1=(base+1u)/halfDim; uint i1=(base+1u)-h1*halfDim; uint ac1=h1*headDim+i1; uint uc1=ac1+halfDim;
                        uint h2=(base+2u)/halfDim; uint i2=(base+2u)-h2*halfDim; uint ac2=h2*headDim+i2; uint uc2=ac2+halfDim;
                        uint h3=(base+3u)/halfDim; uint i3=(base+3u)-h3*halfDim; uint ac3=h3*headDim+i3; uint uc3=ac3+halfDim;
                        for (uint k = sgLocal; k < aCols; k += sgSize)
                        {
                            float av = normed[k]; uint bRow = k * bCols;
                            plo0 += av*BF16_TO_F32(b[bRow+ac0]); phi0 += av*BF16_TO_F32(b[bRow+uc0]);
                            plo1 += av*BF16_TO_F32(b[bRow+ac1]); phi1 += av*BF16_TO_F32(b[bRow+uc1]);
                            plo2 += av*BF16_TO_F32(b[bRow+ac2]); phi2 += av*BF16_TO_F32(b[bRow+uc2]);
                            plo3 += av*BF16_TO_F32(b[bRow+ac3]); phi3 += av*BF16_TO_F32(b[bRow+uc3]);
                        }
                        float lo0=sub_group_reduce_add(plo0), hi0=sub_group_reduce_add(phi0);
                        float lo1=sub_group_reduce_add(plo1), hi1=sub_group_reduce_add(phi1);
                        float lo2=sub_group_reduce_add(plo2), hi2=sub_group_reduce_add(phi2);
                        float lo3=sub_group_reduce_add(plo3), hi3=sub_group_reduce_add(phi3);
                        if (sgLocal == 0u)
                        {
                            if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                            uint pos=(uint)posIds[0]*halfDim;
                            float c0c=cosTab[pos+i0],s0s=sinTab[pos+i0]; float c1c=cosTab[pos+i1],s1s=sinTab[pos+i1];
                            float c2c=cosTab[pos+i2],s2s=sinTab[pos+i2]; float c3c=cosTab[pos+i3],s3s=sinTab[pos+i3];
                            c[ac0]=lo0*c0c-hi0*s0s; c[uc0]=lo0*s0s+hi0*c0c;
                            c[ac1]=lo1*c1c-hi1*s1s; c[uc1]=lo1*s1s+hi1*c1c;
                            c[ac2]=lo2*c2c-hi2*s2s; c[uc2]=lo2*s2s+hi2*c2c;
                            c[ac3]=lo3*c3c-hi3*s3s; c[uc3]=lo3*s3s+hi3*c3c;
                        }
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol=base+j; uint h=pCol/halfDim; uint i=pCol-h*halfDim; uint ac=h*headDim+i; uint uc=ac+halfDim;
                            float plo=0,phi=0;
                            for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bRow=k*bCols; plo+=av*BF16_TO_F32(b[bRow+ac]); phi+=av*BF16_TO_F32(b[bRow+uc]); }
                            float lo=sub_group_reduce_add(plo), hi=sub_group_reduce_add(phi);
                            if (sgLocal==0u){ if(hasBias!=0u){lo+=bias[ac];hi+=bias[uc];} uint t=(uint)posIds[0]*halfDim+i; float cc=cosTab[t],ss=sinTab[t]; c[ac]=lo*cc-hi*ss; c[uc]=lo*ss+hi*cc; }
                        }
                    }
                    return;
                }

                uint col = base;
                if (col >= bCols) return;
                uint avail = bCols - col;
                float pa0=0,pa1=0,pa2=0,pa3=0;
                if (avail >= 4u)
                {
                    for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bBase=k*bCols+col; ushort4 bv=vload4(0,b+bBase); pa0+=av*BF16_TO_F32(bv.s0); pa1+=av*BF16_TO_F32(bv.s1); pa2+=av*BF16_TO_F32(bv.s2); pa3+=av*BF16_TO_F32(bv.s3); }
                }
                else
                {
                    for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bBase=k*bCols+col; pa0+=av*BF16_TO_F32(b[bBase]); if(avail>1u) pa1+=av*BF16_TO_F32(b[bBase+1u]); if(avail>2u) pa2+=av*BF16_TO_F32(b[bBase+2u]); if(avail>3u) pa3+=av*BF16_TO_F32(b[bBase+3u]); }
                }
                float a0=sub_group_reduce_add(pa0),a1=sub_group_reduce_add(pa1),a2=sub_group_reduce_add(pa2),a3=sub_group_reduce_add(pa3);
                if (sgLocal==0u)
                {
                    if(hasBias!=0u){ c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; }
                    else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; }
                }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    for (uint j=0;j<avail&&j<4u;++j)
                    {
                        uint pCol=base+j; uint h=pCol/halfDim; uint i=pCol-h*halfDim; uint ac=h*headDim+i; uint uc=ac+halfDim;
                        float plo=0,phi=0;
                        for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bRow=k*bCols; plo+=av*BF16_TO_F32(b[bRow+ac]); phi+=av*BF16_TO_F32(b[bRow+uc]); }
                        float lo=sub_group_reduce_add(plo), hi=sub_group_reduce_add(phi);
                        if (sgLocal==0u){ if(hasBias!=0u){lo+=bias[ac];hi+=bias[uc];} uint t=(uint)posIds[0]*halfDim+i; float cc=cosTab[t],ss=sinTab[t]; c[ac]=lo*cc-hi*ss; c[uc]=lo*ss+hi*cc; }
                    }
                    return;
                }
                uint col=base; if(col>=bCols) return; uint avail=bCols-col; float pa0=0,pa1=0,pa2=0,pa3=0;
                if (avail>=4u){ for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bBase=k*bCols+col; ushort4 bv=vload4(0,b+bBase); pa0+=av*BF16_TO_F32(bv.s0); pa1+=av*BF16_TO_F32(bv.s1); pa2+=av*BF16_TO_F32(bv.s2); pa3+=av*BF16_TO_F32(bv.s3);} }
                else { for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bBase=k*bCols+col; pa0+=av*BF16_TO_F32(b[bBase]); if(avail>1u)pa1+=av*BF16_TO_F32(b[bBase+1u]); if(avail>2u)pa2+=av*BF16_TO_F32(b[bBase+2u]); if(avail>3u)pa3+=av*BF16_TO_F32(b[bBase+3u]); } }
                float a0=sub_group_reduce_add(pa0),a1=sub_group_reduce_add(pa1),a2=sub_group_reduce_add(pa2),a3=sub_group_reduce_add(pa3);
                if (sgLocal==0u){ if(hasBias!=0u){ c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; } else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; } }
            }
        }

        /* Fused single-row RMSNorm + gate/up GEMV + SwiGLU for cached decode (#1470, Option B), BF16 subgroup. */
        __kernel void rms_norm_gemv_swiglu_subgroup_bf16(
            __global const float* x,
            __global const float* gamma,
            __global const ushort* wGate,
            __global const ushort* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * 4u;
            uint lid = get_local_id(0);

            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize)
            {
                float v = x[k];
                partial += v * v;
            }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= interCols)
                    return;

                uint avail = interCols - col;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        ushort4 gv4 = vload4(0, wGate + bBase);
                        ushort4 uv4 = vload4(0, wUp + bBase);
                        pg0 += av * BF16_TO_F32(gv4.s0); pg1 += av * BF16_TO_F32(gv4.s1); pg2 += av * BF16_TO_F32(gv4.s2); pg3 += av * BF16_TO_F32(gv4.s3);
                        pu0 += av * BF16_TO_F32(uv4.s0); pu1 += av * BF16_TO_F32(uv4.s1); pu2 += av * BF16_TO_F32(uv4.s2); pu3 += av * BF16_TO_F32(uv4.s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        pg0 += av * BF16_TO_F32(wGate[bBase]); pu0 += av * BF16_TO_F32(wUp[bBase]);
                        if (avail > 1u) { pg1 += av * BF16_TO_F32(wGate[bBase + 1u]); pu1 += av * BF16_TO_F32(wUp[bBase + 1u]); }
                        if (avail > 2u) { pg2 += av * BF16_TO_F32(wGate[bBase + 2u]); pu2 += av * BF16_TO_F32(wUp[bBase + 2u]); }
                        if (avail > 3u) { pg3 += av * BF16_TO_F32(wGate[bBase + 3u]); pu3 += av * BF16_TO_F32(wUp[bBase + 3u]); }
                    }
                }
                float g0 = sub_group_reduce_add(pg0); float g1 = sub_group_reduce_add(pg1); float g2 = sub_group_reduce_add(pg2); float g3 = sub_group_reduce_add(pg3);
                float u0 = sub_group_reduce_add(pu0); float u1 = sub_group_reduce_add(pu1); float u2 = sub_group_reduce_add(pu2); float u3 = sub_group_reduce_add(pu3);
                if (sgLocal == 0u)
                {
                    outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                    if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                    if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                    if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                }
                return;
            }
            else
            {
                if (col >= interCols)
                    return;
                uint avail = interCols - col;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        ushort4 gv4 = vload4(0, wGate + bBase);
                        ushort4 uv4 = vload4(0, wUp + bBase);
                        pg0 += av * BF16_TO_F32(gv4.s0); pg1 += av * BF16_TO_F32(gv4.s1); pg2 += av * BF16_TO_F32(gv4.s2); pg3 += av * BF16_TO_F32(gv4.s3);
                        pu0 += av * BF16_TO_F32(uv4.s0); pu1 += av * BF16_TO_F32(uv4.s1); pu2 += av * BF16_TO_F32(uv4.s2); pu3 += av * BF16_TO_F32(uv4.s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        pg0 += av * BF16_TO_F32(wGate[bBase]); pu0 += av * BF16_TO_F32(wUp[bBase]);
                        if (avail > 1u) { pg1 += av * BF16_TO_F32(wGate[bBase + 1u]); pu1 += av * BF16_TO_F32(wUp[bBase + 1u]); }
                        if (avail > 2u) { pg2 += av * BF16_TO_F32(wGate[bBase + 2u]); pu2 += av * BF16_TO_F32(wUp[bBase + 2u]); }
                        if (avail > 3u) { pg3 += av * BF16_TO_F32(wGate[bBase + 3u]); pu3 += av * BF16_TO_F32(wUp[bBase + 3u]); }
                    }
                }
                float g0 = sub_group_reduce_add(pg0); float g1 = sub_group_reduce_add(pg1); float g2 = sub_group_reduce_add(pg2); float g3 = sub_group_reduce_add(pg3);
                float u0 = sub_group_reduce_add(pu0); float u1 = sub_group_reduce_add(pu1); float u2 = sub_group_reduce_add(pu2); float u3 = sub_group_reduce_add(pu3);
                if (sgLocal == 0u)
                {
                    outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
                    if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
                    if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
                    if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
                }
            }
        }

        /* K-split subgroup variant of gemm_gemv_add (#1486): the contraction over k is split
           across subgroup lanes (k = sgLocal; k += sgSize) with partial dot products combined
           via sub_group_reduce_add. Accumulation order is strided, so results differ from the
           base kernel by a few ULP; parity is tolerance-based. Geometry: one subgroup per BLOCK
           (4) output columns. */
        __kernel void gemm_gemv_add_subgroup(
            __global const float* a,
            __global const float* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * 4u;
            if (col >= bCols) return;

            uint avail = bCols - col;
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    float4 bv = vload4(0, b + bBase);
                    pa0 += av * bv.s0;
                    pa1 += av * bv.s1;
                    pa2 += av * bv.s2;
                    pa3 += av * bv.s3;
                }
            }
            else
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    pa0 += av * b[bBase];
                    if (avail > 1u) pa1 += av * b[bBase + 1u];
                    if (avail > 2u) pa2 += av * b[bBase + 2u];
                    if (avail > 3u) pa3 += av * b[bBase + 3u];
                }
            }
            float a0 = sub_group_reduce_add(pa0);
            float a1 = sub_group_reduce_add(pa1);
            float a2 = sub_group_reduce_add(pa2);
            float a3 = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        __kernel void gemm_gemv_add_subgroup_bf16(
            __global const float* a,
            __global const ushort* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * 4u;
            if (col >= bCols) return;

            uint avail = bCols - col;
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    ushort4 bv4 = vload4(0, b + bBase);
                    pa0 += av * BF16_TO_F32(bv4.s0);
                    pa1 += av * BF16_TO_F32(bv4.s1);
                    pa2 += av * BF16_TO_F32(bv4.s2);
                    pa3 += av * BF16_TO_F32(bv4.s3);
                }
            }
            else
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    pa0 += av * BF16_TO_F32(b[bBase]);
                    if (avail > 1u) pa1 += av * BF16_TO_F32(b[bBase + 1u]);
                    if (avail > 2u) pa2 += av * BF16_TO_F32(b[bBase + 2u]);
                    if (avail > 3u) pa3 += av * BF16_TO_F32(b[bBase + 3u]);
                }
            }
            float a0 = sub_group_reduce_add(pa0);
            float a1 = sub_group_reduce_add(pa1);
            float a2 = sub_group_reduce_add(pa2);
            float a3 = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        #endif


        /* GGUF native quantized decode kernels (Q4_K/Q5_0/Q6_K/Q8_0, issue #1816).
           Weights are stored in GGUF-native [outDim,inDim] row-major layout (ne0=inDim contiguous).
           No dequant-to-F32 / requantization; dequant happens in-kernel per access. */

        inline float half_from_uchar(__global const uchar* p) {
            ushort bits = (ushort)p[0] | ((ushort)p[1] << 8);
            return (float)as_half(bits);
        }

        inline float read_q8_0(__global const uchar* w, uint outRow, uint inCol, uint inDim) {
            uint linear = outRow * inDim + inCol;
            uint block = linear / 32u;
            uint within = linear % 32u;
            uint boff = block * 34u;
            float d = half_from_uchar(w + boff);
            int q = (int)w[boff + 2u + within];
            q = (q >= 128) ? (q - 256) : q;
            return d * (float)q;
        }

        inline float read_q5_0(__global const uchar* w, uint outRow, uint inCol, uint inDim) {
            uint linear = outRow * inDim + inCol;
            uint block = linear / 32u;
            uint within = linear % 32u;
            uint boff = block * 22u;
            float d = half_from_uchar(w + boff);
            uint qh = (uint)w[boff+2] | ((uint)w[boff+3] << 8) | ((uint)w[boff+4] << 16) | ((uint)w[boff+5] << 24);
            uint j = within & 15u;
            uchar packed = w[boff + 6u + j];
            uint nib = (within < 16u) ? ((uint)packed & 0x0Fu) : ((uint)packed >> 4);
            uint bit = (within < 16u) ? j : (j + 16u);
            uint qv = nib | (((qh >> bit) & 1u) << 4);
            return d * (float)((int)qv - 16);
        }

        inline float read_q4_0(__global const uchar* w, uint outRow, uint inCol, uint inDim) {
            uint linear = outRow * inDim + inCol;
            uint block = linear / 32u;
            uint within = linear % 32u;
            uint boff = block * 18u;
            float d = half_from_uchar(w + boff);
            uint j = within & 15u;
            uchar packed = w[boff + 2u + j];
            uint nib = (within < 16u) ? ((uint)packed & 0x0Fu) : ((uint)packed >> 4);
            return d * (float)((int)nib - 8);
        }

        inline float read_q4_k(__global const uchar* w, uint outRow, uint inCol, uint inDim) {
            uint linear = outRow * inDim + inCol;
            uint sb = linear / 256u;
            uint within = linear % 256u;
            uint boff = sb * 144u;
            float d = half_from_uchar(w + boff);
            float dmin = half_from_uchar(w + boff + 2u);
            uint sb8 = within / 32u;
            uint l = within % 32u;
            __global const uchar* s = w + boff + 4u;
            uint scv, mv;
            if (sb8 < 4u) {
                scv = (uint)(s[sb8] & 0x3Fu);
                mv = (uint)(s[sb8 + 4u] & 0x3Fu);
            } else {
                uint i = sb8 - 4u;
                scv = (uint)((s[i + 8u] & 0x0Fu) | ((s[i] >> 2) & 0x30u));
                mv = (uint)(((s[i + 8u] >> 4) & 0x0Fu) | ((s[i + 4u] >> 2) & 0x30u));
            }
            float dl = d * (float)scv;
            float ml = dmin * (float)mv;
            uint chunk = sb8 / 2u;
            uint hi = sb8 % 2u;
            uint qoff = boff + 16u + chunk * 32u + l;
            uint qv = (hi == 0u) ? ((uint)(w[qoff] & 0x0Fu)) : ((uint)(w[qoff] >> 4));
            return dl * (float)qv - ml;
        }

        inline float read_q6_k(__global const uchar* w, uint outRow, uint inCol, uint inDim) {
            uint linear = outRow * inDim + inCol;
            uint block = linear / 256u;
            uint within = linear % 256u;
            uint boff = block * 210u;
            uint q8row = within / 32u;
            uint q8col = within % 32u;
            uint chunk = q8row / 4u;
            uint sh = q8row % 4u;
            uint nibble = sh / 2u;
            uint b64High = sh % 2u;
            uint b64 = b64High * 32u + q8col;
            uint qlByteBase = boff + chunk * 64u;
            uint qhByteBase = boff + 128u + chunk * 32u;
            uint qlVal = ((uint)w[qlByteBase + b64] >> (nibble * 4u)) & 0x0Fu;
            uint qhVal = ((uint)w[qhByteBase + q8col] >> (sh * 2u)) & 0x03u;
            int qv = (int)(qlVal | (qhVal << 4)) - 32;
            uint g = within / 16u;
            float d = half_from_uchar(w + boff + 208u);
            int sc = (int)w[boff + 192u + g];
            sc = (sc >= 128) ? (sc - 256) : sc;
            float dl = d * (float)sc;
            return dl * (float)qv;
        }


        // ---- q8_0 native GGUF decode kernels ----
        #define GEMM_ROW4_ACCUMULATE_Q4K \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint bw = 0u; bw < BLOCK; ++bw) { \
                        uint outCol = outCol0 + bw; \
                        smem[x + (TILE + y * BLOCK + bw) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? read_q4_k(b, outCol, bRow, aCols) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_Q5_0 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint bw = 0u; bw < BLOCK; ++bw) { \
                        uint outCol = outCol0 + bw; \
                        smem[x + (TILE + y * BLOCK + bw) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? read_q5_0(b, outCol, bRow, aCols) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_Q6K \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint bw = 0u; bw < BLOCK; ++bw) { \
                        uint outCol = outCol0 + bw; \
                        smem[x + (TILE + y * BLOCK + bw) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? read_q6_k(b, outCol, bRow, aCols) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_Q8_0 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint bw = 0u; bw < BLOCK; ++bw) { \
                        uint outCol = outCol0 + bw; \
                        smem[x + (TILE + y * BLOCK + bw) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? read_q8_0(b, outCol, bRow, aCols) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        #define GEMM_ROW4_ACCUMULATE_Q4_0 \
            __local float smem[TILE * ROWSTRIDE]; \
            uint x = get_local_id(0); \
            uint y = get_local_id(1); \
            uint outRow = get_global_id(0); \
            uint colBase = get_group_id(1) * TILECOLS; \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
            for (uint k0 = 0; k0 < aCols; k0 += TILE) { \
                if (y < 4u) { \
                    uint aColBase = k0 + y * 4u; \
                    uint aBase = outRow * aCols + aColBase; \
                    if (outRow < aRows && (aColBase + 3u) < aCols) { \
                        float4 av = vload4(0, a + aBase); \
                        smem[x + (y * 4u + 0u) * TILE] = av.s0; \
                        smem[x + (y * 4u + 1u) * TILE] = av.s1; \
                        smem[x + (y * 4u + 2u) * TILE] = av.s2; \
                        smem[x + (y * 4u + 3u) * TILE] = av.s3; \
                    } else { \
                        for (uint aw = 0u; aw < 4u; ++aw) { \
                            uint aCol = aColBase + aw; \
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f; \
                        } \
                    } \
                } \
                uint bRow = k0 + x; \
                { \
                    uint outCol0 = colBase + y * BLOCK; \
                    for (uint bw = 0u; bw < BLOCK; ++bw) { \
                        uint outCol = outCol0 + bw; \
                        smem[x + (TILE + y * BLOCK + bw) * TILE] = \
                            (bRow < aCols && outCol < bCols) ? read_q4_0(b, outCol, bRow, aCols) : 0.0f; \
                    } \
                } \
            GEMM_ACCUMULATE_CORE

        __kernel void gemm_q4_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_Q4K
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_q5_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_Q5_0
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_q6_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_Q6K
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_q8_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_Q8_0
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void gemm_q4_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols)
        {
            GEMM_ROW4_ACCUMULATE_Q4_0
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void rms_norm_gemv_q8_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint colBase;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; colBase=g*GEMVCOLS; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; colBase=(g-groups0)*GEMVCOLS; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; colBase=(g-groups0-groups1)*GEMVCOLS; }
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX) {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
                if (col >= bCols) return;
                uint avail = bCols - col;
                float a0=0, a1=0, a2=0, a3=0;
                for (uint k = 0; k < aCols; ++k) {
                    float av = normed[k];
                    a0 += av * read_q8_0(b, col, k, aCols);
                    if (avail > 1u) a1 += av * read_q8_0(b, col + 1u, k, aCols);
                    if (avail > 2u) a2 += av * read_q8_0(b, col + 2u, k, aCols);
                    if (avail > 3u) a3 += av * read_q8_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1]=a1+bias[col+1]; if(avail>2u)c[col+2]=a2+bias[col+2]; if(avail>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3; }
                return;
            }
            if (col >= bCols) return;
            uint avail2 = bCols - col;
            float b0=0,b1=0,b2=0,b3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                b0 += av * read_q8_0(b, col, k, aCols);
                if (avail2 > 1u) b1 += av * read_q8_0(b, col + 1u, k, aCols);
                if (avail2 > 2u) b2 += av * read_q8_0(b, col + 2u, k, aCols);
                if (avail2 > 3u) b3 += av * read_q8_0(b, col + 3u, k, aCols);
            }
            if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail2>1u)c[col+1]=b1+bias[col+1]; if(avail2>2u)c[col+2]=b2+bias[col+2]; if(avail2>3u)c[col+3]=b3+bias[col+3]; }
            else { c[col]=b0; if(avail2>1u)c[col+1]=b1; if(avail2>2u)c[col+2]=b2; if(avail2>3u)c[col+3]=b3; }
        }

        __kernel void gemm_gemv_q8_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q8_0(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q8_0(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q8_0(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q8_0(b, col + 3u, k, aCols);
            }
            c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3;
        }

        __kernel void gemm_gemv_add_q8_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q8_0(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q8_0(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q8_0(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q8_0(b, col + 3u, k, aCols);
            }
            c[col]=a0+residual[col]; if(avail>1u)c[col+1]=a1+residual[col+1]; if(avail>2u)c[col+2]=a2+residual[col+2]; if(avail>3u)c[col+3]=a3+residual[col+3];
        }

        __kernel void rms_norm_gemv_swiglu_q8_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const uchar* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= interCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = interCols - col;
            float g0=0,g1=0,g2=0,g3=0,u0=0,u1=0,u2=0,u3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                g0 += av * read_q8_0(wGate, col, k, aCols);
                u0 += av * read_q8_0(wUp, col, k, aCols);
                if (avail > 1u) { g1 += av * read_q8_0(wGate, col+1u, k, aCols); u1 += av * read_q8_0(wUp, col+1u, k, aCols); }
                if (avail > 2u) { g2 += av * read_q8_0(wGate, col+2u, k, aCols); u2 += av * read_q8_0(wUp, col+2u, k, aCols); }
                if (avail > 3u) { g3 += av * read_q8_0(wGate, col+3u, k, aCols); u3 += av * read_q8_0(wUp, col+3u, k, aCols); }
            }
            outInter[col] = g0 / (1.0f + exp(-g0)) * u0;
            if (avail>1u) outInter[col+1]=g1/(1.0f+exp(-g1))*u1;
            if (avail>2u) outInter[col+2]=g2/(1.0f+exp(-g2))*u2;
            if (avail>3u) outInter[col+3]=g3/(1.0f+exp(-g3))*u3;
        }

        __kernel void rms_norm_lm_head_q8_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                a0 += av * read_q8_0(w, col, k, aCols);
                if (avail > 1u) a1 += av * read_q8_0(w, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q8_0(w, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q8_0(w, col + 3u, k, aCols);
            }
            logits[col]=a0; if(avail>1u)logits[col+1]=a1; if(avail>2u)logits[col+2]=a2; if(avail>3u)logits[col+3]=a3;
        }

        // ---- q5_0 native GGUF decode kernels ----
        __kernel void rms_norm_gemv_q5_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint colBase;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; colBase=g*GEMVCOLS; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; colBase=(g-groups0)*GEMVCOLS; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; colBase=(g-groups0-groups1)*GEMVCOLS; }
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX) {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
                if (col >= bCols) return;
                uint avail = bCols - col;
                float a0=0, a1=0, a2=0, a3=0;
                for (uint k = 0; k < aCols; ++k) {
                    float av = normed[k];
                    a0 += av * read_q5_0(b, col, k, aCols);
                    if (avail > 1u) a1 += av * read_q5_0(b, col + 1u, k, aCols);
                    if (avail > 2u) a2 += av * read_q5_0(b, col + 2u, k, aCols);
                    if (avail > 3u) a3 += av * read_q5_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1]=a1+bias[col+1]; if(avail>2u)c[col+2]=a2+bias[col+2]; if(avail>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3; }
                return;
            }
            if (col >= bCols) return;
            uint avail2 = bCols - col;
            float b0=0,b1=0,b2=0,b3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                b0 += av * read_q5_0(b, col, k, aCols);
                if (avail2 > 1u) b1 += av * read_q5_0(b, col + 1u, k, aCols);
                if (avail2 > 2u) b2 += av * read_q5_0(b, col + 2u, k, aCols);
                if (avail2 > 3u) b3 += av * read_q5_0(b, col + 3u, k, aCols);
            }
            if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail2>1u)c[col+1]=b1+bias[col+1]; if(avail2>2u)c[col+2]=b2+bias[col+2]; if(avail2>3u)c[col+3]=b3+bias[col+3]; }
            else { c[col]=b0; if(avail2>1u)c[col+1]=b1; if(avail2>2u)c[col+2]=b2; if(avail2>3u)c[col+3]=b3; }
        }

        __kernel void gemm_gemv_q5_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q5_0(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q5_0(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q5_0(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q5_0(b, col + 3u, k, aCols);
            }
            c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3;
        }

        __kernel void gemm_gemv_add_q5_0(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q5_0(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q5_0(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q5_0(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q5_0(b, col + 3u, k, aCols);
            }
            c[col]=a0+residual[col]; if(avail>1u)c[col+1]=a1+residual[col+1]; if(avail>2u)c[col+2]=a2+residual[col+2]; if(avail>3u)c[col+3]=a3+residual[col+3];
        }

        __kernel void rms_norm_gemv_swiglu_q5_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const uchar* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= interCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = interCols - col;
            float g0=0,g1=0,g2=0,g3=0,u0=0,u1=0,u2=0,u3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                g0 += av * read_q5_0(wGate, col, k, aCols);
                u0 += av * read_q5_0(wUp, col, k, aCols);
                if (avail > 1u) { g1 += av * read_q5_0(wGate, col+1u, k, aCols); u1 += av * read_q5_0(wUp, col+1u, k, aCols); }
                if (avail > 2u) { g2 += av * read_q5_0(wGate, col+2u, k, aCols); u2 += av * read_q5_0(wUp, col+2u, k, aCols); }
                if (avail > 3u) { g3 += av * read_q5_0(wGate, col+3u, k, aCols); u3 += av * read_q5_0(wUp, col+3u, k, aCols); }
            }
            outInter[col] = g0 / (1.0f + exp(-g0)) * u0;
            if (avail>1u) outInter[col+1]=g1/(1.0f+exp(-g1))*u1;
            if (avail>2u) outInter[col+2]=g2/(1.0f+exp(-g2))*u2;
            if (avail>3u) outInter[col+3]=g3/(1.0f+exp(-g3))*u3;
        }

        __kernel void rms_norm_lm_head_q5_0(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                a0 += av * read_q5_0(w, col, k, aCols);
                if (avail > 1u) a1 += av * read_q5_0(w, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q5_0(w, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q5_0(w, col + 3u, k, aCols);
            }
            logits[col]=a0; if(avail>1u)logits[col+1]=a1; if(avail>2u)logits[col+2]=a2; if(avail>3u)logits[col+3]=a3;
        }

        // ---- q4_k native GGUF decode kernels ----
        __kernel void rms_norm_gemv_q4_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint colBase;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; colBase=g*GEMVCOLS; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; colBase=(g-groups0)*GEMVCOLS; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; colBase=(g-groups0-groups1)*GEMVCOLS; }
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX) {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
                if (col >= bCols) return;
                uint avail = bCols - col;
                float a0=0, a1=0, a2=0, a3=0;
                for (uint k = 0; k < aCols; ++k) {
                    float av = normed[k];
                    a0 += av * read_q4_k(b, col, k, aCols);
                    if (avail > 1u) a1 += av * read_q4_k(b, col + 1u, k, aCols);
                    if (avail > 2u) a2 += av * read_q4_k(b, col + 2u, k, aCols);
                    if (avail > 3u) a3 += av * read_q4_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1]=a1+bias[col+1]; if(avail>2u)c[col+2]=a2+bias[col+2]; if(avail>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3; }
                return;
            }
            if (col >= bCols) return;
            uint avail2 = bCols - col;
            float b0=0,b1=0,b2=0,b3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                b0 += av * read_q4_k(b, col, k, aCols);
                if (avail2 > 1u) b1 += av * read_q4_k(b, col + 1u, k, aCols);
                if (avail2 > 2u) b2 += av * read_q4_k(b, col + 2u, k, aCols);
                if (avail2 > 3u) b3 += av * read_q4_k(b, col + 3u, k, aCols);
            }
            if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail2>1u)c[col+1]=b1+bias[col+1]; if(avail2>2u)c[col+2]=b2+bias[col+2]; if(avail2>3u)c[col+3]=b3+bias[col+3]; }
            else { c[col]=b0; if(avail2>1u)c[col+1]=b1; if(avail2>2u)c[col+2]=b2; if(avail2>3u)c[col+3]=b3; }
        }

        __kernel void gemm_gemv_q4_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q4_k(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q4_k(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q4_k(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q4_k(b, col + 3u, k, aCols);
            }
            c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3;
        }

        __kernel void gemm_gemv_add_q4_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q4_k(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q4_k(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q4_k(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q4_k(b, col + 3u, k, aCols);
            }
            c[col]=a0+residual[col]; if(avail>1u)c[col+1]=a1+residual[col+1]; if(avail>2u)c[col+2]=a2+residual[col+2]; if(avail>3u)c[col+3]=a3+residual[col+3];
        }

        __kernel void rms_norm_gemv_swiglu_q4_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const uchar* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= interCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = interCols - col;
            float g0=0,g1=0,g2=0,g3=0,u0=0,u1=0,u2=0,u3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                g0 += av * read_q4_k(wGate, col, k, aCols);
                u0 += av * read_q4_k(wUp, col, k, aCols);
                if (avail > 1u) { g1 += av * read_q4_k(wGate, col+1u, k, aCols); u1 += av * read_q4_k(wUp, col+1u, k, aCols); }
                if (avail > 2u) { g2 += av * read_q4_k(wGate, col+2u, k, aCols); u2 += av * read_q4_k(wUp, col+2u, k, aCols); }
                if (avail > 3u) { g3 += av * read_q4_k(wGate, col+3u, k, aCols); u3 += av * read_q4_k(wUp, col+3u, k, aCols); }
            }
            outInter[col] = g0 / (1.0f + exp(-g0)) * u0;
            if (avail>1u) outInter[col+1]=g1/(1.0f+exp(-g1))*u1;
            if (avail>2u) outInter[col+2]=g2/(1.0f+exp(-g2))*u2;
            if (avail>3u) outInter[col+3]=g3/(1.0f+exp(-g3))*u3;
        }

        __kernel void rms_norm_lm_head_q4_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                a0 += av * read_q4_k(w, col, k, aCols);
                if (avail > 1u) a1 += av * read_q4_k(w, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q4_k(w, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q4_k(w, col + 3u, k, aCols);
            }
            logits[col]=a0; if(avail>1u)logits[col+1]=a1; if(avail>2u)logits[col+2]=a2; if(avail>3u)logits[col+3]=a3;
        }

        // ---- q6_k native GGUF decode kernels ----
        __kernel void rms_norm_gemv_q6_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint colBase;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; colBase=g*GEMVCOLS; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; colBase=(g-groups0)*GEMVCOLS; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; colBase=(g-groups0-groups1)*GEMVCOLS; }
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX) {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
                if (col >= bCols) return;
                uint avail = bCols - col;
                float a0=0, a1=0, a2=0, a3=0;
                for (uint k = 0; k < aCols; ++k) {
                    float av = normed[k];
                    a0 += av * read_q6_k(b, col, k, aCols);
                    if (avail > 1u) a1 += av * read_q6_k(b, col + 1u, k, aCols);
                    if (avail > 2u) a2 += av * read_q6_k(b, col + 2u, k, aCols);
                    if (avail > 3u) a3 += av * read_q6_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1]=a1+bias[col+1]; if(avail>2u)c[col+2]=a2+bias[col+2]; if(avail>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3; }
                return;
            }
            if (col >= bCols) return;
            uint avail2 = bCols - col;
            float b0=0,b1=0,b2=0,b3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                b0 += av * read_q6_k(b, col, k, aCols);
                if (avail2 > 1u) b1 += av * read_q6_k(b, col + 1u, k, aCols);
                if (avail2 > 2u) b2 += av * read_q6_k(b, col + 2u, k, aCols);
                if (avail2 > 3u) b3 += av * read_q6_k(b, col + 3u, k, aCols);
            }
            if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail2>1u)c[col+1]=b1+bias[col+1]; if(avail2>2u)c[col+2]=b2+bias[col+2]; if(avail2>3u)c[col+3]=b3+bias[col+3]; }
            else { c[col]=b0; if(avail2>1u)c[col+1]=b1; if(avail2>2u)c[col+2]=b2; if(avail2>3u)c[col+3]=b3; }
        }


        __kernel void rms_norm_gemv_q8_0_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            lo += av * read_q8_0(b, ac, k, aCols);
                            hi += av * read_q8_0(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail2 = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = normed[k];
                    a0 += av * read_q8_0(b, col, k, aCols);
                    if (avail2 > 1u) a1 += av * read_q8_0(b, col + 1u, k, aCols);
                    if (avail2 > 2u) a2 += av * read_q8_0(b, col + 2u, k, aCols);
                    if (avail2 > 3u) a3 += av * read_q8_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail2>1u)c[col+1]=a1+bias[col+1]; if(avail2>2u)c[col+2]=a2+bias[col+2]; if(avail2>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail2>1u)c[col+1]=a1; if(avail2>2u)c[col+2]=a2; if(avail2>3u)c[col+3]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            lo += av * read_q8_0(b, ac, k, aCols);
                            hi += av * read_q8_0(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail3 = bCols - col;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    b0 += av * read_q8_0(b, col, k, aCols);
                    if (avail3 > 1u) b1 += av * read_q8_0(b, col + 1u, k, aCols);
                    if (avail3 > 2u) b2 += av * read_q8_0(b, col + 2u, k, aCols);
                    if (avail3 > 3u) b3 += av * read_q8_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail3>1u)c[col+1]=b1+bias[col+1]; if(avail3>2u)c[col+2]=b2+bias[col+2]; if(avail3>3u)c[col+3]=b3+bias[col+3]; }
                else { c[col]=b0; if(avail3>1u)c[col+1]=b1; if(avail3>2u)c[col+2]=b2; if(avail3>3u)c[col+3]=b3; }
            }
        }

        __kernel void rms_norm_gemv_q5_0_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            lo += av * read_q5_0(b, ac, k, aCols);
                            hi += av * read_q5_0(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail2 = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = normed[k];
                    a0 += av * read_q5_0(b, col, k, aCols);
                    if (avail2 > 1u) a1 += av * read_q5_0(b, col + 1u, k, aCols);
                    if (avail2 > 2u) a2 += av * read_q5_0(b, col + 2u, k, aCols);
                    if (avail2 > 3u) a3 += av * read_q5_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail2>1u)c[col+1]=a1+bias[col+1]; if(avail2>2u)c[col+2]=a2+bias[col+2]; if(avail2>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail2>1u)c[col+1]=a1; if(avail2>2u)c[col+2]=a2; if(avail2>3u)c[col+3]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            lo += av * read_q5_0(b, ac, k, aCols);
                            hi += av * read_q5_0(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail3 = bCols - col;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    b0 += av * read_q5_0(b, col, k, aCols);
                    if (avail3 > 1u) b1 += av * read_q5_0(b, col + 1u, k, aCols);
                    if (avail3 > 2u) b2 += av * read_q5_0(b, col + 2u, k, aCols);
                    if (avail3 > 3u) b3 += av * read_q5_0(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail3>1u)c[col+1]=b1+bias[col+1]; if(avail3>2u)c[col+2]=b2+bias[col+2]; if(avail3>3u)c[col+3]=b3+bias[col+3]; }
                else { c[col]=b0; if(avail3>1u)c[col+1]=b1; if(avail3>2u)c[col+2]=b2; if(avail3>3u)c[col+3]=b3; }
            }
        }

        __kernel void rms_norm_gemv_q4_k_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            lo += av * read_q4_k(b, ac, k, aCols);
                            hi += av * read_q4_k(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail2 = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = normed[k];
                    a0 += av * read_q4_k(b, col, k, aCols);
                    if (avail2 > 1u) a1 += av * read_q4_k(b, col + 1u, k, aCols);
                    if (avail2 > 2u) a2 += av * read_q4_k(b, col + 2u, k, aCols);
                    if (avail2 > 3u) a3 += av * read_q4_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail2>1u)c[col+1]=a1+bias[col+1]; if(avail2>2u)c[col+2]=a2+bias[col+2]; if(avail2>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail2>1u)c[col+1]=a1; if(avail2>2u)c[col+2]=a2; if(avail2>3u)c[col+3]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            lo += av * read_q4_k(b, ac, k, aCols);
                            hi += av * read_q4_k(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail3 = bCols - col;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    b0 += av * read_q4_k(b, col, k, aCols);
                    if (avail3 > 1u) b1 += av * read_q4_k(b, col + 1u, k, aCols);
                    if (avail3 > 2u) b2 += av * read_q4_k(b, col + 2u, k, aCols);
                    if (avail3 > 3u) b3 += av * read_q4_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail3>1u)c[col+1]=b1+bias[col+1]; if(avail3>2u)c[col+2]=b2+bias[col+2]; if(avail3>3u)c[col+3]=b3+bias[col+3]; }
                else { c[col]=b0; if(avail3>1u)c[col+1]=b1; if(avail3>2u)c[col+2]=b2; if(avail3>3u)c[col+3]=b3; }
            }
        }

        __kernel void rms_norm_gemv_q6_k_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            lo += av * read_q6_k(b, ac, k, aCols);
                            hi += av * read_q6_k(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail2 = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = normed[k];
                    a0 += av * read_q6_k(b, col, k, aCols);
                    if (avail2 > 1u) a1 += av * read_q6_k(b, col + 1u, k, aCols);
                    if (avail2 > 2u) a2 += av * read_q6_k(b, col + 2u, k, aCols);
                    if (avail2 > 3u) a3 += av * read_q6_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail2>1u)c[col+1]=a1+bias[col+1]; if(avail2>2u)c[col+2]=a2+bias[col+2]; if(avail2>3u)c[col+3]=a3+bias[col+3]; }
                else { c[col]=a0; if(avail2>1u)c[col+1]=a1; if(avail2>2u)c[col+2]=a2; if(avail2>3u)c[col+3]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            lo += av * read_q6_k(b, ac, k, aCols);
                            hi += av * read_q6_k(b, uc, k, aCols);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss;
                        c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint avail3 = bCols - col;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    b0 += av * read_q6_k(b, col, k, aCols);
                    if (avail3 > 1u) b1 += av * read_q6_k(b, col + 1u, k, aCols);
                    if (avail3 > 2u) b2 += av * read_q6_k(b, col + 2u, k, aCols);
                    if (avail3 > 3u) b3 += av * read_q6_k(b, col + 3u, k, aCols);
                }
                if (hasBias != 0u) { c[col]=b0+bias[col]; if(avail3>1u)c[col+1]=b1+bias[col+1]; if(avail3>2u)c[col+2]=b2+bias[col+2]; if(avail3>3u)c[col+3]=b3+bias[col+3]; }
                else { c[col]=b0; if(avail3>1u)c[col+1]=b1; if(avail3>2u)c[col+2]=b2; if(avail3>3u)c[col+3]=b3; }
            }
        }
        __kernel void gemm_gemv_q6_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q6_k(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q6_k(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q6_k(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q6_k(b, col + 3u, k, aCols);
            }
            c[col]=a0; if(avail>1u)c[col+1]=a1; if(avail>2u)c[col+2]=a2; if(avail>3u)c[col+3]=a3;
        }

        __kernel void gemm_gemv_add_q6_k(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = a[k];
                a0 += av * read_q6_k(b, col, k, aCols);
                if (avail > 1u) a1 += av * read_q6_k(b, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q6_k(b, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q6_k(b, col + 3u, k, aCols);
            }
            c[col]=a0+residual[col]; if(avail>1u)c[col+1]=a1+residual[col+1]; if(avail>2u)c[col+2]=a2+residual[col+2]; if(avail>3u)c[col+3]=a3+residual[col+3];
        }

        __kernel void rms_norm_gemv_swiglu_q6_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const uchar* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= interCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = interCols - col;
            float g0=0,g1=0,g2=0,g3=0,u0=0,u1=0,u2=0,u3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                g0 += av * read_q6_k(wGate, col, k, aCols);
                u0 += av * read_q6_k(wUp, col, k, aCols);
                if (avail > 1u) { g1 += av * read_q6_k(wGate, col+1u, k, aCols); u1 += av * read_q6_k(wUp, col+1u, k, aCols); }
                if (avail > 2u) { g2 += av * read_q6_k(wGate, col+2u, k, aCols); u2 += av * read_q6_k(wUp, col+2u, k, aCols); }
                if (avail > 3u) { g3 += av * read_q6_k(wGate, col+3u, k, aCols); u3 += av * read_q6_k(wUp, col+3u, k, aCols); }
            }
            outInter[col] = g0 / (1.0f + exp(-g0)) * u0;
            if (avail>1u) outInter[col+1]=g1/(1.0f+exp(-g1))*u1;
            if (avail>2u) outInter[col+2]=g2/(1.0f+exp(-g2))*u2;
            if (avail>3u) outInter[col+3]=g3/(1.0f+exp(-g3))*u3;
        }

        __kernel void rms_norm_lm_head_q6_k(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v*v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);
            uint avail = bCols - col;
            float a0=0,a1=0,a2=0,a3=0;
            for (uint k = 0; k < aCols; ++k) {
                float av = x[k] * normScale * gamma[k];
                a0 += av * read_q6_k(w, col, k, aCols);
                if (avail > 1u) a1 += av * read_q6_k(w, col + 1u, k, aCols);
                if (avail > 2u) a2 += av * read_q6_k(w, col + 2u, k, aCols);
                if (avail > 3u) a3 += av * read_q6_k(w, col + 3u, k, aCols);
            }
            logits[col]=a0; if(avail>1u)logits[col+1]=a1; if(avail>2u)logits[col+2]=a2; if(avail>3u)logits[col+3]=a3;
        }

        #ifdef SILK_SUBGROUPS
        /* ---- GGUF k-quant subgroup (K-split) decode kernels (#1843) ----
           The base GGUF GEMV kernels give one work item BLOCK (4) output columns and walk the
           whole reduction dimension per item, calling read_q*_0/read_q4_k/read_q6_k once per
           element per column. Two costs follow: the launch is only ceil(cols/4) items (224 for a
           896-row projection, i.e. ~7 work-groups - the iGPU is almost idle), and each read
           re-derives its block offset with two integer divisions plus a multiply. These variants
           give one subgroup BLOCK columns, split k across lanes, and hoist the index math to a
           whole 32-element block, so a lane reads exactly its own byte of the block.
           Geometry: the launch is GemvKSplitGlobalCols (GEMVLANES threads per BLOCK columns).
           Do not assume get_sub_group_size() is GEMVLANES. Q5_0/Q8_0 block-32 K coverage
           strides elem = sgLocal; elem < 32; elem += sgSize, and the reader lane is elem.
           Q4_K/Q6_K keep the sgLocal index. Do not retry elem += sgSize on these two
           kernels: on the locked iGPU (2026-12-26) it made Down slower in every
           interleaved pair (9.852 to 11.832, 8.982 to 12.361, 5.888 to 8.435 ms/token).
           Header sharing stays on rms_norm_gemv_swiglu_q5_0_subgroup only. Rope kernels still
           own columns by workgroup id; a 16-lane compile duplicates that write, it does not
           skip columns. Callers gate on aCols % 32 (q8_0/q5_0) or aCols % 256 (q4_k/q6_k)
           and fall back to the base kernel otherwise. Accumulation order is strided, so
           results differ by a few ULP; parity is tolerance-based.

           The k-quant kernels walk a flat 32-element block index and derive (super-block, sub-block)
           with shifts, exactly as the q8_0/q5_0 variants do, instead of nesting a super-block loop
           around a sub-block loop. The nested form was measured on the Intel iGPU to return results
           that matched neither the base kernel nor a CPU emulation of the same arithmetic; the flat
           form is exact. Keep the flat shape when editing these kernels. */

        inline float gguf_rms_scale(__global const float* x, uint aCols, float eps, uint sgLocal, uint sgSize)
        {
            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            return 1.0f / sqrt(sub_group_reduce_add(partial) / (float)aCols + eps);
        }

        inline float read_q8_0_block(__global const uchar* w, uint nblk, uint row, uint blk, uint lane)
        {
            uint boff = (row * nblk + blk) * 34u;
            float d = half_from_uchar(w + boff);
            int q = (int)w[boff + 2u + lane];
            q = (q >= 128) ? (q - 256) : q;
            return d * (float)q;
        }

        inline float read_q5_0_block_precomp(__global const uchar* w, uint nblk, uint row, uint blk, uint j, uint bit, uint isHiLane)
        {
            uint boff = (row * nblk + blk) * 22u;
            float d = half_from_uchar(w + boff);
            uint qh = (uint)w[boff+2] | ((uint)w[boff+3] << 8) | ((uint)w[boff+4] << 16) | ((uint)w[boff+5] << 24);
            uchar packed = w[boff + 6u + j];
            uint nib = isHiLane != 0u ? ((uint)packed >> 4) : ((uint)packed & 0x0Fu);
            uint qv = nib | (((qh >> bit) & 1u) << 4);
            return d * (float)((int)qv - 16);
        }

        inline float read_q5_0_block(__global const uchar* w, uint nblk, uint row, uint blk, uint lane)
        {
            uint j = lane & 15u;
            uint isHiLane = lane >= 16u ? 1u : 0u;
            uint bit = isHiLane != 0u ? (j + 16u) : j;
            return read_q5_0_block_precomp(w, nblk, row, blk, j, bit, isHiLane);
        }

        inline float read_q4_k_block(__global const uchar* w, uint nsb, uint row, uint sb, uint sb8, uint lane)
        {
            uint boff = (row * nsb + sb) * 144u;
            float d = half_from_uchar(w + boff);
            float dmin = half_from_uchar(w + boff + 2u);
            __global const uchar* s = w + boff + 4u;
            uint scv, mv;
            if (sb8 < 4u) {
                scv = (uint)(s[sb8] & 0x3Fu);
                mv = (uint)(s[sb8 + 4u] & 0x3Fu);
            } else {
                uint i = sb8 - 4u;
                scv = (uint)((s[i + 8u] & 0x0Fu) | ((s[i] >> 2) & 0x30u));
                mv = (uint)(((s[i + 8u] >> 4) & 0x0Fu) | ((s[i + 4u] >> 2) & 0x30u));
            }
            uint chunk = sb8 >> 1;
            uint hi = sb8 & 1u;
            uint qoff = boff + 16u + chunk * 32u + lane;
            uint qv = (hi == 0u) ? ((uint)(w[qoff] & 0x0Fu)) : ((uint)(w[qoff] >> 4));
            return d * (float)scv * (float)qv - dmin * (float)mv;
        }

        inline float read_q6_k_block(__global const uchar* w, uint nsb, uint row, uint sb, uint sb8, uint lane)
        {
            uint boff = (row * nsb + sb) * 210u;
            uint chunk = sb8 >> 2;
            uint sh = sb8 & 3u;
            uint nibble = sh >> 1;
            uint b64 = (sh & 1u) * 32u + lane;
            uint ql = ((uint)w[boff + chunk * 64u + b64] >> (nibble * 4u)) & 0x0Fu;
            uint qh = ((uint)w[boff + 128u + chunk * 32u + lane] >> (sh * 2u)) & 0x03u;
            uint g = (sb8 << 1) | (lane >> 4);
            float d = half_from_uchar(w + boff + 208u);
            int sc = (int)w[boff + 192u + g];
            sc = (sc >= 128) ? (sc - 256) : sc;
            return d * (float)sc * (float)((int)(ql | (qh << 4)) - 32);
        }

        __kernel void rms_norm_lm_head_q8_0_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const float eps)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= bCols) return;

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            uint avail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_q8_0_block(w, nblk, col, blk, elem);
                    if (avail > 1u) a1 += av * read_q8_0_block(w, nblk, col + 1u, blk, elem);
                    if (avail > 2u) a2 += av * read_q8_0_block(w, nblk, col + 2u, blk, elem);
                    if (avail > 3u) a3 += av * read_q8_0_block(w, nblk, col + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                logits[col] = a0;
                if (avail > 1u) logits[col + 1u] = a1;
                if (avail > 2u) logits[col + 2u] = a2;
                if (avail > 3u) logits[col + 3u] = a3;
            }
        }

        inline float silk_sg_bcast_f(float v)
        {
            #if defined(SILK_SUBGROUP_KHR)
            return sub_group_broadcast(v, 0u);
            #elif defined(SILK_SUBGROUP_INTEL)
            return intel_sub_group_shuffle(v, 0u);
            #else
            return v;
            #endif
        }

        inline uint silk_sg_bcast_u(uint v)
        {
            #if defined(SILK_SUBGROUP_KHR)
            return sub_group_broadcast(v, 0u);
            #elif defined(SILK_SUBGROUP_INTEL)
            return intel_sub_group_shuffle(v, 0u);
            #else
            return v;
            #endif
        }

        inline uint q5_0_block_off(uint nblk, uint row, uint blk)
        {
            return (row * nblk + blk) * 22u;
        }

        inline float load_q5_0_d(__global const uchar* w, uint boff)
        {
            return half_from_uchar(w + boff);
        }

        inline uint load_q5_0_qh(__global const uchar* w, uint boff)
        {
            return (uint)w[boff + 2u] | ((uint)w[boff + 3u] << 8) | ((uint)w[boff + 4u] << 16) | ((uint)w[boff + 5u] << 24);
        }

        inline float dequant_q5_0(float d, uint qh, uchar packed, uint within)
        {
            uint j = within & 15u;
            uint isHi = within >= 16u ? 1u : 0u;
            uint nib = isHi != 0u ? ((uint)packed >> 4) : ((uint)packed & 0x0Fu);
            uint bit = isHi != 0u ? (j + 16u) : j;
            uint qv = nib | (((qh >> bit) & 1u) << 4);
            return d * (float)((int)qv - 16);
        }

        /* #1892: each subgroup owns BLOCK columns. Lane 0 loads that subgroup's Q5_0 headers
           (d, qh) and shares them with the probe's broadcast/shuffle. Shuffle does not cross
           subgroups, so a 32-wide workgroup of two 16-lane subgroups must not assume sgSize==32.
           K strides by sgSize so every lane still covers the 32-element block. */
        __kernel void rms_norm_gemv_swiglu_q5_0_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const uchar* wUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const float eps)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= interCols) return;

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            uint avail = interCols - col;
            float g0=0.0f,u0=0.0f,g1=0.0f,u1=0.0f,g2=0.0f,u2=0.0f,g3=0.0f,u3=0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                float gd0=0.0f, ud0=0.0f, gd1=0.0f, ud1=0.0f, gd2=0.0f, ud2=0.0f, gd3=0.0f, ud3=0.0f;
                uint gq0=0u, uq0=0u, gq1=0u, uq1=0u, gq2=0u, uq2=0u, gq3=0u, uq3=0u;
                if (sgLocal == 0u)
                {
                    uint b0 = q5_0_block_off(nblk, col, blk);
                    gd0 = load_q5_0_d(wGate, b0); gq0 = load_q5_0_qh(wGate, b0);
                    ud0 = load_q5_0_d(wUp, b0); uq0 = load_q5_0_qh(wUp, b0);
                    if (avail > 1u)
                    {
                        uint b1 = q5_0_block_off(nblk, col + 1u, blk);
                        gd1 = load_q5_0_d(wGate, b1); gq1 = load_q5_0_qh(wGate, b1);
                        ud1 = load_q5_0_d(wUp, b1); uq1 = load_q5_0_qh(wUp, b1);
                    }
                    if (avail > 2u)
                    {
                        uint b2 = q5_0_block_off(nblk, col + 2u, blk);
                        gd2 = load_q5_0_d(wGate, b2); gq2 = load_q5_0_qh(wGate, b2);
                        ud2 = load_q5_0_d(wUp, b2); uq2 = load_q5_0_qh(wUp, b2);
                    }
                    if (avail > 3u)
                    {
                        uint b3 = q5_0_block_off(nblk, col + 3u, blk);
                        gd3 = load_q5_0_d(wGate, b3); gq3 = load_q5_0_qh(wGate, b3);
                        ud3 = load_q5_0_d(wUp, b3); uq3 = load_q5_0_qh(wUp, b3);
                    }
                }
                gd0 = silk_sg_bcast_f(gd0); gq0 = silk_sg_bcast_u(gq0);
                ud0 = silk_sg_bcast_f(ud0); uq0 = silk_sg_bcast_u(uq0);
                if (avail > 1u)
                {
                    gd1 = silk_sg_bcast_f(gd1); gq1 = silk_sg_bcast_u(gq1);
                    ud1 = silk_sg_bcast_f(ud1); uq1 = silk_sg_bcast_u(uq1);
                }
                if (avail > 2u)
                {
                    gd2 = silk_sg_bcast_f(gd2); gq2 = silk_sg_bcast_u(gq2);
                    ud2 = silk_sg_bcast_f(ud2); uq2 = silk_sg_bcast_u(uq2);
                }
                if (avail > 3u)
                {
                    gd3 = silk_sg_bcast_f(gd3); gq3 = silk_sg_bcast_u(gq3);
                    ud3 = silk_sg_bcast_f(ud3); uq3 = silk_sg_bcast_u(uq3);
                }

                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    uint j = elem & 15u;
                    uint p0 = q5_0_block_off(nblk, col, blk) + 6u + j;
                    g0 += av * dequant_q5_0(gd0, gq0, wGate[p0], elem);
                    u0 += av * dequant_q5_0(ud0, uq0, wUp[p0], elem);
                    if (avail > 1u)
                    {
                        uint p1 = q5_0_block_off(nblk, col + 1u, blk) + 6u + j;
                        g1 += av * dequant_q5_0(gd1, gq1, wGate[p1], elem);
                        u1 += av * dequant_q5_0(ud1, uq1, wUp[p1], elem);
                    }
                    if (avail > 2u)
                    {
                        uint p2 = q5_0_block_off(nblk, col + 2u, blk) + 6u + j;
                        g2 += av * dequant_q5_0(gd2, gq2, wGate[p2], elem);
                        u2 += av * dequant_q5_0(ud2, uq2, wUp[p2], elem);
                    }
                    if (avail > 3u)
                    {
                        uint p3 = q5_0_block_off(nblk, col + 3u, blk) + 6u + j;
                        g3 += av * dequant_q5_0(gd3, gq3, wGate[p3], elem);
                        u3 += av * dequant_q5_0(ud3, uq3, wUp[p3], elem);
                    }
                }
            }
            g0 = sub_group_reduce_add(g0); u0 = sub_group_reduce_add(u0);
            g1 = sub_group_reduce_add(g1); u1 = sub_group_reduce_add(u1);
            g2 = sub_group_reduce_add(g2); u2 = sub_group_reduce_add(u2);
            g3 = sub_group_reduce_add(g3); u3 = sub_group_reduce_add(u3);
            if (sgLocal == 0u)
            {
                outInter[col] = g0 / (1.0f + exp(-g0)) * u0;
                if (avail > 1u) outInter[col + 1u] = g1 / (1.0f + exp(-g1)) * u1;
                if (avail > 2u) outInter[col + 2u] = g2 / (1.0f + exp(-g2)) * u2;
                if (avail > 3u) outInter[col + 3u] = g3 / (1.0f + exp(-g3)) * u3;
            }
        }

        __kernel void rms_norm_gemv_q8_0_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint g = get_group_id(0);
            uint groups0 = (cols0 + BLOCK - 1u) / BLOCK;
            uint groups1 = (cols1 + BLOCK - 1u) / BLOCK;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint col;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; col=g*BLOCK; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; col=(g-groups0)*BLOCK; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; col=(g-groups0-groups1)*BLOCK; }
            if (col >= bCols) return;

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            uint avail = bCols - col;
            float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_q8_0_block(b, nblk, col, blk, elem);
                    if (avail > 1u) a1 += av * read_q8_0_block(b, nblk, col + 1u, blk, elem);
                    if (avail > 2u) a2 += av * read_q8_0_block(b, nblk, col + 2u, blk, elem);
                    if (avail > 3u) a3 += av * read_q8_0_block(b, nblk, col + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; }
            }
        }

        __kernel void rms_norm_gemv_q5_0_subgroup(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint g = get_group_id(0);
            uint groups0 = (cols0 + BLOCK - 1u) / BLOCK;
            uint groups1 = (cols1 + BLOCK - 1u) / BLOCK;
            __global const uchar* b; __global const float* bias; __global float* c; uint bCols; uint col;
            if (g < groups0) { b=w0; bias=bias0; c=out0; bCols=cols0; col=g*BLOCK; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; bCols=cols1; col=(g-groups0)*BLOCK; }
            else { b=w2; bias=bias2; c=out2; bCols=cols2; col=(g-groups0-groups1)*BLOCK; }
            if (col >= bCols) return;

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            uint avail = bCols - col;
            float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_q5_0_block(b, nblk, col, blk, elem);
                    if (avail > 1u) a1 += av * read_q5_0_block(b, nblk, col + 1u, blk, elem);
                    if (avail > 2u) a2 += av * read_q5_0_block(b, nblk, col + 2u, blk, elem);
                    if (avail > 3u) a3 += av * read_q5_0_block(b, nblk, col + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                if (hasBias != 0u) { c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; }
            }
        }

        __kernel void rms_norm_gemv_q8_0_subgroup_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint g = get_group_id(0);
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + BLOCK - 1u) / BLOCK;
            uint groups1 = (pairCols1 + BLOCK - 1u) / BLOCK;

            __global const uchar* b; __global const float* bias; __global float* c;
            uint slot; uint base; uint bCols;
            if (g < groups0) { b=w0; bias=bias0; c=out0; slot=0u; base=g*BLOCK; bCols=cols0; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; slot=1u; base=(g-groups0)*BLOCK; bCols=cols1; }
            else { b=w2; bias=bias2; c=out2; slot=2u; base=(g-groups0-groups1)*BLOCK; bCols=cols2; }

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;

            if (doRope)
            {
                uint pairCount = (slot == 0u) ? (numHeadsQ * halfDim) : (numHeadsK * halfDim);
                if (base >= pairCount) return;
                uint avail = pairCount - base;
                uint h0 = base / halfDim; uint i0 = base - h0 * halfDim; uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                uint h1 = (base + 1u) / halfDim; uint i1 = (base + 1u) - h1 * halfDim; uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                uint h2 = (base + 2u) / halfDim; uint i2 = (base + 2u) - h2 * halfDim; uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                uint h3 = (base + 3u) / halfDim; uint i3 = (base + 3u) - h3 * halfDim; uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                float lo0=0.0f,hi0=0.0f,lo1=0.0f,hi1=0.0f,lo2=0.0f,hi2=0.0f,lo3=0.0f,hi3=0.0f;
                for (uint blk = 0; blk < nblk; ++blk)
                {
                    for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                    {
                        uint k = (blk << 5) + elem;
                        float av = x[k] * normScale * gamma[k];
                        lo0 += av * read_q8_0_block(b, nblk, ac0, blk, elem);
                        hi0 += av * read_q8_0_block(b, nblk, uc0, blk, elem);
                        if (avail > 1u) { lo1 += av * read_q8_0_block(b, nblk, ac1, blk, elem); hi1 += av * read_q8_0_block(b, nblk, uc1, blk, elem); }
                        if (avail > 2u) { lo2 += av * read_q8_0_block(b, nblk, ac2, blk, elem); hi2 += av * read_q8_0_block(b, nblk, uc2, blk, elem); }
                        if (avail > 3u) { lo3 += av * read_q8_0_block(b, nblk, ac3, blk, elem); hi3 += av * read_q8_0_block(b, nblk, uc3, blk, elem); }
                    }
                }
                lo0 = sub_group_reduce_add(lo0); hi0 = sub_group_reduce_add(hi0);
                lo1 = sub_group_reduce_add(lo1); hi1 = sub_group_reduce_add(hi1);
                lo2 = sub_group_reduce_add(lo2); hi2 = sub_group_reduce_add(hi2);
                lo3 = sub_group_reduce_add(lo3); hi3 = sub_group_reduce_add(hi3);
                if (sgLocal == 0u)
                {
                    if (hasBias != 0u) { lo0 += bias[ac0]; hi0 += bias[uc0]; }
                    uint t0 = (uint)posIds[0] * halfDim + i0; float cc0 = cosTab[t0]; float ss0 = sinTab[t0];
                    c[ac0] = lo0 * cc0 - hi0 * ss0; c[uc0] = lo0 * ss0 + hi0 * cc0;
                    if (avail > 1u) { if (hasBias != 0u) { lo1 += bias[ac1]; hi1 += bias[uc1]; } uint t1=(uint)posIds[0]*halfDim+i1; float cc1=cosTab[t1]; float ss1=sinTab[t1]; c[ac1]=lo1*cc1-hi1*ss1; c[uc1]=lo1*ss1+hi1*cc1; }
                    if (avail > 2u) { if (hasBias != 0u) { lo2 += bias[ac2]; hi2 += bias[uc2]; } uint t2=(uint)posIds[0]*halfDim+i2; float cc2=cosTab[t2]; float ss2=sinTab[t2]; c[ac2]=lo2*cc2-hi2*ss2; c[uc2]=lo2*ss2+hi2*cc2; }
                    if (avail > 3u) { if (hasBias != 0u) { lo3 += bias[ac3]; hi3 += bias[uc3]; } uint t3=(uint)posIds[0]*halfDim+i3; float cc3=cosTab[t3]; float ss3=sinTab[t3]; c[ac3]=lo3*cc3-hi3*ss3; c[uc3]=lo3*ss3+hi3*cc3; }
                }
                return;
            }

            if (base >= bCols) return;
            uint avail2 = bCols - base;
            float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_q8_0_block(b, nblk, base, blk, elem);
                    if (avail2 > 1u) a1 += av * read_q8_0_block(b, nblk, base + 1u, blk, elem);
                    if (avail2 > 2u) a2 += av * read_q8_0_block(b, nblk, base + 2u, blk, elem);
                    if (avail2 > 3u) a3 += av * read_q8_0_block(b, nblk, base + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0); a1 = sub_group_reduce_add(a1); a2 = sub_group_reduce_add(a2); a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                if (hasBias != 0u) { c[base]=a0+bias[base]; if(avail2>1u)c[base+1u]=a1+bias[base+1u]; if(avail2>2u)c[base+2u]=a2+bias[base+2u]; if(avail2>3u)c[base+3u]=a3+bias[base+3u]; }
                else { c[base]=a0; if(avail2>1u)c[base+1u]=a1; if(avail2>2u)c[base+2u]=a2; if(avail2>3u)c[base+3u]=a3; }
            }
        }

        __kernel void rms_norm_gemv_q5_0_subgroup_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint g = get_group_id(0);
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + BLOCK - 1u) / BLOCK;
            uint groups1 = (pairCols1 + BLOCK - 1u) / BLOCK;

            __global const uchar* b; __global const float* bias; __global float* c;
            uint slot; uint base; uint bCols;
            if (g < groups0) { b=w0; bias=bias0; c=out0; slot=0u; base=g*BLOCK; bCols=cols0; }
            else if (g < groups0 + groups1) { b=w1; bias=bias1; c=out1; slot=1u; base=(g-groups0)*BLOCK; bCols=cols1; }
            else { b=w2; bias=bias2; c=out2; slot=2u; base=(g-groups0-groups1)*BLOCK; bCols=cols2; }

            float normScale = gguf_rms_scale(x, aCols, eps, sgLocal, sgSize);
            uint nblk = aCols >> 5;
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;

            if (doRope)
            {
                uint pairCount = (slot == 0u) ? (numHeadsQ * halfDim) : (numHeadsK * halfDim);
                if (base >= pairCount) return;
                uint avail = pairCount - base;
                uint h0 = base / halfDim; uint i0 = base - h0 * halfDim; uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                uint h1 = (base + 1u) / halfDim; uint i1 = (base + 1u) - h1 * halfDim; uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                uint h2 = (base + 2u) / halfDim; uint i2 = (base + 2u) - h2 * halfDim; uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                uint h3 = (base + 3u) / halfDim; uint i3 = (base + 3u) - h3 * halfDim; uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                float lo0=0.0f,hi0=0.0f,lo1=0.0f,hi1=0.0f,lo2=0.0f,hi2=0.0f,lo3=0.0f,hi3=0.0f;
                for (uint blk = 0; blk < nblk; ++blk)
                {
                    for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                    {
                        uint k = (blk << 5) + elem;
                        float av = x[k] * normScale * gamma[k];
                        lo0 += av * read_q5_0_block(b, nblk, ac0, blk, elem);
                        hi0 += av * read_q5_0_block(b, nblk, uc0, blk, elem);
                        if (avail > 1u) { lo1 += av * read_q5_0_block(b, nblk, ac1, blk, elem); hi1 += av * read_q5_0_block(b, nblk, uc1, blk, elem); }
                        if (avail > 2u) { lo2 += av * read_q5_0_block(b, nblk, ac2, blk, elem); hi2 += av * read_q5_0_block(b, nblk, uc2, blk, elem); }
                        if (avail > 3u) { lo3 += av * read_q5_0_block(b, nblk, ac3, blk, elem); hi3 += av * read_q5_0_block(b, nblk, uc3, blk, elem); }
                    }
                }
                lo0 = sub_group_reduce_add(lo0); hi0 = sub_group_reduce_add(hi0);
                lo1 = sub_group_reduce_add(lo1); hi1 = sub_group_reduce_add(hi1);
                lo2 = sub_group_reduce_add(lo2); hi2 = sub_group_reduce_add(hi2);
                lo3 = sub_group_reduce_add(lo3); hi3 = sub_group_reduce_add(hi3);
                if (sgLocal == 0u)
                {
                    if (hasBias != 0u) { lo0 += bias[ac0]; hi0 += bias[uc0]; }
                    uint t0 = (uint)posIds[0] * halfDim + i0; float cc0 = cosTab[t0]; float ss0 = sinTab[t0];
                    c[ac0] = lo0 * cc0 - hi0 * ss0; c[uc0] = lo0 * ss0 + hi0 * cc0;
                    if (avail > 1u) { if (hasBias != 0u) { lo1 += bias[ac1]; hi1 += bias[uc1]; } uint t1=(uint)posIds[0]*halfDim+i1; float cc1=cosTab[t1]; float ss1=sinTab[t1]; c[ac1]=lo1*cc1-hi1*ss1; c[uc1]=lo1*ss1+hi1*cc1; }
                    if (avail > 2u) { if (hasBias != 0u) { lo2 += bias[ac2]; hi2 += bias[uc2]; } uint t2=(uint)posIds[0]*halfDim+i2; float cc2=cosTab[t2]; float ss2=sinTab[t2]; c[ac2]=lo2*cc2-hi2*ss2; c[uc2]=lo2*ss2+hi2*cc2; }
                    if (avail > 3u) { if (hasBias != 0u) { lo3 += bias[ac3]; hi3 += bias[uc3]; } uint t3=(uint)posIds[0]*halfDim+i3; float cc3=cosTab[t3]; float ss3=sinTab[t3]; c[ac3]=lo3*cc3-hi3*ss3; c[uc3]=lo3*ss3+hi3*cc3; }
                }
                return;
            }

            if (base >= bCols) return;
            uint avail2 = bCols - base;
            float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_q5_0_block(b, nblk, base, blk, elem);
                    if (avail2 > 1u) a1 += av * read_q5_0_block(b, nblk, base + 1u, blk, elem);
                    if (avail2 > 2u) a2 += av * read_q5_0_block(b, nblk, base + 2u, blk, elem);
                    if (avail2 > 3u) a3 += av * read_q5_0_block(b, nblk, base + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0); a1 = sub_group_reduce_add(a1); a2 = sub_group_reduce_add(a2); a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                if (hasBias != 0u) { c[base]=a0+bias[base]; if(avail2>1u)c[base+1u]=a1+bias[base+1u]; if(avail2>2u)c[base+2u]=a2+bias[base+2u]; if(avail2>3u)c[base+3u]=a3+bias[base+3u]; }
                else { c[base]=a0; if(avail2>1u)c[base+1u]=a1; if(avail2>2u)c[base+2u]=a2; if(avail2>3u)c[base+3u]=a3; }
            }
        }

        __kernel void gemm_gemv_add_q4_k_subgroup(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= bCols) return;

            uint nblk = aCols >> 5;
            uint nsb = aCols >> 8;
            uint avail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                uint k = (blk << 5) + sgLocal;
                uint sb = blk >> 3;
                uint sb8 = blk & 7u;
                float av = a[k];
                a0 += av * read_q4_k_block(b, nsb, col, sb, sb8, sgLocal);
                if (avail > 1u) a1 += av * read_q4_k_block(b, nsb, col + 1u, sb, sb8, sgLocal);
                if (avail > 2u) a2 += av * read_q4_k_block(b, nsb, col + 2u, sb, sb8, sgLocal);
                if (avail > 3u) a3 += av * read_q4_k_block(b, nsb, col + 3u, sb, sb8, sgLocal);
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        __kernel void gemm_gemv_add_q6_k_subgroup(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= bCols) return;

            uint nblk = aCols >> 5;
            uint nsb = aCols >> 8;
            uint avail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                uint k = (blk << 5) + sgLocal;
                uint sb = blk >> 3;
                uint sb8 = blk & 7u;
                float av = a[k];
                a0 += av * read_q6_k_block(b, nsb, col, sb, sb8, sgLocal);
                if (avail > 1u) a1 += av * read_q6_k_block(b, nsb, col + 1u, sb, sb8, sgLocal);
                if (avail > 2u) a2 += av * read_q6_k_block(b, nsb, col + 2u, sb, sb8, sgLocal);
                if (avail > 3u) a3 += av * read_q6_k_block(b, nsb, col + 3u, sb, sb8, sgLocal);
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        __kernel void gemm_gemv_add_q8_0_subgroup(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= bCols) return;

            uint nblk = aCols >> 5;
            uint avail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = a[k];
                    a0 += av * read_q8_0_block(b, nblk, col, blk, elem);
                    if (avail > 1u) a1 += av * read_q8_0_block(b, nblk, col + 1u, blk, elem);
                    if (avail > 2u) a2 += av * read_q8_0_block(b, nblk, col + 2u, blk, elem);
                    if (avail > 3u) a3 += av * read_q8_0_block(b, nblk, col + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        __kernel void gemm_gemv_add_q5_0_subgroup(
            __global const float* a,
            __global const uchar* b,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols)
        {
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            uint col = (get_group_id(0) * (GEMVLANES / sgSize) + (get_local_id(0) / sgSize)) * BLOCK;
            if (col >= bCols) return;

            uint nblk = aCols >> 5;
            uint avail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint blk = 0; blk < nblk; ++blk)
            {
                for (uint elem = sgLocal; elem < 32u; elem += sgSize)
                {
                    uint k = (blk << 5) + elem;
                    float av = a[k];
                    a0 += av * read_q5_0_block(b, nblk, col, blk, elem);
                    if (avail > 1u) a1 += av * read_q5_0_block(b, nblk, col + 1u, blk, elem);
                    if (avail > 2u) a2 += av * read_q5_0_block(b, nblk, col + 2u, blk, elem);
                    if (avail > 3u) a3 += av * read_q5_0_block(b, nblk, col + 3u, blk, elem);
                }
            }
            a0 = sub_group_reduce_add(a0);
            a1 = sub_group_reduce_add(a1);
            a2 = sub_group_reduce_add(a2);
            a3 = sub_group_reduce_add(a3);
            if (sgLocal == 0u)
            {
                c[col] = a0 + residual[col];
                if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
                if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
                if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
            }
        }

        /* #1889 probe: validate subgroup broadcast/shuffle semantics for the 32-lane shape used by
           GGUF decode kernels. Simulates the reverted #1886 pattern: only lane 0 reads a per-block
           header (d as float, qh as uint); other lanes start with poison values; the shared value is
           then observed by every lane. */
        __kernel void subgroup_broadcast_shuffle_probe(
            __global float* outFloat,
            __global float* outUintBits,
            const float dVal,
            const uint qhVal)
        {
            uint lid = get_local_id(0);
            uint sgLocal = get_sub_group_local_id();
            uint sgSize = get_sub_group_size();
            uint baseF = lid * 4u;
            uint baseU = lid * 4u;

            // Only subgroup-lane-0 holds the header (matches real kernel: each subgroup handles its own column block).
            float myD = (sgLocal == 0u) ? dVal : -999.0f;
            uint myQh = (sgLocal == 0u) ? qhVal : 0xDEADBEEFu;

            float bcastD = -777.0f;
            uint bcastQh = 0xBAD0BAD0u;
            #if defined(SILK_SUBGROUP_KHR)
            bcastD = sub_group_broadcast(myD, 0u);
            bcastQh = sub_group_broadcast(myQh, 0u);
            #elif defined(SILK_SUBGROUP_INTEL)
            // intel_sub_group_broadcast has limited overloads on this driver; shuffle from lane 0
            // is the intel-subgroups idiom for lane-0 broadcast.
            bcastD = intel_sub_group_shuffle(myD, 0u);
            bcastQh = intel_sub_group_shuffle(myQh, 0u);
            #endif

            float shuffleD = -555.0f;
            uint shuffleQh = 0xFEEDFACEu;
            #if defined(SILK_SUBGROUP_INTEL)
            shuffleD = intel_sub_group_shuffle(myD, 0u);
            shuffleQh = intel_sub_group_shuffle(myQh, 0u);
            #endif

            outFloat[baseF + 0u] = (float)sgLocal;
            outFloat[baseF + 1u] = (float)sgSize;
            outFloat[baseF + 2u] = bcastD;
            outFloat[baseF + 3u] = shuffleD;
            outUintBits[baseU + 0u] = as_float(sgLocal);
            outUintBits[baseU + 1u] = as_float(sgSize);
            outUintBits[baseU + 2u] = as_float(bcastQh);
            outUintBits[baseU + 3u] = as_float(shuffleQh);
        }
        #endif

        /* INT4 block-32 quantized decode kernels (smollm-quant probe). Symmetric, no zero point,
           one F32 scale per 32 input rows per output column. Packed nibbles (low=even, high=odd). */


        __kernel void rms_norm_gemv_int4(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;

            __global const uchar* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0)
            {
                b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; colBase = g * GEMVCOLS;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; colBase = (g - groups0) * GEMVCOLS;
            }
            else
            {
                b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; colBase = (g - groups0 - groups1) * GEMVCOLS;
            }

            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= bCols)
                    return;

                uint avail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        float wv0,wv1,wv2,wv3;
                        read_int4x4_scaled(b, sc, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                        a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        a0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                        if (avail > 1u) a1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                        if (avail > 2u) a2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                        if (avail > 3u) a3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (avail > 1u) c[col + 1u] = a1;
                    if (avail > 2u) c[col + 2u] = a2;
                    if (avail > 3u) c[col + 3u] = a3;
                }
                return;
            }

            if (col >= bCols)
                return;
            uint avail2 = bCols - col;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (avail2 >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    float wv0,wv1,wv2,wv3;
                    read_int4x4_scaled(b, sc, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                    b0 += av * wv0; b1 += av * wv1; b2 += av * wv2; b3 += av * wv3;
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    b0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                    if (avail2 > 1u) b1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                    if (avail2 > 2u) b2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                    if (avail2 > 3u) b3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                }
            }
            if (hasBias != 0u)
            {
                c[col] = b0 + bias[col];
                if (avail2 > 1u) c[col + 1u] = b1 + bias[col + 1u];
                if (avail2 > 2u) c[col + 2u] = b2 + bias[col + 2u];
                if (avail2 > 3u) c[col + 3u] = b3 + bias[col + 3u];
            }
            else
            {
                c[col] = b0;
                if (avail2 > 1u) c[col + 1u] = b1;
                if (avail2 > 2u) c[col + 2u] = b2;
                if (avail2 > 3u) c[col + 3u] = b3;
            }
        }

        __kernel void rms_norm_gemv_int4_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    if (avail >= 4u)
                    {
                        uint h0 = pairCol / halfDim; uint i0 = pairCol - h0 * halfDim;
                        uint h1 = (pairCol + 1u) / halfDim; uint i1 = (pairCol + 1u) - h1 * halfDim;
                        uint h2 = (pairCol + 2u) / halfDim; uint i2 = (pairCol + 2u) - h2 * halfDim;
                        uint h3 = (pairCol + 3u) / halfDim; uint i3 = (pairCol + 3u) - h3 * halfDim;
                        uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            lo0 += av * read_int4_scaled(b, sc, k, ac0, bCols, numBlocks); hi0 += av * read_int4_scaled(b, sc, k, uc0, bCols, numBlocks);
                            lo1 += av * read_int4_scaled(b, sc, k, ac1, bCols, numBlocks); hi1 += av * read_int4_scaled(b, sc, k, uc1, bCols, numBlocks);
                            lo2 += av * read_int4_scaled(b, sc, k, ac2, bCols, numBlocks); hi2 += av * read_int4_scaled(b, sc, k, uc2, bCols, numBlocks);
                            lo3 += av * read_int4_scaled(b, sc, k, ac3, bCols, numBlocks); hi3 += av * read_int4_scaled(b, sc, k, uc3, bCols, numBlocks);
                        }
                        if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                        uint pos = (uint)posIds[0] * halfDim;
                        float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                        float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                        float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                        float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                        c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                        c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                        c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                        c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol = pairCol + j;
                            uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i; uint uc = ac + halfDim;
                            float lo = 0.0f, hi = 0.0f;
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = normed[k];
                                lo += av * read_int4_scaled(b, sc, k, ac, bCols, numBlocks);
                                hi += av * read_int4_scaled(b, sc, k, uc, bCols, numBlocks);
                            }
                            if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                            uint t = (uint)posIds[0] * halfDim + i;
                            float cc = cosTab[t]; float ss = sinTab[t];
                            c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                        }
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        float wv0,wv1,wv2,wv3;
                        read_int4x4_scaled(b, sc, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                        a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        a0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                        if (colAvail > 1u) a1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                        if (colAvail > 2u) a2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                        if (colAvail > 3u) a3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                    }
                }
                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (colAvail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (colAvail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (colAvail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (colAvail > 1u) c[col + 1u] = a1;
                    if (colAvail > 2u) c[col + 2u] = a2;
                    if (colAvail > 3u) c[col + 3u] = a3;
                }
                return;
            }

            if (doRope)
            {
                uint pairCol = pairBase + lid * BLOCK;
                uint pairCount = nHeads * halfDim;
                if (pairCol >= pairCount) return;
                uint avail = pairCount - pairCol;
                if (avail >= 4u)
                {
                    uint h0 = pairCol / halfDim; uint i0 = pairCol - h0 * halfDim;
                    uint h1 = (pairCol + 1u) / halfDim; uint i1 = (pairCol + 1u) - h1 * halfDim;
                    uint h2 = (pairCol + 2u) / halfDim; uint i2 = (pairCol + 2u) - h2 * halfDim;
                    uint h3 = (pairCol + 3u) / halfDim; uint i3 = (pairCol + 3u) - h3 * halfDim;
                    uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                    uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                    uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                    uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                    float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                    float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        lo0 += av * read_int4_scaled(b, sc, k, ac0, bCols, numBlocks); hi0 += av * read_int4_scaled(b, sc, k, uc0, bCols, numBlocks);
                        lo1 += av * read_int4_scaled(b, sc, k, ac1, bCols, numBlocks); hi1 += av * read_int4_scaled(b, sc, k, uc1, bCols, numBlocks);
                        lo2 += av * read_int4_scaled(b, sc, k, ac2, bCols, numBlocks); hi2 += av * read_int4_scaled(b, sc, k, uc2, bCols, numBlocks);
                        lo3 += av * read_int4_scaled(b, sc, k, ac3, bCols, numBlocks); hi3 += av * read_int4_scaled(b, sc, k, uc3, bCols, numBlocks);
                    }
                    if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                    uint pos = (uint)posIds[0] * halfDim;
                    float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                    float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                    float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                    float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                    c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                    c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                    c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                    c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                }
                else
                {
                    for (uint j = 0; j < avail; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k];
                            lo += av * read_int4_scaled(b, sc, k, ac, bCols, numBlocks);
                            hi += av * read_int4_scaled(b, sc, k, uc, bCols, numBlocks);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                    }
                }
                return;
            }

            uint col = pairBase + lid * BLOCK;
            if (col >= bCols) return;
            uint colAvail = bCols - col;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (colAvail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                    a1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                    a2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                    a3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    a0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                    if (colAvail > 1u) a1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                    if (colAvail > 2u) a2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                    if (colAvail > 3u) a3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                }
            }
            if (hasBias != 0u)
            {
                c[col] = a0 + bias[col];
                if (colAvail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                if (colAvail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                if (colAvail > 3u) c[col + 3u] = a3 + bias[col + 3u];
            }
            else
            {
                c[col] = a0;
                if (colAvail > 1u) c[col + 1u] = a1;
                if (colAvail > 2u) c[col + 2u] = a2;
                if (colAvail > 3u) c[col + 3u] = a3;
            }
        }

        __kernel void gemm_gemv_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bScale,
            __global float* c,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            if (avail >= 4u)
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    float wv0,wv1,wv2,wv3;
                    read_int4x4_scaled(b, bScale, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                    a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                }
                c[col] = a0; c[col + 1u] = a1; c[col + 2u] = a2; c[col + 3u] = a3;
            }
            else
            {
                for (uint i = 0; i < avail; ++i)
                {
                    float acc = 0.0f;
                    for (uint k = 0; k < aCols; ++k) acc += a[k] * read_int4_scaled(b, bScale, k, col + i, bCols, numBlocks);
                    c[col + i] = acc;
                }
            }
        }

        /* GemmGrid is the Row4 tile, not one thread per output. dim1 is
           RoundUp(bCols, TILECOLS) / BLOCK threads, and each thread writes BLOCK
           columns at colBase = get_group_id(1) * TILECOLS. A get_global_id(1)
           column index only covers the first GemmGlobalCols columns. B is nibble
           packed, so the tile load is read_int4_* rather than the INT8 byte vload4. */
        __kernel void gemm_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bScale,
            __global float* c,
            const uint aRows,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            __local float smem[TILE * ROWSTRIDE];
            uint x = get_local_id(0);
            uint y = get_local_id(1);
            uint outRow = get_global_id(0);
            uint colBase = get_group_id(1) * TILECOLS;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint k0 = 0; k0 < aCols; k0 += TILE) {
                if (y < 4u) {
                    uint aColBase = k0 + y * 4u;
                    uint aBase = outRow * aCols + aColBase;
                    if (outRow < aRows && (aColBase + 3u) < aCols) {
                        float4 av = vload4(0, a + aBase);
                        smem[x + (y * 4u + 0u) * TILE] = av.s0;
                        smem[x + (y * 4u + 1u) * TILE] = av.s1;
                        smem[x + (y * 4u + 2u) * TILE] = av.s2;
                        smem[x + (y * 4u + 3u) * TILE] = av.s3;
                    } else {
                        for (uint aw = 0u; aw < 4u; ++aw) {
                            uint aCol = aColBase + aw;
                            smem[x + (y * 4u + aw) * TILE] = (outRow < aRows && aCol < aCols) ? a[outRow * aCols + aCol] : 0.0f;
                        }
                    }
                }
                {
                    uint bRow = k0 + x;
                    uint outCol0 = colBase + y * BLOCK;
                    if (bRow < aCols && (outCol0 + 3u) < bCols) {
                        float wv0, wv1, wv2, wv3;
                        read_int4x4_scaled(b, bScale, bRow, outCol0, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                        smem[x + (TILE + y * BLOCK + 0) * TILE] = wv0;
                        smem[x + (TILE + y * BLOCK + 1) * TILE] = wv1;
                        smem[x + (TILE + y * BLOCK + 2) * TILE] = wv2;
                        smem[x + (TILE + y * BLOCK + 3) * TILE] = wv3;
                    } else {
                        for (uint w = 0; w < BLOCK; ++w) {
                            uint outCol = outCol0 + w;
                            smem[x + (TILE + y * BLOCK + w) * TILE] =
                                (bRow < aCols && outCol < bCols)
                                    ? read_int4_scaled(b, bScale, bRow, outCol, bCols, numBlocks)
                                    : 0.0f;
                        }
                    }
                }
            GEMM_ACCUMULATE_CORE
            if (outRow < aRows)
            {
                uint rowBase = outRow * bCols + colBase + y * BLOCK;
                if (c0 < bCols) c[rowBase + 0] = a0;
                if (c1 < bCols) c[rowBase + 1] = a1;
                if (c2 < bCols) c[rowBase + 2] = a2;
                if (c3 < bCols) c[rowBase + 3] = a3;
            }
        }

        __kernel void rms_norm_lm_head_int4(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w,
            __global const float* wScale,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const uint numBlocks,
            const float eps)
        {
            uint col = get_group_id(0) * GEMVCOLS + get_local_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    float wv0,wv1,wv2,wv3;
                    read_int4x4_scaled(w, wScale, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                    a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                }
                logits[col] = a0; logits[col + 1u] = a1; logits[col + 2u] = a2; logits[col + 3u] = a3;
            }
            else
            {
                for (uint i = 0; i < avail; ++i)
                {
                    float acc = 0.0f;
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        acc += av * read_int4_scaled(w, wScale, k, col + i, bCols, numBlocks);
                    }
                    logits[col + i] = acc;
                }
            }
        }

        __kernel void gemm_gemv_add_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bScale,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;
            if (avail >= 4u)
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    float wv0,wv1,wv2,wv3;
                    read_int4x4_scaled(b, bScale, k, col, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                    a0 += av * wv0; a1 += av * wv1; a2 += av * wv2; a3 += av * wv3;
                }
                c[col] = a0 + residual[col];
                c[col + 1u] = a1 + residual[col + 1u];
                c[col + 2u] = a2 + residual[col + 2u];
                c[col + 3u] = a3 + residual[col + 3u];
            }
            else
            {
                for (uint i = 0; i < avail; ++i)
                {
                    float acc = 0.0f;
                    for (uint k = 0; k < aCols; ++k) acc += a[k] * read_int4_scaled(b, bScale, k, col + i, bCols, numBlocks);
                    c[col + i] = acc + residual[col + i];
                }
            }
        }

        __kernel void rms_norm_gemv_swiglu_int4(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const float* scaleGate,
            __global const uchar* wUp,
            __global const float* scaleUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const uint numBlocks,
            const float eps)
        {
            uint colBase = get_group_id(0) * GEMVCOLS;
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (col >= interCols) return;
            uint avail = interCols - col;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        float gv0,gv1,gv2,gv3, uv0,uv1,uv2,uv3;
                        read_int4x4_scaled(wGate, scaleGate, k, col, interCols, numBlocks, &gv0,&gv1,&gv2,&gv3);
                        read_int4x4_scaled(wUp, scaleUp, k, col, interCols, numBlocks, &uv0,&uv1,&uv2,&uv3);
                        g0 += av * gv0; g1 += av * gv1; g2 += av * gv2; g3 += av * gv3;
                        u0 += av * uv0; u1 += av * uv1; u2 += av * uv2; u3 += av * uv3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        g0 += av * read_int4_scaled(wGate, scaleGate, k, col, interCols, numBlocks);
                        u0 += av * read_int4_scaled(wUp, scaleUp, k, col, interCols, numBlocks);
                        if (avail > 1u) { g1 += av * read_int4_scaled(wGate, scaleGate, k, col + 1u, interCols, numBlocks); u1 += av * read_int4_scaled(wUp, scaleUp, k, col + 1u, interCols, numBlocks); }
                        if (avail > 2u) { g2 += av * read_int4_scaled(wGate, scaleGate, k, col + 2u, interCols, numBlocks); u2 += av * read_int4_scaled(wUp, scaleUp, k, col + 2u, interCols, numBlocks); }
                        if (avail > 3u) { g3 += av * read_int4_scaled(wGate, scaleGate, k, col + 3u, interCols, numBlocks); u3 += av * read_int4_scaled(wUp, scaleUp, k, col + 3u, interCols, numBlocks); }
                    }
                }
            }
            else
            {
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        float gv0,gv1,gv2,gv3, uv0,uv1,uv2,uv3;
                        read_int4x4_scaled(wGate, scaleGate, k, col, interCols, numBlocks, &gv0,&gv1,&gv2,&gv3);
                        read_int4x4_scaled(wUp, scaleUp, k, col, interCols, numBlocks, &uv0,&uv1,&uv2,&uv3);
                        g0 += av * gv0; g1 += av * gv1; g2 += av * gv2; g3 += av * gv3;
                        u0 += av * uv0; u1 += av * uv1; u2 += av * uv2; u3 += av * uv3;
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        g0 += av * read_int4_scaled(wGate, scaleGate, k, col, interCols, numBlocks);
                        u0 += av * read_int4_scaled(wUp, scaleUp, k, col, interCols, numBlocks);
                        if (avail > 1u) { g1 += av * read_int4_scaled(wGate, scaleGate, k, col + 1u, interCols, numBlocks); u1 += av * read_int4_scaled(wUp, scaleUp, k, col + 1u, interCols, numBlocks); }
                        if (avail > 2u) { g2 += av * read_int4_scaled(wGate, scaleGate, k, col + 2u, interCols, numBlocks); u2 += av * read_int4_scaled(wUp, scaleUp, k, col + 2u, interCols, numBlocks); }
                        if (avail > 3u) { g3 += av * read_int4_scaled(wGate, scaleGate, k, col + 3u, interCols, numBlocks); u3 += av * read_int4_scaled(wUp, scaleUp, k, col + 3u, interCols, numBlocks); }
                    }
                }
            }

            outInter[col] = (g0 / (1.0f + exp(-g0))) * u0;
            if (avail > 1u) outInter[col + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
            if (avail > 2u) outInter[col + 2u] = (g2 / (1.0f + exp(-g2))) * u2;
            if (avail > 3u) outInter[col + 3u] = (g3 / (1.0f + exp(-g3))) * u3;
        }

        /* INT8 block-32 quantized decode kernels (issue #1469). Symmetric, no zero point, one F32
           scale per 32 input rows per output column. Weight storage is char (int8); dequant
           happens in registers: (float)weight * scale. F32 accumulators. */

        __kernel void rms_norm_gemv_int8(
            __global const float* x,
            __global const float* gamma,
            __global const char* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const char* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const char* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + GEMVCOLS - 1) / GEMVCOLS;
            uint groups1 = (cols1 + GEMVCOLS - 1) / GEMVCOLS;

            __global const char* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0)
            {
                b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; colBase = g * GEMVCOLS;
            }
            else if (g < groups0 + groups1)
            {
                b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; colBase = (g - groups0) * GEMVCOLS;
            }
            else
            {
                b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; colBase = (g - groups0 - groups1) * GEMVCOLS;
            }

            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k)
            {
                float v = x[k];
                ssq += v * v;
            }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];

            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES)
                    normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (col >= bCols)
                    return;

                uint avail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        char4 cv4 = vload4(0, b + bBase);
                        uint bi = k >> 5;
                        float s0v = sc[col * numBlocks + bi];
                        float s1v = sc[(col + 1u) * numBlocks + bi];
                        float s2v = sc[(col + 2u) * numBlocks + bi];
                        float s3v = sc[(col + 3u) * numBlocks + bi];
                        a0 += av * ((float)cv4.s0 * s0v);
                        a1 += av * ((float)cv4.s1 * s1v);
                        a2 += av * ((float)cv4.s2 * s2v);
                        a3 += av * ((float)cv4.s3 * s3v);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        uint bi = k >> 5;
                        a0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (avail > 1u) a1 += av * ((float)b[bBase + 1u] * sc[(col + 1u) * numBlocks + bi]);
                        if (avail > 2u) a2 += av * ((float)b[bBase + 2u] * sc[(col + 2u) * numBlocks + bi]);
                        if (avail > 3u) a3 += av * ((float)b[bBase + 3u] * sc[(col + 3u) * numBlocks + bi]);
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (avail > 1u) c[col + 1u] = a1;
                    if (avail > 2u) c[col + 2u] = a2;
                    if (avail > 3u) c[col + 3u] = a3;
                }
                return;
            }
            else
            {
                if (col >= bCols)
                    return;

                uint avail = bCols - col;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        char4 cv4 = vload4(0, b + bBase);
                        uint bi = k >> 5;
                        float s0v = sc[col * numBlocks + bi];
                        float s1v = sc[(col + 1u) * numBlocks + bi];
                        float s2v = sc[(col + 2u) * numBlocks + bi];
                        float s3v = sc[(col + 3u) * numBlocks + bi];
                        a0 += av * ((float)cv4.s0 * s0v);
                        a1 += av * ((float)cv4.s1 * s1v);
                        a2 += av * ((float)cv4.s2 * s2v);
                        a3 += av * ((float)cv4.s3 * s3v);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        uint bi = k >> 5;
                        a0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (avail > 1u) a1 += av * ((float)b[bBase + 1u] * sc[(col + 1u) * numBlocks + bi]);
                        if (avail > 2u) a2 += av * ((float)b[bBase + 2u] * sc[(col + 2u) * numBlocks + bi]);
                        if (avail > 3u) a3 += av * ((float)b[bBase + 3u] * sc[(col + 3u) * numBlocks + bi]);
                    }
                }

                if (hasBias != 0u)
                {
                    c[col] = a0 + bias[col];
                    if (avail > 1u) c[col + 1u] = a1 + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2 + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3 + bias[col + 3u];
                }
                else
                {
                    c[col] = a0;
                    if (avail > 1u) c[col + 1u] = a1;
                    if (avail > 2u) c[col + 2u] = a2;
                    if (avail > 3u) c[col + 3u] = a3;
                }
            }
        }

        /* INT8 gemm_gemv_add: a (F32) x b (INT8, dequanted) + residual. */
        __kernel void gemm_gemv_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    char4 cv4 = vload4(0, b + bBase);
                    uint bi = k >> 5;
                    float s0 = bscale[col * numBlocks + bi];
                    float s1 = bscale[(col + 1u) * numBlocks + bi];
                    float s2 = bscale[(col + 2u) * numBlocks + bi];
                    float s3 = bscale[(col + 3u) * numBlocks + bi];
                    a0 += av * ((float)cv4.s0 * s0);
                    a1 += av * ((float)cv4.s1 * s1);
                    a2 += av * ((float)cv4.s2 * s2);
                    a3 += av * ((float)cv4.s3 * s3);
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    uint bi = k >> 5;
                    a0 += av * ((float)b[bBase] * bscale[col * numBlocks + bi]);
                    if (avail > 1u) a1 += av * ((float)b[bBase + 1u] * bscale[(col + 1u) * numBlocks + bi]);
                    if (avail > 2u) a2 += av * ((float)b[bBase + 2u] * bscale[(col + 2u) * numBlocks + bi]);
                    if (avail > 3u) a3 += av * ((float)b[bBase + 3u] * bscale[(col + 3u) * numBlocks + bi]);
                }
            }

            c[col] = a0;
            if (avail > 1u) c[col + 1u] = a1;
            if (avail > 2u) c[col + 2u] = a2;
            if (avail > 3u) c[col + 3u] = a3;
        }

        __kernel void gemm_gemv_add_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    char4 cv4 = vload4(0, b + bBase);
                    uint bi = k >> 5;
                    float s0 = bscale[col * numBlocks + bi];
                    float s1 = bscale[(col + 1u) * numBlocks + bi];
                    float s2 = bscale[(col + 2u) * numBlocks + bi];
                    float s3 = bscale[(col + 3u) * numBlocks + bi];
                    a0 += av * ((float)cv4.s0 * s0);
                    a1 += av * ((float)cv4.s1 * s1);
                    a2 += av * ((float)cv4.s2 * s2);
                    a3 += av * ((float)cv4.s3 * s3);
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = a[k];
                    uint bBase = k * bCols + col;
                    uint bi = k >> 5;
                    a0 += av * ((float)b[bBase] * bscale[col * numBlocks + bi]);
                    if (avail > 1u) a1 += av * ((float)b[bBase + 1u] * bscale[(col + 1u) * numBlocks + bi]);
                    if (avail > 2u) a2 += av * ((float)b[bBase + 2u] * bscale[(col + 2u) * numBlocks + bi]);
                    if (avail > 3u) a3 += av * ((float)b[bBase + 3u] * bscale[(col + 3u) * numBlocks + bi]);
                }
            }

            c[col] = a0 + residual[col];
            if (avail > 1u) c[col + 1u] = a1 + residual[col + 1u];
            if (avail > 2u) c[col + 2u] = a2 + residual[col + 2u];
            if (avail > 3u) c[col + 3u] = a3 + residual[col + 3u];
        }

        #ifdef SILK_SUBGROUPS
        /* INT8 subgroup gemm_gemv_add */
        __kernel void gemm_gemv_add_subgroup_int8(
            __global const float* a,
            __global const char* b,
            __global const float* bscale,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint col = get_global_id(0) * BLOCK; // not used; subgroup per 4 cols
            // subgroup variant: one subgroup per 4 output cols
            uint sgCol = (get_group_id(0)) * 4u;
            if (sgCol >= bCols) return;
            uint avail = bCols - sgCol;
            uint sgLocal = get_sub_group_local_id();
            uint sgSize = get_sub_group_size();

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + sgCol;
                    char4 cv4 = vload4(0, b + bBase);
                    uint bi = k >> 5;
                    float s0 = bscale[sgCol * numBlocks + bi];
                    float s1 = bscale[(sgCol + 1u) * numBlocks + bi];
                    float s2 = bscale[(sgCol + 2u) * numBlocks + bi];
                    float s3 = bscale[(sgCol + 3u) * numBlocks + bi];
                    pa0 += av * ((float)cv4.s0 * s0);
                    pa1 += av * ((float)cv4.s1 * s1);
                    pa2 += av * ((float)cv4.s2 * s2);
                    pa3 += av * ((float)cv4.s3 * s3);
                }
            }
            else
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    uint bBase = k * bCols + sgCol;
                    uint bi = k >> 5;
                    pa0 += av * ((float)b[bBase] * bscale[sgCol * numBlocks + bi]);
                    if (avail > 1u) pa1 += av * ((float)b[bBase + 1u] * bscale[(sgCol + 1u) * numBlocks + bi]);
                    if (avail > 2u) pa2 += av * ((float)b[bBase + 2u] * bscale[(sgCol + 2u) * numBlocks + bi]);
                    if (avail > 3u) pa3 += av * ((float)b[bBase + 3u] * bscale[(sgCol + 3u) * numBlocks + bi]);
                }
            }
            float a0r = sub_group_reduce_add(pa0);
            float a1r = sub_group_reduce_add(pa1);
            float a2r = sub_group_reduce_add(pa2);
            float a3r = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                c[sgCol] = a0r + residual[sgCol];
                if (avail > 1u) c[sgCol + 1u] = a1r + residual[sgCol + 1u];
                if (avail > 2u) c[sgCol + 2u] = a2r + residual[sgCol + 2u];
                if (avail > 3u) c[sgCol + 3u] = a3r + residual[sgCol + 3u];
            }
        }

        __kernel void gemm_gemv_add_subgroup_int4(
            __global const float* a,
            __global const uchar* b,
            __global const float* bScale,
            __global float* c,
            __global const float* residual,
            const uint aCols,
            const uint bCols,
            const uint numBlocks)
        {
            uint sgCol = (get_group_id(0)) * 4u;
            if (sgCol >= bCols) return;
            uint avail = bCols - sgCol;
            uint sgLocal = get_sub_group_local_id();
            uint sgSize = get_sub_group_size();

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    float wv0,wv1,wv2,wv3;
                    read_int4x4_scaled(b, bScale, k, sgCol, bCols, numBlocks, &wv0,&wv1,&wv2,&wv3);
                    pa0 += av * wv0; pa1 += av * wv1; pa2 += av * wv2; pa3 += av * wv3;
                }
            }
            else
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = a[k];
                    pa0 += av * read_int4_scaled(b, bScale, k, sgCol, bCols, numBlocks);
                    if (avail > 1u) pa1 += av * read_int4_scaled(b, bScale, k, sgCol + 1u, bCols, numBlocks);
                    if (avail > 2u) pa2 += av * read_int4_scaled(b, bScale, k, sgCol + 2u, bCols, numBlocks);
                    if (avail > 3u) pa3 += av * read_int4_scaled(b, bScale, k, sgCol + 3u, bCols, numBlocks);
                }
            }
            float a0r = sub_group_reduce_add(pa0);
            float a1r = sub_group_reduce_add(pa1);
            float a2r = sub_group_reduce_add(pa2);
            float a3r = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                c[sgCol] = a0r + residual[sgCol];
                if (avail > 1u) c[sgCol + 1u] = a1r + residual[sgCol + 1u];
                if (avail > 2u) c[sgCol + 2u] = a2r + residual[sgCol + 2u];
                if (avail > 3u) c[sgCol + 3u] = a3r + residual[sgCol + 3u];
            }
        }

        #endif

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461), INT8 weights. */
        __kernel void rms_norm_gemv_int8_rope(
            __global const float* x,
            __global const float* gamma,
            __global const char* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const char* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const char* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + GEMVCOLS - 1u) / GEMVCOLS;
            uint groups1 = (pairCols1 + GEMVCOLS - 1u) / GEMVCOLS;

            uint g = get_group_id(0);
            __global const char* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint pairBase;
            uint slot;
            if (g < groups0) { b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; pairBase = g * GEMVCOLS; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; pairBase = (g - groups0) * GEMVCOLS; slot = 1u; }
            else { b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; pairBase = (g - groups0 - groups1) * GEMVCOLS; slot = 2u; }

            uint lid = get_local_id(0);
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                    float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
                    if (avail >= 4u)
                    {
                        uint h0 = pairCol / halfDim; uint i0 = pairCol - h0 * halfDim;
                        uint h1 = (pairCol + 1u) / halfDim; uint i1 = (pairCol + 1u) - h1 * halfDim;
                        uint h2 = (pairCol + 2u) / halfDim; uint i2 = (pairCol + 2u) - h2 * halfDim;
                        uint h3 = (pairCol + 3u) / halfDim; uint i3 = (pairCol + 3u) - h3 * halfDim;
                        uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = normed[k];
                            uint bRow = k * bCols;
                            uint bi = k >> 5;
                            lo0 += av * ((float)b[bRow + ac0] * sc[ac0 * numBlocks + bi]); hi0 += av * ((float)b[bRow + uc0] * sc[uc0 * numBlocks + bi]);
                            lo1 += av * ((float)b[bRow + ac1] * sc[ac1 * numBlocks + bi]); hi1 += av * ((float)b[bRow + uc1] * sc[uc1 * numBlocks + bi]);
                            lo2 += av * ((float)b[bRow + ac2] * sc[ac2 * numBlocks + bi]); hi2 += av * ((float)b[bRow + uc2] * sc[uc2 * numBlocks + bi]);
                            lo3 += av * ((float)b[bRow + ac3] * sc[ac3 * numBlocks + bi]); hi3 += av * ((float)b[bRow + uc3] * sc[uc3 * numBlocks + bi]);
                        }
                        if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                        uint pos = (uint)posIds[0] * halfDim;
                        float c0c = cosTab[pos + i0]; float s0s = sinTab[pos + i0];
                        float c1c = cosTab[pos + i1]; float s1s = sinTab[pos + i1];
                        float c2c = cosTab[pos + i2]; float s2s = sinTab[pos + i2];
                        float c3c = cosTab[pos + i3]; float s3s = sinTab[pos + i3];
                        c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                        c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                        c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                        c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                    }
                    else
                    {
                        for (uint j = 0; j < avail; ++j)
                        {
                            uint pCol = pairCol + j;
                            uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i; uint uc = ac + halfDim;
                            float lo = 0.0f, hi = 0.0f;
                            for (uint k = 0; k < aCols; ++k)
                            {
                                float av = normed[k]; uint bRow = k * bCols; uint bi = k >> 5;
                                lo += av * ((float)b[bRow + ac] * sc[ac * numBlocks + bi]);
                                hi += av * ((float)b[bRow + uc] * sc[uc * numBlocks + bi]);
                            }
                            if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                            uint t = (uint)posIds[0] * halfDim + i;
                            float cc = cosTab[t]; float ss = sinTab[t];
                            c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                        }
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k]; uint bBase = k * bCols + col; uint bi = k >> 5;
                        char4 cv4 = vload4(0, b + bBase);
                        a0 += av * ((float)cv4.s0 * sc[col * numBlocks + bi]);
                        a1 += av * ((float)cv4.s1 * sc[(col + 1u) * numBlocks + bi]);
                        a2 += av * ((float)cv4.s2 * sc[(col + 2u) * numBlocks + bi]);
                        a3 += av * ((float)cv4.s3 * sc[(col + 3u) * numBlocks + bi]);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k]; uint bBase = k * bCols + col; uint bi = k >> 5;
                        a0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (colAvail > 1u) a1 += av * ((float)b[bBase + 1u] * sc[(col + 1u) * numBlocks + bi]);
                        if (colAvail > 2u) a2 += av * ((float)b[bBase + 2u] * sc[(col + 2u) * numBlocks + bi]);
                        if (colAvail > 3u) a3 += av * ((float)b[bBase + 3u] * sc[(col + 3u) * numBlocks + bi]);
                    }
                }
                if (hasBias != 0u) { c[col] = a0 + bias[col]; if (colAvail>1u) c[col+1u]=a1+bias[col+1u]; if (colAvail>2u) c[col+2u]=a2+bias[col+2u]; if (colAvail>3u) c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if (colAvail>1u) c[col+1u]=a1; if (colAvail>2u) c[col+2u]=a2; if (colAvail>3u) c[col+3u]=a3; }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCol = pairBase + lid * BLOCK;
                    uint pairCount = nHeads * halfDim;
                    if (pairCol >= pairCount) return;
                    uint avail = pairCount - pairCol;
                    for (uint j = 0; j < avail && j < 4u; ++j)
                    {
                        uint pCol = pairCol + j;
                        uint h = pCol / halfDim; uint i = pCol - h * halfDim;
                        uint ac = h * headDim + i; uint uc = ac + halfDim;
                        float lo = 0.0f, hi = 0.0f;
                        for (uint k = 0; k < aCols; ++k)
                        {
                            float av = x[k] * normScale * gamma[k]; uint bRow = k * bCols; uint bi = k >> 5;
                            lo += av * ((float)b[bRow + ac] * sc[ac * numBlocks + bi]);
                            hi += av * ((float)b[bRow + uc] * sc[uc * numBlocks + bi]);
                        }
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t]; float ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                    }
                    return;
                }

                uint col = pairBase + lid * BLOCK;
                if (col >= bCols) return;
                uint colAvail = bCols - col;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k]; uint bBase = k * bCols + col; uint bi = k >> 5;
                        char4 cv4 = vload4(0, b + bBase);
                        a0 += av * ((float)cv4.s0 * sc[col * numBlocks + bi]);
                        a1 += av * ((float)cv4.s1 * sc[(col + 1u) * numBlocks + bi]);
                        a2 += av * ((float)cv4.s2 * sc[(col + 2u) * numBlocks + bi]);
                        a3 += av * ((float)cv4.s3 * sc[(col + 3u) * numBlocks + bi]);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k]; uint bBase = k * bCols + col; uint bi = k >> 5;
                        a0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (colAvail > 1u) a1 += av * ((float)b[bBase + 1u] * sc[(col + 1u) * numBlocks + bi]);
                        if (colAvail > 2u) a2 += av * ((float)b[bBase + 2u] * sc[(col + 2u) * numBlocks + bi]);
                        if (colAvail > 3u) a3 += av * ((float)b[bBase + 3u] * sc[(col + 3u) * numBlocks + bi]);
                    }
                }
                if (hasBias != 0u) { c[col] = a0 + bias[col]; if (colAvail>1u) c[col+1u]=a1+bias[col+1u]; if (colAvail>2u) c[col+2u]=a2+bias[col+2u]; if (colAvail>3u) c[col+3u]=a3+bias[col+3u]; }
                else { c[col]=a0; if (colAvail>1u) c[col+1u]=a1; if (colAvail>2u) c[col+2u]=a2; if (colAvail>3u) c[col+3u]=a3; }
            }
        }

        /* INT8 rms_norm_gemv_swiglu: norm + gate + up + swiglu, fused, INT8 weights. */
        __kernel void rms_norm_gemv_swiglu_int8(
            __global const float* x,
            __global const float* gamma,
            __global const char* wGate,
            __global const float* scaleGate,
            __global const char* wUp,
            __global const float* scaleUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const uint numBlocks,
            const float eps)
        {
            uint colBase = get_group_id(0) * GEMVCOLS;
            uint col = colBase + get_local_id(0) * BLOCK;
            uint lid = get_local_id(0);

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (col >= interCols) return;
            uint avail = interCols - col;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        char4 gv = vload4(0, wGate + bBase);
                        char4 uv = vload4(0, wUp + bBase);
                        uint bi = k >> 5;
                        float sg0 = scaleGate[col * numBlocks + bi];
                        float sg1 = scaleGate[(col+1u)*numBlocks + bi];
                        float sg2 = scaleGate[(col+2u)*numBlocks + bi];
                        float sg3 = scaleGate[(col+3u)*numBlocks + bi];
                        float su0 = scaleUp[col * numBlocks + bi];
                        float su1 = scaleUp[(col+1u)*numBlocks + bi];
                        float su2 = scaleUp[(col+2u)*numBlocks + bi];
                        float su3 = scaleUp[(col+3u)*numBlocks + bi];
                        a0 += av * ((float)gv.s0 * sg0);
                        a1 += av * ((float)gv.s1 * sg1);
                        a2 += av * ((float)gv.s2 * sg2);
                        a3 += av * ((float)gv.s3 * sg3);
                        u0 += av * ((float)uv.s0 * su0);
                        u1 += av * ((float)uv.s1 * su1);
                        u2 += av * ((float)uv.s2 * su2);
                        u3 += av * ((float)uv.s3 * su3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + col;
                        uint bi = k >> 5;
                        a0 += av * ((float)wGate[bBase] * scaleGate[col * numBlocks + bi]);
                        if (avail > 1u) a1 += av * ((float)wGate[bBase+1u] * scaleGate[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) a2 += av * ((float)wGate[bBase+2u] * scaleGate[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) a3 += av * ((float)wGate[bBase+3u] * scaleGate[(col+3u)*numBlocks + bi]);
                        u0 += av * ((float)wUp[bBase] * scaleUp[col * numBlocks + bi]);
                        if (avail > 1u) u1 += av * ((float)wUp[bBase+1u] * scaleUp[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) u2 += av * ((float)wUp[bBase+2u] * scaleUp[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) u3 += av * ((float)wUp[bBase+3u] * scaleUp[(col+3u)*numBlocks + bi]);
                    }
                }
            }
            else
            {
                if (col >= interCols) return;
                avail = interCols - col;
                if (avail >= 4u)
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        char4 gv = vload4(0, wGate + bBase);
                        char4 uv = vload4(0, wUp + bBase);
                        uint bi = k >> 5;
                        float sg0 = scaleGate[col * numBlocks + bi];
                        float sg1 = scaleGate[(col+1u)*numBlocks + bi];
                        float sg2 = scaleGate[(col+2u)*numBlocks + bi];
                        float sg3 = scaleGate[(col+3u)*numBlocks + bi];
                        float su0 = scaleUp[col * numBlocks + bi];
                        float su1 = scaleUp[(col+1u)*numBlocks + bi];
                        float su2 = scaleUp[(col+2u)*numBlocks + bi];
                        float su3 = scaleUp[(col+3u)*numBlocks + bi];
                        a0 += av * ((float)gv.s0 * sg0);
                        a1 += av * ((float)gv.s1 * sg1);
                        a2 += av * ((float)gv.s2 * sg2);
                        a3 += av * ((float)gv.s3 * sg3);
                        u0 += av * ((float)uv.s0 * su0);
                        u1 += av * ((float)uv.s1 * su1);
                        u2 += av * ((float)uv.s2 * su2);
                        u3 += av * ((float)uv.s3 * su3);
                    }
                }
                else
                {
                    for (uint k = 0; k < aCols; ++k)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + col;
                        uint bi = k >> 5;
                        a0 += av * ((float)wGate[bBase] * scaleGate[col * numBlocks + bi]);
                        if (avail > 1u) a1 += av * ((float)wGate[bBase+1u] * scaleGate[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) a2 += av * ((float)wGate[bBase+2u] * scaleGate[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) a3 += av * ((float)wGate[bBase+3u] * scaleGate[(col+3u)*numBlocks + bi]);
                        u0 += av * ((float)wUp[bBase] * scaleUp[col * numBlocks + bi]);
                        if (avail > 1u) u1 += av * ((float)wUp[bBase+1u] * scaleUp[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) u2 += av * ((float)wUp[bBase+2u] * scaleUp[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) u3 += av * ((float)wUp[bBase+3u] * scaleUp[(col+3u)*numBlocks + bi]);
                    }
                }
            }

            // swiglu: silu(gate)*up
            auto_silu0: ;
            float s0g = 1.0f / (1.0f + exp(-a0));
            float r0 = a0 * s0g * u0;
            float s1g = 1.0f / (1.0f + exp(-a1));
            float r1 = a1 * s1g * u1;
            float s2g = 1.0f / (1.0f + exp(-a2));
            float r2 = a2 * s2g * u2;
            float s3g = 1.0f / (1.0f + exp(-a3));
            float r3 = a3 * s3g * u3;

            outInter[col] = r0;
            if (avail > 1u) outInter[col+1u] = r1;
            if (avail > 2u) outInter[col+2u] = r2;
            if (avail > 3u) outInter[col+3u] = r3;
        }

        /* INT8 rms_norm_lm_head: fused norm + matvec (vocab), INT8 weights. Single slot. */
        __kernel void rms_norm_lm_head_int8(
            __global const float* x,
            __global const float* gamma,
            __global const char* w,
            __global const float* wscale,
            __global float* logits,
            const uint aCols,
            const uint bCols,
            const uint numBlocks,
            const float eps)
        {
            uint col = get_global_id(0) * BLOCK;
            if (col >= bCols) return;
            uint avail = bCols - col;

            float ssq = 0.0f;
            for (uint k = 0; k < aCols; ++k) { float v = x[k]; ssq += v * v; }
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (avail >= 4u)
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    uint bBase = k * bCols + col;
                    char4 cv4 = vload4(0, w + bBase);
                    uint bi = k >> 5;
                    float s0 = wscale[col * numBlocks + bi];
                    float s1 = wscale[(col+1u)*numBlocks + bi];
                    float s2 = wscale[(col+2u)*numBlocks + bi];
                    float s3 = wscale[(col+3u)*numBlocks + bi];
                    a0 += av * ((float)cv4.s0 * s0);
                    a1 += av * ((float)cv4.s1 * s1);
                    a2 += av * ((float)cv4.s2 * s2);
                    a3 += av * ((float)cv4.s3 * s3);
                }
            }
            else
            {
                for (uint k = 0; k < aCols; ++k)
                {
                    float av = x[k] * normScale * gamma[k];
                    uint bBase = k * bCols + col;
                    uint bi = k >> 5;
                    a0 += av * ((float)w[bBase] * wscale[col * numBlocks + bi]);
                    if (avail > 1u) a1 += av * ((float)w[bBase+1u] * wscale[(col+1u)*numBlocks + bi]);
                    if (avail > 2u) a2 += av * ((float)w[bBase+2u] * wscale[(col+2u)*numBlocks + bi]);
                    if (avail > 3u) a3 += av * ((float)w[bBase+3u] * wscale[(col+3u)*numBlocks + bi]);
                }
            }
            logits[col] = a0;
            if (avail > 1u) logits[col+1u] = a1;
            if (avail > 2u) logits[col+2u] = a2;
            if (avail > 3u) logits[col+3u] = a3;
        }

        #ifdef SILK_SUBGROUPS
        /* INT8 subgroup rms_norm_gemv */
        __kernel void rms_norm_gemv_subgroup_int8(
            __global const float* x,
            __global const float* gamma,
            __global const char* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const char* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const char* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + 3u) / 4u;
            uint groups1 = (cols1 + 3u) / 4u;

            __global const char* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint colBase;
            if (g < groups0) { b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; colBase = g * 4u; }
            else if (g < groups0 + groups1) { b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; colBase = (g - groups0) * 4u; }
            else { b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; colBase = (g - groups0 - groups1) * 4u; }

            uint col = colBase;
            uint lid = get_local_id(0);
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (col >= bCols) return;
            uint avail = bCols - col;

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        char4 cv4 = vload4(0, b + bBase);
                        uint bi = k >> 5;
                        float s0 = sc[col * numBlocks + bi];
                        float s1 = sc[(col+1u)*numBlocks + bi];
                        float s2 = sc[(col+2u)*numBlocks + bi];
                        float s3 = sc[(col+3u)*numBlocks + bi];
                        pa0 += av * ((float)cv4.s0 * s0);
                        pa1 += av * ((float)cv4.s1 * s1);
                        pa2 += av * ((float)cv4.s2 * s2);
                        pa3 += av * ((float)cv4.s3 * s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * bCols + col;
                        uint bi = k >> 5;
                        pa0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (avail > 1u) pa1 += av * ((float)b[bBase+1u] * sc[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) pa2 += av * ((float)b[bBase+2u] * sc[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) pa3 += av * ((float)b[bBase+3u] * sc[(col+3u)*numBlocks + bi]);
                    }
                }
            }
            else
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        char4 cv4 = vload4(0, b + bBase);
                        uint bi = k >> 5;
                        float s0 = sc[col * numBlocks + bi];
                        float s1 = sc[(col+1u)*numBlocks + bi];
                        float s2 = sc[(col+2u)*numBlocks + bi];
                        float s3 = sc[(col+3u)*numBlocks + bi];
                        pa0 += av * ((float)cv4.s0 * s0);
                        pa1 += av * ((float)cv4.s1 * s1);
                        pa2 += av * ((float)cv4.s2 * s2);
                        pa3 += av * ((float)cv4.s3 * s3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * bCols + col;
                        uint bi = k >> 5;
                        pa0 += av * ((float)b[bBase] * sc[col * numBlocks + bi]);
                        if (avail > 1u) pa1 += av * ((float)b[bBase+1u] * sc[(col+1u)*numBlocks + bi]);
                        if (avail > 2u) pa2 += av * ((float)b[bBase+2u] * sc[(col+2u)*numBlocks + bi]);
                        if (avail > 3u) pa3 += av * ((float)b[bBase+3u] * sc[(col+3u)*numBlocks + bi]);
                    }
                }
            }

            float a0r = sub_group_reduce_add(pa0);
            float a1r = sub_group_reduce_add(pa1);
            float a2r = sub_group_reduce_add(pa2);
            float a3r = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                if (hasBias != 0u)
                {
                    c[col] = a0r + bias[col];
                    if (avail > 1u) c[col+1u] = a1r + bias[col+1u];
                    if (avail > 2u) c[col+2u] = a2r + bias[col+2u];
                    if (avail > 3u) c[col+3u] = a3r + bias[col+3u];
                }
                else
                {
                    c[col] = a0r;
                    if (avail > 1u) c[col+1u] = a1r;
                    if (avail > 2u) c[col+2u] = a2r;
                    if (avail > 3u) c[col+3u] = a3r;
                }
            }
        }

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K (#1461), INT8 subgroup. */
        __kernel void rms_norm_gemv_subgroup_int8_rope(
            __global const float* x,
            __global const float* gamma,
            __global const char* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const char* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const char* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + 3u) / 4u;
            uint groups1 = (pairCols1 + 3u) / 4u;

            uint g = get_group_id(0);
            __global const char* b; __global const float* sc; __global const float* bias; __global float* c;
            uint bCols; uint base; uint slot;
            if (g < groups0) { b=w0; sc=scale0; bias=bias0; c=out0; bCols=cols0; base=g*4u; slot=0u; }
            else if (g < groups0+groups1) { b=w1; sc=scale1; bias=bias1; c=out1; bCols=cols1; base=(g-groups0)*4u; slot=1u; }
            else { b=w2; sc=scale2; bias=bias2; c=out2; bCols=cols2; base=(g-groups0-groups1)*4u; slot=2u; }

            uint lid = get_local_id(0); uint sgSize = get_sub_group_size(); uint sgLocal = get_sub_group_local_id();
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    float plo0=0,plo1=0,plo2=0,plo3=0,phi0=0,phi1=0,phi2=0,phi3=0;
                    if (avail >= 4u)
                    {
                        uint h0=base/halfDim; uint i0=base-h0*halfDim; uint ac0=h0*headDim+i0; uint uc0=ac0+halfDim;
                        uint h1=(base+1u)/halfDim; uint i1=(base+1u)-h1*halfDim; uint ac1=h1*headDim+i1; uint uc1=ac1+halfDim;
                        uint h2=(base+2u)/halfDim; uint i2=(base+2u)-h2*halfDim; uint ac2=h2*headDim+i2; uint uc2=ac2+halfDim;
                        uint h3=(base+3u)/halfDim; uint i3=(base+3u)-h3*halfDim; uint ac3=h3*headDim+i3; uint uc3=ac3+halfDim;
                        for (uint k = sgLocal; k < aCols; k += sgSize)
                        {
                            float av = normed[k]; uint bRow = k * bCols; uint bi = k >> 5;
                            plo0 += av*((float)b[bRow+ac0]*sc[ac0*numBlocks+bi]); phi0 += av*((float)b[bRow+uc0]*sc[uc0*numBlocks+bi]);
                            plo1 += av*((float)b[bRow+ac1]*sc[ac1*numBlocks+bi]); phi1 += av*((float)b[bRow+uc1]*sc[uc1*numBlocks+bi]);
                            plo2 += av*((float)b[bRow+ac2]*sc[ac2*numBlocks+bi]); phi2 += av*((float)b[bRow+uc2]*sc[uc2*numBlocks+bi]);
                            plo3 += av*((float)b[bRow+ac3]*sc[ac3*numBlocks+bi]); phi3 += av*((float)b[bRow+uc3]*sc[uc3*numBlocks+bi]);
                        }
                        float lo0=sub_group_reduce_add(plo0), hi0=sub_group_reduce_add(phi0);
                        float lo1=sub_group_reduce_add(plo1), hi1=sub_group_reduce_add(phi1);
                        float lo2=sub_group_reduce_add(plo2), hi2=sub_group_reduce_add(phi2);
                        float lo3=sub_group_reduce_add(plo3), hi3=sub_group_reduce_add(phi3);
                        if (sgLocal == 0u)
                        {
                            if (hasBias != 0u) { lo0+=bias[ac0]; hi0+=bias[uc0]; lo1+=bias[ac1]; hi1+=bias[uc1]; lo2+=bias[ac2]; hi2+=bias[uc2]; lo3+=bias[ac3]; hi3+=bias[uc3]; }
                            uint pos=(uint)posIds[0]*halfDim;
                            float c0c=cosTab[pos+i0],s0s=sinTab[pos+i0]; float c1c=cosTab[pos+i1],s1s=sinTab[pos+i1];
                            float c2c=cosTab[pos+i2],s2s=sinTab[pos+i2]; float c3c=cosTab[pos+i3],s3s=sinTab[pos+i3];
                            c[ac0]=lo0*c0c-hi0*s0s; c[uc0]=lo0*s0s+hi0*c0c; c[ac1]=lo1*c1c-hi1*s1s; c[uc1]=lo1*s1s+hi1*c1c;
                            c[ac2]=lo2*c2c-hi2*s2s; c[uc2]=lo2*s2s+hi2*c2c; c[ac3]=lo3*c3c-hi3*s3s; c[uc3]=lo3*s3s+hi3*c3c;
                        }
                    }
                    else
                    {
                        for (uint j=0;j<avail;++j)
                        {
                            uint pCol=base+j; uint h=pCol/halfDim; uint i=pCol-h*halfDim; uint ac=h*headDim+i; uint uc=ac+halfDim;
                            float plo=0,phi=0;
                            for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bRow=k*bCols; uint bi=k>>5; plo+=av*((float)b[bRow+ac]*sc[ac*numBlocks+bi]); phi+=av*((float)b[bRow+uc]*sc[uc*numBlocks+bi]); }
                            float lo=sub_group_reduce_add(plo), hi=sub_group_reduce_add(phi);
                            if(sgLocal==0u){ if(hasBias!=0u){lo+=bias[ac];hi+=bias[uc];} uint t=(uint)posIds[0]*halfDim+i; float cc=cosTab[t],ss=sinTab[t]; c[ac]=lo*cc-hi*ss; c[uc]=lo*ss+hi*cc; }
                        }
                    }
                    return;
                }

                uint col = base; if (col >= bCols) return; uint avail = bCols - col;
                float pa0=0,pa1=0,pa2=0,pa3=0;
                if (avail >= 4u)
                {
                    for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bBase=k*bCols+col; char4 cv4=vload4(0,b+bBase); uint bi=k>>5; pa0+=av*((float)cv4.s0*sc[col*numBlocks+bi]); pa1+=av*((float)cv4.s1*sc[(col+1u)*numBlocks+bi]); pa2+=av*((float)cv4.s2*sc[(col+2u)*numBlocks+bi]); pa3+=av*((float)cv4.s3*sc[(col+3u)*numBlocks+bi]); }
                }
                else
                {
                    for (uint k=sgLocal;k<aCols;k+=sgSize){ float av=normed[k]; uint bBase=k*bCols+col; uint bi=k>>5; pa0+=av*((float)b[bBase]*sc[col*numBlocks+bi]); if(avail>1u)pa1+=av*((float)b[bBase+1u]*sc[(col+1u)*numBlocks+bi]); if(avail>2u)pa2+=av*((float)b[bBase+2u]*sc[(col+2u)*numBlocks+bi]); if(avail>3u)pa3+=av*((float)b[bBase+3u]*sc[(col+3u)*numBlocks+bi]); }
                }
                float a0=sub_group_reduce_add(pa0),a1=sub_group_reduce_add(pa1),a2=sub_group_reduce_add(pa2),a3=sub_group_reduce_add(pa3);
                if (sgLocal==0u){ if(hasBias!=0u){ c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; } else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; } }
                return;
            }
            else
            {
                if (doRope)
                {
                    uint pairCount = nHeads * halfDim; if (base >= pairCount) return; uint avail = pairCount - base;
                    for (uint j=0;j<avail&&j<4u;++j)
                    {
                        uint pCol=base+j; uint h=pCol/halfDim; uint i=pCol-h*halfDim; uint ac=h*headDim+i; uint uc=ac+halfDim;
                        float plo=0,phi=0;
                        for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bRow=k*bCols; uint bi=k>>5; plo+=av*((float)b[bRow+ac]*sc[ac*numBlocks+bi]); phi+=av*((float)b[bRow+uc]*sc[uc*numBlocks+bi]); }
                        float lo=sub_group_reduce_add(plo), hi=sub_group_reduce_add(phi);
                        if(sgLocal==0u){ if(hasBias!=0u){lo+=bias[ac];hi+=bias[uc];} uint t=(uint)posIds[0]*halfDim+i; float cc=cosTab[t],ss=sinTab[t]; c[ac]=lo*cc-hi*ss; c[uc]=lo*ss+hi*cc; }
                    }
                    return;
                }
                uint col=base; if(col>=bCols) return; uint avail=bCols-col; float pa0=0,pa1=0,pa2=0,pa3=0;
                if (avail>=4u){ for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bBase=k*bCols+col; char4 cv4=vload4(0,b+bBase); uint bi=k>>5; pa0+=av*((float)cv4.s0*sc[col*numBlocks+bi]); pa1+=av*((float)cv4.s1*sc[(col+1u)*numBlocks+bi]); pa2+=av*((float)cv4.s2*sc[(col+2u)*numBlocks+bi]); pa3+=av*((float)cv4.s3*sc[(col+3u)*numBlocks+bi]); } }
                else { for(uint k=sgLocal;k<aCols;k+=sgSize){ float av=x[k]*normScale*gamma[k]; uint bBase=k*bCols+col; uint bi=k>>5; pa0+=av*((float)b[bBase]*sc[col*numBlocks+bi]); if(avail>1u)pa1+=av*((float)b[bBase+1u]*sc[(col+1u)*numBlocks+bi]); if(avail>2u)pa2+=av*((float)b[bBase+2u]*sc[(col+2u)*numBlocks+bi]); if(avail>3u)pa3+=av*((float)b[bBase+3u]*sc[(col+3u)*numBlocks+bi]); } }
                float a0=sub_group_reduce_add(pa0),a1=sub_group_reduce_add(pa1),a2=sub_group_reduce_add(pa2),a3=sub_group_reduce_add(pa3);
                if (sgLocal==0u){ if(hasBias!=0u){ c[col]=a0+bias[col]; if(avail>1u)c[col+1u]=a1+bias[col+1u]; if(avail>2u)c[col+2u]=a2+bias[col+2u]; if(avail>3u)c[col+3u]=a3+bias[col+3u]; } else { c[col]=a0; if(avail>1u)c[col+1u]=a1; if(avail>2u)c[col+2u]=a2; if(avail>3u)c[col+3u]=a3; } }
            }
        }

        /* INT8 subgroup rms_norm_gemv_swiglu */
        __kernel void rms_norm_gemv_swiglu_subgroup_int8(
            __global const float* x,
            __global const float* gamma,
            __global const char* wGate,
            __global const float* scaleGate,
            __global const char* wUp,
            __global const float* scaleUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const uint numBlocks,
            const float eps)
        {
            uint sgCol = get_group_id(0) * 4u;
            if (sgCol >= interCols) return;
            uint avail = interCols - sgCol;
            uint sgLocal = get_sub_group_local_id();
            uint sgSize = get_sub_group_size();
            uint lid = get_local_id(0);

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            float pa0=0,pa1=0,pa2=0,pa3=0, pu0=0,pu1=0,pu2=0,pu3=0;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + sgCol;
                        char4 gv = vload4(0, wGate + bBase);
                        char4 uv = vload4(0, wUp + bBase);
                        uint bi = k >> 5;
                        float sg0 = scaleGate[sgCol * numBlocks + bi];
                        float sg1 = scaleGate[(sgCol+1u)*numBlocks + bi];
                        float sg2 = scaleGate[(sgCol+2u)*numBlocks + bi];
                        float sg3 = scaleGate[(sgCol+3u)*numBlocks + bi];
                        float su0 = scaleUp[sgCol * numBlocks + bi];
                        float su1 = scaleUp[(sgCol+1u)*numBlocks + bi];
                        float su2 = scaleUp[(sgCol+2u)*numBlocks + bi];
                        float su3 = scaleUp[(sgCol+3u)*numBlocks + bi];
                        pa0 += av * ((float)gv.s0 * sg0);
                        pa1 += av * ((float)gv.s1 * sg1);
                        pa2 += av * ((float)gv.s2 * sg2);
                        pa3 += av * ((float)gv.s3 * sg3);
                        pu0 += av * ((float)uv.s0 * su0);
                        pu1 += av * ((float)uv.s1 * su1);
                        pu2 += av * ((float)uv.s2 * su2);
                        pu3 += av * ((float)uv.s3 * su3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        uint bBase = k * interCols + sgCol;
                        uint bi = k >> 5;
                        pa0 += av * ((float)wGate[bBase] * scaleGate[sgCol * numBlocks + bi]);
                        if (avail > 1u) pa1 += av * ((float)wGate[bBase+1u] * scaleGate[(sgCol+1u)*numBlocks + bi]);
                        if (avail > 2u) pa2 += av * ((float)wGate[bBase+2u] * scaleGate[(sgCol+2u)*numBlocks + bi]);
                        if (avail > 3u) pa3 += av * ((float)wGate[bBase+3u] * scaleGate[(sgCol+3u)*numBlocks + bi]);
                        pu0 += av * ((float)wUp[bBase] * scaleUp[sgCol * numBlocks + bi]);
                        if (avail > 1u) pu1 += av * ((float)wUp[bBase+1u] * scaleUp[(sgCol+1u)*numBlocks + bi]);
                        if (avail > 2u) pu2 += av * ((float)wUp[bBase+2u] * scaleUp[(sgCol+2u)*numBlocks + bi]);
                        if (avail > 3u) pu3 += av * ((float)wUp[bBase+3u] * scaleUp[(sgCol+3u)*numBlocks + bi]);
                    }
                }
            }
            else
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + sgCol;
                        char4 gv = vload4(0, wGate + bBase);
                        char4 uv = vload4(0, wUp + bBase);
                        uint bi = k >> 5;
                        float sg0 = scaleGate[sgCol * numBlocks + bi];
                        float sg1 = scaleGate[(sgCol+1u)*numBlocks + bi];
                        float sg2 = scaleGate[(sgCol+2u)*numBlocks + bi];
                        float sg3 = scaleGate[(sgCol+3u)*numBlocks + bi];
                        float su0 = scaleUp[sgCol * numBlocks + bi];
                        float su1 = scaleUp[(sgCol+1u)*numBlocks + bi];
                        float su2 = scaleUp[(sgCol+2u)*numBlocks + bi];
                        float su3 = scaleUp[(sgCol+3u)*numBlocks + bi];
                        pa0 += av * ((float)gv.s0 * sg0);
                        pa1 += av * ((float)gv.s1 * sg1);
                        pa2 += av * ((float)gv.s2 * sg2);
                        pa3 += av * ((float)gv.s3 * sg3);
                        pu0 += av * ((float)uv.s0 * su0);
                        pu1 += av * ((float)uv.s1 * su1);
                        pu2 += av * ((float)uv.s2 * su2);
                        pu3 += av * ((float)uv.s3 * su3);
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        uint bBase = k * interCols + sgCol;
                        uint bi = k >> 5;
                        pa0 += av * ((float)wGate[bBase] * scaleGate[sgCol * numBlocks + bi]);
                        if (avail > 1u) pa1 += av * ((float)wGate[bBase+1u] * scaleGate[(sgCol+1u)*numBlocks + bi]);
                        if (avail > 2u) pa2 += av * ((float)wGate[bBase+2u] * scaleGate[(sgCol+2u)*numBlocks + bi]);
                        if (avail > 3u) pa3 += av * ((float)wGate[bBase+3u] * scaleGate[(sgCol+3u)*numBlocks + bi]);
                        pu0 += av * ((float)wUp[bBase] * scaleUp[sgCol * numBlocks + bi]);
                        if (avail > 1u) pu1 += av * ((float)wUp[bBase+1u] * scaleUp[(sgCol+1u)*numBlocks + bi]);
                        if (avail > 2u) pu2 += av * ((float)wUp[bBase+2u] * scaleUp[(sgCol+2u)*numBlocks + bi]);
                        if (avail > 3u) pu3 += av * ((float)wUp[bBase+3u] * scaleUp[(sgCol+3u)*numBlocks + bi]);
                    }
                }
            }

            float g0 = sub_group_reduce_add(pa0);
            float g1 = sub_group_reduce_add(pa1);
            float g2 = sub_group_reduce_add(pa2);
            float g3 = sub_group_reduce_add(pa3);
            float u0r = sub_group_reduce_add(pu0);
            float u1r = sub_group_reduce_add(pu1);
            float u2r = sub_group_reduce_add(pu2);
            float u3r = sub_group_reduce_add(pu3);

            if (sgLocal == 0u)
            {
                float s0g = 1.0f/(1.0f+exp(-g0)); outInter[sgCol] = g0*s0g*u0r;
                if (avail > 1u) { float s1g = 1.0f/(1.0f+exp(-g1)); outInter[sgCol+1u] = g1*s1g*u1r; }
                if (avail > 2u) { float s2g = 1.0f/(1.0f+exp(-g2)); outInter[sgCol+2u] = g2*s2g*u2r; }
                if (avail > 3u) { float s3g = 1.0f/(1.0f+exp(-g3)); outInter[sgCol+3u] = g3*s3g*u3r; }
            }
        }

        /* INT4 subgroup rms_norm_gemv. Same K-split geometry as the INT8 twin; dequant is nibble
           unpack via read_int4_scaled / read_int4x4_scaled, not a byte vload. */
        __kernel void rms_norm_gemv_subgroup_int4(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps)
        {
            uint g = get_group_id(0);
            uint groups0 = (cols0 + 3u) / 4u;
            uint groups1 = (cols1 + 3u) / 4u;

            __global const uchar* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint col;
            if (g < groups0) { b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; col = g * 4u; }
            else if (g < groups0 + groups1) { b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; col = (g - groups0) * 4u; }
            else { b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; col = (g - groups0 - groups1) * 4u; }

            uint lid = get_local_id(0);
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (col >= bCols) return;
            uint avail = bCols - col;

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        float wv0, wv1, wv2, wv3;
                        read_int4x4_scaled(b, sc, k, col, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                        pa0 += av * wv0; pa1 += av * wv1; pa2 += av * wv2; pa3 += av * wv3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        pa0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                        if (avail > 1u) pa1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                        if (avail > 2u) pa2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                        if (avail > 3u) pa3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                    }
                }
            }
            else
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        float wv0, wv1, wv2, wv3;
                        read_int4x4_scaled(b, sc, k, col, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                        pa0 += av * wv0; pa1 += av * wv1; pa2 += av * wv2; pa3 += av * wv3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        pa0 += av * read_int4_scaled(b, sc, k, col, bCols, numBlocks);
                        if (avail > 1u) pa1 += av * read_int4_scaled(b, sc, k, col + 1u, bCols, numBlocks);
                        if (avail > 2u) pa2 += av * read_int4_scaled(b, sc, k, col + 2u, bCols, numBlocks);
                        if (avail > 3u) pa3 += av * read_int4_scaled(b, sc, k, col + 3u, bCols, numBlocks);
                    }
                }
            }

            float a0r = sub_group_reduce_add(pa0);
            float a1r = sub_group_reduce_add(pa1);
            float a2r = sub_group_reduce_add(pa2);
            float a3r = sub_group_reduce_add(pa3);

            if (sgLocal == 0u)
            {
                if (hasBias != 0u)
                {
                    c[col] = a0r + bias[col];
                    if (avail > 1u) c[col + 1u] = a1r + bias[col + 1u];
                    if (avail > 2u) c[col + 2u] = a2r + bias[col + 2u];
                    if (avail > 3u) c[col + 3u] = a3r + bias[col + 3u];
                }
                else
                {
                    c[col] = a0r;
                    if (avail > 1u) c[col + 1u] = a1r;
                    if (avail > 2u) c[col + 2u] = a2r;
                    if (avail > 3u) c[col + 3u] = a3r;
                }
            }
        }

        /* Fused decode RMSNorm + Q/K/V GEMV + half-split RoPE on Q/K, INT4 subgroup.
           Q/K pair columns are not a contiguous nibble quad, so those loads stay scalar. */
        __kernel void rms_norm_gemv_subgroup_int4_rope(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* w0,
            __global const float* scale0,
            __global const float* bias0,
            __global float* out0,
            __global const uchar* w1,
            __global const float* scale1,
            __global const float* bias1,
            __global float* out1,
            __global const uchar* w2,
            __global const float* scale2,
            __global const float* bias2,
            __global float* out2,
            const uint aCols,
            const uint cols0,
            const uint cols1,
            const uint cols2,
            const uint hasBias,
            const uint numBlocks,
            const float eps,
            __global const int* posIds,
            __global const float* cosTab,
            __global const float* sinTab,
            const uint numHeadsQ,
            const uint numHeadsK,
            const uint headDim)
        {
            uint halfDim = headDim / 2u;
            uint pairCols0 = (headDim > 0u) ? (numHeadsQ * halfDim) : cols0;
            uint pairCols1 = (headDim > 0u) ? (numHeadsK * halfDim) : cols1;
            uint groups0 = (pairCols0 + 3u) / 4u;
            uint groups1 = (pairCols1 + 3u) / 4u;

            uint g = get_group_id(0);
            __global const uchar* b;
            __global const float* sc;
            __global const float* bias;
            __global float* c;
            uint bCols;
            uint base;
            uint slot;
            if (g < groups0) { b = w0; sc = scale0; bias = bias0; c = out0; bCols = cols0; base = g * 4u; slot = 0u; }
            else if (g < groups0 + groups1) { b = w1; sc = scale1; bias = bias1; c = out1; bCols = cols1; base = (g - groups0) * 4u; slot = 1u; }
            else { b = w2; sc = scale2; bias = bias2; c = out2; bCols = cols2; base = (g - groups0 - groups1) * 4u; slot = 2u; }

            uint lid = get_local_id(0);
            uint sgSize = get_sub_group_size();
            uint sgLocal = get_sub_group_local_id();
            int doRope = (headDim > 0u && slot < 2u) ? 1 : 0;
            uint nHeads = (slot == 0u) ? numHeadsQ : numHeadsK;

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);

                if (doRope)
                {
                    uint pairCount = nHeads * halfDim;
                    if (base >= pairCount) return;
                    uint avail = pairCount - base;
                    if (avail >= 4u)
                    {
                        uint h0 = base / halfDim; uint i0 = base - h0 * halfDim; uint ac0 = h0 * headDim + i0; uint uc0 = ac0 + halfDim;
                        uint h1 = (base + 1u) / halfDim; uint i1 = (base + 1u) - h1 * halfDim; uint ac1 = h1 * headDim + i1; uint uc1 = ac1 + halfDim;
                        uint h2 = (base + 2u) / halfDim; uint i2 = (base + 2u) - h2 * halfDim; uint ac2 = h2 * headDim + i2; uint uc2 = ac2 + halfDim;
                        uint h3 = (base + 3u) / halfDim; uint i3 = (base + 3u) - h3 * halfDim; uint ac3 = h3 * headDim + i3; uint uc3 = ac3 + halfDim;
                        float plo0 = 0.0f, plo1 = 0.0f, plo2 = 0.0f, plo3 = 0.0f;
                        float phi0 = 0.0f, phi1 = 0.0f, phi2 = 0.0f, phi3 = 0.0f;
                        for (uint k = sgLocal; k < aCols; k += sgSize)
                        {
                            float av = normed[k];
                            plo0 += av * read_int4_scaled(b, sc, k, ac0, bCols, numBlocks); phi0 += av * read_int4_scaled(b, sc, k, uc0, bCols, numBlocks);
                            plo1 += av * read_int4_scaled(b, sc, k, ac1, bCols, numBlocks); phi1 += av * read_int4_scaled(b, sc, k, uc1, bCols, numBlocks);
                            plo2 += av * read_int4_scaled(b, sc, k, ac2, bCols, numBlocks); phi2 += av * read_int4_scaled(b, sc, k, uc2, bCols, numBlocks);
                            plo3 += av * read_int4_scaled(b, sc, k, ac3, bCols, numBlocks); phi3 += av * read_int4_scaled(b, sc, k, uc3, bCols, numBlocks);
                        }
                        float lo0 = sub_group_reduce_add(plo0), hi0 = sub_group_reduce_add(phi0);
                        float lo1 = sub_group_reduce_add(plo1), hi1 = sub_group_reduce_add(phi1);
                        float lo2 = sub_group_reduce_add(plo2), hi2 = sub_group_reduce_add(phi2);
                        float lo3 = sub_group_reduce_add(plo3), hi3 = sub_group_reduce_add(phi3);
                        if (sgLocal == 0u)
                        {
                            if (hasBias != 0u) { lo0 += bias[ac0]; hi0 += bias[uc0]; lo1 += bias[ac1]; hi1 += bias[uc1]; lo2 += bias[ac2]; hi2 += bias[uc2]; lo3 += bias[ac3]; hi3 += bias[uc3]; }
                            uint pos = (uint)posIds[0] * halfDim;
                            float c0c = cosTab[pos + i0], s0s = sinTab[pos + i0];
                            float c1c = cosTab[pos + i1], s1s = sinTab[pos + i1];
                            float c2c = cosTab[pos + i2], s2s = sinTab[pos + i2];
                            float c3c = cosTab[pos + i3], s3s = sinTab[pos + i3];
                            c[ac0] = lo0 * c0c - hi0 * s0s; c[uc0] = lo0 * s0s + hi0 * c0c;
                            c[ac1] = lo1 * c1c - hi1 * s1s; c[uc1] = lo1 * s1s + hi1 * c1c;
                            c[ac2] = lo2 * c2c - hi2 * s2s; c[uc2] = lo2 * s2s + hi2 * c2c;
                            c[ac3] = lo3 * c3c - hi3 * s3s; c[uc3] = lo3 * s3s + hi3 * c3c;
                        }
                    }
                    else
                    {
                        for (uint j = 0u; j < avail; ++j)
                        {
                            uint pCol = base + j;
                            uint h = pCol / halfDim;
                            uint i = pCol - h * halfDim;
                            uint ac = h * headDim + i;
                            uint uc = ac + halfDim;
                            float plo = 0.0f, phi = 0.0f;
                            for (uint k = sgLocal; k < aCols; k += sgSize)
                            {
                                float av = normed[k];
                                plo += av * read_int4_scaled(b, sc, k, ac, bCols, numBlocks);
                                phi += av * read_int4_scaled(b, sc, k, uc, bCols, numBlocks);
                            }
                            float lo = sub_group_reduce_add(plo), hi = sub_group_reduce_add(phi);
                            if (sgLocal == 0u)
                            {
                                if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                                uint t = (uint)posIds[0] * halfDim + i;
                                float cc = cosTab[t], ss = sinTab[t];
                                c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                            }
                        }
                    }
                    return;
                }

                if (base >= bCols) return;
                uint colAvail = bCols - base;
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (colAvail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        float wv0, wv1, wv2, wv3;
                        read_int4x4_scaled(b, sc, k, base, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                        pa0 += av * wv0; pa1 += av * wv1; pa2 += av * wv2; pa3 += av * wv3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        pa0 += av * read_int4_scaled(b, sc, k, base, bCols, numBlocks);
                        if (colAvail > 1u) pa1 += av * read_int4_scaled(b, sc, k, base + 1u, bCols, numBlocks);
                        if (colAvail > 2u) pa2 += av * read_int4_scaled(b, sc, k, base + 2u, bCols, numBlocks);
                        if (colAvail > 3u) pa3 += av * read_int4_scaled(b, sc, k, base + 3u, bCols, numBlocks);
                    }
                }
                float a0 = sub_group_reduce_add(pa0), a1 = sub_group_reduce_add(pa1), a2 = sub_group_reduce_add(pa2), a3 = sub_group_reduce_add(pa3);
                if (sgLocal == 0u)
                {
                    if (hasBias != 0u)
                    {
                        c[base] = a0 + bias[base];
                        if (colAvail > 1u) c[base + 1u] = a1 + bias[base + 1u];
                        if (colAvail > 2u) c[base + 2u] = a2 + bias[base + 2u];
                        if (colAvail > 3u) c[base + 3u] = a3 + bias[base + 3u];
                    }
                    else
                    {
                        c[base] = a0;
                        if (colAvail > 1u) c[base + 1u] = a1;
                        if (colAvail > 2u) c[base + 2u] = a2;
                        if (colAvail > 3u) c[base + 3u] = a3;
                    }
                }
                return;
            }

            if (doRope)
            {
                uint pairCount = nHeads * halfDim;
                if (base >= pairCount) return;
                uint avail = pairCount - base;
                uint n = avail < 4u ? avail : 4u;
                for (uint j = 0u; j < n; ++j)
                {
                    uint pCol = base + j;
                    uint h = pCol / halfDim;
                    uint i = pCol - h * halfDim;
                    uint ac = h * headDim + i;
                    uint uc = ac + halfDim;
                    float plo = 0.0f, phi = 0.0f;
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        plo += av * read_int4_scaled(b, sc, k, ac, bCols, numBlocks);
                        phi += av * read_int4_scaled(b, sc, k, uc, bCols, numBlocks);
                    }
                    float lo = sub_group_reduce_add(plo), hi = sub_group_reduce_add(phi);
                    if (sgLocal == 0u)
                    {
                        if (hasBias != 0u) { lo += bias[ac]; hi += bias[uc]; }
                        uint t = (uint)posIds[0] * halfDim + i;
                        float cc = cosTab[t], ss = sinTab[t];
                        c[ac] = lo * cc - hi * ss; c[uc] = lo * ss + hi * cc;
                    }
                }
                return;
            }

            if (base >= bCols) return;
            uint avail2 = bCols - base;
            float qa0 = 0.0f, qa1 = 0.0f, qa2 = 0.0f, qa3 = 0.0f;
            if (avail2 >= 4u)
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = x[k] * normScale * gamma[k];
                    float wv0, wv1, wv2, wv3;
                    read_int4x4_scaled(b, sc, k, base, bCols, numBlocks, &wv0, &wv1, &wv2, &wv3);
                    qa0 += av * wv0; qa1 += av * wv1; qa2 += av * wv2; qa3 += av * wv3;
                }
            }
            else
            {
                for (uint k = sgLocal; k < aCols; k += sgSize)
                {
                    float av = x[k] * normScale * gamma[k];
                    qa0 += av * read_int4_scaled(b, sc, k, base, bCols, numBlocks);
                    if (avail2 > 1u) qa1 += av * read_int4_scaled(b, sc, k, base + 1u, bCols, numBlocks);
                    if (avail2 > 2u) qa2 += av * read_int4_scaled(b, sc, k, base + 2u, bCols, numBlocks);
                    if (avail2 > 3u) qa3 += av * read_int4_scaled(b, sc, k, base + 3u, bCols, numBlocks);
                }
            }
            float ra0 = sub_group_reduce_add(qa0), ra1 = sub_group_reduce_add(qa1), ra2 = sub_group_reduce_add(qa2), ra3 = sub_group_reduce_add(qa3);
            if (sgLocal == 0u)
            {
                if (hasBias != 0u)
                {
                    c[base] = ra0 + bias[base];
                    if (avail2 > 1u) c[base + 1u] = ra1 + bias[base + 1u];
                    if (avail2 > 2u) c[base + 2u] = ra2 + bias[base + 2u];
                    if (avail2 > 3u) c[base + 3u] = ra3 + bias[base + 3u];
                }
                else
                {
                    c[base] = ra0;
                    if (avail2 > 1u) c[base + 1u] = ra1;
                    if (avail2 > 2u) c[base + 2u] = ra2;
                    if (avail2 > 3u) c[base + 3u] = ra3;
                }
            }
        }

        /* INT4 subgroup rms_norm_gemv_swiglu. Gate and up are separate packed buffers. */
        __kernel void rms_norm_gemv_swiglu_subgroup_int4(
            __global const float* x,
            __global const float* gamma,
            __global const uchar* wGate,
            __global const float* scaleGate,
            __global const uchar* wUp,
            __global const float* scaleUp,
            __global float* outInter,
            const uint aCols,
            const uint interCols,
            const uint numBlocks,
            const float eps)
        {
            uint sgCol = get_group_id(0) * 4u;
            if (sgCol >= interCols) return;
            uint avail = interCols - sgCol;
            uint sgLocal = get_sub_group_local_id();
            uint sgSize = get_sub_group_size();
            uint lid = get_local_id(0);

            float partial = 0.0f;
            for (uint k = sgLocal; k < aCols; k += sgSize) { float v = x[k]; partial += v * v; }
            float ssq = sub_group_reduce_add(partial);
            float normScale = 1.0f / sqrt(ssq / (float)aCols + eps);

            __local float normed[STAGED_NORM_MAX];
            if (aCols <= STAGED_NORM_MAX)
            {
                for (uint k = lid; k < aCols; k += GEMVLANES) normed[k] = x[k] * normScale * gamma[k];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
            if (aCols <= STAGED_NORM_MAX)
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                        read_int4x4_scaled(wGate, scaleGate, k, sgCol, interCols, numBlocks, &gv0, &gv1, &gv2, &gv3);
                        read_int4x4_scaled(wUp, scaleUp, k, sgCol, interCols, numBlocks, &uv0, &uv1, &uv2, &uv3);
                        pa0 += av * gv0; pa1 += av * gv1; pa2 += av * gv2; pa3 += av * gv3;
                        pu0 += av * uv0; pu1 += av * uv1; pu2 += av * uv2; pu3 += av * uv3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = normed[k];
                        pa0 += av * read_int4_scaled(wGate, scaleGate, k, sgCol, interCols, numBlocks);
                        pu0 += av * read_int4_scaled(wUp, scaleUp, k, sgCol, interCols, numBlocks);
                        if (avail > 1u)
                        {
                            pa1 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 1u, interCols, numBlocks);
                            pu1 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 1u, interCols, numBlocks);
                        }
                        if (avail > 2u)
                        {
                            pa2 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 2u, interCols, numBlocks);
                            pu2 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 2u, interCols, numBlocks);
                        }
                        if (avail > 3u)
                        {
                            pa3 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 3u, interCols, numBlocks);
                            pu3 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 3u, interCols, numBlocks);
                        }
                    }
                }
            }
            else
            {
                if (avail >= 4u)
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                        read_int4x4_scaled(wGate, scaleGate, k, sgCol, interCols, numBlocks, &gv0, &gv1, &gv2, &gv3);
                        read_int4x4_scaled(wUp, scaleUp, k, sgCol, interCols, numBlocks, &uv0, &uv1, &uv2, &uv3);
                        pa0 += av * gv0; pa1 += av * gv1; pa2 += av * gv2; pa3 += av * gv3;
                        pu0 += av * uv0; pu1 += av * uv1; pu2 += av * uv2; pu3 += av * uv3;
                    }
                }
                else
                {
                    for (uint k = sgLocal; k < aCols; k += sgSize)
                    {
                        float av = x[k] * normScale * gamma[k];
                        pa0 += av * read_int4_scaled(wGate, scaleGate, k, sgCol, interCols, numBlocks);
                        pu0 += av * read_int4_scaled(wUp, scaleUp, k, sgCol, interCols, numBlocks);
                        if (avail > 1u)
                        {
                            pa1 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 1u, interCols, numBlocks);
                            pu1 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 1u, interCols, numBlocks);
                        }
                        if (avail > 2u)
                        {
                            pa2 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 2u, interCols, numBlocks);
                            pu2 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 2u, interCols, numBlocks);
                        }
                        if (avail > 3u)
                        {
                            pa3 += av * read_int4_scaled(wGate, scaleGate, k, sgCol + 3u, interCols, numBlocks);
                            pu3 += av * read_int4_scaled(wUp, scaleUp, k, sgCol + 3u, interCols, numBlocks);
                        }
                    }
                }
            }

            float g0 = sub_group_reduce_add(pa0);
            float g1 = sub_group_reduce_add(pa1);
            float g2 = sub_group_reduce_add(pa2);
            float g3 = sub_group_reduce_add(pa3);
            float u0r = sub_group_reduce_add(pu0);
            float u1r = sub_group_reduce_add(pu1);
            float u2r = sub_group_reduce_add(pu2);
            float u3r = sub_group_reduce_add(pu3);

            if (sgLocal == 0u)
            {
                float s0g = 1.0f / (1.0f + exp(-g0)); outInter[sgCol] = g0 * s0g * u0r;
                if (avail > 1u) { float s1g = 1.0f / (1.0f + exp(-g1)); outInter[sgCol + 1u] = g1 * s1g * u1r; }
                if (avail > 2u) { float s2g = 1.0f / (1.0f + exp(-g2)); outInter[sgCol + 2u] = g2 * s2g * u2r; }
                if (avail > 3u) { float s3g = 1.0f / (1.0f + exp(-g3)); outInter[sgCol + 3u] = g3 * s3g * u3r; }
            }
        }

        #endif


        __kernel void embed_sum_bf16(__global const int* tokenIds, __global const ushort* emb,
            __global float* pooled, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * embedDim;
            if (idx >= total) return;
            uint b = idx / embedDim; uint d = idx % embedDim;
            float sum = 0.0f;
            for (uint t = 0; t < seqLen; ++t) { int tok = tokenIds[b * seqLen + t]; sum += BF16_TO_F32(emb[tok * embedDim + d]); }
            pooled[idx] = sum / (float)seqLen;
        }
        __kernel void embed_sum_f16(__global const int* tokenIds, __global const half* emb,
            __global float* pooled, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * embedDim;
            if (idx >= total) return;
            uint b = idx / embedDim; uint d = idx % embedDim;
            float sum = 0.0f;
            for (uint t = 0; t < seqLen; ++t) { int tok = tokenIds[b * seqLen + t]; sum += vload_half(tok * embedDim + d, (__global const half*)emb); }
            pooled[idx] = sum / (float)seqLen;
        }
        __kernel void embed_gather_tokens_bf16(__global const int* tokenIds, __global const ushort* emb,
            __global float* output, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * seqLen * embedDim;
            if (idx >= total) return;
            uint tokenIndex = idx / embedDim;
            uint d = idx % embedDim;
            int tok = tokenIds[tokenIndex];
            output[idx] = BF16_TO_F32(emb[tok * embedDim + d]);
        }
        __kernel void embed_gather_tokens_f16(__global const int* tokenIds, __global const half* emb,
            __global float* output, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * seqLen * embedDim;
            if (idx >= total) return;
            uint tokenIndex = idx / embedDim;
            uint d = idx % embedDim;
            int tok = tokenIds[tokenIndex];
            output[idx] = vload_half(tok * embedDim + d, (__global const half*)emb);
        }
        __kernel void embed_gather_input_bf16(__global const int* tokenIds, __global const ushort* emb,
            __global float* output, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * embedDim * seqLen;
            if (idx >= total) return;
            uint b = idx / (embedDim * seqLen);
            uint rem = idx % (embedDim * seqLen);
            uint d = rem / seqLen;
            uint t = rem % seqLen;
            int tok = tokenIds[b * seqLen + t];
            output[idx] = BF16_TO_F32(emb[tok * embedDim + d]);
        }
        __kernel void embed_gather_input_f16(__global const int* tokenIds, __global const half* emb,
            __global float* output, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint idx = get_global_id(0);
            uint total = batch * embedDim * seqLen;
            if (idx >= total) return;
            uint b = idx / (embedDim * seqLen);
            uint rem = idx % (embedDim * seqLen);
            uint d = rem / seqLen;
            uint t = rem % seqLen;
            int tok = tokenIds[b * seqLen + t];
            output[idx] = vload_half(tok * embedDim + d, (__global const half*)emb);
        }
        __kernel void emb_scatter_add(__global const int* tokenIds, __global const float* dPooled,
            __global float* dEmb, const uint vocabSize, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint tok = get_global_id(0); uint d = get_global_id(1);
            if (tok >= vocabSize || d >= embedDim) return;
            float sum = 0.0f;
            for (uint b = 0; b < batch; ++b) {
                float g = dPooled[b * embedDim + d] / (float)seqLen;
                for (uint t = 0; t < seqLen; ++t) { if (tokenIds[b * seqLen + t] == (int)tok) sum += g; }
            }
            dEmb[tok * embedDim + d] = sum;
        }
        __kernel void emb_scatter_add_bf16(__global const int* tokenIds, __global const float* dPooled,
            __global float* dEmb, const uint vocabSize, const uint batch, const uint seqLen, const uint embedDim)
        { /* grad accum in f32; same as f32 */
            uint tok = get_global_id(0); uint d = get_global_id(1);
            if (tok >= vocabSize || d >= embedDim) return;
            float sum = 0.0f;
            for (uint b = 0; b < batch; ++b) {
                float g = dPooled[b * embedDim + d] / (float)seqLen;
                for (uint t = 0; t < seqLen; ++t) { if (tokenIds[b * seqLen + t] == (int)tok) sum += g; }
            }
            dEmb[tok * embedDim + d] = sum;
        }
        __kernel void emb_scatter_add_f16(__global const int* tokenIds, __global const float* dPooled,
            __global float* dEmb, const uint vocabSize, const uint batch, const uint seqLen, const uint embedDim)
        {
            uint tok = get_global_id(0); uint d = get_global_id(1);
            if (tok >= vocabSize || d >= embedDim) return;
            float sum = 0.0f;
            for (uint b = 0; b < batch; ++b) {
                float g = dPooled[b * embedDim + d] / (float)seqLen;
                for (uint t = 0; t < seqLen; ++t) { if (tokenIds[b * seqLen + t] == (int)tok) sum += g; }
            }
            dEmb[tok * embedDim + d] = sum;
        }
        __kernel void emb_zero(__global float* dEmb, const uint n) { uint i=get_global_id(0); if(i<n) dEmb[i]=0.0f; }
        __kernel void row_sum(__global const float* x, __global float* y, const uint rows, const uint cols)
        { uint r=get_global_id(0); if(r>=rows) return; float s=0.0f; for(uint c=0;c<cols;++c) s+=x[r*cols+c]; y[r]=s; }
        __kernel void row_sum_bf16(__global const ushort* x, __global float* y, const uint rows, const uint cols)
        { uint r=get_global_id(0); if(r>=rows) return; float s=0.0f; for(uint c=0;c<cols;++c) s+=BF16_TO_F32(x[r*cols+c]); y[r]=s; }
        __kernel void row_sum_f16(__global const half* x, __global float* y, const uint rows, const uint cols)
        { uint r=get_global_id(0); if(r>=rows) return; float s=0.0f; for(uint c=0;c<cols;++c) s+=vload_half(r*cols+c, (__global const half*)x); y[r]=s; }
        __kernel void row_sub_avg(__global float* x, __global const float* rowSums, const uint rows, const uint cols)
        { uint r=get_global_id(0); uint c=get_global_id(1); if(r>=rows||c>=cols) return; x[r*cols+c] = (x[r*cols+c]-rowSums[r])/(float)rows; }
        __kernel void row_sub_avg_bf16(__global ushort* x, __global const float* rowSums, const uint rows, const uint cols)
        { uint r=get_global_id(0); uint c=get_global_id(1); if(r>=rows||c>=cols) return; float v=BF16_TO_F32(x[r*cols+c]); x[r*cols+c]=F32_TO_BF16((v-rowSums[r])/(float)rows); }
        __kernel void row_sub_avg_f16(__global half* x, __global const float* rowSums, const uint rows, const uint cols)
        { uint r=get_global_id(0); uint c=get_global_id(1); if(r>=rows||c>=cols) return; float v=vload_half(r*cols+c, (__global const half*)x); vstore_half((v-rowSums[r])/(float)rows, r*cols+c, (__global half*)x); }
        __kernel void relu_backward_bf16(__global const ushort* h, __global const float* dOut, __global float* dH, const uint n)
        { uint i=get_global_id(0); if(i<n){ dH[i] = BF16_TO_F32(h[i]) > 0.0f ? dOut[i] : 0.0f; } }
        __kernel void relu_backward_f16(__global const half* h, __global const float* dOut, __global float* dH, const uint n)
        { uint i=get_global_id(0); if(i<n){ dH[i] = vload_half(i, (__global const half*)h) > 0.0f ? dOut[i] : 0.0f; } }
        __kernel void sgd_update(__global float* w, __global const float* g, const float lr, const uint n)
        { uint i=get_global_id(0); if(i<n) w[i]-=lr*g[i]; }
        __kernel void sgd_update_bf16(__global ushort* w, __global const float* g, const float lr, const uint n)
        { uint i=get_global_id(0); if(i<n){ float v=BF16_TO_F32(w[i]); w[i]=F32_TO_BF16(v-lr*g[i]); } }
        __kernel void sgd_update_f16(__global half* w, __global const float* g, const float lr, const uint n)
        { uint i=get_global_id(0); if(i<n){ float v=vload_half(i, (__global const half*)w); vstore_half(v-lr*g[i], i, (__global half*)w); } }
        __kernel void adam_update_f16(__global half* w, __global const float* g, __global float* m, __global float* vMom, const float lr, const float bc1, const float bc2, const float eps, const float weightDecay, const uint n)
        { uint i=get_global_id(0); if(i>=n) return; float wi=vload_half(i, (__global const half*)w); float grad=g[i]; float m1=0.9f*m[i]+0.1f*grad; float v1=0.999f*vMom[i]+0.001f*grad*grad; m[i]=m1; vMom[i]=v1; float newW; if(weightDecay!=0.0f) newW=wi-lr*((m1/bc1)/(sqrt(v1/bc2)+eps)+weightDecay*wi); else newW=wi-lr*(m1/bc1)/(sqrt(v1/bc2)+eps); vstore_half(newW,i,(__global half*)w); }
        __kernel void gemm_row4_tn_f16(__global const float* A, __global const half* B, __global float* C,
            const uint M, const uint N, const uint K)
        { uint row=get_global_id(0); uint col=get_global_id(1)*4; if(row>=M||col>=N) return; float s0=0,s1=0,s2=0,s3=0; uint n1=N>0?N-1:0,n2=N>1?N-2:0,n3=N>2?N-3:0; uint c1=min(col+1,n1),c2=min(col+2,n2),c3=min(col+3,n3);
          for(uint k=0;k<K;++k){ float a=A[k*M+row]; s0+=a*vload_half(k*N+col, (__global const half*)B); s1+=a*vload_half(k*N+c1, (__global const half*)B); s2+=a*vload_half(k*N+c2, (__global const half*)B); s3+=a*vload_half(k*N+c3, (__global const half*)B);} C[row*N+col]=s0; if(col+1<N)C[row*N+col+1]=s1; if(col+2<N)C[row*N+col+2]=s2; if(col+3<N)C[row*N+col+3]=s3; }
        __kernel void gemm_row4_nt_f16(__global const half* A, __global const float* B, __global float* C,
            const uint M, const uint N, const uint K)
        { uint row=get_global_id(0); uint col=get_global_id(1)*4; if(row>=M||col>=N) return; float s0=0,s1=0,s2=0,s3=0; uint n1=N>0?N-1:0,n2=N>1?N-2:0,n3=N>2?N-3:0; uint c1=min(col+1,n1),c2=min(col+2,n2),c3=min(col+3,n3);
          for(uint k=0;k<K;++k){ float a=vload_half(row*K+k, (__global const half*)A); s0+=a*B[col*K+k]; s1+=a*B[c1*K+k]; s2+=a*B[c2*K+k]; s3+=a*B[c3*K+k]; } C[row*N+col]=s0; if(col+1<N)C[row*N+col+1]=s1; if(col+2<N)C[row*N+col+2]=s2; if(col+3<N)C[row*N+col+3]=s3; }
        """;
}



