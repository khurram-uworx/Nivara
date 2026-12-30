using Nivara.AutoDiff.Nn;

namespace Nivara.Silk;

public sealed partial class SilkQwenGpuRunner
{
    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenGpuRunner"/> class from F16 weights.
    /// </summary>
    public SilkQwenGpuRunner(
        SilkRuntime runtime,
        QwenSilkConfig config,
        Dictionary<string, (Half[] Data, int[] Shape)> tensors,
        SilkWeightQuantization quantization = SilkWeightQuantization.None)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);

        this.runtime = runtime;
        this.config = config;
        int8Weights = quantization == SilkWeightQuantization.Int8Block32;
        int4Weights = quantization == SilkWeightQuantization.Int4Block32;
        ggufRawWeights = quantization == SilkWeightQuantization.Q4K;
        if (quantization != SilkWeightQuantization.None && !int8Weights && !int4Weights && !ggufRawWeights)
            throw new NotSupportedException($"Quantization '{quantization}' is not supported by SilkQwenGpuRunner yet.");
        ggufRawBuffers = null;
        if (ggufRawWeights)
            throw new NotSupportedException("GGUF raw quantized runner construction is supported only through the GGUF tensor constructor (raw GGUF path; see #1815/#1816).");
        hiddenDim = config.HiddenSize;
        intermediateDim = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        numKvHeads = config.NumKeyValueHeads;
        headDim = hiddenDim / numHeads;
        qDim = numHeads * headDim;
        kvDim = numKvHeads * headDim;
        eps = config.RmsNormEps;
        scale = 1f / MathF.Sqrt(headDim);
        maxPos = config.MaxPositionEmbeddings;
        ropeTheta = config.RopeTheta;
        seqCap = maxPos;
        vocabSize = config.VocabSize;
        bf16Weights = false;
        f16Weights = !int8Weights && !int4Weights;
        runtime.EnsureAttentionLocalMemory(headDim);

        static float[] Widen(Half[] src)
        {
            var dst = new float[src.Length];
            for (int i = 0; i < src.Length; i++)
                dst[i] = (float)src[i];
            return dst;
        }

        try
        {
            int h = hiddenDim;
            var tok = WeightLayout.Req(tensors, "model.embed_tokens.weight", "Silk");
            var tokF32 = Widen(tok.Data);
            tokEmb = runtime.Allocate(tokF32.Length);
            runtime.Upload(tokEmb, tokF32);

            int vocab = config.VocabSize;
            var tokTF32 = new float[vocab * h];
            for (int r = 0; r < vocab; r++)
                for (int c = 0; c < h; c++)
                    tokTF32[c * vocab + r] = tokF32[r * h + c];
            tokEmbTransposed = runtime.Allocate(tokTF32.Length);
            runtime.Upload(tokEmbTransposed, tokTF32);

            if (int8Weights)
            {
                var tokTFf = new float[vocab * h];
                for (int r = 0; r < vocab; r++)
                    for (int c = 0; c < h; c++)
                        tokTFf[c * vocab + r] = (float)tok.Data[r * h + c];
                var (qw, sc) = SilkInt8Quantizer.Quantize(tokTFf.AsSpan(), h, vocab);
                tokEmbInt8 = runtime.AllocateBytes((ulong)qw.Length);
                runtime.Upload(tokEmbInt8, qw.AsSpan());
                tokEmbInt8Scale = runtime.Allocate(sc.Length);
                runtime.Upload(tokEmbInt8Scale, sc.AsSpan());
                tokEmbInt8NumBlocks = (h + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            }
            if (int4Weights)
            {
                var (packed, scale, dequant) = SilkInt4Quantizer.Upload(runtime, tokTF32, h);
                tokEmbInt4 = packed;
                tokEmbInt4Scale = scale;
                runtime.Release(tokEmbTransposed);
                tokEmbTransposed = dequant;
                tokEmbInt4NumBlocks = (h + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            }

            var fn = WeightLayout.Req(tensors, "model.norm.weight", "Silk");
            finalNormW = runtime.Allocate(fn.Data.Length);
            runtime.Upload(finalNormW, Widen(fn.Data));

            layers = new LayerWeights[config.NumHiddenLayers];
            for (int i = 0; i < layers.Length; i++)
                layers[i] = new LayerWeights(this, tensors, i);

            kCache = new nint[config.NumHiddenLayers];
            vCache = new nint[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                kCache[i] = runtime.Allocate(maxPos * kvDim);
                vCache[i] = runtime.Allocate(maxPos * kvDim);
            }

            rotary = new RotaryEmbedding<float>(headDim, maxPos, ropeTheta);

            argmaxGroups = (vocabSize + 255) / 256;
            partialArgmaxIdx = runtime.Allocate(argmaxGroups);
            partialArgmaxVal = runtime.Allocate(argmaxGroups);
        }
        catch
        {
            Dispose();
            throw;
        }
    }
}
