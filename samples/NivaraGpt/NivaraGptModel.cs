using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using System.Numerics;

namespace NivaraGpt;

public sealed class NivaraGptModel<T> : Module<T> where T : struct, IFloatingPointIeee754<T>
{
    readonly int vocabSize;
    readonly int nEmbd;
    readonly int nLayer;
    readonly int blockSize;
    readonly int nHead;
    readonly bool weightTying;

    readonly Embedding<T> tokenEmb;
    readonly Embedding<T> posEmb;
    readonly Dropout<T>? embDropout;
    readonly TransformerBlock<T>[] blocks;
    readonly Dropout<T>? finalDropout;
    readonly Linear<T>? lmHead;

    public NivaraGptModel(
        int vocabSize, int nEmbd, int nLayer, int blockSize, int nHead,
        double dropout = 0.1, bool weightTying = true, double initStd = 0.02,
        NormType normType = NormType.RMSNorm)
    {
        if (nEmbd % nHead != 0)
            throw new ArgumentException($"nEmbd ({nEmbd}) must be divisible by nHead ({nHead}).");

        this.vocabSize = vocabSize;
        this.nEmbd = nEmbd;
        this.nLayer = nLayer;
        this.blockSize = blockSize;
        this.nHead = nHead;
        this.weightTying = weightTying;

        tokenEmb = new Embedding<T>(vocabSize, nEmbd);
        posEmb = new Embedding<T>(blockSize, nEmbd);
        embDropout = dropout > 0.0 ? new Dropout<T>(dropout) : null;

        blocks = new TransformerBlock<T>[nLayer];
        for (int i = 0; i < nLayer; i++)
            blocks[i] = new TransformerBlock<T>(nEmbd, nHead, dropout, blockSize, initStd, normType);

        finalDropout = dropout > 0.0 ? new Dropout<T>(dropout) : null;

        if (!weightTying)
            lmHead = new Linear<T>(nEmbd, vocabSize, bias: false,
                weightInitializer: new Nivara.AutoDiff.Nn.Initializers.NormalInitializer<T>(
                    T.Zero, T.CreateChecked(initStd)));

        if (embDropout != null) RegisterModules(embDropout);
        RegisterModules(tokenEmb, posEmb);
        foreach (var block in blocks) RegisterModules(block);
        if (finalDropout != null) RegisterModules(finalDropout);
        if (lmHead != null) RegisterModules(lmHead);
    }

    public override ReverseGradTensor<T> Forward(ReverseGradTensor<T> input)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));

        int totalTokens = input.Length;
        int L = blockSize;
        int B = totalTokens / L;

        var tokEmb = tokenEmb.Forward(input);
        var posIds = CreatePositionIds(B, L);
        var posEmbTensor = posEmb.Forward(posIds);

        var x = ReverseGradOperations.Add(tokEmb, posEmbTensor);
        x = embDropout != null ? embDropout.Forward(x) : x;

        var blockOutputs = new ReverseGradTensor<T>[B];
        for (int b = 0; b < B; b++)
        {
            var seq = SliceSequence(x, b, L);
            foreach (var block in blocks)
                seq = block.Forward(seq);
            blockOutputs[b] = seq;
        }
        x = ReverseGradOperations.Concat(blockOutputs, axis: 0);

        x = ReverseGradOperations.PerRowRMSNorm(x, B * L, nEmbd);
        x = finalDropout != null ? finalDropout.Forward(x) : x;

        if (weightTying)
        {
            var wteWeight = tokenEmb.Weight!.Tensor;
            var wteT = ReverseGradOperations.Transpose(wteWeight);
            return ReverseGradOperations.MatMul(x, wteT);
        }
        else
        {
            return lmHead!.Forward(x);
        }
    }

    ReverseGradTensor<T> SliceSequence(ReverseGradTensor<T> x, int batchIdx, int L)
    {
        var indices = new int[L];
        for (int i = 0; i < L; i++)
            indices[i] = batchIdx * L + i;
        return ReverseGradOperations.Gather(x, indices, axis: 0);
    }

    static ReverseGradTensor<T> CreatePositionIds(int B, int L)
    {
        var data = new T[B * L];
        for (int b = 0; b < B; b++)
            for (int l = 0; l < L; l++)
                data[b * L + l] = T.CreateChecked(l);

        var col = NivaraColumn.Create(data);
        return new ReverseGradTensor<T>(col, requiresGrad: false);
    }

    /// <summary>
    /// Exports this model's parameters into a Silk/OpenCL NivaraGpt weight dictionary.
    /// Keys mirror CPU model structure (learned pos emb, per-layer TransformerBlock projections,
    /// optional untied lm_head). No sinusoidal-pos or LN-affine shortcuts are baked in.
    /// </summary>
    public Dictionary<string, (float[] Data, int[] Shape)> ToSilkWeights()
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);

        if (tokenEmb.Weight is null) throw new InvalidOperationException("Token embedding weight is not initialized.");
        if (posEmb.Weight is null) throw new InvalidOperationException("Position embedding weight is not initialized.");

        result["tok_emb.weight"] = (TensorToFloatArray(tokenEmb.Weight.Tensor), (int[])tokenEmb.Weight.Tensor.Shape.Clone());
        result["pos_emb.weight"] = (TensorToFloatArray(posEmb.Weight.Tensor), (int[])posEmb.Weight.Tensor.Shape.Clone());

        for (int i = 0; i < blocks.Length; i++)
        {
            var b = blocks[i];
            string p = $"layers.{i}.";
            result[p + "q_proj.weight"] = Param(b.QProj);
            result[p + "k_proj.weight"] = Param(b.KProj);
            result[p + "v_proj.weight"] = Param(b.VProj);
            result[p + "o_proj.weight"] = Param(b.OProj);
            result[p + "mlp_fc1.weight"] = Param(b.MlpFc1);
            result[p + "mlp_fc2.weight"] = Param(b.MlpFc2);
        }

        if (!weightTying)
        {
            if (lmHead?.Weight is null) throw new InvalidOperationException("lm_head weight is not initialized.");
            result["lm_head.weight"] = Param(lmHead);
        }

        // config metadata (small arrays) for loader validation
        result["__config__.shape"] = (new float[] { vocabSize, nEmbd, nLayer, blockSize, nHead, weightTying ? 1f : 0f }, new[] { 6 });
        return result;
    }

    /// <summary>
    /// Loads parameters from a NivaraGpt Silk/OpenCL checkpoint dictionary (same keys/shapes as
    /// <see cref="ToSilkWeights"/>).
    /// </summary>
    public void LoadFromSilkWeights(Dictionary<string, (float[] Data, int[] Shape)> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);

        void SetParam(Parameter<T>? param, string key)
        {
            if (param is null) return;
            if (!weights.TryGetValue(key, out var entry))
                throw new KeyNotFoundException($"Missing Silk weight '{key}'.");
            var (data, shape) = entry;
            var arr = new T[data.Length];
            for (int i = 0; i < data.Length; i++) arr[i] = T.CreateChecked(data[i]);
            var col = NivaraColumn.Create(arr);
            var t = new ReverseGradTensor<T>(col, param.Tensor.RequiresGrad);
            t.Reshape(shape);
            param.Tensor = t;
        }

        SetParam(tokenEmb.Weight, "tok_emb.weight");
        SetParam(posEmb.Weight, "pos_emb.weight");

        for (int i = 0; i < blocks.Length; i++)
        {
            var b = blocks[i];
            string p = $"layers.{i}.";
            SetParam(b.QProj.Weight, p + "q_proj.weight");
            SetParam(b.KProj.Weight, p + "k_proj.weight");
            SetParam(b.VProj.Weight, p + "v_proj.weight");
            SetParam(b.OProj.Weight, p + "o_proj.weight");
            SetParam(b.MlpFc1.Weight, p + "mlp_fc1.weight");
            SetParam(b.MlpFc2.Weight, p + "mlp_fc2.weight");
        }

        if (!weightTying)
            SetParam(lmHead?.Weight, "lm_head.weight");
    }

    static (float[] Data, int[] Shape) Param(Linear<T> linear)
    {
        if (linear.Weight is null) throw new InvalidOperationException("Linear weight is not initialized.");
        return (TensorToFloatArray(linear.Weight.Tensor), (int[])linear.Weight.Tensor.Shape.Clone());
    }

    static float[] TensorToFloatArray(ReverseGradTensor<T> tensor)
    {
        tensor.Data.TryGetSpan(out var span);
        var result = new float[tensor.Length];
        int n = Math.Min(span.Length, result.Length);
        for (int i = 0; i < n; i++)
            result[i] = float.CreateChecked(span[i]);
        return result;
    }

}
