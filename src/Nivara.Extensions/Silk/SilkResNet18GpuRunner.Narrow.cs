namespace Nivara.Silk;

public sealed partial class SilkResNet18GpuRunner
{
    /// <summary>Initializes a new instance for narrow-precision (bf16/fp16) weights.</summary>
    public SilkResNet18GpuRunner(
        SilkRuntime runtime,
        Dictionary<string, (ushort[] Data, int[] Shape)> tensors,
        int numClasses = 1000,
        bool isBf16 = false,
        bool isFp16 = false)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(tensors);
        this.runtime = runtime;
        this.numClasses = numClasses;
        this.narrowBf16 = isBf16;
        this.narrowF16 = isFp16;

        Func<ushort, float> widen = isBf16
            ? (u => (float)BitConverter.UInt16BitsToBFloat16(u))
            : (u => (float)BitConverter.Int16BitsToHalf((short)u));

        stemConvW = Uw(tensors["resnet.embedder.embedder.convolution.weight"].Data);
        var (sm, sv, sg, sb) = UBnNarrow(tensors, "resnet.embedder.embedder", widen);
        stemBnMean = sm; stemBnVar = sv; stemBnGamma = sg; stemBnBeta = sb;

        int[][] stageChannels = { new[] { 64, 64 }, new[] { 64, 128 }, new[] { 128, 256 }, new[] { 256, 512 } };
        int[] strides = { 1, 2, 2, 2 };
        blocks = new BlockWeights[8];
        int bi = 0;
        for (int s = 0; s < 4; s++)
        {
            int inC = stageChannels[s][0];
            int outC = stageChannels[s][1];
            int stride0 = strides[s];
            for (int l = 0; l < 2; l++)
            {
                int stride = (l == 0) ? stride0 : 1;
                int inChannels = (l == 0) ? inC : outC;
                var bw = new BlockWeights { InC = inChannels, OutC = outC, Stride = stride };
                bw.HasDownsample = (inChannels != outC || stride != 1);
                string prefix = $"resnet.encoder.stages.{s}.layers.{l}";
                bw.Conv1W = Uw(tensors[$"{prefix}.layer.0.convolution.weight"].Data);
                var b1 = UBnNarrow(tensors, $"{prefix}.layer.0", widen);
                bw.Bn1Mean = b1.mean; bw.Bn1Var = b1.var; bw.Bn1Gamma = b1.gamma; bw.Bn1Beta = b1.beta;
                bw.Conv2W = Uw(tensors[$"{prefix}.layer.1.convolution.weight"].Data);
                var b2 = UBnNarrow(tensors, $"{prefix}.layer.1", widen);
                bw.Bn2Mean = b2.mean; bw.Bn2Var = b2.var; bw.Bn2Gamma = b2.gamma; bw.Bn2Beta = b2.beta;
                if (bw.HasDownsample)
                {
                    bw.DsConvW = Uw(tensors[$"{prefix}.shortcut.convolution.weight"].Data);
                    var ds = UBnNarrow(tensors, $"{prefix}.shortcut", widen);
                    bw.DsBnMean = ds.mean; bw.DsBnVar = ds.var; bw.DsBnGamma = ds.gamma; bw.DsBnBeta = ds.beta;
                }
                blocks[bi++] = bw;
            }
        }

        var cw = tensors["classifier.1.weight"];
        int oc = cw.Shape[0], ic = cw.Shape[1];
        var wT = new ushort[ic * oc];
        for (int i = 0; i < oc; i++)
            for (int j = 0; j < ic; j++)
                wT[j * oc + i] = cw.Data[i * ic + j];
        fcW = Uw(wT);
        if (tensors.TryGetValue("classifier.1.bias", out var cb))
        {
            var bf = new float[cb.Data.Length];
            for (int i = 0; i < bf.Length; i++) bf[i] = widen(cb.Data[i]);
            fcB = U(bf);
        }
        else
            fcB = runtime.Allocate(oc);
    }

    nint Uw(ushort[] data)
    {
        nint buf = runtime.AllocateBytes((ulong)data.Length * sizeof(ushort));
        runtime.Upload(buf, data.AsSpan());
        return buf;
    }

    (nint mean, nint var, nint gamma, nint beta) UBnNarrow(
        Dictionary<string, (ushort[] Data, int[] Shape)> tensors, string prefix, Func<ushort, float> widen)
    {
        ushort[]? meanU = tensors.TryGetValue(prefix + ".normalization.running_mean", out var a) ? a.Data : null;
        ushort[]? varU = tensors.TryGetValue(prefix + ".normalization.running_var", out var b) ? b.Data : null;
        ushort[]? gammaU = tensors.TryGetValue(prefix + ".normalization.weight", out var c) ? c.Data : null;
        ushort[]? betaU = tensors.TryGetValue(prefix + ".normalization.bias", out var d) ? d.Data : null;
        int ch = (meanU?.Length ?? gammaU?.Length ?? 1);
        float[] mean = new float[ch];
        float[] varr = new float[ch];
        float[] gamma = new float[ch];
        float[] beta = new float[ch];
        if (meanU == null) { for (int i = 0; i < ch; i++) mean[i] = 0f; }
        else { for (int i = 0; i < ch; i++) mean[i] = widen(meanU[i]); }
        if (varU == null) { for (int i = 0; i < ch; i++) varr[i] = 1f; }
        else { for (int i = 0; i < ch; i++) varr[i] = widen(varU[i]); }
        if (gammaU == null) { for (int i = 0; i < ch; i++) gamma[i] = 1f; }
        else { for (int i = 0; i < ch; i++) gamma[i] = widen(gammaU[i]); }
        if (betaU == null) { for (int i = 0; i < ch; i++) beta[i] = 0f; }
        else { for (int i = 0; i < ch; i++) beta[i] = widen(betaU[i]); }
        return (U(mean), U(varr), U(gamma), U(beta));
    }
}
