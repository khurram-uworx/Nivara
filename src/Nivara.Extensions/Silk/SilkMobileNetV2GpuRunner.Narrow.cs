namespace Nivara.Silk;

public sealed partial class SilkMobileNetV2GpuRunner
{
    /// <summary>Initializes a new instance for narrow-precision (bf16/fp16) weights.</summary>
    public SilkMobileNetV2GpuRunner(
        SilkRuntime runtime,
        Dictionary<string, (ushort[] Data, int[] Shape)> tensors,
        int numClasses = 1001,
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

        stemFirstW = Uw(tensors["mobilenet_v2.conv_stem.first_conv.convolution.weight"].Data);
        (stemFirstMean, stemFirstVar, stemFirstGamma, stemFirstBeta) = UBnNarrow(tensors, "mobilenet_v2.conv_stem.first_conv", widen);
        stemDwW = Uw(tensors["mobilenet_v2.conv_stem.conv_3x3.convolution.weight"].Data);
        (stemDwMean, stemDwVar, stemDwGamma, stemDwBeta) = UBnNarrow(tensors, "mobilenet_v2.conv_stem.conv_3x3", widen);
        stemPwW = Uw(tensors["mobilenet_v2.conv_stem.reduce_1x1.convolution.weight"].Data);
        (stemPwMean, stemPwVar, stemPwGamma, stemPwBeta) = UBnNarrow(tensors, "mobilenet_v2.conv_stem.reduce_1x1", widen);

        int[] expands = { 96, 144, 144, 192, 192, 192, 384, 384, 384, 384, 576, 576, 576, 960, 960, 960 };
        int[] outs = { 24, 24, 32, 32, 32, 64, 64, 64, 64, 96, 96, 96, 160, 160, 160, 320 };
        blocks = new BlockWeights[16];
        int inCh = 16;
        for (int i = 0; i < 16; i++)
        {
            var bw = new BlockWeights();
            int expand = expands[i];
            bw.HasExpansion = inCh != expand;
            string prefix = $"mobilenet_v2.layer.{i}";
            if (bw.HasExpansion)
            {
                bw.ExpandW = Uw(tensors[$"{prefix}.expand_1x1.convolution.weight"].Data);
                (bw.ExpandMean, bw.ExpandVar, bw.ExpandGamma, bw.ExpandBeta) = UBnNarrow(tensors, $"{prefix}.expand_1x1", widen);
            }
            bw.DwW = Uw(tensors[$"{prefix}.conv_3x3.convolution.weight"].Data);
            (bw.DwMean, bw.DwVar, bw.DwGamma, bw.DwBeta) = UBnNarrow(tensors, $"{prefix}.conv_3x3", widen);
            bw.ProjW = Uw(tensors[$"{prefix}.reduce_1x1.convolution.weight"].Data);
            (bw.ProjMean, bw.ProjVar, bw.ProjGamma, bw.ProjBeta) = UBnNarrow(tensors, $"{prefix}.reduce_1x1", widen);
            blocks[i] = bw;
            inCh = outs[i];
        }

        headConvW = Uw(tensors["mobilenet_v2.conv_1x1.convolution.weight"].Data);
        (headBnMean, headBnVar, headBnGamma, headBnBeta) = UBnNarrow(tensors, "mobilenet_v2.conv_1x1", widen);

        var cw = tensors["classifier.weight"];
        int oc = cw.Shape[0], ic = cw.Shape[1];
        var wT = new ushort[ic * oc];
        for (int i = 0; i < oc; i++)
            for (int j = 0; j < ic; j++)
                wT[j * oc + i] = cw.Data[i * ic + j];
        classifierW = Uw(wT);
        if (tensors.TryGetValue("classifier.bias", out var cb))
        {
            var bf = new float[cb.Data.Length];
            for (int i = 0; i < bf.Length; i++) bf[i] = widen(cb.Data[i]);
            classifierB = U(bf);
        }
        else
            classifierB = runtime.Allocate(oc);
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
