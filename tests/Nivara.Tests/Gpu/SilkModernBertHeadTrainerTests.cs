using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity/smoke gate for <see cref="SilkModernBertHeadTrainer"/> (F32, issues #1581/#1583).
/// Forward logits are compared against the CPU AutoDiff <see cref="ModernBertClassificationHead{TModel,TWeight}"/>
/// on identical weights/inputs. Backward/Adam step is compared against a CPU GeluExact training-step
/// reference with stated tolerance; see docs/SILK-PARITY.md.
/// </summary>
[Category("Gpu")]
public sealed class SilkModernBertHeadTrainerTests
{
    const int HiddenDim = 16;
    const int NumClasses = 4;
    const float ForwardTolerance = 1e-4f;
    const float StepTolerance = 1e-5f;

    [Test]
    public void Forward_LogitsMatchCpuHead()
    {
        using var rt = CreateRuntime();
        using var trainer = new SilkModernBertHeadTrainer(rt, HiddenDim, NumClasses);

        var exported = trainer.ExportCheckpoint();
        var cpuHead = ModernBertClassificationHead<float, float>.LoadWeights(exported, HiddenDim, NumClasses);

        var cls = CreateCls(seed: 2);
        var silkLogits = trainer.Forward(cls);

        var clsTensor = ReverseGradTensor<float>.FromMatrix((float[])cls.Clone(), 1, HiddenDim, requiresGrad: false);
        var cpuOut = cpuHead.Forward(clsTensor);
        Assert.That(cpuOut.Data.TryGetSpan(out var cpuSpan), Is.True);

        Assert.That(silkLogits.Length, Is.EqualTo(NumClasses));
        Assert.That(cpuSpan.Length, Is.EqualTo(NumClasses));

        float worst = 0f;
        for (int i = 0; i < NumClasses; i++)
            worst = MathF.Max(worst, MathF.Abs(silkLogits[i] - cpuSpan[i]));
        Assert.That(worst, Is.LessThan(ForwardTolerance), $"worst logit diff {worst}");
    }

    [Test]
    public void BackwardAndAdamUpdate_ExportCheckpointReloads()
    {
        using var rt = CreateRuntime();
        using var trainer = new SilkModernBertHeadTrainer(rt, HiddenDim, NumClasses);

        var before = trainer.ExportCheckpoint();
        var cls = CreateCls(seed: 3);
        var logits = trainer.Forward(cls);
        var dLogits = CreateDLogits(logits, label: 1);

        trainer.Backward(dLogits);
        trainer.AdamUpdate(learningRate: 1e-3f, weightDecay: 0f);

        var exported = trainer.ExportCheckpoint();
        Assert.That(exported.ContainsKey("head.hidden.weight"), Is.True);
        Assert.That(exported.ContainsKey("head.hidden.bias"), Is.True);
        Assert.That(exported.ContainsKey("head.classifier.weight"), Is.True);
        Assert.That(exported.ContainsKey("head.classifier.bias"), Is.True);

        var reloaded = ModernBertClassificationHead<float, float>.LoadWeights(exported, HiddenDim, NumClasses);
        Assert.That(reloaded.HiddenSize, Is.EqualTo(HiddenDim));
        Assert.That(reloaded.NumClasses, Is.EqualTo(NumClasses));

        Assert.That(AnyDifference(before["head.hidden.weight"].Data, exported["head.hidden.weight"].Data, 1e-9f), Is.True,
            "Expected at least one hidden weight to change after backward+Adam step.");
    }

    [Test]
    public void TrainingStep_MatchesCpuGeluExactReference()
    {
        // Parity: CPU reference uses exact GELU derivative (GeluExact training-step semantics).
        // Tolerance accounts for OpenCL erf/kernel numeric differences vs .NET float math.
        using var rt = CreateRuntime();
        using var trainer = new SilkModernBertHeadTrainer(rt, HiddenDim, NumClasses);

        var initial = trainer.ExportCheckpoint();
        var cls = CreateCls(seed: 4);
        var logits = trainer.Forward(cls);
        var dLogits = CreateDLogits(logits, label: 2);

        trainer.Backward(dLogits);
        trainer.AdamUpdate(learningRate: 1e-3f, weightDecay: 0.01f);
        var silkExported = trainer.ExportCheckpoint();

        var cpuExported = CpuReferenceStep(initial, cls, dLogits, learningRate: 1e-3f, weightDecay: 0.01f, adamStep: 1);

        float worst = 0f;
        string worstName = "";
        foreach (var name in new[] { "head.hidden.weight", "head.hidden.bias", "head.classifier.weight", "head.classifier.bias" })
        {
            Assert.That(cpuExported.ContainsKey(name), Is.True, $"CPU reference missing {name}");
            Assert.That(silkExported.ContainsKey(name), Is.True, $"Silk export missing {name}");
            var c = cpuExported[name].Data;
            var s = silkExported[name].Data;
            Assert.That(s.Length, Is.EqualTo(c.Length), $"Length mismatch for {name}");
            for (int i = 0; i < c.Length; i++)
            {
                float d = MathF.Abs(c[i] - s[i]);
                if (d > worst) { worst = d; worstName = name; }
            }
        }

        Assert.That(worst, Is.LessThan(StepTolerance), $"worst param diff {worst} at {worstName}");
    }

    static SilkRuntime CreateRuntime()
    {
        try { return new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"No OpenCL GPU available; skipping Silk ModernBERT head verification. ({ex.Message})"); throw; }
    }

    static float[] CreateCls(int seed)
    {
        var rng = new Random(seed);
        var data = new float[HiddenDim];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        return data;
    }

    static float[] CreateDLogits(float[] logits, int label)
    {
        // Softmax-crossentropy gradient: softmax(logits) - onehot(label)
        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) max = MathF.Max(max, logits[i]);
        var e = new float[logits.Length];
        float sum = 0f;
        for (int i = 0; i < logits.Length; i++) { e[i] = MathF.Exp(logits[i] - max); sum += e[i]; }
        var d = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++) d[i] = e[i] / sum - (i == label ? 1f : 0f);
        return d;
    }

    static bool AnyDifference(float[] a, float[] b, float eps)
    {
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++) if (MathF.Abs(a[i] - b[i]) > eps) return true;
        return a.Length != b.Length;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> CpuReferenceStep(
        Dictionary<string, (float[] Data, int[] Shape)> initial,
        float[] cls,
        float[] dLogits,
        float learningRate,
        float weightDecay,
        int adamStep)
    {
        // Mirror SilkModernBertHeadTrainer forward/backward/AdamUpdate with exact GELU derivative.
        // Device weight layout is [K,N]=[in,out]. Exported checkpoints are [N,K]=[out,in].
        var hiddenW = OutInToInOut(initial["head.hidden.weight"].Data, HiddenDim, HiddenDim);
        var hiddenB = (float[])initial["head.hidden.bias"].Data.Clone();
        var classW = OutInToInOut(initial["head.classifier.weight"].Data, NumClasses, HiddenDim);
        var classB = (float[])initial["head.classifier.bias"].Data.Clone();

        // Forward in device layout: out[n] = sum_k in[k]*W[k,n] + b[n]
        var hiddenPre = new float[HiddenDim];
        for (int n = 0; n < HiddenDim; n++)
        {
            float s = hiddenB[n];
            for (int k = 0; k < HiddenDim; k++) s += cls[k] * hiddenW[k * HiddenDim + n];
            hiddenPre[n] = s;
        }
        var hiddenAct = new float[HiddenDim];
        for (int n = 0; n < HiddenDim; n++) hiddenAct[n] = Gelu(hiddenPre[n]);

        // Backward with exact GELU derivative (matches GradKernels.GeluExactGradient / Silk gelu_backward intent).
        var dHiddenAct = new float[HiddenDim];
        for (int k = 0; k < HiddenDim; k++)
        {
            float s = 0f;
            for (int n = 0; n < NumClasses; n++) s += classW[k * NumClasses + n] * dLogits[n];
            dHiddenAct[k] = s;
        }
        var dHiddenPre = new float[HiddenDim];
        for (int n = 0; n < HiddenDim; n++)
            dHiddenPre[n] = GeluExactDerivative(hiddenPre[n]) * dHiddenAct[n];

        var classGradW = new float[NumClasses * HiddenDim];
        var classGradB = (float[])dLogits.Clone();
        for (int k = 0; k < HiddenDim; k++)
            for (int n = 0; n < NumClasses; n++)
                classGradW[k * NumClasses + n] += dLogits[n] * hiddenAct[k];

        var hiddenGradW = new float[HiddenDim * HiddenDim];
        var hiddenGradB = new float[HiddenDim];
        for (int n = 0; n < HiddenDim; n++)
        {
            hiddenGradB[n] += dHiddenPre[n];
            for (int k = 0; k < HiddenDim; k++)
                hiddenGradW[k * HiddenDim + n] += dHiddenPre[n] * cls[k];
        }

        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        float c1 = 1f - MathF.Pow(beta1, adamStep);
        float c2 = 1f - MathF.Pow(beta2, adamStep);

        AdamUpdateInPlace(hiddenW, hiddenGradW, new float[hiddenW.Length], new float[hiddenW.Length], learningRate, c1, c2, eps, weightDecay, beta1, beta2);
        AdamUpdateInPlace(hiddenB, hiddenGradB, new float[hiddenB.Length], new float[hiddenB.Length], learningRate, c1, c2, eps, weightDecay, beta1, beta2);
        AdamUpdateInPlace(classW, classGradW, new float[classW.Length], new float[classW.Length], learningRate, c1, c2, eps, weightDecay, beta1, beta2);
        AdamUpdateInPlace(classB, classGradB, new float[classB.Length], new float[classB.Length], learningRate, c1, c2, eps, weightDecay, beta1, beta2);

        return new Dictionary<string, (float[] Data, int[] Shape)>
        {
            ["head.hidden.weight"] = (InOutToOutIn(hiddenW, HiddenDim, HiddenDim), new[] { HiddenDim, HiddenDim }),
            ["head.hidden.bias"] = (hiddenB, new[] { HiddenDim }),
            ["head.classifier.weight"] = (InOutToOutIn(classW, NumClasses, HiddenDim), new[] { NumClasses, HiddenDim }),
            ["head.classifier.bias"] = (classB, new[] { NumClasses }),
        };
    }

    static float[] OutInToInOut(float[] outIn, int outDim, int inDim)
    {
        var inOut = new float[outDim * inDim];
        for (int k = 0; k < inDim; k++)
            for (int n = 0; n < outDim; n++)
                inOut[k * outDim + n] = outIn[n * inDim + k];
        return inOut;
    }

    static float[] InOutToOutIn(float[] inOut, int outDim, int inDim)
    {
        var outIn = new float[outDim * inDim];
        for (int k = 0; k < inDim; k++)
            for (int n = 0; n < outDim; n++)
                outIn[n * inDim + k] = inOut[k * outDim + n];
        return outIn;
    }

    static void AdamUpdateInPlace(
        float[] w, float[] g, float[] m, float[] v,
        float lr, float c1, float c2, float eps, float wd, float beta1, float beta2)
    {
        for (int i = 0; i < w.Length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * g[i];
            v[i] = beta2 * v[i] + (1f - beta2) * g[i] * g[i];
            float mHat = m[i] / c1;
            float vHat = v[i] / c2;
            w[i] = w[i] - lr * (mHat / (MathF.Sqrt(vHat) + eps) + wd * w[i]);
        }
    }

    static float Gelu(float x)
    {
        // Mirrors SilkKernels.gelu_exact (Abramowitz & Stegun erf approximation).
        float z = x * 0.7071067811865475f;
        float e = ErfApprox(z);
        return 0.5f * x * (1f + e);
    }

    static float GeluExactDerivative(float x)
    {
        // Mirrors GradKernels.GeluExactGradient (A&S erf approximation), the CPU GeluExact reference.
        const float invSqrt2 = 0.7071067811865475f;
        const float invSqrt2Pi = 0.3989422804014327f;
        float cdf = 0.5f * (1f + ErfApprox(x * invSqrt2));
        float pdf = MathF.Exp(-0.5f * x * x) * invSqrt2Pi;
        return cdf + x * pdf;
    }

    static float ErfApprox(float x)
    {
        float az = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * az);
        float p = 1.061405429f * t - 1.453152027f;
        p = p * t + 1.421413741f;
        p = p * t - 0.284496736f;
        p = p * t + 0.254829592f;
        float e = 1f - p * t * MathF.Exp(-az * az);
        return x < 0f ? -e : e;
    }
}
