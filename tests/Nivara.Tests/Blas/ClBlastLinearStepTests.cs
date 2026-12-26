using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.Extensions.Blas;
using NUnit.Framework;

namespace Nivara.Tests.Blas;

[NonParallelizable]
public class ClBlastLinearStepTests
{
    [Test]
    public void ForwardAndBackward_MatchHostLinearLayouts_AndDoNotTouchHostDispatch()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        BlasDispatch.Reset();
        const int batch = 2;
        const int inn = 3;
        const int outs = 2;
        float[] weight = [0.5f, -0.25f, 0.125f, 1f, 0.5f, -1f];
        float[] input = [1f, 2f, 3f, -1f, 0.5f, 4f];
        float[] dOutput = [0.1f, -0.2f, 0.3f, 0.4f];

        using var step = ClBlastLinearStep.Create(gpu, inn, outs, maxBatch: 4, weight);
        float[] predictions = new float[batch * outs];
        DeviceBlasStatus forward = step.Forward(input, batch, predictions);
        Assert.That(forward.IsSuccess, Is.True, forward.Detail);

        float[] expectedPred = new float[batch * outs];
        GradKernels.MatMulTransposedB(input, weight, expectedPred, batch, inn, outs);
        Assert.That(MaxAbs(predictions, expectedPred), Is.LessThanOrEqualTo(1e-5f));

        float[] dWeight = new float[outs * inn];
        float[] dInput = new float[batch * inn];
        DeviceBlasStatus backward = step.Backward(input, dOutput, batch, dWeight, dInput);
        Assert.That(backward.IsSuccess, Is.True, backward.Detail);

        float[] expectedDInput = new float[batch * inn];
        GradKernels.MatMul(dOutput, weight, expectedDInput, batch, outs, inn);
        float[] gradT = new float[outs * batch];
        GradKernels.Transpose<float>(dOutput, gradT, batch, outs);
        float[] expectedDWeight = new float[outs * inn];
        GradKernels.MatMul(gradT, input, expectedDWeight, outs, batch, inn);
        Assert.That(MaxAbs(dInput, expectedDInput), Is.LessThanOrEqualTo(1e-5f));
        Assert.That(MaxAbs(dWeight, expectedDWeight), Is.LessThanOrEqualTo(1e-5f));
        Assert.That(step.SubmitCount, Is.EqualTo(3));
        Assert.That(BlasDispatch.Snapshot().GemmCalls, Is.EqualTo(0));

        float[] before = (float[])weight.Clone();
        var host = ReverseGradTensor<float>.FromMatrix((float[])weight.Clone(), outs, inn, requiresGrad: true);
        host.Grad = NivaraColumn.Create((float[])dWeight.Clone());
        var opt = new Adam<float>(1e-3f);
        opt.AddParameterGroup(new Parameter<float>("Weight", host));
        opt.Step();

        DeviceBlasStatus adam = step.AdamStep(1e-3f);
        Assert.That(adam.IsSuccess, Is.True, adam.Detail);
        float[] actual = new float[weight.Length];
        Assert.That(step.DownloadWeights(actual).IsSuccess, Is.True);
        host.Data.TryGetSpan(out var expected);
        Assert.That(MaxAbs(actual, expected.ToArray()), Is.LessThanOrEqualTo(1e-5f));
        Assert.That(step.AdamSteps, Is.EqualTo(1));
        Assert.That(MaxAbs(before, weight), Is.EqualTo(0f));
    }

    [Test]
    public void Create_RejectsAWeightThatIsNotOutByIn()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        Assert.Throws<ArgumentException>(() => ClBlastLinearStep.Create(gpu, 2, 2, 1, [1f, 2f, 3f]));
    }

    static ClBlastDeviceBlas OpenOrIgnore()
    {
        ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
        if (gpu is null)
            Assert.Ignore(NivaraBlas.LastDiagnostic ?? "CLBlast unavailable");
        return gpu!;
    }

    static float MaxAbs(float[] actual, float[] expected)
    {
        float max = 0;
        for (int i = 0; i < actual.Length; i++)
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        return max;
    }
}
