using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using NUnit.Framework;
using System.Linq;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class MixedPrecisionTrainingTests
{
    [Test]
    public void LinearMixed_Bf16Weights_TrainingLossDecreases()
    {
        using var model = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>());
        var optimizer = new SGD<float>(0.05f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var input = ReverseGradTensor<float>.FromMatrix(new[] { 0f, 1f, 2f, 3f }, 4, 1, requiresGrad: false);
        var target = ReverseGradTensor<float>.FromMatrix(new[] { 1f, 3f, 5f, 7f }, 4, 1, requiresGrad: false);

        var losses = new List<float>();
        for (int epoch = 0; epoch < 10; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(input);
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                losses.Add(loss[0]);
                GradientUtils.ZeroGrad(model.Parameters().Values);
                loss.Backward();
            }
            optimizer.Step();
        }

        Assert.That(losses.All(float.IsFinite), Is.True);
        Assert.That(losses.All(v => !float.IsNaN(v) && !float.IsInfinity(v)), Is.True);
        Assert.That(losses[^1], Is.LessThan(losses[0]));
    }

    [Test]
    public void LinearMixed_StateDict_RoundTrip_PreservesWeights()
    {
        using var model = new Linear<float, BFloat16>(2, 3);
        var input = ReverseGradTensor<float>.FromMatrix(new[] { 1f, 2f, 3f, 4f }, 2, 2, requiresGrad: false);

        var sd = model.StateDict();
        Assert.That(sd.ContainsKey("Weight"), Is.True);

        using var copy = new Linear<float, BFloat16>(2, 3);
        copy.LoadStateDict(sd);

        var before = model.Forward(input);
        var after = copy.Forward(input);
        for (int i = 0; i < before.Length; i++)
            Assert.That(after[i], Is.EqualTo(before[i]).Within(1e-4f));
    }

    [Test]
    public void EmbeddingMixed_Bf16Weights_TrainingLossDecreases()
    {
        using var model = new Embedding<float, BFloat16>(8, 4);
        var optimizer = new SGD<float>(0.05f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var target = ReverseGradTensor<float>.FromMatrix(
            new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
            4, 4, requiresGrad: false);

        var losses = new List<float>();
        for (int epoch = 0; epoch < 10; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(new[] { 0, 1, 2, 3 });
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                losses.Add(loss[0]);
                GradientUtils.ZeroGrad(model.Parameters().Values);
                loss.Backward();
            }
            optimizer.Step();
        }

        Assert.That(losses.All(float.IsFinite), Is.True);
        Assert.That(losses.All(v => !float.IsNaN(v) && !float.IsInfinity(v)), Is.True);
        Assert.That(losses[^1], Is.LessThan(losses[0]));
    }

    [Test]
    public void EmbeddingMixed_StateDict_RoundTrip_PreservesWeights()
    {
        using var model = new Embedding<float, BFloat16>(5, 3);
        var sd = model.StateDict();
        Assert.That(sd.ContainsKey("Weight"), Is.True);

        using var copy = new Embedding<float, BFloat16>(5, 3);
        copy.LoadStateDict(sd);

        var before = model.Forward(new[] { 0, 1, 2 });
        var after = copy.Forward(new[] { 0, 1, 2 });
        for (int i = 0; i < before.Length; i++)
            Assert.That(after[i], Is.EqualTo(before[i]).Within(1e-4f));
    }

    [Test]
    public void LinearMixed_HalfWeights_TrainingLossDecreases()
    {
        using var model = new Linear<float, Half>(1, 1, weightInitializer: new DeterministicInit<Half>());
        var optimizer = new SGD<float>(0.05f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var input = ReverseGradTensor<float>.FromMatrix(new[] { 0f, 1f, 2f, 3f }, 4, 1, requiresGrad: false);
        var target = ReverseGradTensor<float>.FromMatrix(new[] { 1f, 3f, 5f, 7f }, 4, 1, requiresGrad: false);

        var losses = new List<float>();
        for (int epoch = 0; epoch < 10; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(input);
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                losses.Add(loss[0]);
                GradientUtils.ZeroGrad(model.Parameters().Values);
                loss.Backward();
            }
            optimizer.Step();
        }

        Assert.That(losses.All(float.IsFinite), Is.True);
        Assert.That(losses.All(v => !float.IsNaN(v) && !float.IsInfinity(v)), Is.True);
        Assert.That(losses[^1], Is.LessThan(losses[0]));
    }

    [Test]
    public void EmbeddingMixed_HalfWeights_TrainingLossDecreases()
    {
        using var model = new Embedding<float, Half>(8, 4);
        var optimizer = new SGD<float>(0.05f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var target = ReverseGradTensor<float>.FromMatrix(
            new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
            4, 4, requiresGrad: false);

        var losses = new List<float>();
        for (int epoch = 0; epoch < 10; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(new[] { 0, 1, 2, 3 });
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                losses.Add(loss[0]);
                GradientUtils.ZeroGrad(model.Parameters().Values);
                loss.Backward();
            }
            optimizer.Step();
        }

        Assert.That(losses.All(float.IsFinite), Is.True);
        Assert.That(losses.All(v => !float.IsNaN(v) && !float.IsInfinity(v)), Is.True);
        Assert.That(losses[^1], Is.LessThan(losses[0]));
    }

    [Test]
    public void LinearMixed_FrozenWeight_RemainsUnchanged()
    {
        using var model = new Linear<float, BFloat16>(2, 3);
        var before = Enumerable.Range(0, model.Weight!.Length)
            .Select(i => float.CreateChecked(model.Weight!.Tensor[i]))
            .ToArray();

        model.Freeze();
        var optimizer = new SGD<float>(0.1f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var input = ReverseGradTensor<float>.FromMatrix(new[] { 1f, 2f, 3f, 4f }, 2, 2, requiresGrad: false);
        var target = ReverseGradTensor<float>.FromMatrix(new float[6], 2, 3, requiresGrad: false);

        for (int epoch = 0; epoch < 3; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(input);
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                Assert.That(loss.RequiresGrad, Is.False);
                GradientUtils.ZeroGrad(model.Parameters().Values);
            }
            optimizer.Step();
        }

        for (int i = 0; i < model.Weight!.Length; i++)
            Assert.That(float.CreateChecked(model.Weight!.Tensor[i]), Is.EqualTo(before[i]).Within(1e-6f));
    }

    [Test]
    public void EmbeddingMixed_FrozenWeight_RemainsUnchanged()
    {
        using var model = new Embedding<float, BFloat16>(5, 3);
        var before = Enumerable.Range(0, model.Weight!.Length)
            .Select(i => float.CreateChecked(model.Weight!.Tensor[i]))
            .ToArray();

        model.Freeze();
        var optimizer = new SGD<float>(0.1f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var target = ReverseGradTensor<float>.FromMatrix(new float[9], 3, 3, requiresGrad: false);
        for (int epoch = 0; epoch < 3; epoch++)
        {
            using (GradientUtils.Grad())
            {
                var pred = model.Forward(new[] { 0, 1, 2 });
                var diff = pred - target;
                var loss = ReverseGradOperations.Sum(diff * diff);
                Assert.That(loss.RequiresGrad, Is.False);
                GradientUtils.ZeroGrad(model.Parameters().Values);
            }
            optimizer.Step();
        }

        for (int i = 0; i < model.Weight!.Length; i++)
            Assert.That(float.CreateChecked(model.Weight!.Tensor[i]), Is.EqualTo(before[i]).Within(1e-6f));
    }
}
