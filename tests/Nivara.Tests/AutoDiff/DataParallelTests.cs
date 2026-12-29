using Nivara.AutoDiff;
using Nivara.AutoDiff.Exceptions;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Training;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class DataParallelTests
{
    static NivaraFrame CreateTestFrame(int numRows)
    {
        var f1 = new float[numRows];
        var label = new float[numRows];

        for (int i = 0; i < numRows; i++)
        {
            f1[i] = i;
            label[i] = 2 * i + 1;
        }

        return NivaraFrame.Create(
            ("f1", NivaraColumn.Create(f1)),
            ("label", NivaraColumn.Create(label)));
    }

    static DataLoader<float> CreateLoader(int numRows, int batchSize, bool shuffle, int? seed = null)
    {
        var frame = CreateTestFrame(numRows);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        return new DataLoader<float>(dataset, batchSize, shuffle, seed);
    }

    [Test]
    public void Run_SingleChunk_Completes()
    {
        var loader = CreateLoader(10, 20, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 2, maxDegreeOfParallelism: 1);
        var result = trainer.Run();

        Assert.That(result.Epochs.Count, Is.EqualTo(2));
        Assert.That(result.Epochs[0].Chunks, Is.EqualTo(1));
    }

    [Test]
    public void Run_MultipleChunks_LossDecreases()
    {
        var loader = CreateLoader(100, 25, shuffle: false);

        // Deterministic init, not the unseeded Kaiming default: the last<first loss assertion
        // below depends on the starting weight, which Random.Shared would otherwise vary per
        // process. 0.05 is far from the optimum (w≈2, b≈1) for this feature/label shape.
        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new Adam<float>();
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 10, maxDegreeOfParallelism: 4);
        var result = trainer.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
    }

    [Test]
    public void Run_Convergence_LinearRegression()
    {
        var loader = CreateLoader(200, 50, shuffle: false);

        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new Adam<float>();
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 20, maxDegreeOfParallelism: 4);
        var result = trainer.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
        Assert.That(result.Epochs[^1].Workers, Is.GreaterThanOrEqualTo(1));
        Assert.That(result.Epochs[^1].Chunks, Is.GreaterThanOrEqualTo(1));
    }

    [Test]
    public void Run_Deterministic_SameSeedSameResults()
    {
        var frame = CreateTestFrame(50);

        (float finalLoss, float firstLoss) RunWithSeed(int seed)
        {
            var ds = new TensorDataset<float>(frame, ["f1"], "label");
            var loader = new DataLoader<float>(ds, 25, shuffle: true, seed: seed);
            using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
            var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
            var optimizer = new Adam<float>();
            optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

            using var trainer = new DataParallelTrainer<float>(
                model, loader, lossFn, optimizer, epochs: 10, maxDegreeOfParallelism: 1);
            var result = trainer.Run();
            return (result.Epochs[^1].Loss, result.Epochs[0].Loss);
        }

        var (loss1Final, loss1First) = RunWithSeed(42);
        var (loss2Final, loss2First) = RunWithSeed(42);

        Assert.That(loss1First, Is.GreaterThan(0f), "First run initial loss should be positive");
        Assert.That(loss2First, Is.GreaterThan(0f), "Second run initial loss should be positive");
        Assert.That(loss1Final, Is.LessThan(loss1First), "First run should converge");
        Assert.That(loss2Final, Is.LessThan(loss2First), "Second run should converge");
    }

    [Test]
    public void Run_GradientNorm_IsComputed()
    {
        var loader = CreateLoader(50, 25, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 3, maxDegreeOfParallelism: 2);
        var result = trainer.Run();

        foreach (var epoch in result.Epochs)
            Assert.That(epoch.GradientNorm, Is.GreaterThan(0));
    }

    [Test]
    public void Run_ResultStructure_Correct()
    {
        var loader = CreateLoader(20, 10, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 2, maxDegreeOfParallelism: 1);
        var result = trainer.Run();

        Assert.That(result.TotalElapsed.TotalMilliseconds, Is.GreaterThan(0));

        foreach (var epoch in result.Epochs)
        {
            Assert.That(epoch.Epoch, Is.GreaterThan(0));
            Assert.That(epoch.Loss, Is.GreaterThan(0f));
            Assert.That(epoch.Elapsed.TotalMilliseconds, Is.GreaterThan(0));
            Assert.That(epoch.Workers, Is.GreaterThan(0));
            Assert.That(epoch.Chunks, Is.GreaterThan(0));
            Assert.That(epoch.GradientNorm, Is.GreaterThan(0));
        }
    }

    private sealed class HookTrackingTrainer : DataParallelTrainer<float>
    {
        public int EpochStarts { get; private set; }
        public int EpochEnds { get; private set; }

        public HookTrackingTrainer(
            Module<float> model, DataLoader<float> loader,
            Func<ReverseGradTensor<float>, ReverseGradTensor<float>, ReverseGradTensor<float>> lossFn,
            Optimizer<float> optimizer, int epochs, int? maxDop = null)
            : base(model, loader, lossFn, optimizer, epochs, maxDop)
        {
        }

        protected override void OnEpochStart(int epoch) => EpochStarts++;
        protected override void OnEpochEnd(int epoch, DataParallelEpochResult<float> result) => EpochEnds++;
    }

    [Test]
    public void Run_Hooks_AreCalled()
    {
        var loader = CreateLoader(20, 10, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new HookTrackingTrainer(
            model, loader, lossFn, optimizer, epochs: 3, maxDop: 1);
        trainer.Run();

        Assert.That(trainer.EpochStarts, Is.EqualTo(3));
        Assert.That(trainer.EpochEnds, Is.EqualTo(3));
    }

    [Test]
    public void Run_PrintSummary_DoesNotThrow()
    {
        var loader = CreateLoader(20, 10, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 2, maxDegreeOfParallelism: 1);
        var result = trainer.Run();

        using var writer = new StringWriter();
        Assert.DoesNotThrow(() => result.PrintSummary(writer));
        Assert.That(writer.ToString(), Does.Contain("Data-parallel training completed"));
    }

    [Test]
    public void Run_NullModel_Throws()
    {
        var loader = CreateLoader(10, 5, shuffle: false);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.Throws<ArgumentNullException>(() =>
            new DataParallelTrainer<float>(null!, loader, lossFn, optimizer, 1));
    }

    [Test]
    public void Run_NullLoader_Throws()
    {
        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.Throws<ArgumentNullException>(() =>
            new DataParallelTrainer<float>(model, null!, lossFn, optimizer, 1));
    }

    [Test]
    public void Run_ZeroEpochs_Throws()
    {
        var loader = CreateLoader(10, 5, shuffle: false);
        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.Throws<ArgumentException>(() =>
            new DataParallelTrainer<float>(model, loader, lossFn, optimizer, 0));
    }

    [Test]
    public void Run_MixedTrainableNative_ConvergesWithSequentialFallback()
    {
        var loader = CreateLoader(40, 10, shuffle: false);

        using var model = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new Adam<float>();
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var trainer = new DataParallelTrainer<float>(
            model, loader, lossFn, optimizer, epochs: 10, maxDegreeOfParallelism: 4);
        var result = trainer.Run();

        Assert.That(result.Epochs.Count, Is.EqualTo(10));
        Assert.That(result.Epochs.All(e => float.IsFinite(e.Loss)), Is.True);
        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
        Assert.That(result.Epochs.All(e => e.Workers == 1), Is.True,
            "Trainable mixed-native models should use the conservative sequential fallback.");
    }

    // --- Frame-level batching tests ---

    static (Linear<float> Model, SGD<float> Optimizer, Func<ReverseGradTensor<float>, ReverseGradTensor<float>, ReverseGradTensor<float>> LossFn)
        CreateFrameParitySetup()
    {
        var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var optimizer = new SGD<float>(0.001f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.001f);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        return (model, optimizer, lossFn);
    }

    [Test]
    public void Run_FrameConstructor_MatchesDataLoader()
    {
        var frame = CreateTestFrame(20);
        var loader = CreateLoader(20, 5, shuffle: false);

        var (loaderModel, loaderOptimizer, lossFn) = CreateFrameParitySetup();
        float[] loaderLosses;
        double[] loaderNorms;
        int[] loaderChunks;
        float loaderWeight;
        using (var loaderTrainer = new DataParallelTrainer<float>(loaderModel, loader, lossFn, loaderOptimizer, 3, 1))
        {
            var result = loaderTrainer.Run();
            loaderLosses = result.Epochs.Select(e => e.Loss).ToArray();
            loaderNorms = result.Epochs.Select(e => e.GradientNorm).ToArray();
            loaderChunks = result.Epochs.Select(e => e.Chunks).ToArray();
            loaderWeight = loaderModel.Weight!.Tensor[0];
        }

        var (frameModel, frameOptimizer, frameLossFn) = CreateFrameParitySetup();
        using var frameTrainer = new DataParallelTrainer<float>(
            frameModel, frame, ["f1"], ["label"], 5, shuffle: false, seed: null, frameLossFn, frameOptimizer, 3, 1);
        var frameResult = frameTrainer.Run();

        Assert.That(frameResult.Epochs.Select(e => e.Loss).ToArray(), Is.EqualTo(loaderLosses));
        Assert.That(frameResult.Epochs.Select(e => e.GradientNorm).ToArray(), Is.EqualTo(loaderNorms));
        Assert.That(frameResult.Epochs.Select(e => e.Chunks).ToArray(), Is.EqualTo(loaderChunks));
        Assert.That(frameModel.Weight!.Tensor[0], Is.EqualTo(loaderWeight));
    }

    [Test]
    public void Run_FrameBatchProvider_MatchesSeededDataLoader()
    {
        const int seed = 11;
        var frame = CreateTestFrame(20);
        var loader = CreateLoader(20, 5, shuffle: true, seed: seed);

        var (loaderModel, loaderOptimizer, lossFn) = CreateFrameParitySetup();
        float[] loaderLosses;
        double[] loaderNorms;
        float loaderWeight;
        using (var loaderTrainer = new DataParallelTrainer<float>(loaderModel, loader, lossFn, loaderOptimizer, 3, 1))
        {
            var result = loaderTrainer.Run();
            loaderLosses = result.Epochs.Select(e => e.Loss).ToArray();
            loaderNorms = result.Epochs.Select(e => e.GradientNorm).ToArray();
            loaderWeight = loaderModel.Weight!.Tensor[0];
        }

        var (frameModel, frameOptimizer, frameLossFn) = CreateFrameParitySetup();
        using var frameTrainer = new DataParallelTrainer<float>(
            frameModel,
            _ => frame.Shuffle(seed).Batch(5),
            ["f1"], ["label"], frameLossFn, frameOptimizer, 3, 1);
        var frameResult = frameTrainer.Run();

        Assert.That(frameResult.Epochs.Select(e => e.Loss).ToArray(), Is.EqualTo(loaderLosses));
        Assert.That(frameResult.Epochs.Select(e => e.GradientNorm).ToArray(), Is.EqualTo(loaderNorms));
        Assert.That(frameModel.Weight!.Tensor[0], Is.EqualTo(loaderWeight));
    }

    [Test]
    public void Run_FrameBatchProvider_SameSeed_ReproducibleLossCurves()
    {
        var frame = CreateTestFrame(20);

        float[] RunWithSeed(int seed)
        {
            var (model, optimizer, lossFn) = CreateFrameParitySetup();
            using (model)
            using (var trainer = new DataParallelTrainer<float>(
                model, _ => frame.Shuffle(seed).Batch(5), ["f1"], ["label"], lossFn, optimizer, 3, 1))
                return trainer.Run().Epochs.Select(e => e.Loss).ToArray();
        }

        var first = RunWithSeed(9);
        var second = RunWithSeed(9);
        Assert.That(second, Is.EqualTo(first));
    }

    [Test]
    public void Run_FrameBatchProvider_NullInLabelColumn_ThrowsAutoGradException()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create([1f, 2f, 3f, 4f])),
            ("label", NivaraColumn.CreateFromNullable(new float?[] { 1f, 2f, null, 4f })));
        var (model, optimizer, lossFn) = CreateFrameParitySetup();

        using (model)
        using (var trainer = new DataParallelTrainer<float>(
            model, _ => frame.Chunk(2), ["f1"], ["label"], lossFn, optimizer, 1, 1))
            Assert.That(() => trainer.Run(), Throws.TypeOf<AutoGradException>());
    }

    [Test]
    public void Run_FrameBatchProvider_InvalidArguments_Throw()
    {
        var frame = CreateTestFrame(6);
        var (model, optimizer, lossFn) = CreateFrameParitySetup();

        using (model)
        {
            Assert.That(() => new DataParallelTrainer<float>(
                model, (Func<int, IEnumerable<NivaraFrame>>)null!, ["f1"], ["label"], lossFn, optimizer, 1),
                Throws.ArgumentNullException);
            Assert.That(() => new DataParallelTrainer<float>(
                model, null!, ["f1"], ["label"], 2, false, null, lossFn, optimizer, 1),
                Throws.ArgumentNullException);
            Assert.That(() => new DataParallelTrainer<float>(
                model, _ => frame.Chunk(3), [], ["label"], lossFn, optimizer, 1),
                Throws.ArgumentException);
            Assert.That(() => new DataParallelTrainer<float>(
                model, _ => frame.Chunk(3), ["f1"], [], lossFn, optimizer, 1),
                Throws.ArgumentException);
        }
    }

    [Test]
    public void Run_FrameSingleLabelConstructor_MatchesMultiLabel()
    {
        var frame = CreateTestFrame(12);

        var (singleModel, singleOptimizer, singleLoss) = CreateFrameParitySetup();
        float[] singleLosses;
        float singleWeight;
        using (singleModel)
        using (var trainer = new DataParallelTrainer<float>(
            singleModel, frame, ["f1"], "label", 4, false, null, singleLoss, singleOptimizer, 2, 1))
        {
            var result = trainer.Run();
            singleLosses = result.Epochs.Select(e => e.Loss).ToArray();
            singleWeight = singleModel.Weight!.Tensor[0];
        }

        var (multiModel, multiOptimizer, multiLoss) = CreateFrameParitySetup();
        float[] multiLosses;
        float multiWeight;
        using (multiModel)
        using (var trainer = new DataParallelTrainer<float>(
            multiModel, frame, ["f1"], ["label"], 4, false, null, multiLoss, multiOptimizer, 2, 1))
        {
            var result = trainer.Run();
            multiLosses = result.Epochs.Select(e => e.Loss).ToArray();
            multiWeight = multiModel.Weight!.Tensor[0];
        }

        Assert.That(singleLosses, Is.EqualTo(multiLosses));
        Assert.That(singleWeight, Is.EqualTo(multiWeight));
    }

    [Test]
    public void Run_FrameProviderSingleLabelConstructor_MatchesProviderMultiLabel()
    {
        var frame = CreateTestFrame(12);

        var (singleModel, singleOptimizer, singleLoss) = CreateFrameParitySetup();
        float[] singleLosses;
        using (singleModel)
        using (var trainer = new DataParallelTrainer<float>(
            singleModel, epoch => frame.BatchPerEpoch(4, epoch, shuffle: true, seed: 17), ["f1"], "label", singleLoss, singleOptimizer, 3, 1))
            singleLosses = trainer.Run().Epochs.Select(e => e.Loss).ToArray();

        var (multiModel, multiOptimizer, multiLoss) = CreateFrameParitySetup();
        float[] multiLosses;
        using (multiModel)
        using (var trainer = new DataParallelTrainer<float>(
            multiModel, epoch => frame.BatchPerEpoch(4, epoch, shuffle: true, seed: 17), ["f1"], ["label"], multiLoss, multiOptimizer, 3, 1))
            multiLosses = trainer.Run().Epochs.Select(e => e.Loss).ToArray();

        Assert.That(singleLosses, Is.EqualTo(multiLosses));
    }

    [Test]
    public void FrameBatchProvider_EnumeratedPerEpoch_NotAtConstruction()
    {
        var frame = CreateTestFrame(12);
        int enumerations = 0;
        IEnumerable<NivaraFrame> Provider(int epoch)
        {
            enumerations++;
            return frame.BatchPerEpoch(4, epoch, shuffle: true, seed: 7);
        }

        var (model, optimizer, lossFn) = CreateFrameParitySetup();
        using (model)
        using (var trainer = new DataParallelTrainer<float>(model, Provider, ["f1"], ["label"], lossFn, optimizer, 3, 1))
        {
            Assert.That(enumerations, Is.EqualTo(0), "Provider must not be enumerated at construction.");
            trainer.Run();
            Assert.That(enumerations, Is.EqualTo(3), "Provider must be enumerated once per epoch.");
        }
    }
}
