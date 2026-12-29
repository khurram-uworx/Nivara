using Nivara.AutoDiff;
using Nivara.AutoDiff.Exceptions;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Training;
using Nivara.AutoDiff.Utilities;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class TrainingTests
{
    IDisposable? gradScope;

    [SetUp]
    public void SetUp() => gradScope = GradientUtils.Grad();

    [TearDown]
    public void TearDown() => gradScope?.Dispose();

    static DataLoader<float> CreateLoader(int numRows, int batchSize, bool shuffle, int? seed = null)
    {
        var frame = CreateTestFrame(numRows);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        return new DataLoader<float>(dataset, batchSize, shuffle, seed);
    }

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

    static List<float> FlattenBatches(DataLoader<float> loader)
    {
        var result = new List<float>();
        foreach (var batch in loader)
        {
            for (int i = 0; i < batch.Size; i++)
                result.Add(batch.Features[i]);
        }
        return result;
    }

    // --- Batch tests ---

    [Test]
    public void Batch_Creation_StoresFeaturesAndLabels()
    {
        var features = new ReverseGradTensor<float>(
            NivaraColumn.Create([1f, 2f, 3f]));
        var labels = new ReverseGradTensor<float>(
            NivaraColumn.Create([4f, 5f, 6f]));

        var batch = new Batch<float>(features, labels);

        Assert.That(batch.Features, Is.SameAs(features));
        Assert.That(batch.Labels, Is.SameAs(labels));
        Assert.That(batch.Size, Is.EqualTo(3));
    }

    [Test]
    public void Batch_NullFeatures_Throws()
    {
        var labels = new ReverseGradTensor<float>(
            NivaraColumn.Create([1f]));
        Assert.That(() => new Batch<float>(null!, labels), Throws.ArgumentNullException);
    }

    [Test]
    public void Batch_NullLabels_Throws()
    {
        var features = new ReverseGradTensor<float>(
            NivaraColumn.Create([1f]));
        Assert.That(() => new Batch<float>(features, null!), Throws.ArgumentNullException);
    }

    // --- TensorDataset tests ---

    [Test]
    public void TensorDataset_Count_ReturnsRowCount()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");

        Assert.That(dataset.Count, Is.EqualTo(10));
    }

    [Test]
    public void TensorDataset_SingleFeature_GetBatch_ReturnsCorrectShape()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");

        var batch = dataset.GetBatch([0, 1, 2]);

        Assert.That(batch.Size, Is.EqualTo(3));
        Assert.That(batch.Features.Shape, Is.EqualTo(new[] { 3, 1 }));
        Assert.That(batch.Labels.Shape, Is.EqualTo(new[] { 3, 1 }));
        Assert.That(batch.Features[0], Is.EqualTo(0f));
        Assert.That(batch.Features[1], Is.EqualTo(1f));
        Assert.That(batch.Features[2], Is.EqualTo(2f));
    }

    [Test]
    public void TensorDataset_MultipleFeatures_CombinesColumns()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create([1f, 2f, 3f])),
            ("f2", NivaraColumn.Create([10f, 20f, 30f])),
            ("label", NivaraColumn.Create([100f, 200f, 300f])));

        var dataset = new TensorDataset<float>(frame, ["f1", "f2"], "label");
        var batch = dataset.GetBatch([0, 1]);

        Assert.That(batch.Features.Shape, Is.EqualTo(new[] { 2, 2 }));
        Assert.That(batch.Features.Length, Is.EqualTo(4));
        Assert.That(batch.Features[0], Is.EqualTo(1f));
        Assert.That(batch.Features[1], Is.EqualTo(10f));
        Assert.That(batch.Features[2], Is.EqualTo(2f));
        Assert.That(batch.Features[3], Is.EqualTo(20f));
        Assert.That(batch.Labels.Shape, Is.EqualTo(new[] { 2, 1 }));
    }

    [Test]
    public void TensorDataset_ColumnNameMismatch_Throws()
    {
        var frame = CreateTestFrame(10);

        Assert.That(() => new TensorDataset<float>(frame, ["nonexistent"], "label"),
            Throws.ArgumentException);
    }

    [Test]
    public void TensorDataset_EmptyFeatureColumns_Throws()
    {
        var frame = CreateTestFrame(10);

        Assert.That(() => new TensorDataset<float>(frame, [], "label"),
            Throws.ArgumentException);
    }

    [Test]
    public void TensorDataset_EmptyLabelColumns_Throws()
    {
        var frame = CreateTestFrame(10);

        Assert.That(() => new TensorDataset<float>(frame, ["f1"], []),
            Throws.ArgumentException);
    }

    [Test]
    public void TensorDataset_EmptyFrame_Throws()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create(Array.Empty<float>())),
            ("label", NivaraColumn.Create(Array.Empty<float>())));

        Assert.That(() => new TensorDataset<float>(frame, ["f1"], "label"),
            Throws.ArgumentException);
    }

    [Test]
    public void TensorDataset_NullFrame_Throws()
    {
        Assert.That(() => new TensorDataset<float>(null!, ["f1"], "label"),
            Throws.ArgumentNullException);
    }

    // --- DataLoader tests ---

    [Test]
    public void DataLoader_YieldsCorrectNumberOfBatches()
    {
        var loader = CreateLoader(10, 3, shuffle: false);
        var batches = new List<Batch<float>>();

        foreach (var batch in loader)
            batches.Add(batch);

        Assert.That(batches.Count, Is.EqualTo(4));
        Assert.That(batches[0].Size, Is.EqualTo(3));
        Assert.That(batches[1].Size, Is.EqualTo(3));
        Assert.That(batches[2].Size, Is.EqualTo(3));
        Assert.That(batches[3].Size, Is.EqualTo(1));
    }

    [Test]
    public void DataLoader_NoShuffle_SequentialOrder()
    {
        var loader = CreateLoader(10, 3, shuffle: false);
        var data = FlattenBatches(loader);

        Assert.That(data, Is.EqualTo(new[] { 0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f }));
    }

    [Test]
    public void DataLoader_DeterministicSeed_SameOrder()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader1 = new DataLoader<float>(dataset, 3, shuffle: true, seed: 42);
        var loader2 = new DataLoader<float>(dataset, 3, shuffle: true, seed: 42);

        Assert.That(FlattenBatches(loader1), Is.EqualTo(FlattenBatches(loader2)));
    }

    [Test]
    public void DataLoader_DifferentSeed_DifferentOrder()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader1 = new DataLoader<float>(dataset, 3, shuffle: true, seed: 42);
        var loader2 = new DataLoader<float>(dataset, 3, shuffle: true, seed: 123);

        Assert.That(FlattenBatches(loader1), Is.Not.EqualTo(FlattenBatches(loader2)));
    }

    [Test]
    public void DataLoader_BatchSizeLargerThanDataset_OneBatch()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 100, shuffle: false);

        var batches = loader.ToList();

        Assert.That(batches.Count, Is.EqualTo(1));
        Assert.That(batches[0].Size, Is.EqualTo(10));
    }

    [Test]
    public void DataLoader_ExactMultiple_SizeLastBatchFull()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: false);

        var batches = loader.ToList();

        Assert.That(batches.Count, Is.EqualTo(2));
        Assert.That(batches[0].Size, Is.EqualTo(5));
        Assert.That(batches[1].Size, Is.EqualTo(5));
    }

    [Test]
    public void DataLoader_RepeatedEnumeration_ProducesNewShuffle()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: true);

        var first = FlattenBatches(loader);
        var second = FlattenBatches(loader);

        Assert.That(first, Is.Not.EqualTo(second));
    }

    [Test]
    public void DataLoader_NullDataset_Throws()
    {
        Assert.That(() => new DataLoader<float>(null!, 5), Throws.ArgumentNullException);
    }

    [Test]
    public void DataLoader_BatchSizeZero_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");

        Assert.That(() => new DataLoader<float>(dataset, 0), Throws.ArgumentException);
    }

    [Test]
    public void DataLoader_BatchSizeNegative_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");

        Assert.That(() => new DataLoader<float>(dataset, -1), Throws.ArgumentException);
    }

    [Test]
    public void DataLoader_MultipleLabelColumns_CombinesCorrectly()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create([1f, 2f, 3f])),
            ("l1", NivaraColumn.Create([10f, 20f, 30f])),
            ("l2", NivaraColumn.Create([100f, 200f, 300f])));

        var dataset = new TensorDataset<float>(frame, ["f1"], ["l1", "l2"]);
        var batch = dataset.GetBatch([0, 1]);

        Assert.That(batch.Labels.Shape, Is.EqualTo(new[] { 2, 2 }));
        Assert.That(batch.Labels[0], Is.EqualTo(10f));
        Assert.That(batch.Labels[1], Is.EqualTo(100f));
        Assert.That(batch.Labels[2], Is.EqualTo(20f));
        Assert.That(batch.Labels[3], Is.EqualTo(200f));
    }

    // --- TrainingLoop tests ---

    [Test]
    public void TrainingLoop_Run_CompletesEpochs()
    {
        var frame = CreateTestFrame(20);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: false);

        // Deterministic init, not the unseeded Kaiming default: a 1x1 weight start near
        // the optimum (~2.01) leaves the last-epoch loss above the first at lr=0.001, so
        // the last<first assertion below depends on the init draw. 0.05 is far from that band.
        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.001f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.001f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 10);
        var result = loop.Run();

        Assert.That(result.Epochs.Count, Is.EqualTo(10));
        Assert.That(result.Epochs[0].Loss, Is.GreaterThan(0f));
        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
        Assert.That(result.TotalElapsed.TotalMilliseconds, Is.GreaterThan(0d));
    }

    [Test]
    public void TrainingLoop_EpochResults_HaveCorrectStructure()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 2);
        var result = loop.Run();

        foreach (var epoch in result.Epochs)
        {
            Assert.That(epoch.Epoch, Is.GreaterThan(0));
            Assert.That(epoch.Batches, Is.GreaterThan(0));
            Assert.That(epoch.Loss, Is.GreaterThan(0f));
            Assert.That(epoch.Elapsed.TotalMilliseconds, Is.GreaterThan(0d));
        }
    }

    [Test]
    public void TrainingLoop_MultipleBatches_WeightsUpdateEachStep()
    {
        var frame = CreateTestFrame(20);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var en = loader.GetEnumerator();
        en.MoveNext();
        var batch1 = en.Current;

        var wBefore = model.Weight!.Tensor[0];
        var bBefore = model.Bias!.Tensor[0];

        var output1 = model.Forward(batch1.Features);
        var loss1 = lossFn(output1, batch1.Labels);
        loss1.Backward();

        optimizer.Step();
        optimizer.ZeroGrad();

        Assert.That(model.Weight!.Tensor[0], Is.Not.EqualTo(wBefore), "Weight should change after step");
        Assert.That(model.Bias!.Tensor[0], Is.Not.EqualTo(bBefore), "Bias should change after step");
    }

    [Test]
    public void TrainingLoop_WithAdam_Converges()
    {
        var frame = CreateTestFrame(100);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 50, shuffle: false);

        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new Adam<float>();
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 20);
        var result = loop.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
    }

    [Test]
    public void TrainingLoop_MultiLayer_Converges()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f })),
            ("f2", NivaraColumn.Create(new float[] { 5f, 6f, 7f, 8f, 1f, 2f, 3f, 4f })),
            ("label", NivaraColumn.Create(new float[] { 11f, 17f, 25f, 35f, 11f, 17f, 25f, 35f })));
        var dataset = new TensorDataset<float>(frame, ["f1", "f2"], "label");
        var loader = new DataLoader<float>(dataset, 8, shuffle: false);

        using var model = new Sequential<float>(
            new Linear<float>(2, 3, weightInitializer: new DeterministicInit<float>()),
            new Linear<float>(3, 1, weightInitializer: new DeterministicInit<float>()));
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 50);
        var result = loop.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss),
            "Multi-layer model should converge (all layers training)");
    }

    private sealed class HookTrackingTrainingLoop : TrainingLoop<float>
    {
        public int EpochStarts { get; private set; }
        public int BatchEnds { get; private set; }
        public int EpochEnds { get; private set; }

        public HookTrackingTrainingLoop(
            Module<float> model, DataLoader<float> loader,
            Func<ReverseGradTensor<float>, ReverseGradTensor<float>, ReverseGradTensor<float>> lossFn,
            Optimizer<float> optimizer, int epochs)
            : base(model, loader, lossFn, optimizer, epochs)
        {
        }

        protected override void OnEpochStart(int epoch) => EpochStarts++;
        protected override void OnBatchEnd(int epoch, int batch, float lossValue) => BatchEnds++;
        protected override void OnEpochEnd(int epoch, EpochResult<float> result) => EpochEnds++;
    }

    [Test]
    public void TrainingLoop_VirtualMethods_AreCalled()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new HookTrackingTrainingLoop(
            model, loader, lossFn, optimizer, epochs: 3);

        loop.Run();

        Assert.That(loop.EpochStarts, Is.EqualTo(3));
        Assert.That(loop.EpochEnds, Is.EqualTo(3));
        Assert.That(loop.BatchEnds, Is.EqualTo(6));
    }

    [Test]
    public void TrainingLoop_NullModel_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);

        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.That(() => new TrainingLoop<float>(null!, loader, lossFn, optimizer, 1),
            Throws.ArgumentNullException);
    }

    [Test]
    public void TrainingLoop_NullLoader_Throws()
    {
        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.That(() => new TrainingLoop<float>(model, null!, lossFn, optimizer, 1),
            Throws.ArgumentNullException);
    }

    [Test]
    public void TrainingLoop_NullLossFn_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);
        using var model = new Linear<float>(1, 1);
        var optimizer = new SGD<float>(0.01f);

        Assert.That(() => new TrainingLoop<float>(model, loader, null!, optimizer, 1),
            Throws.ArgumentNullException);
    }

    [Test]
    public void TrainingLoop_NullOptimizer_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);
        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);

        Assert.That(() => new TrainingLoop<float>(model, loader, lossFn, null!, 1),
            Throws.ArgumentNullException);
    }

    [Test]
    public void TrainingLoop_ZeroEpochs_Throws()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);
        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);

        Assert.That(() => new TrainingLoop<float>(model, loader, lossFn, optimizer, 0),
            Throws.ArgumentException);
    }

    [Test]
    public void PrintSummary_DoesNotThrow()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 10, shuffle: false);

        using var model = new Linear<float>(1, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 1);
        var result = loop.Run();

        using var writer = new StringWriter();
        Assert.DoesNotThrow(() => result.PrintSummary(writer));
        Assert.That(writer.ToString(), Does.Contain("Training completed"));
    }

    // --- Minibatch test gaps (I5) ---

    [Test]
    public void TrainingLoop_PartialBatch_TrainsToCompletion()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 3, shuffle: false);

        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 20);
        var result = loop.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
    }

    [Test]
    public void DataLoader_PartialBatch_LastBatchHasCorrectSize()
    {
        var frame = CreateTestFrame(10);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 3, shuffle: false);

        var batches = loader.ToList();

        Assert.That(batches.Count, Is.EqualTo(4));
        Assert.That(batches[0].Size, Is.EqualTo(3));
        Assert.That(batches[1].Size, Is.EqualTo(3));
        Assert.That(batches[2].Size, Is.EqualTo(3));
        Assert.That(batches[3].Size, Is.EqualTo(1));
    }

    [Test]
    public void TrainingLoop_MultiEpochShuffle_Converges()
    {
        var frame = CreateTestFrame(20);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: true, seed: 42);

        using var model = new Linear<float>(1, 1, weightInitializer: new DeterministicInit<float>());
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 30);
        var result = loop.Run();

        Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss),
            "Shuffled minibatch training should converge");
    }

    [Test]
    public void TrainingLoop_MixedTrainableNative_CheckpointResume_PreservesState()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create([0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f])),
            ("label", NivaraColumn.Create([1f, 3f, 5f, 7f, 9f, 11f, 13f, 15f])));
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 4, shuffle: false);

        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var path = Path.Combine(Path.GetTempPath(), "nivara_mixed_trainingloop_resume.json");

        try
        {
            float lossBeforeSave;
            int epochBeforeSave;
            float[] masterSnapshot;
            BFloat16[] nativeSnapshot;

            using (var model = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>()))
            {
                var optimizer = new SGD<float>(0.001f);
                optimizer.AddParameterGroup(model.GetParameters().Values, 0.001f);

                using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 5);
                var result = loop.Run();

                Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));
                Assert.That(result.Epochs.All(e => float.IsFinite(e.Loss)), Is.True);

                lossBeforeSave = result.Epochs[^1].Loss;
                epochBeforeSave = result.Epochs[^1].Epoch;

                var master = model.GetParameters()["Weight"].Tensor;
                masterSnapshot = new float[master.Length];
                master.Data.CopyTo(masterSnapshot, 0f);

                var native = model.Weight!.Tensor;
                nativeSnapshot = new BFloat16[native.Length];
                native.Data.CopyTo(nativeSnapshot, BFloat16.Zero);

                loop.SaveCheckpoint(path, epochBeforeSave, lossBeforeSave);
            }

            using var resumedModel = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>());
            var resumedOptimizer = new SGD<float>(0.001f);
            resumedOptimizer.AddParameterGroup(resumedModel.GetParameters().Values, 0.001f);
            using var resumedLoop = new TrainingLoop<float>(resumedModel, loader, lossFn, resumedOptimizer, epochs: 5);
            resumedLoop.LoadCheckpoint(path);

            var resumedMaster = resumedModel.GetParameters()["Weight"].Tensor;
            for (int i = 0; i < masterSnapshot.Length; i++)
                Assert.That(resumedMaster[i], Is.EqualTo(masterSnapshot[i]).Within(1e-6f));

            var resumedNative = resumedModel.Weight!.Tensor;
            for (int i = 0; i < nativeSnapshot.Length; i++)
                Assert.That(float.CreateChecked(resumedNative[i]), Is.EqualTo(float.CreateChecked(nativeSnapshot[i])).Within(1e-3f));

            var continued = resumedLoop.Continue(2);
            Assert.That(continued.Epochs[0].Epoch, Is.EqualTo(epochBeforeSave + 1));
            Assert.That(continued.Epochs[^1].Epoch, Is.EqualTo(epochBeforeSave + 2));
            Assert.That(continued.Epochs.All(e => float.IsFinite(e.Loss)), Is.True);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    // --- Frame-level batching tests ---

    static (Linear<float> Model, SGD<float> Optimizer, Func<ReverseGradTensor<float>, ReverseGradTensor<float>, ReverseGradTensor<float>> LossFn)
        CreateFrameParitySetup(int inputSize = 1, int outputSize = 1)
    {
        var model = new Linear<float>(inputSize, outputSize, weightInitializer: new DeterministicInit<float>());
        var optimizer = new SGD<float>(0.001f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.001f);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        return (model, optimizer, lossFn);
    }

    [Test]
    public void TrainingLoop_FrameBatches_FixedSequence_MatchesDataLoader()
    {
        var frame = CreateTestFrame(20);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 5, shuffle: false);
        var frameBatches = frame.Chunk(5);

        var (loaderModel, loaderOptimizer, lossFn) = CreateFrameParitySetup();
        float[] loaderLosses;
        float loaderWeight;
        float loaderBias;
        using (var loaderLoop = new TrainingLoop<float>(loaderModel, loader, lossFn, loaderOptimizer, epochs: 6))
        {
            loaderLosses = loaderLoop.Run().Epochs.Select(e => e.Loss).ToArray();
            loaderWeight = loaderModel.Weight!.Tensor[0];
            loaderBias = loaderModel.Bias!.Tensor[0];
        }

        var (frameModel, frameOptimizer, frameLossFn) = CreateFrameParitySetup();
        using var frameLoop = new TrainingLoop<float>(frameModel, frameBatches, ["f1"], "label", frameLossFn, frameOptimizer, epochs: 6);
        var frameResult = frameLoop.Run();

        Assert.That(frameResult.Epochs.Select(e => e.Loss).ToArray(), Is.EqualTo(loaderLosses));
        Assert.That(frameResult.Epochs[0].Batches, Is.EqualTo(4));
        Assert.That(frameModel.Weight!.Tensor[0], Is.EqualTo(loaderWeight));
        Assert.That(frameModel.Bias!.Tensor[0], Is.EqualTo(loaderBias));
    }

    [Test]
    public void TrainingLoop_FrameBatches_PerEpochProvider_MatchesSeededDataLoader()
    {
        const int seed = 42;
        const int batchSize = 6;
        var frame = CreateTestFrame(24);
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, batchSize, shuffle: true, seed: seed);

        var (loaderModel, loaderOptimizer, lossFn) = CreateFrameParitySetup();
        float[] loaderLosses;
        float loaderWeight;
        using (var loaderLoop = new TrainingLoop<float>(loaderModel, loader, lossFn, loaderOptimizer, epochs: 5))
        {
            loaderLosses = loaderLoop.Run().Epochs.Select(e => e.Loss).ToArray();
            loaderWeight = loaderModel.Weight!.Tensor[0];
        }

        var (frameModel, frameOptimizer, frameLossFn) = CreateFrameParitySetup();
        using var frameLoop = new TrainingLoop<float>(
            frameModel,
            epoch => frame.Shuffle(seed + epoch).Batch(batchSize),
            ["f1"], "label", frameLossFn, frameOptimizer, epochs: 5);
        var frameResult = frameLoop.Run();

        Assert.That(frameResult.Epochs.Select(e => e.Loss).ToArray(), Is.EqualTo(loaderLosses));
        Assert.That(frameModel.Weight!.Tensor[0], Is.EqualTo(loaderWeight));
    }

    [Test]
    public void TrainingLoop_FrameBatches_SameSeed_ReproducibleLossCurves()
    {
        var frame = CreateTestFrame(20);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);

        float[] RunWithSeed(int seed)
        {
            var (model, optimizer, fn) = CreateFrameParitySetup();
            using (model)
            using (var loop = new TrainingLoop<float>(
                model,
                epoch => frame.Shuffle(seed + epoch).Batch(5),
                ["f1"], "label", fn, optimizer, epochs: 4))
                return loop.Run().Epochs.Select(e => e.Loss).ToArray();
        }

        var first = RunWithSeed(7);
        var second = RunWithSeed(7);
        var other = RunWithSeed(8);

        Assert.That(second, Is.EqualTo(first));
        Assert.That(other, Is.Not.EqualTo(first));
    }

    [Test]
    public void TrainingLoop_FrameBatches_MultipleFeaturesAndLabels_MatchesDataLoader()
    {
        int rows = 12;
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create(Enumerable.Range(0, rows).Select(i => (float)i).ToArray())),
            ("f2", NivaraColumn.Create(Enumerable.Range(0, rows).Select(i => (float)(2 * i)).ToArray())),
            ("l1", NivaraColumn.Create(Enumerable.Range(0, rows).Select(i => (float)(2 * i + 1)).ToArray())),
            ("l2", NivaraColumn.Create(Enumerable.Range(0, rows).Select(i => (float)(3 * i + 2)).ToArray())));
        var dataset = new TensorDataset<float>(frame, ["f1", "f2"], ["l1", "l2"]);
        var loader = new DataLoader<float>(dataset, 4, shuffle: false);

        var (loaderModel, loaderOptimizer, lossFn) = CreateFrameParitySetup(2, 2);
        float[] loaderLosses;
        using (var loaderLoop = new TrainingLoop<float>(loaderModel, loader, lossFn, loaderOptimizer, epochs: 4))
            loaderLosses = loaderLoop.Run().Epochs.Select(e => e.Loss).ToArray();

        var (frameModel, frameOptimizer, frameLossFn) = CreateFrameParitySetup(2, 2);
        using var frameLoop = new TrainingLoop<float>(
            frameModel, frame.Chunk(4), ["f1", "f2"], ["l1", "l2"], frameLossFn, frameOptimizer, epochs: 4);
        var frameResult = frameLoop.Run();

        Assert.That(frameResult.Epochs.Select(e => e.Loss).ToArray(), Is.EqualTo(loaderLosses));
    }

    [Test]
    public void TrainingLoop_FrameBatches_NullInFeatureColumn_ThrowsAutoGradException()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.CreateFromNullable(new float?[] { 1f, null, 3f, 4f })),
            ("label", NivaraColumn.Create([1f, 2f, 3f, 4f])));
        var (model, optimizer, lossFn) = CreateFrameParitySetup();
        using (model)
        using (var loop = new TrainingLoop<float>(model, frame.Chunk(2), ["f1"], "label", lossFn, optimizer, epochs: 1))
            Assert.That(() => loop.Run(), Throws.TypeOf<AutoGradException>());
    }

    [Test]
    public void TrainingLoop_FrameBatches_NullInLabelColumn_ThrowsAutoGradException()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn.Create([1f, 2f, 3f, 4f])),
            ("label", NivaraColumn.CreateFromNullable(new float?[] { 1f, 2f, null, 4f })));
        var (model, optimizer, lossFn) = CreateFrameParitySetup();
        using (model)
        using (var loop = new TrainingLoop<float>(model, frame.Chunk(2), ["f1"], "label", lossFn, optimizer, epochs: 1))
            Assert.That(() => loop.Run(), Throws.TypeOf<AutoGradException>());
    }

    [Test]
    public void TrainingLoop_FrameBatches_LoaderPropertyThrows()
    {
        var frame = CreateTestFrame(6);
        var (model, optimizer, lossFn) = CreateFrameParitySetup();
        using (model)
        using (var loop = new TrainingLoop<float>(model, frame.Chunk(3), ["f1"], "label", lossFn, optimizer, epochs: 1))
            Assert.That(() => loop.Loader, Throws.InvalidOperationException);
    }

    [Test]
    public void TrainingLoop_FrameBatches_InvalidArguments_Throw()
    {
        var frame = CreateTestFrame(6);
        var (model, optimizer, lossFn) = CreateFrameParitySetup();
        using (model)
        {
            Assert.That(() => new TrainingLoop<float>(model, (IEnumerable<NivaraFrame>)null!, ["f1"], "label", lossFn, optimizer, 1),
                Throws.ArgumentNullException);
            Assert.That(() => new TrainingLoop<float>(model, (Func<int, IEnumerable<NivaraFrame>>)null!, ["f1"], "label", lossFn, optimizer, 1),
                Throws.ArgumentNullException);
            Assert.That(() => new TrainingLoop<float>(model, frame.Chunk(3), [], "label", lossFn, optimizer, 1),
                Throws.ArgumentException);
            Assert.That(() => new TrainingLoop<float>(model, frame.Chunk(3), ["f1"], [], lossFn, optimizer, 1),
                Throws.ArgumentException);
        }
    }
}
