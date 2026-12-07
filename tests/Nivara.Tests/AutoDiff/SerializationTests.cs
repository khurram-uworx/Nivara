using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Training;
using Nivara.AutoDiff.Utilities;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class SerializationTests
{
    static readonly string TestDir = Path.Combine(Path.GetTempPath(), "nivara_serialization_tests");

    [OneTimeSetUp]
    public void Setup() => Directory.CreateDirectory(TestDir);

    [OneTimeTearDown]
    public void Cleanup()
    {
        if (Directory.Exists(TestDir))
            Directory.Delete(TestDir, recursive: true);
    }

    [Test]
    public void SaveLoad_LinearFloat_RoundTrip()
    {
        var model = new Linear<float>(4, 3);
        var path = Path.Combine(TestDir, "linear_float.json");

        ModelSerializer.Save(model, path);

        var loaded = new Linear<float>(4, 3);
        ModelSerializer.Load(loaded, path);

        Assert.That(model.Weight!.Tensor.Length, Is.EqualTo(loaded.Weight!.Tensor.Length));
        for (int i = 0; i < model.Weight!.Tensor.Length; i++)
            Assert.That(loaded.Weight!.Tensor[i], Is.EqualTo(model.Weight!.Tensor[i]).Within(1e-6f));

        Assert.That(model.Bias, Is.Not.Null);
        Assert.That(loaded.Bias, Is.Not.Null);
        for (int i = 0; i < model.Bias!.Tensor.Length; i++)
            Assert.That(loaded.Bias!.Tensor[i], Is.EqualTo(model.Bias!.Tensor[i]).Within(1e-6f));

        File.Delete(path);
    }

    [Test]
    public void SaveLoad_LinearDouble_RoundTrip()
    {
        var model = new Linear<double>(3, 2);
        var path = Path.Combine(TestDir, "linear_double.json");

        ModelSerializer.Save(model, path);

        var loaded = new Linear<double>(3, 2);
        ModelSerializer.Load(loaded, path);

        for (int i = 0; i < model.Weight!.Tensor.Length; i++)
            Assert.That(loaded.Weight!.Tensor[i], Is.EqualTo(model.Weight!.Tensor[i]).Within(1e-12));

        File.Delete(path);
    }

    [Test]
    public void SaveLoad_MultiLayerModel_RoundTrip()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn<float>.Create([1f, 2f, 3f, 4f])),
            ("f2", NivaraColumn<float>.Create([5f, 6f, 7f, 8f])),
            ("label", NivaraColumn<float>.Create([10f, 20f, 30f, 40f])));

        using var model = new Linear<float>(2, 1);
        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);

        var dataset = new TensorDataset<float>(frame, ["f1", "f2"], "label");
        var loader = new DataLoader<float>(dataset, 4, shuffle: false);
        using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 5);
        loop.Run();

        var path = Path.Combine(TestDir, "trained_model.json");
        ModelSerializer.Save(model, path);

        var loaded = new Linear<float>(2, 1);
        ModelSerializer.Load(loaded, path);

        for (int i = 0; i < model.Weight!.Tensor.Length; i++)
            Assert.That(loaded.Weight!.Tensor[i], Is.EqualTo(model.Weight!.Tensor[i]).Within(1e-6f));

        File.Delete(path);
    }

    [Test]
    public void SaveCheckpoint_RoundTrip()
    {
        using var model = new Linear<float>(2, 1);
        var path = Path.Combine(TestDir, "checkpoint.json");
        var epoch = new EpochResult<float>(10, 0.123f, TimeSpan.FromSeconds(1.5), 5);

        ModelSerializer.SaveCheckpoint(model, epoch, path);

        var checkpoint = ModelSerializer.LoadCheckpoint<float>(path);

        Assert.That(checkpoint.Epoch, Is.EqualTo(10));
        Assert.That(checkpoint.Loss, Is.EqualTo(0.123).Within(1e-6));
        Assert.That(checkpoint.Parameters.Count, Is.EqualTo(2));
        Assert.That(checkpoint.Parameters.ContainsKey("Weight"), Is.True);
        Assert.That(checkpoint.Parameters.ContainsKey("Bias"), Is.True);

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_CheckpointValues()
    {
        using var model = new Linear<float>(3, 2);
        var path = Path.Combine(TestDir, "checkpoint_values.json");
        var epoch = new EpochResult<float>(5, 0.5f, TimeSpan.FromSeconds(2), 3);

        ModelSerializer.SaveCheckpoint(model, epoch, path);

        var checkpoint = ModelSerializer.LoadCheckpoint<float>(path);

        var weightData = checkpoint.Parameters["Weight"];
        Assert.That(weightData.Shape, Is.EqualTo(model.Weight!.Tensor.Shape));
        Assert.That(weightData.Values.Length, Is.EqualTo(model.Weight!.Tensor.Length));

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_Continue_ResumesEpochNumbering()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn<float>.Create([1f, 2f, 3f, 4f])),
            ("f2", NivaraColumn<float>.Create([5f, 6f, 7f, 8f])),
            ("label", NivaraColumn<float>.Create([10f, 20f, 30f, 40f])));

        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) => new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);

        var dataset = new TensorDataset<float>(frame, ["f1", "f2"], "label");
        var loader = new DataLoader<float>(dataset, 4, shuffle: false);

        var path = Path.Combine(TestDir, "checkpoint_resume.json");
        using (var model = new Linear<float>(2, 1))
        {
            var optimizer = new SGD<float>(0.01f);
            optimizer.AddParameterGroup(model.GetParameters().Values, 0.01f);
            using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 5);
            loop.Run();
            loop.SaveCheckpoint(path, epoch: 5, loss: 0.25f);
        }

        using var resumedModel = new Linear<float>(2, 1);
        var resumed = new SGD<float>(0.01f);
        resumed.AddParameterGroup(resumedModel.GetParameters().Values, 0.01f);
        using var resumedLoop = new TrainingLoop<float>(resumedModel, loader, lossFn, resumed, epochs: 5);
        resumedLoop.LoadCheckpoint(path);

        var result = resumedLoop.Continue(additionalEpochs: 2);

        Assert.That(result.Epochs[0].Epoch, Is.EqualTo(6));
        Assert.That(result.Epochs[1].Epoch, Is.EqualTo(7));
        Assert.That(resumedLoop.MaxEpoch, Is.EqualTo(7));

        File.Delete(path);
    }

    [Test]
    public void StateDict_LoadStateDict_RoundTrip()
    {
        using var source = new Linear<float>(2, 3);
        using var target = new Linear<float>(2, 3);

        source.GetParameters()["Weight"].Tensor =
            ReverseGradTensor<float>.FromMatrix([1f, 2f, 3f, 4f, 5f, 6f], 3, 2, requiresGrad: true);
        source.GetParameters()["Bias"].Tensor =
            ReverseGradTensor<float>.FromMatrix([7f, 8f, 9f], 1, 3, requiresGrad: true);

        target.LoadStateDict(source.StateDict(), strict: true);

        Assert.That(target.Weight!.Tensor.Shape, Is.EqualTo(source.Weight!.Tensor.Shape));
        for (int i = 0; i < source.Weight!.Tensor.Length; i++)
            Assert.That(target.Weight!.Tensor[i], Is.EqualTo(source.Weight!.Tensor[i]).Within(1e-6f));

        Assert.That(target.Bias, Is.Not.Null);
        for (int i = 0; i < source.Bias!.Tensor.Length; i++)
            Assert.That(target.Bias!.Tensor[i], Is.EqualTo(source.Bias!.Tensor[i]).Within(1e-6f));
    }

    [Test]
    public void LoadStateDict_PartialLoad_LeavesMissingParametersUnchanged()
    {
        using var source = new Linear<float>(2, 2);
        using var target = new Linear<float>(2, 2);

        source.GetParameters()["Weight"].Tensor =
            ReverseGradTensor<float>.FromMatrix([1f, 2f, 3f, 4f], 2, 2, requiresGrad: true);
        source.GetParameters()["Bias"].Tensor =
            ReverseGradTensor<float>.FromMatrix([5f, 6f], 1, 2, requiresGrad: true);
        target.GetParameters()["Bias"].Tensor =
            ReverseGradTensor<float>.FromMatrix([10f, 20f], 1, 2, requiresGrad: true);

        var state = source.StateDict();
        state.Remove("Bias");

        target.LoadStateDict(state);

        for (int i = 0; i < source.Weight!.Tensor.Length; i++)
            Assert.That(target.Weight!.Tensor[i], Is.EqualTo(source.Weight!.Tensor[i]).Within(1e-6f));

        Assert.That(target.Bias, Is.Not.Null);
        Assert.That(target.Bias!.Tensor[0], Is.EqualTo(10f).Within(1e-6f));
        Assert.That(target.Bias!.Tensor[1], Is.EqualTo(20f).Within(1e-6f));
    }

    [Test]
    public void LoadStateDict_StrictMissingParameter_Throws()
    {
        using var source = new Linear<float>(2, 2);
        using var target = new Linear<float>(2, 2);

        var state = source.StateDict();
        state.Remove("Bias");

        Assert.Throws<InvalidOperationException>(() =>
            target.LoadStateDict(state, strict: true));
    }

    [Test]
    public void LoadStateDict_ShapeMismatch_Throws()
    {
        using var source = new Linear<float>(3, 2);
        using var target = new Linear<float>(2, 2);

        Assert.Throws<InvalidOperationException>(() =>
            target.LoadStateDict(source.StateDict()));
    }

    [Test]
    public void StateDictBytes_RoundTrip()
    {
        using var model = new Linear<float>(2, 2);
        model.GetParameters()["Weight"].Tensor =
            ReverseGradTensor<float>.FromMatrix([1f, 2f, 3f, 4f], 2, 2, requiresGrad: true);

        var bytes = ModelSerializer.StateDictToBytes(model.StateDict());
        var restored = ModelSerializer.StateDictFromBytes<float>(bytes, requiresGrad: true);

        Assert.That(restored.Keys, Does.Contain("Weight"));
        Assert.That(restored["Weight"].RequiresGrad, Is.True);
        Assert.That(restored["Weight"].Shape, Is.EqualTo(model.Weight!.Tensor.Shape));
        for (int i = 0; i < model.Weight!.Tensor.Length; i++)
            Assert.That(restored["Weight"][i], Is.EqualTo(model.Weight!.Tensor[i]).Within(1e-6f));
    }

    [Test]
    public void Load_DifferentParameterNames_Throws()
    {
        using var model = new Linear<float>(3, 2);
        var path = Path.Combine(TestDir, "mismatch.json");
        ModelSerializer.Save(model, path);

        // Linear<float>(2, 3) has Weight[3,2] and Bias[1,3] vs Weight[2,3] and Bias[1,2]
        var differentModel = new Linear<float>(4, 1);

        Assert.Throws<InvalidOperationException>(() =>
            ModelSerializer.Load(differentModel, path));

        File.Delete(path);
    }

    [Test]
    public void Load_NonexistentFile_Throws()
    {
        using var model = new Linear<float>(2, 1);

        Assert.Throws<FileNotFoundException>(() =>
            ModelSerializer.Load(model, "nonexistent.json"));
    }

    [Test]
    public void LoadCheckpoint_NonexistentFile_Throws()
    {
        Assert.Throws<FileNotFoundException>(() =>
            ModelSerializer.LoadCheckpoint<float>("nonexistent.json"));
    }

    [Test]
    public void Save_NullModel_Throws()
    {
        Assert.Throws<ArgumentNullException>(() =>
            ModelSerializer.Save<float>(null!, "path.json"));
    }

    [Test]
    public void Save_NullPath_Throws()
    {
        using var model = new Linear<float>(2, 1);

        Assert.Throws<ArgumentNullException>(() =>
            ModelSerializer.Save(model, null!));
    }

    [Test]
    public void SaveCheckpoint_NullModel_Throws()
    {
        var epoch = new EpochResult<float>(1, 0f, TimeSpan.Zero, 0);
        Assert.Throws<ArgumentNullException>(() =>
            ModelSerializer.SaveCheckpoint<float>(null!, epoch, "path.json"));
    }

    [Test]
    public void SaveCheckpoint_NullEpoch_Throws()
    {
        using var model = new Linear<float>(2, 1);
        Assert.Throws<ArgumentNullException>(() =>
            ModelSerializer.SaveCheckpoint(model, null!, "path.json"));
    }

    [Test]
    public void Save_FileContainsCorrectFormat()
    {
        using var model = new Linear<float>(2, 1);
        var path = Path.Combine(TestDir, "format_check.nva");

        ModelSerializer.Save(model, path);
        var bytes = File.ReadAllBytes(path);
        var json = System.Text.Encoding.UTF8.GetString(bytes);

        Assert.That(json, Does.Contain("\"format\":\"nivara\""));
        Assert.That(json, Does.Contain("\"kind\":\"checkpoint\""));
        Assert.That(json, Does.Contain("\"version\":1"));
        Assert.That(json, Does.Contain("Weight"));
        Assert.That(json, Does.Contain("Bias"));
        Assert.That(json, Does.Contain("shape"));
        Assert.That(json, Does.Not.Contain("nivara-training-v1"));
        Assert.That(json, Does.Not.Contain("\"Data\""));
        Assert.That(json, Does.Not.Contain("HasNulls"));
        Assert.That(json, Does.Not.Contain("NullMask"));

        File.Delete(path);
    }

    [Test]
    public void SaveCheckpoint_FileContainsCorrectFormat()
    {
        using var model = new Linear<float>(2, 1);
        var path = Path.Combine(TestDir, "ckpt_format.nva");
        var epoch = new EpochResult<float>(3, 0.5f, TimeSpan.FromSeconds(1), 2);

        ModelSerializer.SaveCheckpoint(model, epoch, path);
        var bytes = File.ReadAllBytes(path);
        var json = System.Text.Encoding.UTF8.GetString(bytes);

        Assert.That(json, Does.Contain("\"format\":\"nivara\""));
        Assert.That(json, Does.Contain("\"kind\":\"checkpoint\""));
        Assert.That(json, Does.Contain("\"epoch\":3"));
        Assert.That(json, Does.Not.Contain("nivara-training-v1"));

        File.Delete(path);
    }

    [Test]
    public void SaveLoad_Sequential_MultiLayer_RoundTrip()
    {
        using var model = new Sequential<float>(
            new Linear<float>(2, 3),
            new Linear<float>(3, 1));
        var path = Path.Combine(TestDir, "sequential_multilayer.json");

        ModelSerializer.Save(model, path);

        using var loaded = new Sequential<float>(
            new Linear<float>(2, 3),
            new Linear<float>(3, 1));
        ModelSerializer.Load(loaded, path);

        var modelParams = model.Parameters();
        var loadedParams = loaded.Parameters();
        Assert.That(loadedParams.Count, Is.EqualTo(modelParams.Count));

        foreach (var (name, tensor) in modelParams)
        {
            Assert.That(loadedParams.ContainsKey(name), Is.True,
                $"Parameter '{name}' should exist in loaded model");
            for (int i = 0; i < tensor.Length; i++)
                Assert.That(loadedParams[name][i], Is.EqualTo(tensor[i]).Within(1e-6f));
        }

        File.Delete(path);
    }

    [Test]
    public void SaveLoad_NoBiasLinear_RoundTrip()
    {
        var model = new Linear<float>(3, 2, bias: false);
        var path = Path.Combine(TestDir, "no_bias.json");

        ModelSerializer.Save(model, path);

        var loaded = new Linear<float>(3, 2, bias: false);
        ModelSerializer.Load(loaded, path);

        for (int i = 0; i < model.Weight!.Tensor.Length; i++)
            Assert.That(loaded.Weight!.Tensor[i], Is.EqualTo(model.Weight!.Tensor[i]).Within(1e-6f));

        Assert.That(model.Bias, Is.Null);
        Assert.That(loaded.Bias, Is.Null);

        File.Delete(path);
    }

    [Test]
    public void SaveCheckpoint_MixedTrainableLinear_RoundTripsStateAndOptimizer()
    {
        var path = Path.Combine(TestDir, "mixed_checkpoint.json");

        using var model = new Linear<float, BFloat16>(2, 3, weightInitializer: new DeterministicInit<BFloat16>());
        var optimizer = new SGD<float>(0.01f);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        using (GradientUtils.Grad())
        {
            var input = ReverseGradTensor<float>.FromMatrix([1f, 2f, 3f, 4f], 2, 2, requiresGrad: false);
            var target = ReverseGradTensor<float>.FromMatrix([1f, 0f, 0f, 0f, 1f, 0f], 2, 3, requiresGrad: false);
            var output = model.Forward(input);
            var diff = output - target;
            var loss = ReverseGradOperations.Sum(diff * diff);
            GradientUtils.ZeroGrad(model.Parameters().Values);
            loss.Backward();
        }

        optimizer.Step();
        optimizer.ZeroGrad();

        var masterBefore = model.GetParameters()["Weight"].Tensor;
        var masterSnapshot = new float[masterBefore.Length];
        masterBefore.Data.CopyTo(masterSnapshot, 0f);

        var nativeBefore = model.Weight!.Tensor;
        var nativeSnapshot = new BFloat16[nativeBefore.Length];
        nativeBefore.Data.CopyTo(nativeSnapshot, BFloat16.Zero);

        var optimizerState = optimizer.StateDict();
        var epoch = new EpochResult<float>(7, 1.25f, TimeSpan.FromSeconds(0.5), 3);
        ModelSerializer.SaveCheckpoint(model, epoch, path, optimizerState);

        var checkpoint = ModelSerializer.LoadCheckpoint<float>(path);

        Assert.That(checkpoint.Epoch, Is.EqualTo(7));
        Assert.That(checkpoint.Loss, Is.EqualTo(1.25).Within(1e-6));
        Assert.That(checkpoint.Parameters["Weight"].Role, Is.EqualTo("trainableMixedMaster"));
        Assert.That(checkpoint.Parameters["Weight"].Native, Is.Not.Null);
        Assert.That(checkpoint.Parameters["Weight"].Native!.DType, Is.EqualTo(nameof(BFloat16)));

        using var loaded = new Linear<float, BFloat16>(2, 3, weightInitializer: new DeterministicInit<BFloat16>());
        var loadedOptimizer = new SGD<float>(0.01f);
        loadedOptimizer.AddParameterGroup(loaded.GetParameters().Values);

        loaded.LoadStateDict(checkpoint.Parameters.ToDictionary(
            kv => kv.Key,
            kv => new ReverseGradTensor<float>(
                NivaraColumn<float>.CreateFromOwnedArray(kv.Value.Values),
                requiresGrad: kv.Value.RequiresGrad,
                kv.Value.Shape)));
        loadedOptimizer.LoadStateDict(new Dictionary<string, float[]>(checkpoint.OptimizerState));

        var loadedMaster = loaded.GetParameters()["Weight"].Tensor;
        for (int i = 0; i < masterSnapshot.Length; i++)
            Assert.That(loadedMaster[i], Is.EqualTo(masterSnapshot[i]).Within(1e-6f));

        var loadedNative = loaded.Weight!.Tensor;
        for (int i = 0; i < nativeSnapshot.Length; i++)
            Assert.That(float.CreateChecked(loadedNative[i]), Is.EqualTo(float.CreateChecked(nativeSnapshot[i])).Within(1e-3f));

        foreach (var (key, value) in optimizerState)
        {
            Assert.That(checkpoint.OptimizerState.ContainsKey(key), Is.True);
            Assert.That(checkpoint.OptimizerState[key], Is.EqualTo(value));
        }

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_MalformedFormat_ThrowsActionableError()
    {
        var path = Path.Combine(TestDir, "malformed_format.nva");
        File.WriteAllBytes(path, MakeEnvelope("{\"format\":\"wrong\",\"kind\":\"checkpoint\",\"version\":1,\"modelDType\":\"Single\",\"parameters\":[],\"optimizerState\":[]}"));

        var ex = Assert.Throws<InvalidOperationException>(() => ModelSerializer.LoadCheckpoint<float>(path));
        Assert.That(ex!.Message, Does.Contain("Unsupported artifact format").Or.Contain("format"));

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_MalformedPayload_ThrowsActionableError()
    {
        var path = Path.Combine(TestDir, "malformed_payload.nva");
        // Valid-ish length prefix but invalid JSON manifest payload.
        File.WriteAllBytes(path, MakeEnvelope("{not json"));

        var ex = Assert.Throws<InvalidOperationException>(() => ModelSerializer.LoadCheckpoint<float>(path));
        Assert.That(ex!.Message, Does.Contain("manifest").IgnoreCase.Or.Contain("Invalid Nivara artifact").IgnoreCase);

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_ShapeMismatch_ThrowsActionableError()
    {
        var path = Path.Combine(TestDir, "shape_mismatch.nva");
        // Shape says [2,2] (4 floats = 16 bytes) but block stores only 2 floats (8 bytes).
        var payload = new byte[] { 0, 0, 128, 63, 0, 0, 0, 64 };
        var manifest = "{" +
            "\"format\":\"nivara\",\"kind\":\"checkpoint\",\"version\":1,\"modelDType\":\"Single\",\"epoch\":1,\"loss\":0.1," +
            "\"parameters\":[{" +
            "\"name\":\"Weight\",\"role\":\"parameter\",\"requiresGrad\":true,\"dtype\":\"Single\",\"shape\":[2,2]," +
            "\"block\":{\"offset\":0,\"length\":8,\"encoding\":\"single\",\"compression\":\"none\",\"checksum\":\"0f0e2d2e\"}" +
            "}],\"optimizerState\":[]}";
        File.WriteAllBytes(path, MakeEnvelope(manifest, payload));

        var ex = Assert.Throws<InvalidOperationException>(() => ModelSerializer.LoadCheckpoint<float>(path));
        Assert.That(ex!.Message, Does.Contain("size mismatch").IgnoreCase.Or.Contain("does not match").IgnoreCase);

        File.Delete(path);
    }

    [Test]
    public void LoadCheckpoint_MissingMetadata_ThrowsActionableError()
    {
        var path = Path.Combine(TestDir, "missing_metadata.nva");
        var payload = new byte[] { 0, 0, 128, 63, 0, 0, 0, 64 };
        var manifest = "{" +
            "\"format\":\"nivara\",\"kind\":\"checkpoint\",\"version\":1,\"modelDType\":\"Single\",\"epoch\":1,\"loss\":0.1," +
            "\"parameters\":[{" +
            "\"name\":\"Weight\",\"role\":\"\",\"requiresGrad\":true,\"dtype\":\"Single\",\"shape\":[2]," +
            "\"block\":{\"offset\":0,\"length\":8,\"encoding\":\"single\",\"compression\":\"none\",\"checksum\":\"0f0e2d2e\"}" +
            "}],\"optimizerState\":[]}";
        File.WriteAllBytes(path, MakeEnvelope(manifest, payload));

        var ex = Assert.Throws<InvalidOperationException>(() => ModelSerializer.LoadCheckpoint<float>(path));
        Assert.That(ex!.Message, Does.Contain("role").IgnoreCase);

        File.Delete(path);
    }

    [Test]
    public void SaveMergedModel_LoadMergedModel_RoundTripsStateDict()
    {
        var path = Path.Combine(TestDir, "merged.nva");

        var a = ReverseGradTensor<float>.FromArray([1.0f, 2.0f, 3.0f, 4.0f], requiresGrad: false);
        var b = ReverseGradTensor<float>.FromArray([5.0f, 6.0f], requiresGrad: false);
        var state = new Dictionary<string, ReverseGradTensor<float>>
        {
            ["w0"] = a,
            ["w1"] = b
        };

        ModelSerializer.SaveMergedModel(state, path, baseModelId: "test-model", sourceAdapter: "adapter.nva");
        var loaded = ModelSerializer.LoadMergedModel<float>(path);

        Assert.That(loaded.BaseModelId, Is.EqualTo("test-model"));
        Assert.That(loaded.SourceAdapter, Is.EqualTo("adapter.nva"));
        Assert.That(loaded.StateDict.Count, Is.EqualTo(2));
        Assert.That(System.Linq.Enumerable.ToArray(loaded.StateDict["w0"].Data), Is.EqualTo(new[] { 1.0f, 2.0f, 3.0f, 4.0f }));
        Assert.That(System.Linq.Enumerable.ToArray(loaded.StateDict["w1"].Data), Is.EqualTo(new[] { 5.0f, 6.0f }));

        File.Delete(path);
    }

    [Test]
    public void LoadMergedModel_WrongKind_ThrowsActionableError()
    {
        var path = Path.Combine(TestDir, "wrong_kind_merged.nva");
        var payload = new byte[] { 0, 0, 128, 63 };
        var manifest = "{" +
            "\"format\":\"nivara\",\"kind\":\"checkpoint\",\"version\":1,\"baseModelId\":\"m\",\"dtype\":\"Single\",\"tensors\":[" +
            "{\"name\":\"w\",\"dtype\":\"Single\",\"shape\":[1],\"block\":{\"offset\":0,\"length\":4,\"encoding\":\"float32\",\"compression\":\"none\",\"checksum\":\"0f0e2d2e\"}}" +
            "]}";
        File.WriteAllBytes(path, MakeEnvelope(manifest, payload));

        var ex = Assert.Throws<InvalidOperationException>(() => ModelSerializer.LoadMergedModel<float>(path));
        Assert.That(ex!.Message, Does.Contain("kind").IgnoreCase);

        File.Delete(path);
    }

    static byte[] MakeEnvelope(string manifestJson, byte[]? payload = null)
    {
        var manifest = System.Text.Encoding.UTF8.GetBytes(manifestJson);
        using var ms = new MemoryStream();
        ms.Write(BitConverter.GetBytes((ulong)manifest.Length));
        ms.Write(manifest);
        if (payload != null)
            ms.Write(payload);
        return ms.ToArray();
    }
}
