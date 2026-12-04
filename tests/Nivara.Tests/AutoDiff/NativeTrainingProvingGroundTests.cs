using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Training;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Silk;
using NivaraFineTuning;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class NativeTrainingProvingGroundTests
{
    [Test]
    public void LoRASft_NativeBaseCpu_Smoke_TrainSaveLoadResume_PreservesNativeSemantics()
    {
        const int vocabSize = 32;
        const int hidden = 16;
        const int layers = 1;
        const int heads = 2;
        const int kvHeads = 2;
        const int intermediate = 32;
        const int maxPos = 32;

        using var model = new LlamaForCausalLM<float, BFloat16>(
            vocabSize, hidden, layers, heads, kvHeads, intermediate,
            rmsNormEps: 1e-5f, maxPositionEmbeddings: maxPos, ropeTheta: 10000f,
            tieWordEmbeddings: true, qkvBias: false);
        model.Freeze();

        var baseEmbedSnapshot = SnapshotTensor(model.Embed.Weight!.Tensor);
        Assert.That(baseEmbedSnapshot.Length, Is.GreaterThan(0));

        var trainTok = CreateTokenizedExamples(vocabSize, count: 4, seqLen: 8, promptTokens: 4);
        var valTok = CreateTokenizedExamples(vocabSize, count: 2, seqLen: 8, promptTokens: 4, seedOffset: 100);

        var outDir = Path.Combine(Path.GetTempPath(), $"nivara_lora_pg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(outDir);
        var trainingCheckpointPath = Path.Combine(outDir, "training_checkpoint.json");

        try
        {
            var options = new WorklogLoraSftOptions
            {
                ModelDir = outDir,
                TrainPath = "unused-train.jsonl",
                ValPath = "unused-val.jsonl",
                OutputDir = outDir,
                Template = "qwen",
                Rank = 2,
                Alpha = 4f,
                Targets = LlamaLoRATarget.Q | LlamaLoRATarget.V,
                LearningRate = 1e-3f,
                Epochs = 2,
                MaxLen = 16,
                Seed = 42,
                LogEvery = 0,
                SaveAdapter = true,
                ComputeWorklogEvalMetrics = false,
                TrainingCheckpointPath = trainingCheckpointPath,
            };

            var result = WorklogLoraSftTrainer.Train<float, BFloat16>(
                options, model, tokenizer: null, trainTok: trainTok, valTok: valTok, valExamples: null);

            Assert.That(result.TrainExamples, Is.EqualTo(trainTok.Count));
            Assert.That(result.ValExamples, Is.EqualTo(valTok.Count));
            Assert.That(result.TrainableParams, Is.GreaterThan(0));
            Assert.That(result.BaseParams, Is.GreaterThan(result.TrainableParams));
            Assert.That(float.IsFinite(result.InitialValLoss), Is.True);
            Assert.That(float.IsFinite(result.BestValLoss), Is.True);
            Assert.That(result.TrainLossPerEpoch, Has.Count.EqualTo(2));
            Assert.That(result.ValLossPerEpoch, Has.Count.EqualTo(2));
            Assert.That(result.TrainLossPerEpoch.All(float.IsFinite), Is.True);
            Assert.That(result.ValLossPerEpoch.All(float.IsFinite), Is.True);
            Assert.That(result.AdapterPath, Is.Not.Null.And.Not.Empty);
            Assert.That(File.Exists(result.AdapterPath!), Is.True);
            Assert.That(result.TrainingCheckpointPath, Is.EqualTo(trainingCheckpointPath));
            Assert.That(File.Exists(trainingCheckpointPath), Is.True);

            // Native-base storage semantics: frozen BF16 base weights remain unchanged.
            var baseEmbedAfter = SnapshotTensor(model.Embed.Weight!.Tensor);
            Assert.That(baseEmbedAfter, Is.EqualTo(baseEmbedSnapshot));

            // LoRA adapters are trainable F32 params managed by the SFT trainer.
            Assert.That(result.TrainableParams, Is.EqualTo(128)); // 2 adapters (Q,V) * rank 2 * (16+16) = 128

            // Adapter bundle save/load round-trip into a fresh same-base model preserves adapted eval loss.
            using var reloadedModel = new LlamaForCausalLM<float, BFloat16>(
                vocabSize, hidden, layers, heads, kvHeads, intermediate,
                rmsNormEps: 1e-5f, maxPositionEmbeddings: maxPos, ropeTheta: 10000f,
                tieWordEmbeddings: true, qkvBias: false);
            reloadedModel.Freeze();
            reloadedModel.LoadStateDict(model.StateDict());
            var reloadedAdapters = reloadedModel.AttachLora(options.Targets, options.Rank, options.Alpha);
            LoadCpuAdapterBundle(result.AdapterPath!, reloadedAdapters);

            float valLossOriginal = EvaluateLoss(model, valTok);
            float valLossReloaded = EvaluateLoss(reloadedModel, valTok);
            Assert.That(valLossReloaded, Is.EqualTo(valLossOriginal).Within(1e-4f));

            // Training checkpoint resume continues training with restored state.
            var resumedOptions = options with
            {
                Epochs = 1,
                ResumeFromTrainingCheckpoint = trainingCheckpointPath,
                TrainingCheckpointPath = trainingCheckpointPath,
                SaveAdapter = false,
            };

            var resumed = WorklogLoraSftTrainer.Train<float, BFloat16>(
                resumedOptions, model, tokenizer: null, trainTok: trainTok, valTok: valTok, valExamples: null);

            Assert.That(resumed.ResumedFromEpoch, Is.EqualTo(2));
            Assert.That(resumed.TrainLossPerEpoch, Has.Count.EqualTo(3));
            Assert.That(resumed.ValLossPerEpoch, Has.Count.EqualTo(3));
            Assert.That(resumed.TrainLossPerEpoch.All(float.IsFinite), Is.True);
            Assert.That(resumed.ValLossPerEpoch.All(float.IsFinite), Is.True);
            Assert.That(float.IsFinite(resumed.BestValLoss), Is.True);
        }
        finally
        {
            try { if (Directory.Exists(outDir)) Directory.Delete(outDir, recursive: true); }
            catch { /* best effort */ }
        }
    }

    [Test]
    public void TrainableNative_NonLoRA_Smoke_UpdatesMasterSyncsNative_AndResumesCheckpoint()
    {
        var frame = NivaraFrame.Create(
            ("f1", NivaraColumn<float>.Create([0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f])),
            ("label", NivaraColumn<float>.Create([1f, 3f, 5f, 7f, 9f, 11f, 13f, 15f])));
        var dataset = new TensorDataset<float>(frame, ["f1"], "label");
        var loader = new DataLoader<float>(dataset, 4, shuffle: false);

        var lossFn = (ReverseGradTensor<float> pred, ReverseGradTensor<float> tgt) =>
            new MSELoss<float>(Reduction.Sum).Forward(pred, tgt);
        var path = Path.Combine(Path.GetTempPath(), $"nivara_trainable_native_pg_{Guid.NewGuid():N}.json");

        try
        {
            float[] masterAfterSave;
            BFloat16[] nativeAfterSave;
            int epochAfterSave;
            float lossAfterSave;

            using (var model = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>()))
            {
                var optimizer = new SGD<float>(0.001f);
                optimizer.AddParameterGroup(model.GetParameters().Values, 0.001f);

                var masterBefore = SnapshotTensor(model.GetParameters()["Weight"].Tensor);
                var nativeBefore = SnapshotTensor(model.Weight!.Tensor);

                using var loop = new TrainingLoop<float>(model, loader, lossFn, optimizer, epochs: 5);
                var result = loop.Run();

                Assert.That(result.Epochs.All(e => float.IsFinite(e.Loss)), Is.True);
                Assert.That(result.Epochs[^1].Loss, Is.LessThan(result.Epochs[0].Loss));

                masterAfterSave = SnapshotTensor(model.GetParameters()["Weight"].Tensor);
                nativeAfterSave = SnapshotTensor(model.Weight!.Tensor);

                Assert.That(masterAfterSave, Is.Not.EqualTo(masterBefore), "Trainable mixed master weights should update.");
                Assert.That(nativeAfterSave, Is.Not.EqualTo(nativeBefore), "Native BF16 storage should be synced after training steps.");

                for (int i = 0; i < masterAfterSave.Length; i++)
                {
                    Assert.That((float)nativeAfterSave[i], Is.EqualTo(masterAfterSave[i]).Within(1e-2f),
                        "Post-step native storage should reflect synced master value (BF16 narrowing tolerance).");
                }

                epochAfterSave = result.Epochs[^1].Epoch;
                lossAfterSave = result.Epochs[^1].Loss;
                loop.SaveCheckpoint(path, epochAfterSave, lossAfterSave);
            }

            using var resumedModel = new Linear<float, BFloat16>(1, 1, weightInitializer: new DeterministicInit<BFloat16>());
            var resumedOptimizer = new SGD<float>(0.001f);
            resumedOptimizer.AddParameterGroup(resumedModel.GetParameters().Values, 0.001f);
            using var resumedLoop = new TrainingLoop<float>(resumedModel, loader, lossFn, resumedOptimizer, epochs: 5);
            resumedLoop.LoadCheckpoint(path);

            var resumedMaster = SnapshotTensor(resumedModel.GetParameters()["Weight"].Tensor);
            var resumedNative = SnapshotTensor(resumedModel.Weight!.Tensor);
            Assert.That(resumedMaster, Is.EqualTo(masterAfterSave).Within(1e-6f));
            for (int i = 0; i < resumedNative.Length; i++)
                Assert.That((float)resumedNative[i], Is.EqualTo((float)nativeAfterSave[i]).Within(1e-3f));

            var continued = resumedLoop.Continue(2);
            Assert.That(continued.Epochs[0].Epoch, Is.EqualTo(epochAfterSave + 1));
            Assert.That(continued.Epochs[^1].Epoch, Is.EqualTo(epochAfterSave + 2));
            Assert.That(continued.Epochs.All(e => float.IsFinite(e.Loss)), Is.True);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    static List<WorklogTokenizedExample> CreateTokenizedExamples(int vocabSize, int count, int seqLen, int promptTokens, int seedOffset = 0)
    {
        var examples = new List<WorklogTokenizedExample>(count);
        for (int e = 0; e < count; e++)
        {
            var input = new int[seqLen];
            var labels = new int[seqLen];
            for (int i = 0; i < seqLen; i++)
            {
                input[i] = (seedOffset + e * 17 + i * 3 + 1) % vocabSize;
                labels[i] = i < promptTokens ? -100 : (seedOffset + e * 13 + i * 5 + 2) % vocabSize;
            }
            int answerTokens = labels.Count(x => x != -100);
            examples.Add(new WorklogTokenizedExample(input, labels, promptTokens, answerTokens));
        }
        return examples;
    }

    static T[] SnapshotTensor<T>(ReverseGradTensor<T> tensor) where T : struct, IFloatingPointIeee754<T>
    {
        var data = new T[tensor.Length];
        tensor.Data.CopyTo(data, default);
        return data;
    }

    static float EvaluateLoss(LlamaForCausalLM<float, BFloat16> model, List<WorklogTokenizedExample> examples)
    {
        model.Eval();
        var lossFn = new CrossEntropyLoss<float>();
        float total = 0f;
        int count = 0;
        foreach (var ex in examples)
        {
            var logits = model.Forward(ex.InputIds);
            var loss = lossFn.Forward(logits, ex.Labels, -100);
            total += float.CreateChecked(loss.Data[0]);
            count++;
        }
        return count > 0 ? total / count : float.NaN;
    }

    static void LoadCpuAdapterBundle(string path, IReadOnlyList<LoRALinear<float, BFloat16>> adapters)
    {
        var bundle = LoraSftAdapterBundle.Load(path);
        if (bundle.Adapters.Length != adapters.Count)
            throw new InvalidOperationException($"Adapter count mismatch: bundle {bundle.Adapters.Length}, model {adapters.Count}.");

        for (int i = 0; i < adapters.Count; i++)
        {
            var entry = bundle.Adapters[i];
            var a = Decode<float>(entry.A);
            var b = Decode<float>(entry.B);
            adapters[i].A.Tensor = ReverseGradTensor<float>.FromMatrix(a, entry.AShape[0], entry.AShape[1], requiresGrad: true);
            adapters[i].B.Tensor = ReverseGradTensor<float>.FromMatrix(b, entry.BShape[0], entry.BShape[1], requiresGrad: true);
        }
    }

    static T[] Decode<T>(string base64) where T : struct, IFloatingPointIeee754<T>
    {
        var bytes = Convert.FromBase64String(base64);
        var arr = new T[bytes.Length / System.Runtime.InteropServices.Marshal.SizeOf<T>()];
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(bytes.AsSpan()).CopyTo(arr);
        return arr;
    }
}
