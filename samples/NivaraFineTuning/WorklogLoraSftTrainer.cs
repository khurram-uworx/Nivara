using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.Samples;
using Nivara.Silk;
using System.Diagnostics;
using System.Numerics;

namespace NivaraFineTuning;

public sealed record WorklogLoraSftOptions
{
    public required string ModelDir { get; init; }
    public required string TrainPath { get; init; }
    public required string ValPath { get; init; }
    public string? OutputDir { get; init; }
    public string Template { get; init; } = "qwen";
    public int Rank { get; init; } = 8;
    public float Alpha { get; init; } = 16f;
    public LlamaLoRATarget Targets { get; init; } = LlamaLoRATarget.Q | LlamaLoRATarget.V;
    public float LearningRate { get; init; } = 2e-4f;
    public int Epochs { get; init; } = 3;
    public int MaxLen { get; init; } = 256;
    public int MaxExamples { get; init; } = 0;
    public int MaxValExamples { get; init; } = 0;
    public int Patience { get; init; } = 0;
    public float MinDelta { get; init; } = 0f;
    public int GradientAccumulationSteps { get; init; } = 1;
    public int Seed { get; init; } = 42;
    public int LogEvery { get; init; } = 10;
    public bool SaveAdapter { get; init; } = true;
    public string BaseModelId { get; init; } = "";
    public bool ComputeWorklogEvalMetrics { get; init; } = false;
    public int EvalMaxNewTokens { get; init; } = 128;
    public int MaxEvalExamples { get; init; } = 0; // 0 = all val examples
    public string? TrainingCheckpointPath { get; init; }
    public string? ResumeFromTrainingCheckpoint { get; init; }
}

public sealed record WorklogLoraSftResult(
    float InitialValLoss,
    float BestValLoss,
    int BestEpoch,
    int TrainExamples,
    int ValExamples,
    int TrainableParams,
    int BaseParams,
    long ElapsedMs,
    string? AdapterPath,
    List<float> TrainLossPerEpoch = default!,
    List<float> ValLossPerEpoch = default!,
    WorklogEvalMetrics? BestValMetrics = null,
    int EvalExamples = 0,
    long EvalElapsedMs = 0,
    string? TrainingCheckpointPath = null,
    int ResumedFromEpoch = 0);

public static class WorklogLoraSftTrainer
{
    public static WorklogLoraSftResult TrainQwenFloatBf16(WorklogLoraSftOptions options)
        => Train<float, BFloat16>(options);

    public static WorklogLoraSftResult TrainSmolLMFloatBf16(WorklogLoraSftOptions options)
        => Train<float, BFloat16>(options);

    public static WorklogLoraSftResult Train<TModel, TWeight>(
        WorklogLoraSftOptions options,
        LlamaForCausalLM<TModel, TWeight>? model = null,
        Gpt2BpeTokenizer? tokenizer = null,
        List<WorklogTokenizedExample>? trainTok = null,
        List<WorklogTokenizedExample>? valTok = null,
        IReadOnlyList<WorklogSftExample>? valExamples = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.MaxLen < 2 || options.MaxLen > 2048)
            throw new ArgumentOutOfRangeException(nameof(options.MaxLen), "MaxLen must be between 2 and 2048.");
        if (options.GradientAccumulationSteps < 1)
            throw new ArgumentOutOfRangeException(nameof(options.GradientAccumulationSteps), "GradientAccumulationSteps must be >= 1.");
        if (options.Patience < 0)
            throw new ArgumentOutOfRangeException(nameof(options.Patience), "Patience must be >= 0.");

        bool ownsModel = model is null;
        if (ownsModel)
        {
            if (!Directory.Exists(options.ModelDir))
                throw new DirectoryNotFoundException($"Model dir not found: {options.ModelDir}");
            Console.WriteLine($"Loading model from {options.ModelDir} ({typeof(TModel).Name}/{typeof(TWeight).Name})...");
            var loaded = LlamaLoader.LoadModel<TModel, TWeight>(options.ModelDir, requiresGrad: false);
            model = loaded.Model;
            tokenizer ??= loaded.Tokenizer;
        }
        model!.Eval();

        Console.WriteLine("Attaching LoRA adapters...");
        var adapters = model.AttachLora(options.Targets, options.Rank, TModel.CreateChecked(options.Alpha));
        // Seed adapter A init for reproducible training given options.Seed.
        var seededInit = new Nivara.AutoDiff.Nn.Initializers.KaimingUniformInitializer<TModel>(options.Seed);
        foreach (var adapter in adapters) seededInit.Initialize(adapter.A);
        int trainable = adapters.Sum(a => a.A.Tensor.Length + a.B.Tensor.Length);
        int baseParams = model.GetParameters().Values.Sum(p => p.Tensor.Length);
        Console.WriteLine($"  Base params: {baseParams:N0}");
        Console.WriteLine($"  Adapters: {adapters.Count}, trainable params: {trainable:N0}");

        IReadOnlyList<WorklogSftExample>? evalValExamples = valExamples;
        if (trainTok is null || valTok is null)
        {
            if (tokenizer is null)
                throw new InvalidOperationException("Tokenizer is required when tokenized examples are not provided.");
            var trainExamples = WorklogSftDataset.LoadJsonl(options.TrainPath);
            var loadedValExamples = WorklogSftDataset.LoadJsonl(options.ValPath);
            if (options.MaxExamples > 0 && trainExamples.Count > options.MaxExamples)
                trainExamples = trainExamples.Take(options.MaxExamples).ToList();
            if (options.MaxValExamples > 0 && loadedValExamples.Count > options.MaxValExamples)
                loadedValExamples = loadedValExamples.Take(options.MaxValExamples).ToList();

            Console.WriteLine($"Tokenizing train={trainExamples.Count}, val={loadedValExamples.Count}, maxLen={options.MaxLen}, template={options.Template}...");
            trainTok = WorklogSftDataset.Tokenize(trainExamples, tokenizer, options.Template, options.MaxLen);
            valTok = WorklogSftDataset.Tokenize(loadedValExamples, tokenizer, options.Template, options.MaxLen);
            evalValExamples ??= loadedValExamples;
        }
        if (trainTok.Count == 0) throw new InvalidOperationException("No train examples after tokenization.");
        if (valTok.Count == 0) throw new InvalidOperationException("No val examples after tokenization.");
        Console.WriteLine($"  Tokenized train={trainTok.Count}, val={valTok.Count}");

        if (options.ComputeWorklogEvalMetrics)
        {
            if (tokenizer is null)
                throw new InvalidOperationException("Tokenizer is required when ComputeWorklogEvalMetrics is enabled.");
            if (evalValExamples is null || evalValExamples.Count == 0)
                throw new InvalidOperationException("Val examples are required when ComputeWorklogEvalMetrics is enabled. Provide valExamples or a val path that can be loaded.");
        }

        Console.WriteLine("  Running initial validation...");

        var optimizer = new AdamW<TModel>(TModel.CreateChecked(options.LearningRate));
        foreach (var adapter in adapters)
        {
            optimizer.AddParameterGroup(new Parameter<TModel>[] { adapter.A, adapter.B });
        }

        var lossFn = new CrossEntropyLoss<TModel>();
        var rng = new Random(options.Seed);

        float initialValLoss = EvaluateLoss(model, lossFn, valTok);
        Console.WriteLine($"Initial val loss: {initialValLoss:F4}");

        float bestValLoss = initialValLoss;
        int bestEpoch = 0;
        int epochsWithoutImprovement = 0;
        List<(string Name, TModel[] Data, int[] Shape)>? bestSnapshot = null;
        var trainLossPerEpoch = new List<float>();
        var valLossPerEpoch = new List<float>();
        int startEpoch = 1;
        int resumedFromEpoch = 0;

        if (!string.IsNullOrWhiteSpace(options.ResumeFromTrainingCheckpoint))
        {
            var checkpoint = LoadTrainingCheckpoint(options.ResumeFromTrainingCheckpoint!);
            RestoreTrainingCheckpoint(checkpoint, optimizer, adapters, out var restoredBest);
            bestSnapshot = restoredBest;
            initialValLoss = checkpoint.InitialValLoss;
            bestValLoss = checkpoint.BestValLoss;
            bestEpoch = checkpoint.BestEpoch;
            epochsWithoutImprovement = checkpoint.EpochsWithoutImprovement;
            trainLossPerEpoch = [.. checkpoint.TrainLossPerEpoch];
            valLossPerEpoch = [.. checkpoint.ValLossPerEpoch];
            resumedFromEpoch = checkpoint.CompletedEpochs;
            startEpoch = checkpoint.CompletedEpochs + 1;

            for (int replay = 0; replay < checkpoint.CompletedEpochs; replay++)
                Shuffle(trainTok, rng);

            Console.WriteLine($"Resumed training checkpoint from {options.ResumeFromTrainingCheckpoint} (completedEpochs={checkpoint.CompletedEpochs}, bestValLoss={bestValLoss:F4}).");
        }

        int endEpoch = resumedFromEpoch + options.Epochs;
        int completedEpochsTotal = resumedFromEpoch;

        var sw = Stopwatch.StartNew();
        for (int epoch = startEpoch; epoch <= endEpoch; epoch++)
        {
            Shuffle(trainTok, rng);
            model.Train();
            float epochLoss = 0f;
            int steps = 0;

            int accumSteps = Math.Max(1, options.GradientAccumulationSteps);
            for (int i = 0; i < trainTok.Count; i++)
            {
                var ex = trainTok[i];
                if (options.LogEvery > 0 && (i + 1) % options.LogEvery == 0)
                    Console.WriteLine($"  epoch {epoch}/{endEpoch} step {i + 1}/{trainTok.Count}: forward...");
                using (Nivara.AutoDiff.Utilities.GradientUtils.Grad())
                {
                    var logits = model.Forward(ex.InputIds); // [L, vocab]
                    var loss = lossFn.Forward(logits, ex.Labels, -100);
                    if (options.LogEvery > 0 && (i + 1) % options.LogEvery == 0)
                        Console.WriteLine($"  epoch {epoch}/{endEpoch} step {i + 1}/{trainTok.Count}: backward (loss={float.CreateChecked(loss.Data[0]):F4})...");
                    loss.Backward();
                    epochLoss += float.CreateChecked(loss.Data[0]);
                    steps++;
                }

                bool stepNow = ((i + 1) % accumSteps == 0) || (i == trainTok.Count - 1);
                if (stepNow)
                {
                    optimizer.Step();
                    optimizer.ZeroGrad();
                }

                if (options.LogEvery > 0 && (i + 1) % options.LogEvery == 0)
                    Console.WriteLine($"  epoch {epoch}/{endEpoch} step {i + 1}/{trainTok.Count} avgLoss={epochLoss / steps:F4}");
            }

            float trainAvg = steps > 0 ? epochLoss / steps : float.NaN;
            float valLoss = EvaluateLoss(model, lossFn, valTok);
            trainLossPerEpoch.Add(trainAvg);
            valLossPerEpoch.Add(valLoss);
            Console.WriteLine($"Epoch {epoch}: trainLoss={trainAvg:F4} valLoss={valLoss:F4}");

            bool improved = valLoss < bestValLoss - options.MinDelta;
            if (improved)
            {
                bestValLoss = valLoss;
                bestEpoch = epoch;
                bestSnapshot = SnapshotAdapters(adapters);
                epochsWithoutImprovement = 0;
            }
            else
            {
                epochsWithoutImprovement++;
            }

            completedEpochsTotal = epoch;

            if (options.Patience > 0 && epochsWithoutImprovement >= options.Patience)
            {
                Console.WriteLine($"Early stopping at epoch {epoch} (patience={options.Patience}).");
                break;
            }
        }
        sw.Stop();

        string? trainingCheckpointPath = options.TrainingCheckpointPath ?? options.ResumeFromTrainingCheckpoint;
        if (!string.IsNullOrWhiteSpace(trainingCheckpointPath))
        {
            SaveTrainingCheckpoint(
                trainingCheckpointPath!,
                options,
                epoch: completedEpochsTotal,
                initialValLoss,
                bestValLoss,
                bestEpoch,
                epochsWithoutImprovement,
                trainLossPerEpoch,
                valLossPerEpoch,
                completedEpochs: completedEpochsTotal,
                optimizer,
                adapters,
                bestSnapshot);
            Console.WriteLine($"Saved training checkpoint to {trainingCheckpointPath}");
        }

        if (bestSnapshot is not null)
            RestoreAdapters(adapters, bestSnapshot);

        WorklogEvalMetrics? bestValMetrics = null;
        int evalExamplesCount = 0;
        long evalElapsedMs = 0;
        if (options.ComputeWorklogEvalMetrics)
        {
            var evalExamples = evalValExamples!;
            if (options.MaxEvalExamples > 0 && evalExamples.Count > options.MaxEvalExamples)
                evalExamples = evalExamples.Take(options.MaxEvalExamples).ToList();

            Console.WriteLine($"Evaluating worklog metrics on {evalExamples.Count} val example(s) (maxNewTokens={options.EvalMaxNewTokens})...");
            var evalSw = Stopwatch.StartNew();
            model.Eval();
            bestValMetrics = WorklogSftGeneration.Evaluate(
                model,
                tokenizer!,
                evalExamples,
                options.Template,
                options.EvalMaxNewTokens);
            evalSw.Stop();
            evalExamplesCount = evalExamples.Count;
            evalElapsedMs = evalSw.ElapsedMilliseconds;
            Console.WriteLine(bestValMetrics.ToReport("Best-checkpoint val eval"));
        }

        string? adapterPath = null;
        if (options.SaveAdapter && !string.IsNullOrWhiteSpace(options.OutputDir))
        {
            Directory.CreateDirectory(options.OutputDir!);
            adapterPath = Path.Combine(options.OutputDir!, "lora_adapters.json");
            SaveAdapters(adapters, adapterPath, options);
            Console.WriteLine($"Saved adapters to {adapterPath}");
        }

        if (ownsModel) model.Dispose();
        return new WorklogLoraSftResult(initialValLoss, bestValLoss, bestEpoch, trainTok.Count, valTok.Count, trainable, baseParams, sw.ElapsedMilliseconds, adapterPath, trainLossPerEpoch, valLossPerEpoch, bestValMetrics, evalExamplesCount, evalElapsedMs, trainingCheckpointPath, resumedFromEpoch);
    }

    static float EvaluateLoss<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        CrossEntropyLoss<TModel> lossFn,
        List<WorklogTokenizedExample> examples)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        model.Eval();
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

    static void Shuffle<T>(IList<T> list, Random rng)
    {
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }

    static List<(string Name, TModel[] Data, int[] Shape)> SnapshotAdapters<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var snap = new List<(string, TModel[], int[])>(adapters.Count * 2);
        for (int i = 0; i < adapters.Count; i++)
        {
            snap.Add(($"adapters.{i}.A", Copy(adapters[i].A.Tensor), adapters[i].A.Tensor.Shape.ToArray()));
            snap.Add(($"adapters.{i}.B", Copy(adapters[i].B.Tensor), adapters[i].B.Tensor.Shape.ToArray()));
        }
        return snap;
    }

    static void RestoreAdapters<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        List<(string Name, TModel[] Data, int[] Shape)> snapshot)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        int idx = 0;
        for (int i = 0; i < adapters.Count; i++)
        {
            var (_, aData, aShape) = snapshot[idx++];
            var (_, bData, bShape) = snapshot[idx++];
            adapters[i].A.Tensor = ReverseGradTensor<TModel>.FromMatrix(aData, aShape[0], aShape[1], requiresGrad: true);
            adapters[i].B.Tensor = ReverseGradTensor<TModel>.FromMatrix(bData, bShape[0], bShape[1], requiresGrad: true);
        }
    }

    static T[] Copy<T>(ReverseGradTensor<T> tensor) where T : struct, IFloatingPointIeee754<T>
    {
        var data = new T[tensor.Length];
        tensor.Data.CopyTo(data, default);
        return data;
    }

    static void SaveAdapters<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        string path,
        WorklogLoraSftOptions options)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var slotMeta = InferSlotMetadata(options.Targets, adapters.Count);
        var slots = adapters.Select((a, i) =>
        {
            var meta = slotMeta[i];
            return new Nivara.AI.LoraAdapterSlotData(
                Index: i,
                Layer: meta.Layer,
                Target: meta.Target,
                InFeatures: a.A.Tensor.Shape[0],
                OutFeatures: a.B.Tensor.Shape[1],
                A: ToFloatArray(Copy(a.A.Tensor)),
                B: ToFloatArray(Copy(a.B.Tensor)));
        }).ToList();

        var baseModelId = string.IsNullOrWhiteSpace(options.BaseModelId)
            ? (string.IsNullOrWhiteSpace(options.ModelDir) ? "unknown" : options.ModelDir)
            : options.BaseModelId;

        Nivara.AI.LoraAdapterIO.Save(
            path,
            baseModelId: baseModelId,
            rank: options.Rank,
            alpha: options.Alpha,
            targets: Nivara.AI.LoraAdapterIO.NormalizeTargets(TargetNames(options.Targets)),
            slots: slots,
            template: options.Template,
            trainableParams: adapters.Sum(a => a.A.Tensor.Length + a.B.Tensor.Length));
    }

    static List<(int Layer, string Target)> InferSlotMetadata(LlamaLoRATarget targets, int adapterCount)
    {
        var perLayer = TargetNames(targets);
        if (perLayer.Length == 0 || adapterCount % perLayer.Length != 0)
            throw new InvalidOperationException($"Cannot infer LoRA slot metadata: adapterCount={adapterCount}, targetsPerLayer={perLayer.Length}.");

        int numLayers = adapterCount / perLayer.Length;
        var result = new List<(int Layer, string Target)>(adapterCount);
        for (int layer = 0; layer < numLayers; layer++)
        {
            foreach (var target in perLayer)
                result.Add((layer, target));
        }

        return result;
    }

    static string[] TargetNames(LlamaLoRATarget targets)
    {
        var names = new List<string>();
        if (targets.HasFlag(LlamaLoRATarget.Q)) names.Add("q");
        if (targets.HasFlag(LlamaLoRATarget.K)) names.Add("k");
        if (targets.HasFlag(LlamaLoRATarget.V)) names.Add("v");
        if (targets.HasFlag(LlamaLoRATarget.O)) names.Add("o");
        if (targets.HasFlag(LlamaLoRATarget.FFN)) { names.Add("gate"); names.Add("up"); names.Add("down"); }
        return names.ToArray();
    }

    static float[] ToFloatArray<T>(T[] values) where T : struct, IFloatingPointIeee754<T>
    {
        if (typeof(T) == typeof(float))
            return (float[])(object)values;
        var result = new float[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = float.CreateChecked(values[i]);
        return result;
    }

    static void SaveTrainingCheckpoint<TModel, TWeight>(
        string path,
        WorklogLoraSftOptions options,
        int epoch,
        float initialValLoss,
        float bestValLoss,
        int bestEpoch,
        int epochsWithoutImprovement,
        List<float> trainLossPerEpoch,
        List<float> valLossPerEpoch,
        int completedEpochs,
        AdamW<TModel> optimizer,
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        List<(string Name, TModel[] Data, int[] Shape)>? bestSnapshot)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var checkpoint = new WorklogLoraTrainingCheckpoint
        {
            Epoch = epoch,
            InitialValLoss = initialValLoss,
            BestValLoss = bestValLoss,
            BestEpoch = bestEpoch,
            EpochsWithoutImprovement = epochsWithoutImprovement,
            TrainLossPerEpoch = [.. trainLossPerEpoch],
            ValLossPerEpoch = [.. valLossPerEpoch],
            Seed = options.Seed,
            CompletedEpochs = completedEpochs,
            OptimizerState = EncodeOptimizerState(optimizer.StateDict()),
            Adapters = SnapshotAdaptersToCheckpointEntries(adapters),
            BestAdapters = bestSnapshot is null
                ? SnapshotAdaptersToCheckpointEntries(adapters)
                : SnapshotToCheckpointEntries(bestSnapshot),
        };

        WorklogLoraTrainingCheckpoint.Save(path, checkpoint);
    }

    static WorklogLoraTrainingCheckpoint LoadTrainingCheckpoint(string path)
        => WorklogLoraTrainingCheckpoint.Load(path);

    static void RestoreTrainingCheckpoint<TModel, TWeight>(
        WorklogLoraTrainingCheckpoint checkpoint,
        AdamW<TModel> optimizer,
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        out List<(string Name, TModel[] Data, int[] Shape)> bestSnapshot)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (checkpoint.Adapters.Length != adapters.Count)
            throw new InvalidOperationException(
                $"Training checkpoint adapter count {checkpoint.Adapters.Length} does not match model adapter count {adapters.Count}.");

        RestoreAdaptersFromCheckpointEntries(adapters, checkpoint.Adapters);
        optimizer.LoadStateDict(DecodeOptimizerState<TModel>(checkpoint.OptimizerState));
        bestSnapshot = CheckpointEntriesToSnapshot<TModel>(checkpoint.BestAdapters.Length > 0 ? checkpoint.BestAdapters : checkpoint.Adapters);
    }

    static Dictionary<string, string> EncodeOptimizerState<T>(Dictionary<string, T[]> state)
        where T : struct, IFloatingPointIeee754<T>
    {
        var encoded = new Dictionary<string, string>(state.Count, StringComparer.Ordinal);
        foreach (var (key, value) in state)
            encoded[key] = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(value.AsSpan()));
        return encoded;
    }

    static Dictionary<string, T[]> DecodeOptimizerState<T>(Dictionary<string, string> state)
        where T : struct, IFloatingPointIeee754<T>
    {
        var decoded = new Dictionary<string, T[]>(state.Count, StringComparer.Ordinal);
        foreach (var (key, value) in state)
        {
            var bytes = Convert.FromBase64String(value);
            var arr = new T[bytes.Length / System.Runtime.InteropServices.Marshal.SizeOf<T>()];
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(bytes.AsSpan()).CopyTo(arr);
            decoded[key] = arr;
        }
        return decoded;
    }

    static WorklogLoraTrainingAdapterEntry[] SnapshotAdaptersToCheckpointEntries<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var entries = new WorklogLoraTrainingAdapterEntry[adapters.Count];
        for (int i = 0; i < adapters.Count; i++)
        {
            entries[i] = new WorklogLoraTrainingAdapterEntry
            {
                Name = $"adapters.{i}",
                AShape = adapters[i].A.Tensor.Shape.ToArray(),
                BShape = adapters[i].B.Tensor.Shape.ToArray(),
                A = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Copy(adapters[i].A.Tensor).AsSpan())),
                B = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Copy(adapters[i].B.Tensor).AsSpan())),
            };
        }
        return entries;
    }

    static WorklogLoraTrainingAdapterEntry[] SnapshotToCheckpointEntries<TModel>(
        List<(string Name, TModel[] Data, int[] Shape)> snapshot)
        where TModel : struct, IFloatingPointIeee754<TModel>
    {
        var entries = new WorklogLoraTrainingAdapterEntry[snapshot.Count / 2];
        for (int i = 0; i < snapshot.Count; i += 2)
        {
            var a = snapshot[i];
            var b = snapshot[i + 1];
            entries[i / 2] = new WorklogLoraTrainingAdapterEntry
            {
                Name = $"adapters.{i / 2}",
                AShape = a.Shape.ToArray(),
                BShape = b.Shape.ToArray(),
                A = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.Data.AsSpan())),
                B = Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(b.Data.AsSpan())),
            };
        }
        return entries;
    }

    static void RestoreAdaptersFromCheckpointEntries<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        WorklogLoraTrainingAdapterEntry[] entries)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        for (int i = 0; i < adapters.Count; i++)
        {
            var entry = entries[i];
            var aData = DecodeTensorData<TModel>(entry.A);
            var bData = DecodeTensorData<TModel>(entry.B);
            adapters[i].A.Tensor = ReverseGradTensor<TModel>.FromMatrix(aData, entry.AShape[0], entry.AShape[1], requiresGrad: true);
            adapters[i].B.Tensor = ReverseGradTensor<TModel>.FromMatrix(bData, entry.BShape[0], entry.BShape[1], requiresGrad: true);
        }
    }

    static List<(string Name, TModel[] Data, int[] Shape)> CheckpointEntriesToSnapshot<TModel>(
        WorklogLoraTrainingAdapterEntry[] entries)
        where TModel : struct, IFloatingPointIeee754<TModel>
    {
        var snap = new List<(string, TModel[], int[])>(entries.Length * 2);
        for (int i = 0; i < entries.Length; i++)
        {
            var entry = entries[i];
            snap.Add(($"adapters.{i}.A", DecodeTensorData<TModel>(entry.A), entry.AShape.ToArray()));
            snap.Add(($"adapters.{i}.B", DecodeTensorData<TModel>(entry.B), entry.BShape.ToArray()));
        }
        return snap;
    }

    static T[] DecodeTensorData<T>(string base64) where T : struct, IFloatingPointIeee754<T>
    {
        var bytes = Convert.FromBase64String(base64);
        var arr = new T[bytes.Length / System.Runtime.InteropServices.Marshal.SizeOf<T>()];
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(bytes.AsSpan()).CopyTo(arr);
        return arr;
    }
}
