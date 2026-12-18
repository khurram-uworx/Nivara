using Microsoft.ML.Tokenizers;
using Nivara;
using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Utilities;
using Nivara.Metrics;
using Nivara.Samples;
using Nivara.Silk;
using System.Globalization;
using System.Numerics;
using System.Text.Json;

namespace NivaraFineTuning;

sealed record CliArgs
{
    public string Mode { get; init; } = "train";
    public int Epochs { get; init; } = 3;
    public float Lr { get; init; } = 2e-5f;
    public int BatchSize { get; init; } = 4;
    public int MaxLen { get; init; } = 128;
    public string DataDir { get; init; } = "";
    public string ModelDir { get; init; } = "";
    public string SavePath { get; init; } = "";
    public int MaxExamples { get; init; }
    public int TrainableLayers { get; init; } = -1;
    public bool Silk { get; init; }
    public string Precision { get; init; } = "f32";

    // LoRA SFT options
    public string TrainData { get; init; } = "";
    public string ValData { get; init; } = "";
    public string TestData { get; init; } = "";
    public string OutDir { get; init; } = "";
    public string AdapterPath { get; init; } = "";
    public string Template { get; init; } = "qwen";
    public int Rank { get; init; } = 8;
    public float Alpha { get; init; } = 16f;
    public string Targets { get; init; } = "q,v";
    public int Seed { get; init; } = 42;
    public int LogEvery { get; init; } = 10;
    public int Patience { get; init; } = 0;
    public float MinDelta { get; init; } = 0f;
    public int GradAccum { get; init; } = 1;
    public bool Force { get; init; }
    public int MaxNewTokens { get; init; } = 128;
    public long MaxMemory { get; init; }
    public bool Eval { get; init; } = true;
    public double ValRatio { get; init; } = 0.0;
    public string BaseDate { get; init; } = "2026-07-19";
    public string TrainingCheckpointPath { get; init; } = "";
    public string ResumeFromTrainingCheckpoint { get; init; } = "";
    public string PerCaseOut { get; init; } = "";
    public string Quantization { get; init; } = "none";
    public bool QuantizationSpecified { get; init; }
    public bool? QuantInt8Alias { get; init; }

    static void ValidatePrecision(string mode, string precision, bool silk)
    {
        bool isFt = mode is "ft-lora" or "ft-eval" or "ft-generate";
        if (!isFt)
        {
            // DistilBERT modes (train/eval/predict): keep existing f32/bf16 behavior.
            if (precision is "native" or "fp16")
            {
                Console.Error.WriteLine($"--precision {precision} is not supported for DistilBERT mode '{mode}'. Use --precision f32 or bf16.");
                Environment.Exit(1);
            }
            return;
        }

        // ft-generate does not load a model; precision is accepted but has no effect.
        if (mode == "ft-generate")
            return;

        // SmolLM/Qwen LoRA ft modes.
        if (precision == "fp16")
        {
            Console.Error.WriteLine("SmolLM/Qwen precision error: fp16 (Half) is not supported for SmolLM/Qwen fine-tuning/eval. Use --precision native (BF16 storage + F32 compute, recommended), --precision bf16 (alias of native), or --precision f32.");
            Environment.Exit(1);
        }

        if (silk && precision == "f32")
        {
            Console.Error.WriteLine("--silk ft-lora/ft-eval uses the native BF16-storage/F32-compute device path; --precision f32 is not supported for --silk (no silent widen/fallback). Use --precision native or bf16.");
            Environment.Exit(1);
        }
    }

    public static CliArgs Parse(string[] args)
    {
        var dataDir = Program.FindDefaultPath("data");
        var modelDir = Program.FindDefaultPath("data/distilbert");
        var savePath = Path.Combine(modelDir, "finetuned_model.json");

        string mode = "train";
        int epochs = 3;
        float lr = 2e-5f;
        int batchSize = 4;
        int maxLen = 128;
        int maxExamples = 0;
        int trainableLayers = -1;
        bool silk = false;
        string precision = "f32";
        bool precisionSet = false;
        string quantization = "none";
        bool quantizationSpecified = false;
        bool? quantInt8Alias = null;
        string trainData = "";
        string valData = "";
        string testData = "";
        string outDir = "";
        string adapterPath = "";
        string template = "qwen";
        int rank = 8;
        float alpha = 16f;
        string targets = "q,v";
        int seed = 42;
        int logEvery = 10;
        int patience = 0;
        float minDelta = 0f;
        int gradAccum = 1;
        bool force = false;
        int maxNewTokens = 128;
        long maxMemory = 0;
        bool eval = true;
        double valRatio = 0.0;
        string baseDate = "2026-07-19";
        string trainingCheckpointPath = "";
        string resumeFromTrainingCheckpoint = "";
        string perCaseOut = "";

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--mode" when i + 1 < args.Length:
                    mode = args[++i];
                    break;
                case "--epochs" when i + 1 < args.Length:
                    epochs = int.Parse(args[++i]);
                    break;
                case "--lr" when i + 1 < args.Length:
                    lr = float.Parse(args[++i]);
                    break;
                case "--batch-size" when i + 1 < args.Length:
                    batchSize = int.Parse(args[++i]);
                    break;
                case "--max-len" when i + 1 < args.Length:
                    maxLen = int.Parse(args[++i]);
                    break;
                case "--max-examples" when i + 1 < args.Length:
                    maxExamples = int.Parse(args[++i]);
                    break;
                case "--trainable-layers" when i + 1 < args.Length:
                    trainableLayers = int.Parse(args[++i]);
                    break;
                case "--data-dir" when i + 1 < args.Length:
                    dataDir = args[++i];
                    break;
                case "--model-dir" when i + 1 < args.Length:
                    modelDir = args[++i];
                    savePath = Path.Combine(modelDir, "finetuned_model.json");
                    break;
                case "--save-path" when i + 1 < args.Length:
                    savePath = args[++i];
                    break;
                case "--silk":
                    silk = true;
                    break;
                case "--quantization" when i + 1 < args.Length:
                    quantization = args[++i];
                    quantizationSpecified = true;
                    break;
                case "--quantization":
                    throw new ArgumentException("missing value for --quantization. Expected: none, int8, int4.");
                case "--quant-int8":
                    quantInt8Alias = true;
                    break;
                case "--no-quant-int8":
                    quantInt8Alias = false;
                    break;
                case "--precision" when i + 1 < args.Length:
                    precision = args[++i].ToLowerInvariant();
                    precisionSet = true;
                    break;
                case "--train-data" when i + 1 < args.Length:
                    trainData = args[++i];
                    break;
                case "--val-data" when i + 1 < args.Length:
                    valData = args[++i];
                    break;
                case "--test-data" when i + 1 < args.Length:
                    testData = args[++i];
                    break;
                case "--out-dir" when i + 1 < args.Length:
                    outDir = args[++i];
                    break;
                case "--adapter" when i + 1 < args.Length:
                    adapterPath = args[++i];
                    break;
                case "--template" when i + 1 < args.Length:
                    template = args[++i].ToLowerInvariant();
                    break;
                case "--rank" when i + 1 < args.Length:
                    rank = int.Parse(args[++i]);
                    break;
                case "--alpha" when i + 1 < args.Length:
                    alpha = float.Parse(args[++i]);
                    break;
                case "--targets" when i + 1 < args.Length:
                    targets = args[++i].ToLowerInvariant();
                    break;
                case "--seed" when i + 1 < args.Length:
                    seed = int.Parse(args[++i]);
                    break;
                case "--log-every" when i + 1 < args.Length:
                    logEvery = int.Parse(args[++i]);
                    break;
                case "--patience" when i + 1 < args.Length:
                    patience = int.Parse(args[++i]);
                    break;
                case "--min-delta" when i + 1 < args.Length:
                    minDelta = float.Parse(args[++i], CultureInfo.InvariantCulture);
                    break;
                case "--grad-accum" when i + 1 < args.Length:
                    gradAccum = int.Parse(args[++i]);
                    break;
                case "--force":
                    force = true;
                    break;
                case "--max-new-tokens" when i + 1 < args.Length:
                    maxNewTokens = int.Parse(args[++i]);
                    break;
                case "--max-memory" when i + 1 < args.Length:
                    maxMemory = long.Parse(args[++i]);
                    break;
                case "--training-checkpoint" when i + 1 < args.Length:
                    trainingCheckpointPath = args[++i];
                    break;
                case "--resume-from-checkpoint" when i + 1 < args.Length:
                    resumeFromTrainingCheckpoint = args[++i];
                    break;
                case "--no-eval":
                    eval = false;
                    break;
                case "--eval":
                    eval = true;
                    break;
                case "--val-ratio" when i + 1 < args.Length:
                    valRatio = double.Parse(args[++i], CultureInfo.InvariantCulture);
                    break;
                case "--base-date" when i + 1 < args.Length:
                    baseDate = args[++i];
                    break;
                case "--per-case-out" when i + 1 < args.Length:
                    perCaseOut = args[++i];
                    break;
                case "--help":
                case "-h":
                    PrintHelp();
                    Environment.Exit(0);
                    break;
            }
        }

        precision = precision switch
        {
            "bfloat16" => "bf16",
            "f16" or "half" => "fp16",
            _ => precision
        };
        if (precision is not ("f32" or "bf16" or "fp16" or "native"))
        {
            Console.Error.WriteLine($"--precision expects f32, bf16, fp16 or native; got '{precision}'.");
            Environment.Exit(1);
        }

        // Preserve DistilBERT default (f32). For qwen/smollm ft-* modes default to native
        // (BF16 storage + F32 compute), which matches the native-weights path and is required
        // for --silk (no silent f32 fallback).
        if (!precisionSet && mode is "ft-lora" or "ft-eval")
            precision = "native";

        ValidatePrecision(mode, precision, silk);

        return new CliArgs
        {
            Mode = mode,
            Epochs = epochs,
            Lr = lr,
            BatchSize = batchSize,
            MaxLen = maxLen,
            MaxExamples = maxExamples,
            TrainableLayers = trainableLayers,
            DataDir = dataDir,
            ModelDir = modelDir,
            SavePath = savePath,
            Silk = silk,
            Precision = precision,
            TrainData = trainData,
            ValData = valData,
            TestData = testData,
            OutDir = outDir,
            AdapterPath = adapterPath,
            Template = template,
            Rank = rank,
            Alpha = alpha,
            Targets = targets,
            Seed = seed,
            LogEvery = logEvery,
            Patience = patience,
            MinDelta = minDelta,
            GradAccum = gradAccum,
            Force = force,
            MaxNewTokens = maxNewTokens,
            MaxMemory = maxMemory,
            Eval = eval,
            ValRatio = valRatio,
            BaseDate = baseDate,
            TrainingCheckpointPath = trainingCheckpointPath,
            ResumeFromTrainingCheckpoint = resumeFromTrainingCheckpoint,
            PerCaseOut = perCaseOut,
            Quantization = quantization,
            QuantizationSpecified = quantizationSpecified,
            QuantInt8Alias = quantInt8Alias
        };
    }

    static void PrintHelp()
    {
        Console.WriteLine("""
NivaraFineTuning - DistilBERT fine-tuning and Llama-family LoRA SFT showcase

Usage:
  NivaraFineTuning --mode <train|eval|predict|ft-lora|ft-eval|ft-generate|matrix> [options]
  NivaraFineTuning --mode matrix   Print the precision/mode/device support matrix (markdown) to stdout

DistilBERT options:
  --mode          train|eval|predict|ft-lora|ft-eval|ft-generate (default: train)
  --epochs        Number of training epochs (default: 3)
  --lr            Learning rate
  --batch-size    Batch size for training/eval (default: 4)
  --max-len       Maximum sequence length (default: 128)
  --max-examples  Limit examples (default: 0 = all)
  --trainable-layers  Top transformer layers to train (-1 all)
  --data-dir      Path to SST-2 data directory
  --model-dir     Path to model directory
  --save-path     Path to save/load fine-tuned model
  --silk          Use OpenCL/Silk path when supported
  --quantization  <none|int8|int4> canonical knob (default: none). Silk ft-lora only: int8 quantizes frozen base projection weights to INT8 block-32 (explicit opt-in). int4 is not supported for ft-lora. Env NIVARA_QUANT_INT8=1|true promotes unspecified to int8 (explicit --quantization wins). Alias: --quant-int8/--no-quant-int8.
  --precision     f32|bf16|fp16|native (default: f32). qwen/smollm ft-*: native/bf16 = BF16 storage + F32 compute (recommended for native weights), f32 = full F32. fp16 rejected for qwen/smollm. DistilBERT: f32|bf16.

LoRA SFT options:
  --train-data    JSONL training data path
  --val-data      JSONL validation data path
  --test-data     JSONL test data path
  --out-dir       Output directory for adapters/reports
  --adapter       Adapter file path
  --per-case-out  Optional per-case eval JSONL output path
  --template      qwen|smollm (default: qwen)
  --rank          LoRA rank (default: 8)
  --alpha         LoRA alpha (default: 16)
  --targets       q,v,k,o,ffn comma-separated (default: q,v)
  --seed          Random seed (default: 42)
  --log-every     Training log interval (default: 10)
  --patience      Early stopping patience in epochs (default: 0 = disabled)
  --min-delta     Minimum val-loss improvement to reset patience (default: 0)
  --grad-accum    Gradient accumulation steps (default: 1)
  --force         Overwrite outputs
  --training-checkpoint  Save/load LoRA training checkpoint for resume (CPU ft-lora)
  --resume-from-checkpoint  Resume ft-lora from a training checkpoint
  --max-new-tokens  Max tokens to generate during ft-eval (default: 128)
  --max-memory    Requested advisory memory budget in bytes reported in the run report (default: 0 = unspecified; not measured runtime footprint; not a hard runtime cap)
  --eval/--no-eval  Run base vs adapted eval during ft-lora and emit before/after metrics (default: --eval)
  --val-ratio     Validation split ratio for ft-generate (default: 0.0)
  --base-date     Base/today date for ft-generate relative dates (YYYY-MM-DD, default: 2026-07-19)

Examples:
  NivaraFineTuning --mode train --epochs 3 --batch-size 4
  NivaraFineTuning --mode ft-generate --out-dir samples/data/worklog --seed 42 --max-examples 350 --force
  NivaraFineTuning --mode ft-lora --model-dir samples/data/qwen2.5-0.5b-instruct --train-data samples/data/worklog/train.jsonl --val-data samples/data/worklog/test.jsonl --template qwen --epochs 1 --max-examples 32 --max-len 256 --out-dir out/worklog-lora
   NivaraFineTuning --mode ft-lora --model-dir samples/data/smollm-135m-instruct --train-data samples/data/worklog/train.jsonl --val-data samples/data/worklog/test.jsonl --template smollm --epochs 1 --max-examples 8 --max-len 128 --out-dir out/worklog-lora-smollm
""");
    }
}

static class Program
{
    static int Main(string[] args)
    {
        try
        {
            var cli = CliArgs.Parse(args);

            return cli.Mode switch
            {
                "train" => cli.Silk ? RunTrainSilk(cli) : RunTrain(cli),
                "eval" => RunEval(cli),
                "predict" => RunPredict(cli),
                "ft-lora" => RunFtLora(cli),
                "ft-eval" => RunFtEval(cli),
                "ft-generate" => RunFtGenerate(cli),
                "matrix" => RunMatrix(),
                _ => throw new ArgumentException($"Unknown mode '{cli.Mode}'. Use --help for usage.")
            };
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"ERROR: {ex.Message}");
            return 1;
        }
    }

    static int RunTrain(CliArgs cli)
        => cli.Precision == "bf16"
            ? RunTrainCore<float>(cli, loadBf16Weights: true)
            : RunTrainCore<float>(cli);

    static int RunTrainCore<T>(CliArgs cli, bool loadBf16Weights = false) where T : struct, System.Numerics.IFloatingPointIeee754<T>
    {
        var modelPath = cli.ModelDir;
        var dataPath = cli.DataDir;

        EnsureExists(Path.Combine(modelPath, "config.json"), "DistilBERT config.json");
        EnsureExists(Path.Combine(modelPath, "model.safetensors"), "DistilBERT model.safetensors");
        EnsureExists(Path.Combine(modelPath, "vocab.txt"), "DistilBERT vocab.txt");
        var sst2Dir = Path.Combine(dataPath, "sst2");
        EnsureExists(Path.Combine(sst2Dir, "train-00000-of-00001.parquet"), "SST-2 train.parquet");
        EnsureExists(Path.Combine(sst2Dir, "validation-00000-of-00001.parquet"), "SST-2 dev.parquet");

        Console.WriteLine($"Loading DistilBERT config from {modelPath}...");
        var distilConfig = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelPath, "config.json")));
        var bertConfig = distilConfig.ToBertConfig();
        Console.WriteLine($"  dim={distilConfig.Dim}, layers={distilConfig.NLayers}, heads={distilConfig.NHeads}");

        Console.WriteLine("Loading SafeTensors weights...");
        Dictionary<string, (T[] Data, int[] Shape)> tensors;
        if (loadBf16Weights)
        {
            var bf16Tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelPath, "model.safetensors"));
            tensors = new Dictionary<string, (T[] Data, int[] Shape)>(bf16Tensors.Count);
            foreach (var kv in bf16Tensors)
            {
                var data = new T[kv.Value.Data.Length];
                for (int i = 0; i < data.Length; i++) data[i] = T.CreateChecked(kv.Value.Data[i]);
                tensors[kv.Key] = (data, kv.Value.Shape);
            }
            Console.WriteLine($"  Loaded {bf16Tensors.Count} tensors (BF16, widened to {typeof(T).Name} internally)");
        }
        else
        {
            tensors = SafeTensorsLoader.Read<T>(Path.Combine(modelPath, "model.safetensors"));
            Console.WriteLine($"  Loaded {tensors.Count} tensors");
        }

        Console.WriteLine($"Building model (numClasses=2)...");
        using var model = new DistilBertForSequenceClassification<T>(bertConfig, numClasses: 2);
        model.LoadWeights(tensors);
        model.Train();
        Console.WriteLine("  Model built, encoder weights loaded, classifier head random-initialized.");

        Console.WriteLine($"Loading tokenizer from {modelPath}/vocab.txt...");
        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelPath, "vocab.txt"));

        Console.WriteLine($"Loading SST-2 dataset from {dataPath}...");
        var dataset = Sst2Dataset.LoadFromParquet(dataPath);

        Console.WriteLine("Tokenizing training set...");
        var trainData = dataset.Train;
        if (cli.MaxExamples > 0 && cli.MaxExamples < trainData.Count)
        {
            trainData = trainData.Take(cli.MaxExamples).ToList();
            Console.WriteLine($"  (limited to {cli.MaxExamples} examples by --max-examples)");
        }
        var trainTokenized = Sst2Dataset.Tokenize(tokenizer, trainData, cli.MaxLen);
        Console.WriteLine($"  {trainTokenized.Count} examples, seqLen={cli.MaxLen}");

        Console.WriteLine("Tokenizing dev set...");
        var devTokenized = Sst2Dataset.Tokenize(tokenizer, dataset.Dev, cli.MaxLen);
        Console.WriteLine($"  {devTokenized.Count} examples");

        var lossFn = new CrossEntropyLoss<T>();
        using var optimizer = new AdamW<T>(T.CreateChecked(cli.Lr), beta1: 0.9, beta2: 0.999, eps: 1e-8);

        var allParams = model.GetParameters().Values;
        optimizer.AddParameterGroup(allParams, learningRate: T.CreateChecked(cli.Lr), weightDecay: T.CreateChecked(0.01f));
        Console.WriteLine($"  Optimizer: AdamW(lr={cli.Lr}, weightDecay=0.01)");

        for (int epoch = 1; epoch <= cli.Epochs; epoch++)
        {
            Console.WriteLine($"\n=== Epoch {epoch}/{cli.Epochs} ===");

            model.Train();
            float epochLoss = 0f;
            int batchCount = 0;
            var batchSw = System.Diagnostics.Stopwatch.StartNew();
            var epochBatchElapsed = new List<TimeSpan>();

            var trainBatches = Sst2Dataset.CreateBatches(trainTokenized, cli.BatchSize, shuffle: true).ToList();
            int totalTrainBatches = trainBatches.Count;

            foreach (var batch in trainBatches)
            {
                var intIds = Array.ConvertAll(batch.TokenIds, x => (int)x);
                var attnMask = GradientUtils.Constant(Array.ConvertAll(batch.AttentionMask, x => T.CreateChecked(x)));

                using (GradientUtils.Grad())
                {
                    var logits = model.Forward(intIds, attnMask, batch.BatchSize, batch.SeqLen);
                    var loss = lossFn.Forward(logits, batch.Labels);
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();

                    epochLoss += float.CreateChecked(loss.Data[0]);
                }

                batchCount++;
                epochBatchElapsed.Add(batchSw.Elapsed);
                Console.WriteLine($"  Batch {batchCount}/{totalTrainBatches} [{batchSw.Elapsed.TotalSeconds:F1}s] - loss: {epochLoss / batchCount:F4}");
                batchSw.Restart();
            }

            float avgTrainLoss = epochLoss / batchCount;
            Console.WriteLine($"Epoch {epoch} training complete. Avg loss: {avgTrainLoss:F4}");
            if (epochBatchElapsed.Count > 1)
            {
                double steadySumMs = 0;
                for (int i = 1; i < epochBatchElapsed.Count; i++)
                    steadySumMs += epochBatchElapsed[i].TotalMilliseconds;
                double steadyMs = steadySumMs / (epochBatchElapsed.Count - 1);
                Console.WriteLine($"  Steady-state ms/batch: {steadyMs:F1}");
            }

            var (devLoss, devAcc) = Evaluate<T>(model, lossFn, tokenizer, dataset.Dev, cli.MaxLen, cli.BatchSize);
            Console.WriteLine($"Dev - loss: {devLoss:F4}, accuracy: {devAcc:F2}%");
        }

        Console.WriteLine($"\nSaving fine-tuned model to {cli.SavePath}...");
        ModelSerializer.Save(model, cli.SavePath);
        Console.WriteLine("Done.");

        return 0;
    }

    static int RunTrainSilk(CliArgs cli)
    {
        var modelPath = cli.ModelDir;
        var dataPath = cli.DataDir;

        EnsureExists(Path.Combine(modelPath, "config.json"), "DistilBERT config.json");
        EnsureExists(Path.Combine(modelPath, "model.safetensors"), "DistilBERT model.safetensors");
        EnsureExists(Path.Combine(modelPath, "vocab.txt"), "DistilBERT vocab.txt");
        var sst2Dir = Path.Combine(dataPath, "sst2");
        EnsureExists(Path.Combine(sst2Dir, "train-00000-of-00001.parquet"), "SST-2 train.parquet");
        EnsureExists(Path.Combine(sst2Dir, "validation-00000-of-00001.parquet"), "SST-2 dev.parquet");

        Console.WriteLine($"Loading DistilBERT config from {modelPath}...");
        var distilConfig = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelPath, "config.json")));
        var bertConfig = distilConfig.ToBertConfig();
        Console.WriteLine($"  dim={distilConfig.Dim}, layers={distilConfig.NLayers}, heads={distilConfig.NHeads}");

        Console.WriteLine("Loading SafeTensors weights...");
        var f32Tensors = SafeTensorsLoader.Read(Path.Combine(modelPath, "model.safetensors"));
        Console.WriteLine($"  Loaded {f32Tensors.Count} tensors");

        Console.WriteLine("Building CPU model (numClasses=2)...");
        using var model = new DistilBertForSequenceClassification<float>(bertConfig, numClasses: 2);
        model.LoadWeights(f32Tensors);
        model.Train();
        Console.WriteLine("  Model built, encoder weights loaded, classifier head random-initialized.");

        Console.WriteLine("Initializing OpenCL device (Silk)...");
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"OpenCL device unavailable: {ex.Message}");
            return 1;
        }
        using (runtime)
        {
            int maxBatch = Math.Min(cli.BatchSize, 8);
            int maxSeqLen = Math.Min(cli.MaxLen, 128);
            if (maxBatch != cli.BatchSize)
                Console.WriteLine($"  (batch size clamped to device cap {maxBatch})");
            if (maxSeqLen != cli.MaxLen)
                Console.WriteLine($"  (seq len clamped to device cap {maxSeqLen})");

            using var trainer = cli.Precision == "bf16"
                ? SilkDistilBertTrainer.CreateTrueBf16(
                    runtime, bertConfig,
                    ToBFloat16Tensors(model.ToSilkTensors()),
                    BertGpuNaming.DistilBert, maxBatch, maxSeqLen,
                    trainableLayerCount: cli.TrainableLayers)
                : new SilkDistilBertTrainer(
                    runtime, bertConfig, model.ToSilkTensors(), BertGpuNaming.DistilBert,
                    maxBatch, maxSeqLen, trainableLayerCount: cli.TrainableLayers);
            using var runner = trainer.CreateInferenceRunner();
            Console.WriteLine($"  Device: trainer.DeviceDescription, classes={trainer.NumClasses}");
            if (cli.TrainableLayers >= 0)
                Console.WriteLine($"  Trainable layers: {Math.Clamp(cli.TrainableLayers, 0, bertConfig.NumHiddenLayers)} (head always trainable)");

            Console.WriteLine($"Loading tokenizer from {modelPath}/vocab.txt...");
            var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelPath, "vocab.txt"));

            Console.WriteLine($"Loading SST-2 dataset from {dataPath}...");
            var dataset = Sst2Dataset.LoadFromParquet(dataPath);

            Console.WriteLine("Tokenizing training set...");
            var trainData = dataset.Train;
            if (cli.MaxExamples > 0 && cli.MaxExamples < trainData.Count)
            {
                trainData = trainData.Take(cli.MaxExamples).ToList();
                Console.WriteLine($"  (limited to {cli.MaxExamples} examples by --max-examples)");
            }
            var trainTokenized = Sst2Dataset.Tokenize(tokenizer, trainData, maxSeqLen);
            Console.WriteLine($"  {trainTokenized.Count} examples, seqLen={maxSeqLen}");

            Console.WriteLine("Tokenizing dev set...");
            var devTokenized = Sst2Dataset.Tokenize(tokenizer, dataset.Dev, maxSeqLen);
            Console.WriteLine($"  {devTokenized.Count} examples");

            int sampleCount = trainTokenized.Count;
            int seqLen = maxSeqLen;
            int[] allTokens = new int[sampleCount * maxSeqLen];
            float[] allMask = new float[sampleCount * maxSeqLen];
            int[] allLabels = new int[sampleCount];
            for (int i = 0; i < sampleCount; i++)
            {
                for (int j = 0; j < maxSeqLen; j++)
                {
                    allTokens[i * maxSeqLen + j] = (int)trainTokenized[i].TokenIds[j];
                    allMask[i * maxSeqLen + j] = trainTokenized[i].AttentionMask[j];
                }
                allLabels[i] = trainTokenized[i].Label;
            }

            int currentEpoch = 0;
            float epochLossSum = 0f;
            int epochBatchCount = 0;
            var epochBatchElapsed = new List<TimeSpan>();

            trainer.Train(allTokens, allMask, allLabels, maxBatch, seqLen, cli.Epochs, cli.Lr, 0.01f, seed: 1,
                onBatchCompleted: (e, b, total, loss, elapsed) =>
                {
                    if (e != currentEpoch)
                    {
                        currentEpoch = e;
                        epochLossSum = 0f;
                        epochBatchCount = 0;
                        epochBatchElapsed.Clear();
                        Console.WriteLine($"\n=== Epoch {e}/{cli.Epochs} ===");
                    }
                    epochLossSum += loss;
                    epochBatchCount++;
                    float runningAvg = epochLossSum / epochBatchCount;
                    epochBatchElapsed.Add(elapsed);
                    Console.WriteLine($"  Batch {b}/{total} [{elapsed.TotalSeconds:F1}s] - loss: {runningAvg:F4}");
                },
                onEpochCompleted: (e, total, avgLoss, elapsed) =>
                {
                    Console.WriteLine($"Epoch {e} training complete. Avg loss: {avgLoss:F4}");
                    if (epochBatchElapsed.Count > 1)
                    {
                        double steadySumMs = 0;
                        for (int i = 1; i < epochBatchElapsed.Count; i++)
                            steadySumMs += epochBatchElapsed[i].TotalMilliseconds;
                        double steadyMs = steadySumMs / (epochBatchElapsed.Count - 1);
                        Console.WriteLine($"  Steady-state ms/batch: {steadyMs:F1}");
                    }

                    // Dev evaluation on the device via the inference runner.
                    var (devLoss, devAcc) = EvaluateSilk(runner, tokenizer, dataset.Dev, maxSeqLen, cli.BatchSize);
                    Console.WriteLine($"Dev - loss: {devLoss:F4}, accuracy: {devAcc:F2}%");
                });

            Console.WriteLine($"\nSaving fine-tuned model to {cli.SavePath}...");
            var finalExported = trainer.ExportCheckpoint();
            model.LoadWeights(finalExported);
            ModelSerializer.Save(model, cli.SavePath);
            Console.WriteLine("Done.");

            return 0;
        }
    }

    static int RunEval(CliArgs cli)
    {
        var savePath = cli.SavePath;
        var dataPath = cli.DataDir;
        var modelPath = cli.ModelDir;

        EnsureExists(savePath, "Fine-tuned model");
        var sst2Dir = Path.Combine(dataPath, "sst2");
        EnsureExists(Path.Combine(sst2Dir, "validation-00000-of-00001.parquet"), "SST-2 dev.parquet");
        EnsureExists(Path.Combine(modelPath, "vocab.txt"), "DistilBERT vocab.txt");

        Console.WriteLine($"Loading fine-tuned model from {savePath}...");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelPath, "config.json")));
        using var model = new DistilBertForSequenceClassification<float>(config.ToBertConfig(), numClasses: 2);
        ModelSerializer.Load(model, savePath);
        model.Eval();
        Console.WriteLine("Model loaded.");

        Console.WriteLine($"Loading tokenizer from {modelPath}/vocab.txt...");
        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelPath, "vocab.txt"));

        Console.WriteLine($"Loading SST-2 dev set from {dataPath}...");
        var dataset = Sst2Dataset.LoadFromParquet(dataPath);

        if (cli.Silk)
        {
            try
            {
                return RunEvalSilk(cli, config, model, tokenizer, dataset);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"OpenCL device unavailable: {ex.Message}");
                return 1;
            }
        }

        var lossFn = new CrossEntropyLoss<float>();
        var (loss, acc) = Evaluate(model, lossFn, tokenizer, dataset.Dev, cli.MaxLen, cli.BatchSize);
        Console.WriteLine($"\nResults - loss: {loss:F4}, accuracy: {acc:F2}%");

        return 0;
    }

    static int RunEvalSilk(CliArgs cli, DistilBertConfig config, DistilBertForSequenceClassification<float> model,
        BertTokenizer tokenizer, Sst2Dataset dataset)
    {
        var silkTensors = model.ToSilkTensors();
        var bertConfig = config.ToBertConfig();

        using var runtime = new SilkRuntime();
        using var runner = new SilkBertEncoderRunner(runtime, bertConfig, silkTensors, BertGpuNaming.DistilBert);

        Console.WriteLine($"Device: {runner.DeviceDescription}");

        var tokenized = Sst2Dataset.Tokenize(tokenizer, dataset.Dev, cli.MaxLen);
        var batches = Sst2Dataset.CreateBatches(tokenized, cli.BatchSize, shuffle: false).ToList();

        float totalLoss = 0f;
        int total = 0;
        var predictedLabels = new List<int>();
        var actualLabels = new List<int>();

        foreach (var batch in batches)
        {
            var intIds = Array.ConvertAll(batch.TokenIds, x => (int)x);
            var result = runner.Forward(intIds, batch.AttentionMask, batch.BatchSize, batch.SeqLen);
            var logits = result.Logits ?? Array.Empty<float>();

            // accuracy
            for (int i = 0; i < batch.BatchSize; i++)
            {
                int predicted = logits[i * 2 + 1] > logits[i * 2] ? 1 : 0;
                predictedLabels.Add(predicted);
                actualLabels.Add(batch.Labels[i]);
            }
            total += batch.BatchSize;

            // mean cross-entropy per batch
            float batchLoss = 0f;
            for (int i = 0; i < batch.BatchSize; i++)
            {
                float l0 = logits[i * 2];
                float l1 = logits[i * 2 + 1];
                float max = MathF.Max(l0, l1);
                float e0 = MathF.Exp(l0 - max);
                float e1 = MathF.Exp(l1 - max);
                float sum = e0 + e1;
                int label = batch.Labels[i];
                float prob = (label == 0 ? e0 : e1) / sum;
                batchLoss += -MathF.Log(prob);
            }
            batchLoss /= batch.BatchSize;
            totalLoss += batchLoss;
        }

        long correct = 0;
        if (predictedLabels.Count > 0)
        {
            var accuracyMatrix = NivaraMetrics.ConfusionMatrixFrame(
                NivaraColumn.Create(predictedLabels.ToArray()),
                NivaraColumn.Create(actualLabels.ToArray()));
            for (int r = 0; r < accuracyMatrix.RowCount; r++)
                correct += accuracyMatrix.GetColumn<long>("Correct")[r];
        }

        float loss = totalLoss / batches.Count;
        float acc = total > 0 ? (float)correct / total * 100f : 0f;
        Console.WriteLine($"\nResults (Silk) - loss: {loss:F4}, accuracy: {acc:F2}%");
        return 0;
    }

    static int RunPredict(CliArgs cli)
    {
        var savePath = cli.SavePath;
        var modelPath = cli.ModelDir;

        EnsureExists(savePath, "Fine-tuned model");
        EnsureExists(Path.Combine(modelPath, "vocab.txt"), "DistilBERT vocab.txt");

        Console.WriteLine($"Loading fine-tuned model from {savePath}...");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelPath, "config.json")));
        using var model = new DistilBertForSequenceClassification<float>(config.ToBertConfig(), numClasses: 2);
        ModelSerializer.Load(model, savePath);
        model.Eval();

        Console.WriteLine($"Loading tokenizer from {modelPath}/vocab.txt...");
        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelPath, "vocab.txt"));

        if (cli.Silk)
        {
            try
            {
                return RunPredictSilk(cli, config, model, tokenizer);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"OpenCL device unavailable: {ex.Message}");
                return 1;
            }
        }

        Console.WriteLine("\n=== Interactive Sentiment Predictor ===");
        Console.WriteLine("Type a sentence and press Enter (or 'quit' to exit).\n");

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var (tokenIds, attnMask, seqLen) = MiniLMTokenizer.Encode(tokenizer, line, cli.MaxLen);

            var inputIds = GradientUtils.Constant(tokenIds);
            var mask = GradientUtils.Constant(attnMask);

            var logits = model.Forward(inputIds, mask, 1, seqLen);
            var posConf = float.CreateChecked(logits.Data[1]);
            var negConf = float.CreateChecked(logits.Data[0]);
            var total = posConf + negConf;
            var sentiment = posConf > negConf ? "POSITIVE" : "NEGATIVE";
            var confidence = Math.Max(posConf, negConf) / total * 100;

            Console.WriteLine($"  Sentiment: {sentiment} ({confidence:F1}%)");
        }

        return 0;
    }

    static int RunPredictSilk(CliArgs cli, DistilBertConfig config, DistilBertForSequenceClassification<float> model,
        BertTokenizer tokenizer)
    {
        var silkTensors = model.ToSilkTensors();
        var bertConfig = config.ToBertConfig();

        using var runtime = new SilkRuntime();
        using var runner = new SilkBertEncoderRunner(runtime, bertConfig, silkTensors, BertGpuNaming.DistilBert);

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine("\n=== Interactive Sentiment Predictor (Silk) ===");
        Console.WriteLine("Type a sentence and press Enter (or 'quit' to exit).\n");

        int maxLen = cli.MaxLen;
        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, line, maxLen);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);

            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            var logits = result.Logits ?? Array.Empty<float>();
            float posConf = logits.Length > 1 ? logits[1] : 0f;
            float negConf = logits.Length > 0 ? logits[0] : 0f;
            float total = posConf + negConf;
            var sentiment = posConf > negConf ? "POSITIVE" : "NEGATIVE";
            var confidence = total > 0 ? Math.Max(posConf, negConf) / total * 100 : 0;

            Console.WriteLine($"  Sentiment: {sentiment} ({confidence:F1}%)");
        }

        return 0;
    }

    static (float Loss, float Accuracy) EvaluateSilk(
        SilkBertEncoderRunner runner,
        BertTokenizer tokenizer,
        List<Sst2Example> devSet,
        int maxLen,
        int batchSize)
    {
        var tokenized = Sst2Dataset.Tokenize(tokenizer, devSet, maxLen);
        var batches = Sst2Dataset.CreateBatches(tokenized, Math.Min(batchSize, 8), shuffle: false).ToList();

        float totalLoss = 0f;
        int total = 0;
        var predictedLabels = new List<int>();
        var actualLabels = new List<int>();

        foreach (var batch in batches)
        {
            var intIds = Array.ConvertAll(batch.TokenIds, x => (int)x);
            var result = runner.Forward(intIds, batch.AttentionMask, batch.BatchSize, batch.SeqLen);
            var logits = result.Logits ?? Array.Empty<float>();

            for (int i = 0; i < batch.BatchSize; i++)
            {
                int predicted = logits[i * 2 + 1] > logits[i * 2] ? 1 : 0;
                predictedLabels.Add(predicted);
                actualLabels.Add(batch.Labels[i]);
            }
            total += batch.BatchSize;

            float batchLoss = 0f;
            for (int i = 0; i < batch.BatchSize; i++)
            {
                float l0 = logits[i * 2];
                float l1 = logits[i * 2 + 1];
                float maxv = MathF.Max(l0, l1);
                float e0 = MathF.Exp(l0 - maxv);
                float e1 = MathF.Exp(l1 - maxv);
                float sum = e0 + e1;
                int label = batch.Labels[i];
                float prob = (label == 0 ? e0 : e1) / sum;
                batchLoss += -MathF.Log(prob);
            }
            batchLoss /= batch.BatchSize;
            totalLoss += batchLoss;
        }

        long correct = 0;
        if (predictedLabels.Count > 0)
        {
            var accuracyMatrix = NivaraMetrics.ConfusionMatrixFrame(
                NivaraColumn.Create(predictedLabels.ToArray()),
                NivaraColumn.Create(actualLabels.ToArray()));
            for (int r = 0; r < accuracyMatrix.RowCount; r++)
                correct += accuracyMatrix.GetColumn<long>("Correct")[r];
        }

        float loss = batches.Count > 0 ? totalLoss / batches.Count : 0f;
        float acc = total > 0 ? (float)correct / total * 100f : 0f;
        return (loss, acc);
    }

    static (float Loss, float Accuracy) Evaluate<T>(
        DistilBertForSequenceClassification<T> model,
        CrossEntropyLoss<T> lossFn,
        BertTokenizer tokenizer,
        List<Sst2Example> devSet,
        int maxLen,
        int batchSize) where T : struct, System.Numerics.IFloatingPointIeee754<T>
    {
        model.Eval();
        var tokenized = Sst2Dataset.Tokenize(tokenizer, devSet, maxLen);
        var batches = Sst2Dataset.CreateBatches(tokenized, batchSize, shuffle: false).ToList();

        float totalLoss = 0;
        int total = 0;
        var predictedLabels = new List<int>();
        var actualLabels = new List<int>();

        foreach (var batch in batches)
        {
            var intIds = Array.ConvertAll(batch.TokenIds, x => (int)x);
            var attnMask = GradientUtils.Constant(Array.ConvertAll(batch.AttentionMask, x => T.CreateChecked(x)));

            var logits = model.Forward(intIds, attnMask, batch.BatchSize, batch.SeqLen);
            var loss = lossFn.Forward(logits, batch.Labels);

            totalLoss += float.CreateChecked(loss.Data[0]);

            for (int i = 0; i < batch.BatchSize; i++)
            {
                int predicted = ArgMax<T>(logits, i, model.NumClasses);
                predictedLabels.Add(predicted);
                actualLabels.Add(batch.Labels[i]);
            }
            total += batch.BatchSize;
        }

        long correct = 0;
        if (predictedLabels.Count > 0)
        {
            var accuracyMatrix = NivaraMetrics.ConfusionMatrixFrame(
                NivaraColumn.Create(predictedLabels.ToArray()),
                NivaraColumn.Create(actualLabels.ToArray()));
            for (int r = 0; r < accuracyMatrix.RowCount; r++)
                correct += accuracyMatrix.GetColumn<long>("Correct")[r];
        }

        return (totalLoss / batches.Count, total > 0 ? (float)correct / total * 100 : 0f);
    }

    static int ArgMax<T>(ReverseGradTensor<T> logits, int row, int numClasses) where T : struct, System.Numerics.IFloatingPointIeee754<T>
    {
        int best = 0;
        float bestVal = float.CreateChecked(logits.Data[row * numClasses]);
        for (int c = 1; c < numClasses; c++)
        {
            float val = float.CreateChecked(logits.Data[row * numClasses + c]);
            if (val > bestVal) { bestVal = val; best = c; }
        }
        return best;
    }

    static (string Resolved, bool NativeWeights) ResolveFtPrecision(string precision)
        => precision switch
        {
            "native" or "bf16" => ("native", true), // BF16 storage + F32 compute (native-weights path)
            "f32" => ("f32", false),
            _ => throw new ArgumentException($"Unsupported ft precision '{precision}'.")
        };

    static int RunFtLora(CliArgs cli)
    {
        var modelDir = ResolveModelDir(cli.ModelDir);
        var trainData = ResolveDataPath(cli.TrainData, cli.DataDir, "train.jsonl");
        var valData = ResolveDataPath(cli.ValData, cli.DataDir, "test.jsonl");
        var outDir = string.IsNullOrWhiteSpace(cli.OutDir)
            ? Path.Combine(FindDefaultPath("data"), "worklog", "lora-output")
            : cli.OutDir;
        var (resolvedPrecision, nativeWeights) = ResolveFtPrecision(cli.Precision);

        Console.WriteLine("=== Nivara LoRA SFT (generic Llama-family) ===");
        Console.WriteLine($"Model: {modelDir}");
        Console.WriteLine($"Train: {trainData}");
        Console.WriteLine($"Val:   {valData}");
        Console.WriteLine($"Template: {cli.Template}, rank={cli.Rank}, alpha={cli.Alpha}, targets={cli.Targets}");
        Console.WriteLine($"Epochs={cli.Epochs}, lr={cli.Lr}, maxLen={cli.MaxLen}, maxExamples={cli.MaxExamples}, seed={cli.Seed}");
        Console.WriteLine($"Precision: {resolvedPrecision} ({(nativeWeights ? "BF16 storage + F32 compute" : "F32 storage + F32 compute")})");
        Console.WriteLine($"Silk: {cli.Silk} (D2a parity path; CPU reference implemented, Silk trainer path pending in this branch if unavailable)");
        Console.WriteLine($"MaxMemory (requested advisory budget, not measured): {(cli.MaxMemory > 0 ? cli.MaxMemory.ToString() + " bytes" : "unspecified")}");
        Console.WriteLine($"Eval integration: {(cli.Eval ? "enabled" : "disabled")}");

        SilkWeightQuantization quantization;
        try
        {
            quantization = QuantizationKnob.Resolve(cli.Quantization, cli.QuantizationSpecified, cli.QuantInt8Alias);
            QuantizationKnob.ValidateFineTuningScope(quantization, cli.Silk, "ft-lora");
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"ERROR: {ex.Message}");
            return 1;
        }

        if (cli.Silk)
        {
            return RunFtLoraSilk(cli, modelDir, trainData, valData, outDir, quantization);
        }

        bool qwen = IsQwenModelDir(modelDir, cli.Template);
        var options = new WorklogLoraSftOptions
        {
            ModelDir = modelDir,
            TrainPath = trainData,
            ValPath = valData,
            OutputDir = outDir,
            Template = cli.Template,
            Rank = cli.Rank,
            Alpha = cli.Alpha,
            Targets = ParseTargets(cli.Targets),
            LearningRate = cli.Lr,
            Epochs = cli.Epochs,
            MaxLen = cli.MaxLen,
            MaxExamples = cli.MaxExamples,
            MaxValExamples = cli.MaxExamples > 0 ? Math.Max(1, cli.MaxExamples / 4) : 0,
            Seed = cli.Seed,
            LogEvery = cli.LogEvery,
            Patience = cli.Patience,
            MinDelta = cli.MinDelta,
            GradientAccumulationSteps = cli.GradAccum,
            SaveAdapter = true,
            BaseModelId = qwen ? "qwen2.5-0.5b-instruct" : "smollm-135m-instruct",
            ComputeWorklogEvalMetrics = cli.Eval,
            EvalMaxNewTokens = cli.MaxNewTokens,
            MaxEvalExamples = cli.MaxExamples > 0 ? Math.Max(1, cli.MaxExamples / 4) : 0,
            TrainingCheckpointPath = string.IsNullOrWhiteSpace(cli.TrainingCheckpointPath) ? null : cli.TrainingCheckpointPath,
            ResumeFromTrainingCheckpoint = string.IsNullOrWhiteSpace(cli.ResumeFromTrainingCheckpoint) ? null : cli.ResumeFromTrainingCheckpoint,
        };

        WorklogLoraSftResult result;
        if (nativeWeights)
            result = qwen ? WorklogLoraSftTrainer.TrainQwenFloatBf16(options) : WorklogLoraSftTrainer.TrainSmolLMFloatBf16(options);
        else
            result = WorklogLoraSftTrainer.Train<float, float>(options);

        Console.WriteLine();
        Console.WriteLine("=== LoRA SFT Result ===");
        Console.WriteLine($"Train examples: {result.TrainExamples}, Val examples: {result.ValExamples}");
        Console.WriteLine($"Base params: {result.BaseParams:N0}, Trainable adapter params: {result.TrainableParams:N0}");
        Console.WriteLine($"Initial val loss: {result.InitialValLoss:F4}");
        Console.WriteLine($"Best val loss:    {result.BestValLoss:F4} (epoch {result.BestEpoch})");
        Console.WriteLine($"Elapsed: {result.ElapsedMs / 1000.0:F1}s");
        if (result.ResumedFromEpoch > 0)
            Console.WriteLine($"Resumed from epoch: {result.ResumedFromEpoch}");
        if (result.AdapterPath is not null)
            Console.WriteLine($"Adapter: {result.AdapterPath}");
        if (result.TrainingCheckpointPath is not null)
            Console.WriteLine($"Training checkpoint: {result.TrainingCheckpointPath}");

        // Eval integration (base vs adapted) when enabled.
        WorklogEvalMetrics? baseMetrics = null;
        WorklogEvalMetrics? adaptedMetrics = result.BestValMetrics;
        string? evalDeltas = null;
        int evalExamples = result.EvalExamples;
        if (cli.Eval)
        {
            try
            {
                var (_, tokenizer) = qwen
                    ? LlamaLoader.LoadQwenConfigAndTokenizer(modelDir)
                    : LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);
                var testRows = WorklogSftDataset.LoadJsonl(valData);
                if (cli.MaxExamples > 0 && testRows.Count > cli.MaxExamples)
                    testRows = testRows.Take(Math.Max(1, cli.MaxExamples / 4)).ToList();
                evalExamples = testRows.Count;

                if (nativeWeights)
                {
                    var (model, _, _) = LlamaLoader.LoadModel<float, BFloat16>(modelDir, qwen: qwen, requiresGrad: false);
                    model.Eval();
                    var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);
                    bool hasAdapterPath = !string.IsNullOrWhiteSpace(result.AdapterPath);
                    string? basePerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapterPath ? PerCasePath(cli.PerCaseOut, "base") : cli.PerCaseOut);
                    string? adaptedPerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapterPath ? PerCasePath(cli.PerCaseOut, "adapted") : null);
                    baseMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, basePerCaseOut);

                    if (adaptedMetrics is null && !string.IsNullOrWhiteSpace(result.AdapterPath))
                    {
                        var adapters = model.AttachLora(ParseTargets(cli.Targets), cli.Rank, cli.Alpha);
                        LoadCpuAdapterBundle(result.AdapterPath, adapters);
                        adaptedMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, adaptedPerCaseOut);
                    }
                }
                else
                {
                    var (model, _, _) = LlamaLoader.LoadModel<float, float>(modelDir, qwen: qwen, requiresGrad: false);
                    model.Eval();
                    var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);
                    bool hasAdapterPath = !string.IsNullOrWhiteSpace(result.AdapterPath);
                    string? basePerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapterPath ? PerCasePath(cli.PerCaseOut, "base") : cli.PerCaseOut);
                    string? adaptedPerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapterPath ? PerCasePath(cli.PerCaseOut, "adapted") : null);
                    baseMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, basePerCaseOut);

                    if (adaptedMetrics is null && !string.IsNullOrWhiteSpace(result.AdapterPath))
                    {
                        var adapters = model.AttachLora(ParseTargets(cli.Targets), cli.Rank, cli.Alpha);
                        LoadCpuAdapterBundle(result.AdapterPath, adapters);
                        adaptedMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, adaptedPerCaseOut);
                    }
                }

                if (adaptedMetrics is not null)
                    evalDeltas = FormatWorklogEvalDeltas(baseMetrics, adaptedMetrics);

                PrintWorklogEvalSummary(baseMetrics, adaptedMetrics);
                Console.WriteLine(baseMetrics.ToReport("Base (ft-lora eval, component breakdown)"));
                if (adaptedMetrics is not null)
                {
                    Console.WriteLine(adaptedMetrics.ToReport("LoRA-adapted (ft-lora eval, component breakdown)"));
                    Console.WriteLine(evalDeltas);
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Eval integration skipped: {ex.Message}");
                if (adaptedMetrics is not null)
                {
                    evalExamples = result.EvalExamples;
                    Console.WriteLine(adaptedMetrics.ToReport("Best-checkpoint val eval (trainer)"));
                }
            }
        }

        var lossCurve = new List<LoraSftEpochLoss>();
        for (int i = 0; i < result.TrainLossPerEpoch.Count; i++)
        {
            float tl = i < result.TrainLossPerEpoch.Count ? result.TrainLossPerEpoch[i] : float.NaN;
            float vl = i < result.ValLossPerEpoch.Count ? result.ValLossPerEpoch[i] : float.NaN;
            lossCurve.Add(new LoraSftEpochLoss(i + 1, tl, vl));
        }

        var cpuReport = new LoraSftRunReport
        {
            Mode = "ft-lora",
            Backend = "cpu",
            Precision = resolvedPrecision,
            Quantization = "None",
            Device = "cpu",
            Model = qwen ? "qwen2.5-0.5b-instruct" : "smollm",
            Template = cli.Template,
            Rank = cli.Rank,
            Alpha = cli.Alpha,
            Targets = cli.Targets,
            MaxLen = cli.MaxLen,
            MaxExamples = cli.MaxExamples,
            Seed = cli.Seed,
            TrainExamples = result.TrainExamples,
            ValExamples = result.ValExamples,
            BaseParams = result.BaseParams,
            AdapterParams = result.TrainableParams,
            TrainableParams = result.TrainableParams,
            TotalParams = result.BaseParams + result.TrainableParams,
            InitialValLoss = result.InitialValLoss,
            BestValLoss = result.BestValLoss,
            BestEpoch = result.BestEpoch,
            ElapsedMs = result.ElapsedMs,
            AdapterPath = result.AdapterPath,
            AdapterFormat = result.AdapterPath is null ? null : $"{Nivara.AI.LoraAdapterIO.FormatName}/{Nivara.AI.LoraAdapterIO.Kind}-v{Nivara.AI.LoraAdapterIO.Version}",
            AdapterSha256 = LoraSftRunReport.Sha256File(result.AdapterPath),
            MemoryBudgetBytes = cli.MaxMemory > 0 ? cli.MaxMemory : null,
            MemoryBudgetMode = cli.MaxMemory > 0 ? "advisory" : "unspecified",
            LossCurve = lossCurve,
            EvalRan = baseMetrics is not null || adaptedMetrics is not null,
            EvalSplit = baseMetrics is not null || adaptedMetrics is not null ? "val" : null,
            EvalExamples = evalExamples,
            BaseMetrics = baseMetrics?.ToReport("Base").Trim(),
            AdaptedMetrics = adaptedMetrics?.ToReport("LoRA-adapted").Trim(),
            EvalDeltas = evalDeltas,
            BaseWorklogMetrics = baseMetrics,
            AdaptedWorklogMetrics = adaptedMetrics,
            EvalElapsedMs = result.EvalElapsedMs,
            DatasetPath = valData,
            DatasetName = Path.GetFileName(valData),
            DatasetProvenanceHash = LoraSftRunReport.TryReadDatasetProvenanceHash(valData),
            DecodeMode = (baseMetrics is not null || adaptedMetrics is not null) ? "greedy" : null,
            EvalMaxNewTokens = cli.Eval ? cli.MaxNewTokens : null,
            TimestampUtc = DateTime.UtcNow.ToString("o"),
            CommandLine = string.Join(' ', Environment.GetCommandLineArgs()),
        };
        var cpuReportPath = Path.Combine(outDir, "ft-lora-report.json");
        cpuReport.Save(cpuReportPath);
        cpuReport.SaveMarkdown(Path.Combine(outDir, "ft-lora-report.md"));
        Console.WriteLine($"Report: {cpuReportPath}");
        Console.WriteLine($"Report (md): {Path.Combine(outDir, "ft-lora-report.md")}");
        return 0;
    }

    static int RunFtLoraSilk(CliArgs cli, string modelDir, string trainData, string valData, string outDir, SilkWeightQuantization quantization)
    {
        bool qwen = IsQwenModelDir(modelDir, cli.Template);
        var (resolvedPrecision, _) = ResolveFtPrecision(cli.Precision);
        Console.WriteLine("Silk D2a parity: CPU/Silk parity confirmed by controlled synthetic GPU-gated tests.");
        Console.WriteLine($"Precision: {resolvedPrecision} (BF16 storage + F32 compute, Silk device path)");

        SilkRuntime runtime;
        try { runtime = new SilkRuntime(); }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR: OpenCL/Silk unavailable: {ex.Message}");
            Console.Error.WriteLine("No CPU fallback for --silk. Run without --silk for CPU reference.");
            return 1;
        }

        using (runtime)
        {
            Console.WriteLine($"Device: {runtime.DeviceDescription}");
            Directory.CreateDirectory(outDir);
            var (_, tokenizer) = qwen
                ? LlamaLoader.LoadQwenConfigAndTokenizer(modelDir)
                : LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);
            var trainRows = WorklogSftDataset.LoadJsonl(trainData);
            var valRows = File.Exists(valData) ? WorklogSftDataset.LoadJsonl(valData) : new List<WorklogSftExample>();

            if (cli.MaxExamples > 0) trainRows = trainRows.Take(cli.MaxExamples).ToList();
            int maxVal = cli.MaxExamples > 0 ? Math.Max(1, cli.MaxExamples / 4) : valRows.Count;
            if (maxVal > 0 && valRows.Count > maxVal) valRows = valRows.Take(maxVal).ToList();

            var trainExamples = WorklogSftDataset.Tokenize(trainRows, tokenizer, cli.Template, cli.MaxLen);
            var valExamples = WorklogSftDataset.Tokenize(valRows, tokenizer, cli.Template, cli.MaxLen);
            Console.WriteLine($"Train examples: {trainExamples.Count}, Val examples: {valExamples.Count}");
            if (trainExamples.Count == 0)
            {
                Console.Error.WriteLine("ERROR: no training examples after tokenization.");
                return 1;
            }

            var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
            if (config.MaxPositionEmbeddings > 0 && cli.MaxLen > config.MaxPositionEmbeddings)
                throw new ArgumentOutOfRangeException(nameof(cli.MaxLen), $"MaxLen {cli.MaxLen} exceeds model MaxPositionEmbeddings {config.MaxPositionEmbeddings}.");
            var tensors = SafeTensorsLoader.Read<float>(Path.Combine(modelDir, "model.safetensors"));
            var targets = ParseSilkTargets(cli.Targets);
            using var trainer = new SilkLlamaLoRATrainer(runtime, new SilkLlamaLoRATrainer.Options(
                VocabSize: config.VocabSize,
                HiddenDim: config.HiddenSize,
                IntermediateDim: config.IntermediateSize,
                NumLayers: config.NumHiddenLayers,
                NumHeads: config.NumAttentionHeads,
                NumKvHeads: config.NumKeyValueHeads,
                MaxSeqLen: cli.MaxLen,
                RmsNormEps: config.RmsNormEps,
                RopeTheta: config.RopeTheta,
                Rank: cli.Rank,
                Alpha: cli.Alpha,
                Targets: targets,
                Quantization: quantization,
                HonorEnvQuantizationFallback: false));
            var resolvedQuantization = trainer.Quantization.ToString();
            Console.WriteLine($"Quantization: {resolvedQuantization} (explicit; base projection weights INT8 block-32 when enabled; may be slower on some iGPUs)");
            trainer.UploadBaseWeights(tensors);

            float initialValLoss = EvaluateSilk(trainer, valExamples);
            float bestVal = initialValLoss;
            Console.WriteLine($"Initial val loss: {initialValLoss:F4}");
            int bestEpoch = 0;
            string? adapterPath = null;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var silkTrainLossPerEpoch = new List<float>();
            var silkValLossPerEpoch = new List<float>();

            for (int epoch = 1; epoch <= cli.Epochs; epoch++)
            {
                var order = Enumerable.Range(0, trainExamples.Count).ToArray();
                Shuffle(order, cli.Seed + epoch);
                float epochLoss = 0f;
                for (int i = 0; i < order.Length; i++)
                {
                    var ex = trainExamples[order[i]];
                    float loss = trainer.TrainStep(ex.InputIds, ex.Labels, cli.Lr);
                    epochLoss += loss;
                    if ((i + 1) % Math.Max(1, cli.LogEvery) == 0)
                        Console.WriteLine($"epoch {epoch}/{cli.Epochs} step {i + 1}/{order.Length} loss={loss:F4}");
                }
                epochLoss /= order.Length;
                float valLoss = EvaluateSilk(trainer, valExamples);
                silkTrainLossPerEpoch.Add(epochLoss);
                silkValLossPerEpoch.Add(valLoss);
                Console.WriteLine($"epoch {epoch} train_loss={epochLoss:F4} val_loss={valLoss:F4}");
                if (valLoss <= bestVal)
                {
                    bestVal = valLoss;
                    bestEpoch = epoch;
                    adapterPath = Path.Combine(outDir, "lora-adapter.nva");
                    trainer.SaveAdapterBundle(adapterPath, qwen ? "qwen2.5-0.5b-instruct" : "smollm-135m-instruct", cli.Template);
                }
            }

            sw.Stop();
            Console.WriteLine();
            Console.WriteLine("=== LoRA SFT Result (Silk) ===");
            Console.WriteLine($"Train examples: {trainExamples.Count}, Val examples: {valExamples.Count}");
            Console.WriteLine($"Best val loss: {bestVal:F4} (epoch {bestEpoch})");
            Console.WriteLine($"Elapsed: {sw.ElapsedMilliseconds / 1000.0:F1}s");
            if (adapterPath is not null) Console.WriteLine($"Adapter: {adapterPath}");
            Console.WriteLine("NOTE: CPU/Silk parity confirmed by controlled synthetic GPU-gated tests; real-checkpoint forward+loss smoke tests are scaffolded as Explicit GPU tests.");

            int silkBaseParams = tensors.Values.Sum(v => v.Shape.Aggregate(1, (a, b) => a * b));
            int silkTrainableParams = 0;
            if (!string.IsNullOrWhiteSpace(adapterPath) && File.Exists(adapterPath))
            {
                try { silkTrainableParams = Nivara.AI.LoraAdapterIO.Load(adapterPath).Manifest.TrainableParams ?? 0; } catch { }
            }
            var silkLossCurve = new List<LoraSftEpochLoss>();
            for (int i = 0; i < silkValLossPerEpoch.Count; i++)
            {
                float? trainLoss = i < silkTrainLossPerEpoch.Count ? silkTrainLossPerEpoch[i] : null;
                silkLossCurve.Add(new LoraSftEpochLoss(i + 1, trainLoss, silkValLossPerEpoch[i]));
            }

            string deviceName = runtime.DeviceDescription;
            WorklogEvalMetrics? baseMetrics = null;
            WorklogEvalMetrics? adaptedMetrics = null;
            string? evalDeltas = null;
            int evalExamples = 0;
            long evalElapsedMs = 0;
            if (cli.Eval)
            {
                if (string.IsNullOrWhiteSpace(adapterPath) || !File.Exists(adapterPath))
                    throw new InvalidOperationException("Silk ft-lora eval requires a saved best adapter; no adapter was produced. Disable --eval or ensure training saves an adapter.");
                var evalRowsForGeneration = valRows;
                if (cli.MaxExamples > 0 && evalRowsForGeneration.Count > cli.MaxExamples)
                    evalRowsForGeneration = evalRowsForGeneration.Take(Math.Max(1, cli.MaxExamples / 4)).ToList();
                evalExamples = evalRowsForGeneration.Count;
                if (evalExamples == 0)
                    throw new InvalidOperationException("Silk ft-lora eval requires at least one validation example. Provide validation data or disable --eval.");

                // Free training GPU resources before opening a separate eval session.
                trainer.Dispose();
                runtime.Dispose();

                var evalSw = System.Diagnostics.Stopwatch.StartNew();
                var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);
                if (qwen)
                {
                    var silkConfig = new QwenSilkConfig
                    {
                        HiddenSize = config.HiddenSize,
                        NumHiddenLayers = config.NumHiddenLayers,
                        NumAttentionHeads = config.NumAttentionHeads,
                        NumKeyValueHeads = config.NumKeyValueHeads,
                        IntermediateSize = config.IntermediateSize,
                        VocabSize = config.VocabSize,
                        MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                        RmsNormEps = config.RmsNormEps,
                        RopeTheta = config.RopeTheta,
                    };
                    SilkQwenSession evalSession;
                    try { evalSession = SilkQwenSession.Open(silkConfig, tensors); }
                    catch (Exception ex)
                    {
                        throw new InvalidOperationException($"Silk ft-lora eval failed: OpenCL/Silk unavailable ({ex.Message}). No CPU fallback for --silk eval.", ex);
                    }
                    using (evalSession)
                    {
                        deviceName = evalSession.DeviceDescription;
                        Console.WriteLine($"Eval device: {deviceName}");
                        (baseMetrics, adaptedMetrics, evalDeltas) = EvaluateSilkWorklogGeneration(
                            cli, tokenizer, evalRowsForGeneration, stopIds, config.MaxPositionEmbeddings,
                            evalSession.ForwardPrefillArgmax, evalSession.ForwardCachedArgmax, evalSession.ResetCache,
                            evalSession.LoadAdapterBundle, adapterPath, cli.PerCaseOut);
                    }
                }
                else
                {
                    var silkConfig = new SmolLMConfig
                    {
                        HiddenSize = config.HiddenSize,
                        NumHiddenLayers = config.NumHiddenLayers,
                        NumAttentionHeads = config.NumAttentionHeads,
                        NumKeyValueHeads = config.NumKeyValueHeads,
                        IntermediateSize = config.IntermediateSize,
                        VocabSize = config.VocabSize,
                        MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                        RmsNormEps = config.RmsNormEps,
                        RopeTheta = config.RopeTheta,
                        AttentionBias = config.AttentionBias,
                    };
                    SilkSmolLMSession evalSession;
                    try { evalSession = SilkSmolLMSession.Open(silkConfig, tensors); }
                    catch (Exception ex)
                    {
                        throw new InvalidOperationException($"Silk ft-lora eval failed: OpenCL/Silk unavailable ({ex.Message}). No CPU fallback for --silk eval.", ex);
                    }
                    using (evalSession)
                    {
                        deviceName = evalSession.DeviceDescription;
                        Console.WriteLine($"Eval device: {deviceName}");
                        (baseMetrics, adaptedMetrics, evalDeltas) = EvaluateSilkWorklogGeneration(
                            cli, tokenizer, evalRowsForGeneration, stopIds, config.MaxPositionEmbeddings,
                            evalSession.ForwardPrefillArgmax, evalSession.ForwardCachedArgmax, evalSession.ResetCache,
                            evalSession.LoadAdapterBundle, adapterPath, cli.PerCaseOut);
                    }
                }
                evalSw.Stop();
                evalElapsedMs = evalSw.ElapsedMilliseconds;
            }

            var silkReport = new LoraSftRunReport
            {
                Mode = "ft-lora",
                Backend = "silk",
                Precision = resolvedPrecision,
                Quantization = resolvedQuantization,
                Device = deviceName,
                Model = qwen ? "qwen2.5-0.5b-instruct" : "smollm",
                Template = cli.Template,
                Rank = cli.Rank,
                Alpha = cli.Alpha,
                Targets = cli.Targets,
                MaxLen = cli.MaxLen,
                MaxExamples = cli.MaxExamples,
                Seed = cli.Seed,
                TrainExamples = trainExamples.Count,
                ValExamples = valExamples.Count,
                BaseParams = silkBaseParams,
                AdapterParams = silkTrainableParams,
                TrainableParams = silkTrainableParams,
                TotalParams = silkBaseParams + silkTrainableParams,
                InitialValLoss = initialValLoss,
                BestValLoss = bestVal,
                BestEpoch = bestEpoch,
                ElapsedMs = sw.ElapsedMilliseconds,
                AdapterPath = adapterPath,
                AdapterFormat = adapterPath is null ? null : $"{Nivara.AI.LoraAdapterIO.FormatName}/{Nivara.AI.LoraAdapterIO.Kind}-v{Nivara.AI.LoraAdapterIO.Version}",
                AdapterSha256 = LoraSftRunReport.Sha256File(adapterPath),
                MemoryBudgetBytes = cli.MaxMemory > 0 ? cli.MaxMemory : null,
                MemoryBudgetMode = cli.MaxMemory > 0 ? "advisory" : "unspecified",
                LossCurve = silkLossCurve,
                EvalRan = baseMetrics is not null || adaptedMetrics is not null,
                EvalSplit = (baseMetrics is not null || adaptedMetrics is not null) ? "val" : null,
                EvalExamples = evalExamples,
                BaseMetrics = baseMetrics?.ToReport("Base").Trim(),
                AdaptedMetrics = adaptedMetrics?.ToReport("LoRA-adapted").Trim(),
                EvalDeltas = evalDeltas,
                BaseWorklogMetrics = baseMetrics,
                AdaptedWorklogMetrics = adaptedMetrics,
                EvalElapsedMs = evalElapsedMs,
                DatasetPath = valData,
                DatasetName = Path.GetFileName(valData),
                DatasetProvenanceHash = LoraSftRunReport.TryReadDatasetProvenanceHash(valData),
                DecodeMode = (baseMetrics is not null || adaptedMetrics is not null) ? "greedy" : null,
                EvalMaxNewTokens = cli.Eval ? cli.MaxNewTokens : null,
                TimestampUtc = DateTime.UtcNow.ToString("o"),
                CommandLine = string.Join(' ', Environment.GetCommandLineArgs()),
                ParityStatus = "CPU/Silk parity confirmed by controlled synthetic GPU-gated tests; real-checkpoint forward+loss smoke scaffolded.",
            };
            var silkReportPath = Path.Combine(outDir, "ft-lora-report.json");
            silkReport.Save(silkReportPath);
            silkReport.SaveMarkdown(Path.Combine(outDir, "ft-lora-report.md"));
            Console.WriteLine($"Report: {silkReportPath}");
            Console.WriteLine($"Report (md): {Path.Combine(outDir, "ft-lora-report.md")}");
            return 0;
        }
    }

    static float EvaluateSilk(SilkLlamaLoRATrainer trainer, IReadOnlyList<WorklogTokenizedExample> examples)
    {
        if (examples.Count == 0) return float.PositiveInfinity;
        float sum = 0f;
        for (int i = 0; i < examples.Count; i++)
        {
            var ex = examples[i];
            var (loss, _) = trainer.EvaluatePromptMaskedCrossEntropyLoss(ex.InputIds, ex.Labels);
            sum += loss;
        }
        return sum / examples.Count;
    }

    static SilkLlamaLoRATarget ParseSilkTargets(string targets)
    {
        var result = SilkLlamaLoRATarget.None;
        foreach (var part in targets.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            result |= part.ToLowerInvariant() switch
            {
                "q" => SilkLlamaLoRATarget.Q,
                "k" => SilkLlamaLoRATarget.K,
                "v" => SilkLlamaLoRATarget.V,
                "o" => SilkLlamaLoRATarget.O,
                "ffn" => SilkLlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{part}'. Expected q,k,v,o,ffn.")
            };
        }
        if (result == SilkLlamaLoRATarget.None) result = SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V;
        return result;
    }

    static void Shuffle(int[] values, int seed)
    {
        var rng = new Random(seed);
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    static int RunMatrix()
    {
        Console.Write(SupportMatrix.RenderMarkdown());
        return 0;
    }

    static int RunFtGenerate(CliArgs cli)
    {
        int total = cli.MaxExamples > 0 ? cli.MaxExamples : 450;
        int seed = cli.Seed;
        double valRatio = cli.ValRatio;
        var baseDate = DateTime.ParseExact(cli.BaseDate, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None);
        string outDir = string.IsNullOrWhiteSpace(cli.OutDir)
            ? Path.Combine(FindDefaultPath("data"), "worklog")
            : cli.OutDir;
        Directory.CreateDirectory(outDir);

        var trainPath = Path.Combine(outDir, "train.jsonl");
        var valPath = Path.Combine(outDir, "val.jsonl");
        var testPath = Path.Combine(outDir, "test.jsonl");
        var metaPath = Path.Combine(outDir, "provenance.json");

        bool willWriteVal = valRatio > 0;
        if (!cli.Force && (File.Exists(trainPath) || File.Exists(testPath) || File.Exists(metaPath) || (willWriteVal && File.Exists(valPath))))
        {
            Console.Error.WriteLine($"ERROR: Output files already exist in '{outDir}'. Use --force to overwrite.");
            return 1;
        }

        Console.WriteLine($"Generating deterministic worklog SFT dataset: total={total}, seed={seed}, baseDate={cli.BaseDate}, valRatio={valRatio.ToString(CultureInfo.InvariantCulture)}");
        var all = WorklogSftDataset.GenerateSynthetic(total, seed, baseDate);
        var split = WorklogSftDataset.SplitDeterministic(all, seed, trainRatio: 0.78, valRatio: valRatio);
        var train = split.Train;
        var val = split.Validation;
        var test = split.Test;
        if (!willWriteVal && val.Count > 0)
        {
            test.AddRange(val);
            val = [];
        }

        WorklogSftDataset.SaveJsonl(trainPath, train, force: cli.Force);
        if (willWriteVal)
            WorklogSftDataset.SaveJsonl(valPath, val, force: cli.Force);
        WorklogSftDataset.SaveJsonl(testPath, test, force: cli.Force);

        var meta = new
        {
            format = "nivara-worklog-sft-v1",
            seed,
            total,
            baseDate = cli.BaseDate,
            trainRatio = 0.78,
            valRatio,
            train = train.Count,
            val = val.Count,
            test = test.Count,
            provenanceHash = split.ProvenanceHash,
            fractionRule = "minutes/60 rounded to 2 decimals (MidpointRounding.AwayFromZero), invariant formatting",
            generator = "NivaraFineTuning.WorklogSftDataset.GenerateSynthetic"
        };
        File.WriteAllText(metaPath, JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));

        Console.WriteLine($"Wrote {trainPath} ({train.Count})");
        if (willWriteVal)
            Console.WriteLine($"Wrote {valPath} ({val.Count})");
        Console.WriteLine($"Wrote {testPath} ({test.Count})");
        Console.WriteLine($"Provenance: {split.ProvenanceHash}");
        return 0;
    }

    internal static int RunFtEval(CliArgs cli)
    {
        var modelDir = ResolveModelDir(cli.ModelDir);
        var testData = ResolveDataPath(cli.TestData, cli.DataDir, "test.jsonl");
        bool qwen = IsQwenModelDir(modelDir, cli.Template);
        if (cli.Silk)
            return RunFtEvalSilk(cli, modelDir, testData, qwen);

        var (resolvedPrecision, nativeWeights) = ResolveFtPrecision(cli.Precision);
        Console.WriteLine("=== Nivara LoRA SFT Eval ===");
        Console.WriteLine($"Model: {modelDir}");
        Console.WriteLine($"Test:  {testData}");
        Console.WriteLine($"Template: {cli.Template}, maxNewTokens={cli.MaxNewTokens}, maxExamples={cli.MaxExamples}");
        Console.WriteLine($"Precision: {resolvedPrecision} ({(nativeWeights ? "BF16 storage + F32 compute" : "F32 storage + F32 compute")})");
        if (!string.IsNullOrWhiteSpace(cli.AdapterPath))
            Console.WriteLine($"Adapter: {cli.AdapterPath}");

        var (_, tokenizer) = qwen
            ? LlamaLoader.LoadQwenConfigAndTokenizer(modelDir)
            : LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);
        var testRows = WorklogSftDataset.LoadJsonl(testData);
        if (cli.MaxExamples > 0 && testRows.Count > cli.MaxExamples)
            testRows = testRows.Take(cli.MaxExamples).ToList();

        Console.WriteLine($"Loading model...");
        WorklogEvalMetrics baseMetrics;
        WorklogEvalMetrics? adaptedMetrics = null;
        if (nativeWeights)
        {
            var (model, _, _) = LlamaLoader.LoadModel<float, BFloat16>(modelDir, qwen: qwen, requiresGrad: false);
            model.Eval();
            var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);
            bool hasAdapter = !string.IsNullOrWhiteSpace(cli.AdapterPath);
            string? basePerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapter ? PerCasePath(cli.PerCaseOut, "base") : cli.PerCaseOut);
            string? adaptedPerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapter ? PerCasePath(cli.PerCaseOut, "adapted") : null);
            baseMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, basePerCaseOut);
            if (hasAdapter)
            {
                var adapters = model.AttachLora(ParseTargets(cli.Targets), cli.Rank, cli.Alpha);
                LoadCpuAdapterBundle(cli.AdapterPath!, adapters);
                adaptedMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, adaptedPerCaseOut);
            }
        }
        else
        {
            var (model, _, _) = LlamaLoader.LoadModel<float, float>(modelDir, qwen: qwen, requiresGrad: false);
            model.Eval();
            var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);
            bool hasAdapter = !string.IsNullOrWhiteSpace(cli.AdapterPath);
            string? basePerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapter ? PerCasePath(cli.PerCaseOut, "base") : cli.PerCaseOut);
            string? adaptedPerCaseOut = string.IsNullOrWhiteSpace(cli.PerCaseOut) ? null : (hasAdapter ? PerCasePath(cli.PerCaseOut, "adapted") : null);
            baseMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, basePerCaseOut);
            if (hasAdapter)
            {
                var adapters = model.AttachLora(ParseTargets(cli.Targets), cli.Rank, cli.Alpha);
                LoadCpuAdapterBundle(cli.AdapterPath!, adapters);
                adaptedMetrics = WorklogSftGeneration.Evaluate(model, tokenizer, testRows, cli.Template, cli.MaxNewTokens, stopIds, adaptedPerCaseOut);
            }
        }

        PrintWorklogEvalSummary(baseMetrics, adaptedMetrics);
        Console.WriteLine(baseMetrics.ToReport("Base (component breakdown)"));
        if (adaptedMetrics is not null)
        {
            Console.WriteLine(adaptedMetrics.ToReport("LoRA-adapted (component breakdown)"));
            Console.WriteLine(FormatWorklogEvalDeltas(baseMetrics, adaptedMetrics));
        }

        var evalReport = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "cpu",
            Precision = resolvedPrecision,
            Device = "cpu",
            Model = qwen ? "qwen2.5-0.5b-instruct" : "smollm",
            Template = cli.Template,
            Rank = cli.Rank,
            Alpha = cli.Alpha,
            Targets = cli.Targets,
            MaxLen = cli.MaxLen,
            MaxExamples = cli.MaxExamples,
            Seed = cli.Seed,
            TrainExamples = 0,
            ValExamples = testRows.Count,
            AdapterPath = string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : cli.AdapterPath,
            AdapterFormat = string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : $"{Nivara.AI.LoraAdapterIO.FormatName}/{Nivara.AI.LoraAdapterIO.Kind}-v{Nivara.AI.LoraAdapterIO.Version}",
            AdapterSha256 = LoraSftRunReport.Sha256File(string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : cli.AdapterPath),
            MemoryBudgetBytes = cli.MaxMemory > 0 ? cli.MaxMemory : null,
            MemoryBudgetMode = cli.MaxMemory > 0 ? "advisory" : "unspecified",
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = testRows.Count,
            BaseMetrics = baseMetrics.ToReport("Base").Trim(),
            AdaptedMetrics = adaptedMetrics?.ToReport("LoRA-adapted").Trim(),
            BaseWorklogMetrics = baseMetrics,
            AdaptedWorklogMetrics = adaptedMetrics,
            EvalDeltas = adaptedMetrics is null ? null : FormatWorklogEvalDeltas(baseMetrics, adaptedMetrics),
            DatasetPath = testData,
            DatasetName = Path.GetFileName(testData),
            DatasetProvenanceHash = LoraSftRunReport.TryReadDatasetProvenanceHash(testData),
            DecodeMode = "greedy",
            EvalMaxNewTokens = cli.MaxNewTokens,
            TimestampUtc = DateTime.UtcNow.ToString("o"),
            CommandLine = string.Join(' ', Environment.GetCommandLineArgs()),
        };
        var evalReportPath = Path.Combine(string.IsNullOrWhiteSpace(cli.OutDir) ? Path.GetDirectoryName(cli.AdapterPath) ?? "." : cli.OutDir, "ft-eval-report.json");
        var evalMdPath = Path.Combine(string.IsNullOrWhiteSpace(cli.OutDir) ? Path.GetDirectoryName(cli.AdapterPath) ?? "." : cli.OutDir, "ft-eval-report.md");
        try { evalReport.Save(evalReportPath); Console.WriteLine($"Report: {evalReportPath}"); }
        catch (Exception ex) { Console.WriteLine($"Report write skipped: {ex.Message}"); }
        try { evalReport.SaveMarkdown(evalMdPath); Console.WriteLine($"Report (md): {evalMdPath}"); }
        catch (Exception ex) { Console.WriteLine($"Report (md) write skipped: {ex.Message}"); }
        return 0;
    }


    internal static int RunFtEvalSilk(CliArgs cli, string modelDir, string testData, bool qwen)
    {
        var (resolvedPrecision, _) = ResolveFtPrecision(cli.Precision);
        Console.WriteLine("=== Nivara LoRA SFT Eval (Silk) ===");
        Console.WriteLine($"Model: {modelDir}");
        Console.WriteLine($"Test:  {testData}");
        Console.WriteLine($"Template: {cli.Template}, maxNewTokens={cli.MaxNewTokens}, maxExamples={cli.MaxExamples}");
        Console.WriteLine($"Precision: {resolvedPrecision} (BF16 storage + F32 compute, Silk device path)");
        if (!string.IsNullOrWhiteSpace(cli.AdapterPath))
            Console.WriteLine($"Adapter: {cli.AdapterPath}");

        var (_, tokenizer) = qwen
            ? LlamaLoader.LoadQwenConfigAndTokenizer(modelDir)
            : LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);
        var testRows = WorklogSftDataset.LoadJsonl(testData);
        if (cli.MaxExamples > 0 && testRows.Count > cli.MaxExamples)
            testRows = testRows.Take(cli.MaxExamples).ToList();

        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        if (config.MaxPositionEmbeddings > 0 && cli.MaxLen > config.MaxPositionEmbeddings)
            throw new ArgumentOutOfRangeException(nameof(cli.MaxLen), $"MaxLen {cli.MaxLen} exceeds model MaxPositionEmbeddings {config.MaxPositionEmbeddings}.");

        Console.WriteLine("Loading model tensors...");
        var tensors = SafeTensorsLoader.Read<float>(Path.Combine(modelDir, "model.safetensors"));
        var stopIds = WorklogSftGeneration.GetStopTokenIds(tokenizer, cli.Template);

        if (qwen)
        {
            var silkConfig = new QwenSilkConfig
            {
                HiddenSize = config.HiddenSize,
                NumHiddenLayers = config.NumHiddenLayers,
                NumAttentionHeads = config.NumAttentionHeads,
                NumKeyValueHeads = config.NumKeyValueHeads,
                IntermediateSize = config.IntermediateSize,
                VocabSize = config.VocabSize,
                MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                RmsNormEps = config.RmsNormEps,
                RopeTheta = config.RopeTheta,
            };

            SilkQwenSession session;
            try { session = SilkQwenSession.Open(silkConfig, tensors); }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"ERROR: OpenCL/Silk unavailable: {ex.Message}");
                Console.Error.WriteLine("No CPU fallback for --silk. Run without --silk for CPU reference.");
                return 1;
            }

            using (session)
            {
                Console.WriteLine($"Device: {session.DeviceDescription}");
                return RunFtEvalSilkWithSession(cli, tokenizer, testRows, stopIds, config.MaxPositionEmbeddings,
                    session.DeviceDescription, "qwen2.5-0.5b-instruct",
                    session.ForwardPrefillArgmax, session.ForwardCachedArgmax, session.ResetCache,
                    session.LoadAdapterBundle, testData);
            }
        }
        else
        {
            var silkConfig = new SmolLMConfig
            {
                HiddenSize = config.HiddenSize,
                NumHiddenLayers = config.NumHiddenLayers,
                NumAttentionHeads = config.NumAttentionHeads,
                NumKeyValueHeads = config.NumKeyValueHeads,
                IntermediateSize = config.IntermediateSize,
                VocabSize = config.VocabSize,
                MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                RmsNormEps = config.RmsNormEps,
                RopeTheta = config.RopeTheta,
                AttentionBias = config.AttentionBias,
            };

            SilkSmolLMSession session;
            try { session = SilkSmolLMSession.Open(silkConfig, tensors); }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"ERROR: OpenCL/Silk unavailable: {ex.Message}");
                Console.Error.WriteLine("No CPU fallback for --silk. Run without --silk for CPU reference.");
                return 1;
            }

            using (session)
            {
                Console.WriteLine($"Device: {session.DeviceDescription}");
                return RunFtEvalSilkWithSession(cli, tokenizer, testRows, stopIds, config.MaxPositionEmbeddings,
                    session.DeviceDescription, "smollm",
                    session.ForwardPrefillArgmax, session.ForwardCachedArgmax, session.ResetCache,
                    session.LoadAdapterBundle, testData);
            }
        }
    }

    internal static int RunFtEvalSilkWithSession(
        CliArgs cli,
        Gpt2BpeTokenizer tokenizer,
        IReadOnlyList<WorklogSftExample> testRows,
        int[] stopIds,
        int maxSequenceLength,
        string deviceName,
        string modelName,
        Func<int[], int> prefillArgmax,
        Func<int, int, int> cachedArgmax,
        Action resetCache,
        Action<string> loadAdapterBundle,
        string datasetPath)
    {
        var (baseMetrics, adaptedMetrics, evalDeltas) = EvaluateSilkWorklogGeneration(
            cli, tokenizer, testRows, stopIds, maxSequenceLength,
            prefillArgmax, cachedArgmax, resetCache, loadAdapterBundle, cli.AdapterPath, cli.PerCaseOut);

        var (resolvedPrecision, _) = ResolveFtPrecision(cli.Precision);
        var evalReport = new LoraSftRunReport
        {
            Mode = "ft-eval",
            Backend = "silk",
            Precision = resolvedPrecision,
            Device = deviceName,
            Model = modelName,
            Template = cli.Template,
            Rank = cli.Rank,
            Alpha = cli.Alpha,
            Targets = cli.Targets,
            MaxLen = cli.MaxLen,
            MaxExamples = cli.MaxExamples,
            Seed = cli.Seed,
            TrainExamples = 0,
            ValExamples = testRows.Count,
            AdapterPath = string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : cli.AdapterPath,
            AdapterFormat = string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : $"{Nivara.AI.LoraAdapterIO.FormatName}/{Nivara.AI.LoraAdapterIO.Kind}-v{Nivara.AI.LoraAdapterIO.Version}",
            AdapterSha256 = LoraSftRunReport.Sha256File(string.IsNullOrWhiteSpace(cli.AdapterPath) ? null : cli.AdapterPath),
            MemoryBudgetBytes = cli.MaxMemory > 0 ? cli.MaxMemory : null,
            MemoryBudgetMode = cli.MaxMemory > 0 ? "advisory" : "unspecified",
            EvalRan = true,
            EvalSplit = "test",
            EvalExamples = testRows.Count,
            BaseMetrics = baseMetrics.ToReport("Base").Trim(),
            AdaptedMetrics = adaptedMetrics?.ToReport("LoRA-adapted").Trim(),
            BaseWorklogMetrics = baseMetrics,
            AdaptedWorklogMetrics = adaptedMetrics,
            EvalDeltas = evalDeltas,
            DatasetPath = datasetPath,
            DatasetName = Path.GetFileName(datasetPath),
            DatasetProvenanceHash = LoraSftRunReport.TryReadDatasetProvenanceHash(datasetPath),
            DecodeMode = "greedy",
            EvalMaxNewTokens = cli.MaxNewTokens,
            TimestampUtc = DateTime.UtcNow.ToString("o"),
            CommandLine = string.Join(' ', Environment.GetCommandLineArgs()),
        };
        var evalReportPath = Path.Combine(string.IsNullOrWhiteSpace(cli.OutDir) ? Path.GetDirectoryName(cli.AdapterPath) ?? "." : cli.OutDir, "ft-eval-report.json");
        var evalMdPath = Path.Combine(string.IsNullOrWhiteSpace(cli.OutDir) ? Path.GetDirectoryName(cli.AdapterPath) ?? "." : cli.OutDir, "ft-eval-report.md");
        try { evalReport.Save(evalReportPath); Console.WriteLine($"Report: {evalReportPath}"); }
        catch (Exception ex) { Console.WriteLine($"Report write skipped: {ex.Message}"); }
        try { evalReport.SaveMarkdown(evalMdPath); Console.WriteLine($"Report (md): {evalMdPath}"); }
        catch (Exception ex) { Console.WriteLine($"Report (md) write skipped: {ex.Message}"); }
        return 0;
    }

    static (WorklogEvalMetrics Base, WorklogEvalMetrics? Adapted, string? Deltas) EvaluateSilkWorklogGeneration(
        CliArgs cli,
        Gpt2BpeTokenizer tokenizer,
        IReadOnlyList<WorklogSftExample> evalRows,
        int[] stopIds,
        int maxSequenceLength,
        Func<int[], int> prefillArgmax,
        Func<int, int, int> cachedArgmax,
        Action resetCache,
        Action<string> loadAdapterBundle,
        string? adapterPath,
        string? perCaseOut = null)
    {
        int[] Generate(int[] promptIds) => WorklogSftGeneration.GenerateGreedyCached(
            prefillArgmax, cachedArgmax, resetCache, promptIds, cli.MaxNewTokens, stopIds, maxSequenceLength);

        bool hasAdapter = !string.IsNullOrWhiteSpace(adapterPath);
        string? basePerCaseOut = string.IsNullOrWhiteSpace(perCaseOut) ? null : (hasAdapter ? PerCasePath(perCaseOut, "base") : perCaseOut);
        string? adaptedPerCaseOut = string.IsNullOrWhiteSpace(perCaseOut) ? null : (hasAdapter ? PerCasePath(perCaseOut, "adapted") : null);
        var baseMetrics = WorklogSftGeneration.Evaluate(tokenizer, evalRows, cli.Template, cli.MaxNewTokens, Generate, stopIds, basePerCaseOut);

        WorklogEvalMetrics? adaptedMetrics = null;
        if (hasAdapter)
        {
            Console.WriteLine($"Loading adapter bundle: {adapterPath}");
            loadAdapterBundle(adapterPath!);
            adaptedMetrics = WorklogSftGeneration.Evaluate(tokenizer, evalRows, cli.Template, cli.MaxNewTokens, Generate, stopIds, adaptedPerCaseOut);
        }

        PrintWorklogEvalSummary(baseMetrics, adaptedMetrics);
        Console.WriteLine(baseMetrics.ToReport("Base (component breakdown)"));
        if (adaptedMetrics is not null)
            Console.WriteLine(adaptedMetrics.ToReport("LoRA-adapted (component breakdown)"));

        string? deltas = adaptedMetrics is null ? null : FormatWorklogEvalDeltas(baseMetrics, adaptedMetrics);
        if (deltas is not null) Console.WriteLine(deltas);
        return (baseMetrics, adaptedMetrics, deltas);
    }

    static void PrintWorklogEvalSummary(WorklogEvalMetrics? baseMetrics, WorklogEvalMetrics? adaptedMetrics)
    {
        static string Pct(double value) => string.Create(CultureInfo.InvariantCulture, $"{value * 100:0.0}%");
        if (baseMetrics is not null)
            Console.WriteLine($"Tool-call/behavior success (base): {baseMetrics.CaseSuccessCorrect}/{baseMetrics.CaseSuccessTotal} ({Pct(baseMetrics.CaseSuccessRate)})");
        if (adaptedMetrics is not null)
            Console.WriteLine($"Tool-call/behavior success (adapted): {adaptedMetrics.CaseSuccessCorrect}/{adaptedMetrics.CaseSuccessTotal} ({Pct(adaptedMetrics.CaseSuccessRate)})");
        if (baseMetrics is not null && adaptedMetrics is not null)
            Console.WriteLine(LoraSftRunReport.FormatCaseSuccessDelta(baseMetrics, adaptedMetrics));
    }

    static string? PerCasePath(string? perCaseOut, string suffix)
    {
        if (string.IsNullOrWhiteSpace(perCaseOut)) return null;
        var dir = Path.GetDirectoryName(perCaseOut);
        var name = Path.GetFileNameWithoutExtension(perCaseOut);
        var ext = Path.GetExtension(perCaseOut);
        if (string.IsNullOrEmpty(ext)) ext = ".jsonl";
        var file = $"{name}.{suffix}{ext}";
        return string.IsNullOrEmpty(dir) ? file : Path.Combine(dir, file);
    }

    static string FormatWorklogEvalDeltas(WorklogEvalMetrics baseMetrics, WorklogEvalMetrics adaptedMetrics)
    {
        static string Pct(double value) => string.Create(CultureInfo.InvariantCulture, $"{value * 100:0.0}%");
        static string Pp(double delta) => string.Create(CultureInfo.InvariantCulture, $"{delta * 100.0:+0.0;-0.0;0.0}");
        return
            $"case_success:    {Pp(adaptedMetrics.CaseSuccessRate - baseMetrics.CaseSuccessRate)} pp ({Pct(baseMetrics.CaseSuccessRate)} -> {Pct(adaptedMetrics.CaseSuccessRate)})\n" +
            $"valid_structure: {Pp(adaptedMetrics.ValidStructureRate - baseMetrics.ValidStructureRate)}%\n" +
            $"ticket:          {Pp(adaptedMetrics.TicketAccuracy - baseMetrics.TicketAccuracy)}%\n" +
            $"hours:           {Pp(adaptedMetrics.HoursAccuracy - baseMetrics.HoursAccuracy)}%\n" +
            $"date:            {Pp(adaptedMetrics.DateAccuracy - baseMetrics.DateAccuracy)}%\n" +
            $"convention:      {Pp(adaptedMetrics.ConventionAccuracy - baseMetrics.ConventionAccuracy)}%";
    }

    static void LoadCpuAdapterBundle<TWeight>(string path, IReadOnlyList<LoRALinear<float, TWeight>> adapters)
        where TWeight : struct, System.Numerics.IFloatingPointIeee754<TWeight>
    {
        Nivara.AI.LoraCpuApplier.Apply(adapters, path);
    }

    static string ResolveModelDir(string modelDir)
    {
        if (!string.IsNullOrWhiteSpace(modelDir)) return modelDir;
        var qwen = Path.Combine(FindDefaultPath("data"), "qwen2.5-0.5b-instruct");
        if (Directory.Exists(qwen)) return qwen;
        return FindDefaultPath("data/distilbert");
    }

    static string ResolveDataPath(string explicitPath, string dataDir, string defaultName)
    {
        if (!string.IsNullOrWhiteSpace(explicitPath)) return explicitPath;
        if (!string.IsNullOrWhiteSpace(dataDir))
        {
            var candidate = Path.Combine(dataDir, defaultName);
            if (File.Exists(candidate)) return candidate;
        }
        var worklog = Path.Combine(FindDefaultPath("data"), "worklog", defaultName);
        if (File.Exists(worklog)) return worklog;
        return Path.Combine(FindDefaultPath("data"), defaultName);
    }

    static bool IsQwenModelDir(string modelDir, string template)
    {
        var name = Path.GetFileName(modelDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (name.Contains("qwen", StringComparison.OrdinalIgnoreCase)) return true;
        if (name.Contains("smollm", StringComparison.OrdinalIgnoreCase)) return false;
        return template.Equals("qwen", StringComparison.OrdinalIgnoreCase);
    }

    static LlamaLoRATarget ParseTargets(string targets)
    {
        var result = LlamaLoRATarget.None;
        foreach (var part in targets.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            result |= part.ToLowerInvariant() switch
            {
                "q" => LlamaLoRATarget.Q,
                "k" => LlamaLoRATarget.K,
                "v" => LlamaLoRATarget.V,
                "o" => LlamaLoRATarget.O,
                "ffn" => LlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{part}'. Expected q,k,v,o,ffn.")
            };
        }
        if (result == LlamaLoRATarget.None) result = LlamaLoRATarget.Q | LlamaLoRATarget.V;
        return result;
    }

    internal static string FindDefaultPath(string name)
    {
        var dir = AppContext.BaseDirectory;
        for (int i = 0; i < 5; i++)
        {
            dir = Path.GetDirectoryName(dir);
            if (dir == null) break;
            var candidate = Path.Combine(dir, "samples", name);
            if (Directory.Exists(candidate)) return candidate;
        }
        return Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "samples", name);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> ToBFloat16Tensors(
        Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var result = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count);
        foreach (var kv in src)
        {
            var data = new BFloat16[kv.Value.Data.Length];
            for (int i = 0; i < data.Length; i++) data[i] = BFloat16.CreateChecked(kv.Value.Data[i]);
            result[kv.Key] = (data, kv.Value.Shape);
        }
        return result;
    }

    static void EnsureExists(string path, string label)
    {
        if (!File.Exists(path) && !Directory.Exists(path))
        {
            Console.Error.WriteLine($"ERROR: {label} not found at '{path}'.");
            Console.Error.WriteLine("Run the Python download scripts first to obtain required data.");
            Environment.Exit(1);
        }
    }
}
