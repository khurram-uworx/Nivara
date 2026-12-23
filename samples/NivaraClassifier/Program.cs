using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Training;
using Nivara.Metrics;
using Nivara.Onnx;
using Nivara.Samples;
using Nivara.Silk;
using NivaraClassifier;
using System.Globalization;
using System.Security.Cryptography;

var options = args.Length == 0
    ? InteractiveWizard.Run()
    : Options.Parse(args);

if (options.Help)
{
    Options.PrintHelp();
    if (options.ParseError)
        Environment.ExitCode = 2;
    return;
}

foreach (var (flag, owner) in new[]
{
    ("--num-classes", "parity"),
    ("--lr", "benchmark"),
    ("--tolerance", "parity"),
    ("--precision", "parity"),
    ("--quantization", "parity"),
    ("--json", "parity"),
})
{
    if (options.Supplied.Contains(flag) && options.Command != owner)
    {
        Console.Error.WriteLine($"{flag} is supported only with --command {owner}.");
        Environment.ExitCode = 2;
        return;
    }
}

if (options.Silk && options.Command is not ("train" or "predict" or "benchmark" or "parity"))
{
    Console.Error.WriteLine("--silk is supported only with --command train, predict, benchmark or parity.");
    Environment.ExitCode = 2;
    return;
}

if (!string.IsNullOrWhiteSpace(options.CheckpointPath) && options.Command != "parity")
{
    Console.Error.WriteLine("--checkpoint is supported only with --command parity.");
    Environment.ExitCode = 2;
    return;
}
if (!string.IsNullOrWhiteSpace(options.CheckpointPath) && !File.Exists(options.CheckpointPath))
{
    Console.Error.WriteLine($"Checkpoint not found: {options.CheckpointPath}");
    Environment.ExitCode = 2;
    return;
}

if (options.Precision is not ("f32" or "bf16" or "fp16"))
{
    Console.Error.WriteLine($"Unsupported --precision '{options.Precision}'. Supported: f32, bf16, fp16.");
    Environment.ExitCode = 2;
    return;
}
if (options.Quantization is not ("none" or "int8-block32"))
{
    Console.Error.WriteLine($"Unsupported --quantization '{options.Quantization}'. Supported: none, int8-block32.");
    Environment.ExitCode = 2;
    return;
}
if (options.NumClasses < 2)
{
    Console.Error.WriteLine("--num-classes must be >= 2.");
    Environment.ExitCode = 2;
    return;
}
if (options.Tolerance <= 0 || !double.IsFinite(options.Tolerance))
{
    Console.Error.WriteLine("--tolerance must be a positive finite number.");
    Environment.ExitCode = 2;
    return;
}
if (options.Silk && options.Command == "predict" && !string.IsNullOrWhiteSpace(options.LoadOnnxPath))
{
    Console.Error.WriteLine("--silk cannot be used with --load-onnx (ONNX Runtime has its own providers).");
    Environment.ExitCode = 2;
    return;
}
if (options.Command == "benchmark" && !string.IsNullOrWhiteSpace(options.LoadOnnxPath))
{
    Console.Error.WriteLine("--benchmark does not use --load-onnx; it measures the Nivara and Silk paths.");
    Environment.ExitCode = 2;
    return;
}
if (options.Command == "parity")
{
    if (!options.Silk)
    {
        Console.Error.WriteLine("--command parity requires --silk (CPU↔Silk numeric parity oracle; no CPU-only parity mode).");
        Environment.ExitCode = 2;
        return;
    }
    if (!string.IsNullOrWhiteSpace(options.LoadOnnxPath))
    {
        Console.Error.WriteLine("--command parity does not use --load-onnx.");
        Environment.ExitCode = 2;
        return;
    }
}
if (options.Command == "train")
    RunTraining(options);
else if (options.Command == "predict")
    RunPrediction(options);
else if (options.Command == "benchmark")
    Benchmark.Run(options);
else if (options.Command == "parity")
    RunParity(options);
else if (options.Command == "generate")
    RunGenerate(options);
else if (options.Command == "onnx-compare")
    RunOnnxCompare(options);
else
    Options.PrintHelp();

return;

// ── Commands ────────────────────────────────────────────────────────────────

void RunGenerate(Options opt)
{
    string csvPath = opt.DataPath ?? Path.Combine("samples", "data", "sentiment_data.csv");
    string? dir = Path.GetDirectoryName(csvPath);
    if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
        Directory.CreateDirectory(dir);
    DataGenerator.SaveCsv(csvPath, opt.NumSamples, opt.Seed);
    Console.WriteLine($"Generated {opt.NumSamples} samples → {csvPath}");
}

void RunParity(Options opt)
{
    // Deterministic CPU↔Silk numeric parity oracle (not a demo smoke).
    // Compares logits (max abs diff) and argmax on identical weights/inputs, either seeded
    // synthetically or loaded from a Nivara checkpoint with a recorded artifact model id.
    float logitTol = (float)opt.Tolerance;
    int vocab = Math.Max(32, opt.MaxVocab > 0 ? Math.Min(opt.MaxVocab, 256) : 64);
    int embed = opt.EmbeddingDim;
    int hidden = opt.HiddenDim;
    int seqLen = opt.MaxSeqLen;
    int batch = Math.Max(1, Math.Min(opt.BatchSize, 8));
    int seed = opt.Seed;
    int numClasses = opt.NumClasses;
    string mode = (opt.Mode ?? "all").ToLowerInvariant();
    var precision = opt.Precision switch { "bf16" => GpuTextClassifierPrecision.BF16, "fp16" => GpuTextClassifierPrecision.F16, _ => GpuTextClassifierPrecision.F32 };
    var quant = opt.Quantization switch { "int8-block32" => GpuTextClassifierQuantization.Int8Block32, _ => GpuTextClassifierQuantization.None };

    string source = string.IsNullOrWhiteSpace(opt.CheckpointPath) ? "synthetic" : "checkpoint";
    string? checkpointSha256 = null;
    string? modelId = null;
    CheckpointParityWeights? checkpointWeights = null;
    if (source == "checkpoint")
    {
        if (mode == "all")
        {
            Console.Error.WriteLine("--checkpoint requires an explicit --mode linear, conv or token (not all).");
            Environment.ExitCode = 2;
            return;
        }
        using (var checkpointStream = File.OpenRead(opt.CheckpointPath!))
            checkpointSha256 = Convert.ToHexString(SHA256.HashData(checkpointStream)).ToLowerInvariant();
        modelId = "nivara-classifier-" + checkpointSha256[..16];
        try
        {
            checkpointWeights = LoadCheckpointWeights(opt.CheckpointPath!, mode, seqLen);
        }
        catch (Exception ex) when (ex is InvalidDataException or ArgumentException or NotSupportedException or IOException or InvalidOperationException)
        {
            Console.Error.WriteLine($"Checkpoint cannot be used for parity: {ex.Message}");
            Environment.ExitCode = 2;
            return;
        }
        vocab = checkpointWeights.Vocab;
        embed = checkpointWeights.Embed;
        hidden = checkpointWeights.Hidden;
        numClasses = checkpointWeights.NumClasses;
    }

    var modes = mode switch
    {
        "all" => new[] { "linear", "conv", "token" },
        "linear" or "conv" or "token" => new[] { mode },
        _ => null
    };
    if (modes is null)
    {
        Console.Error.WriteLine($"Unknown --mode '{opt.Mode}' for parity. Expected linear, conv, token, or all.");
        Environment.ExitCode = 2;
        return;
    }

    if (!opt.Json)
    {
        Console.WriteLine("NivaraClassifier parity (CPU↔Silk numeric oracle)");
        var quantNote = opt.Quantization == "int8-block32"
            ? "weight-only block32 dequant-on-kernel runtime (F32 activations; F32 master + re-quantize after optimizer step)"
            : "none";
        Console.WriteLine($"  surface: dtype/precision={opt.Precision.ToUpperInvariant()} (GPU compute/storage); quantization={opt.Quantization} ({quantNote}); native-weight-format=.ntcw (save/load; runtime SetWeights/CPU-layout)");
        Console.WriteLine(source == "checkpoint"
            ? $"  source: checkpoint={opt.CheckpointPath} modelId={modelId} sha256={checkpointSha256}"
            : $"  source: synthetic seed={seed}");
        Console.WriteLine($"  config: vocab={vocab} embed={embed} hidden={hidden} seqLen={seqLen} batch={batch} numClasses={numClasses} seed={seed} modes={string.Join(",", modes)}");
        Console.WriteLine($"  tolerance: maxAbsLogitDiff <= {logitTol:E1}, argmaxMismatches == 0");
    }

    var results = new List<ParityResult>();
    bool allPass = true;
    foreach (var m in modes)
    {
        try
        {
            var result = m switch
            {
                "linear" => ParityLinear(vocab, embed, hidden, seqLen, batch, numClasses, seed, logitTol, precision, quant, checkpointWeights),
                "conv" => ParityConv(vocab, embed, hidden, seqLen, batch, numClasses, seed, logitTol, precision, quant, checkpointWeights),
                "token" => ParityToken(vocab, embed, hidden, seqLen, batch, numClasses, seed, logitTol, precision, quant, checkpointWeights),
                _ => throw new InvalidOperationException($"Unhandled mode '{m}'.")
            };
            results.Add(result);
            if (!opt.Json)
                Console.WriteLine($"  mode={result.Mode} batch={result.Batch} seqLen={result.SeqLen} maxAbsLogitDiff={result.MaxAbs:E6} argmaxMismatches={result.ArgmaxMismatches} => {(result.Pass ? "PASS" : "FAIL")}");
            if (!result.Pass) allPass = false;
        }
        catch (InvalidOperationException ex) when (ex.Message.Contains("OpenCL", StringComparison.OrdinalIgnoreCase) || ex.Message.Contains("Silk", StringComparison.OrdinalIgnoreCase))
        {
            if (opt.Json)
            {
                Console.WriteLine("{\"ok\":false,\"error\":\"Silk/OpenCL unavailable\",\"mode\":\"" + m + "\",\"message\":" + JsonString(ex.Message) + "}");
            }
            else
            {
                Console.Error.WriteLine($"  mode={m} => FAIL (Silk/OpenCL unavailable: {ex.Message})");
                Console.Error.WriteLine("No CPU fallback for --silk parity.");
            }
            Environment.ExitCode = 1;
            return;
        }
        catch (NotSupportedException ex)
        {
            if (opt.Json)
                Console.WriteLine("{\"ok\":false,\"error\":\"unsupported\",\"mode\":\"" + m + "\",\"message\":" + JsonString(ex.Message) + "}");
            else
                Console.Error.WriteLine($"  mode={m} => FAIL (unsupported: {ex.Message})");
            Environment.ExitCode = 1;
            return;
        }
    }

    if (opt.Json)
    {
        Console.Write("{\"ok\":" + (allPass ? "true" : "false"));
        Console.Write($",\"source\":\"{source}\"");
        if (modelId is not null)
            Console.Write($",\"modelId\":\"{modelId}\",\"checkpointSha256\":\"{checkpointSha256}\"");
        Console.Write($",\"precision\":\"{opt.Precision}\",\"quantization\":\"{opt.Quantization}\"");
        Console.Write($",\"config\":{{\"vocab\":{vocab},\"embed\":{embed},\"hidden\":{hidden},\"seqLen\":{seqLen},\"batch\":{batch},\"numClasses\":{numClasses},\"seed\":{seed},\"tolerance\":{logitTol.ToString("R", CultureInfo.InvariantCulture)}}}");
        Console.Write(",\"results\":[");
        for (int i = 0; i < results.Count; i++)
        {
            if (i > 0) Console.Write(",");
            var r = results[i];
            Console.Write($"{{\"mode\":\"{r.Mode}\",\"batch\":{r.Batch},\"seqLen\":{r.SeqLen},\"maxAbsLogitDiff\":{r.MaxAbs.ToString("R", CultureInfo.InvariantCulture)},\"argmaxMismatches\":{r.ArgmaxMismatches},\"pass\":{(r.Pass ? "true" : "false")}}}");
        }
        Console.WriteLine("]}");
    }
    else if (!allPass)
    {
        Console.Error.WriteLine("PARITY FAIL");
    }
    else
    {
        Console.WriteLine("PARITY PASS");
    }

    if (!allPass) Environment.ExitCode = 1;
}

static string JsonString(string value)
{
    return "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "\\r").Replace("\n", "\\n") + "\"";
}

static CheckpointParityWeights LoadCheckpointWeights(string path, string mode, int seqLen)
{
    var checkpoint = ModelSerializer.LoadCheckpoint<float>(path);
    string hiddenBiasName = mode == "conv" ? "Module_4.Bias" : "Module_1.Bias";
    string classBiasName = mode == "conv" ? "Module_5.Bias" : "Module_2.Bias";
    if (!checkpoint.Parameters.TryGetValue("Module_0.Weight", out var embedding)
        || !checkpoint.Parameters.TryGetValue(hiddenBiasName, out var hiddenBias)
        || !checkpoint.Parameters.TryGetValue(classBiasName, out var classBias))
        throw new InvalidDataException($"Checkpoint is not a {mode} classifier (expected Module_0.Weight, {hiddenBiasName} and {classBiasName}).");
    if (embedding.Shape.Length != 2)
        throw new InvalidDataException("Embedding parameter is not rank-2.");

    int vocab = embedding.Shape[0];
    int embed = embedding.Shape[1];
    int hidden = hiddenBias.Shape.Aggregate(1, (a, b) => a * b);
    int numClasses = classBias.Shape.Aggregate(1, (a, b) => a * b);
    int expectedParameters = mode == "conv" ? 11 : 5;
    if (checkpoint.Parameters.Count != expectedParameters)
        throw new InvalidDataException($"--mode {mode} requires a checkpoint with {expectedParameters} parameters; found {checkpoint.Parameters.Count}.");
    if (vocab < 1 || embed < 1 || hidden < 1 || numClasses < 2)
        throw new InvalidDataException("Checkpoint parameter shapes are invalid for classifier parity.");

    float[]? c1w = null, c1b = null, c2w = null, c2b = null, c3w = null, c3b = null;
    if (mode == "conv")
    {
        var conv = new ConvTextClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
        ModelSerializer.Load(conv, path);
        conv.Eval();
        var ps = conv.GetParameters().Values.ToArray();
        int convHidden = 64 * 3 * seqLen;
        if (ps[7].Tensor.Data.Length != hidden * convHidden)
            throw new InvalidDataException($"Checkpoint fc1 width {ps[7].Tensor.Data.Length / hidden} does not match seqLen {seqLen} (expected {convHidden}).");
        c1w = ps[1].Tensor.Data.ToArray(); c1b = ps[2].Tensor.Data.ToArray();
        c2w = ps[3].Tensor.Data.ToArray(); c2b = ps[4].Tensor.Data.ToArray();
        c3w = ps[5].Tensor.Data.ToArray(); c3b = ps[6].Tensor.Data.ToArray();
        var embConv = ps[0].Tensor.Data.ToArray();
        return new CheckpointParityWeights(vocab, embed, hidden, numClasses, embConv,
            ps[7].Tensor.Data.ToArray(), ps[8].Tensor.Data.ToArray(),
            ps[9].Tensor.Data.ToArray(), ps[10].Tensor.Data.ToArray(),
            c1w, c1b, c2w, c2b, c3w, c3b);
    }

    if (mode == "linear")
    {
        var linear = new TextClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
        ModelSerializer.Load(linear, path);
        linear.Eval();
        var ps = linear.GetParameters().Values.ToArray();
        return new CheckpointParityWeights(vocab, embed, hidden, numClasses, ps[0].Tensor.Data.ToArray(),
            ps[1].Tensor.Data.ToArray(), ps[2].Tensor.Data.ToArray(),
            ps[3].Tensor.Data.ToArray(), ps[4].Tensor.Data.ToArray(),
            null, null, null, null, null, null);
    }

    var token = new TokenClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
    ModelSerializer.Load(token, path);
    token.Eval();
    var tp = token.GetParameters().Values.ToArray();
    return new CheckpointParityWeights(vocab, embed, hidden, numClasses, tp[0].Tensor.Data.ToArray(),
        tp[1].Tensor.Data.ToArray(), tp[2].Tensor.Data.ToArray(),
        tp[3].Tensor.Data.ToArray(), tp[4].Tensor.Data.ToArray(),
        null, null, null, null, null, null);
}

static ParityResult ParityLinear(int vocab, int embed, int hidden, int seqLen, int batch, int numClasses, int seed, float tol, GpuTextClassifierPrecision precision, GpuTextClassifierQuantization quant, CheckpointParityWeights? weights = null)
{
    var rng = new Random(seed);
    float[] emb = weights?.Emb ?? Rand(vocab * embed, rng);
    float[] fc1Cpu = weights?.Fc1W ?? Rand(hidden * embed, rng);
    float[] fc1B = weights?.Fc1B ?? Rand(hidden, rng);
    float[] fc2Cpu = weights?.Fc2W ?? Rand(numClasses * hidden, rng);
    float[] fc2B = weights?.Fc2B ?? Rand(numClasses, rng);
    int[] tokens = Tokens(batch, seqLen, vocab, seed + 100);

    var cpu = new TextClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
    SeedLinearCpu(cpu, emb, fc1Cpu, fc1B, fc2Cpu, fc2B);
    cpu.Eval();

    using var gpu = new GpuTextLinearClassifier(vocab, embed, hidden, seed, numClasses, precision, quant);
    gpu.SetWeightsCpuLayout(vocab, embed, seqLen, emb, fc1Cpu, fc1B, fc2Cpu, fc2B);

    var cpuLogits = ForwardLinearCpu(cpu, tokens, batch, seqLen);
    var gpuLogits = gpu.Forward(tokens, batch, seqLen);
    return Compare("linear", batch, seqLen, numClasses, cpuLogits, gpuLogits, tol);
}

static ParityResult ParityConv(int vocab, int embed, int hidden, int seqLen, int batch, int numClasses, int seed, float tol, GpuTextClassifierPrecision precision, GpuTextClassifierQuantization quant, CheckpointParityWeights? weights = null)
{
    if (weights is not null && weights.C1W is null)
        throw new NotSupportedException("Checkpoint does not contain conv classifier weights.");
    var rng = new Random(seed);
    int convHidden = 64 * 3 * seqLen;
    float[] emb = weights?.Emb ?? Rand(vocab * embed, rng);
    float[] c1w = weights?.C1W ?? Rand(64 * embed * 3, rng); float[] c1b = weights?.C1B ?? Rand(64, rng);
    float[] c2w = weights?.C2W ?? Rand(64 * embed * 5, rng); float[] c2b = weights?.C2B ?? Rand(64, rng);
    float[] c3w = weights?.C3W ?? Rand(64 * embed * 7, rng); float[] c3b = weights?.C3B ?? Rand(64, rng);
    float[] fc1Cpu = weights?.Fc1W ?? Rand(hidden * convHidden, rng); float[] fc1B = weights?.Fc1B ?? Rand(hidden, rng);
    float[] fc2Cpu = weights?.Fc2W ?? Rand(numClasses * hidden, rng); float[] fc2B = weights?.Fc2B ?? Rand(numClasses, rng);
    int[] tokens = Tokens(batch, seqLen, vocab, seed + 200);

    var cpu = new ConvTextClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
    SeedConvCpu(cpu, vocab, embed, seqLen, emb, c1w, c1b, c2w, c2b, c3w, c3b, fc1Cpu, fc1B, fc2Cpu, fc2B);
    cpu.Eval();

    using var gpu = new GpuTextConvClassifier(vocab, embed, hidden, seqLen, seed, numClasses, precision, quant);
    gpu.SetWeightsCpuLayout(vocab, embed, seqLen, emb, c1w, c1b, c2w, c2b, c3w, c3b, fc1Cpu, fc1B, fc2Cpu, fc2B);

    var cpuLogits = ForwardConvCpu(cpu, tokens, batch, seqLen);
    var gpuLogits = gpu.Forward(tokens, batch);
    return Compare("conv", batch, seqLen, numClasses, cpuLogits, gpuLogits, tol);
}

static ParityResult ParityToken(int vocab, int embed, int hidden, int seqLen, int batch, int numClasses, int seed, float tol, GpuTextClassifierPrecision precision, GpuTextClassifierQuantization quant, CheckpointParityWeights? weights = null)
{
    var rng = new Random(seed);
    float[] emb = weights?.Emb ?? Rand(vocab * embed, rng);
    float[] fc1Cpu = weights?.Fc1W ?? Rand(hidden * embed, rng);
    float[] fc1B = weights?.Fc1B ?? Rand(hidden, rng);
    float[] fc2Cpu = weights?.Fc2W ?? Rand(numClasses * hidden, rng);
    float[] fc2B = weights?.Fc2B ?? Rand(numClasses, rng);
    int[] tokens = Tokens(batch, seqLen, vocab, seed + 300);

    var cpu = new TokenClassifierModel<float>(vocab, embed, hidden, numClasses, seqLen);
    SeedTokenCpu(cpu, vocab, embed, emb, fc1Cpu, fc1B, fc2Cpu, fc2B);
    cpu.Eval();

    using var gpu = new GpuTokenClassifier(vocab, embed, hidden, seed, numClasses, precision, quant);
    gpu.SetWeightsCpuLayout(vocab, embed, seqLen, emb, fc1Cpu, fc1B, fc2Cpu, fc2B);

    var cpuLogits = ForwardTokenCpu(cpu, tokens, batch, seqLen);
    var gpuLogits = gpu.Forward(tokens, batch, seqLen);
    return Compare("token", batch, seqLen, numClasses, cpuLogits, gpuLogits, tol);
}

static ParityResult Compare(string mode, int batch, int seqLen, int numClasses, float[] cpuLogits, float[] gpuLogits, float tol)
{
    if (cpuLogits.Length != gpuLogits.Length)
        return new ParityResult(mode, batch, seqLen, float.PositiveInfinity, -1, false);
    float maxAbs = 0f;
    for (int i = 0; i < cpuLogits.Length; i++)
    {
        float diff = MathF.Abs(cpuLogits[i] - gpuLogits[i]);
        if (diff > maxAbs) maxAbs = diff;
    }
    int rows = cpuLogits.Length / numClasses;
    int mismatches = 0;
    for (int r = 0; r < rows; r++)
    {
        int cpuArg = ArgMax(cpuLogits, r * numClasses, numClasses);
        int gpuArg = ArgMax(gpuLogits, r * numClasses, numClasses);
        if (cpuArg != gpuArg) mismatches++;
    }
    return new ParityResult(mode, batch, seqLen, maxAbs, mismatches, maxAbs <= tol && mismatches == 0);
}

static int ArgMax(float[] values, int offset, int count)
{
    int best = 0;
    float bestVal = values[offset];
    for (int i = 1; i < count; i++)
    {
        float v = values[offset + i];
        if (v > bestVal) { bestVal = v; best = i; }
    }
    return best;
}

static float[] Rand(int count, Random rng)
{
    var values = new float[count];
    for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
    return values;
}

static int[] Tokens(int batch, int seqLen, int vocab, int seed)
{
    var rng = new Random(seed);
    var tokens = new int[batch * seqLen];
    for (int i = 0; i < tokens.Length; i++) tokens[i] = rng.Next(1, vocab);
    return tokens;
}

static void SeedLinearCpu(TextClassifierModel<float> model, float[] emb, float[] fc1Cpu, float[] fc1B, float[] fc2Cpu, float[] fc2B)
{
    var ps = model.GetParameters().Values.ToArray();
    ps[0].Tensor = ReverseGradTensor<float>.FromMatrix(emb, ps[0].Tensor.Shape[0], ps[0].Tensor.Shape[1], requiresGrad: false);
    ps[1].Tensor = ReverseGradTensor<float>.FromMatrix(fc1Cpu, ps[1].Tensor.Shape[0], ps[1].Tensor.Shape[1], requiresGrad: false);
    ps[2].Tensor = ReverseGradTensor<float>.FromMatrix(fc1B, 1, fc1B.Length, requiresGrad: false);
    ps[3].Tensor = ReverseGradTensor<float>.FromMatrix(fc2Cpu, ps[3].Tensor.Shape[0], ps[3].Tensor.Shape[1], requiresGrad: false);
    ps[4].Tensor = ReverseGradTensor<float>.FromMatrix(fc2B, 1, fc2B.Length, requiresGrad: false);
}

static void SeedTokenCpu(TokenClassifierModel<float> model, int vocab, int embed, float[] emb, float[] fc1Cpu, float[] fc1B, float[] fc2Cpu, float[] fc2B)
{
    int numClasses = fc2B.Length;
    var ps = model.GetParameters().Values.ToArray();
    ps[0].Tensor = ReverseGradTensor<float>.FromMatrix(emb, vocab, embed, requiresGrad: false);
    ps[1].Tensor = ReverseGradTensor<float>.FromMatrix(fc1Cpu, fc1Cpu.Length / embed, embed, requiresGrad: false);
    ps[2].Tensor = ReverseGradTensor<float>.FromMatrix(fc1B, 1, fc1B.Length, requiresGrad: false);
    ps[3].Tensor = ReverseGradTensor<float>.FromMatrix(fc2Cpu, numClasses, fc2Cpu.Length / numClasses, requiresGrad: false);
    ps[4].Tensor = ReverseGradTensor<float>.FromMatrix(fc2B, 1, fc2B.Length, requiresGrad: false);
}

static void SeedConvCpu(ConvTextClassifierModel<float> model, int vocab, int embed, int seqLen,
    float[] emb, float[] c1w, float[] c1b, float[] c2w, float[] c2b, float[] c3w, float[] c3b,
    float[] fc1Cpu, float[] fc1B, float[] fc2Cpu, float[] fc2B)
{
    model.SetWeights(vocab, embed, seqLen, emb, c1w, c1b, c2w, c2b, c3w, c3b, fc1Cpu, fc1B, fc2Cpu, fc2B);
}

static float[] ForwardLinearCpu(TextClassifierModel<float> model, int[] tokens, int batch, int seqLen)
{
    var data = new float[tokens.Length];
    for (int i = 0; i < tokens.Length; i++) data[i] = tokens[i];
    var input = ReverseGradTensor<float>.FromMatrix(data, batch, seqLen, requiresGrad: false);
    var logits = model.Forward(input);
    return logits.Data.ToArray();
}

static float[] ForwardConvCpu(ConvTextClassifierModel<float> model, int[] tokens, int batch, int seqLen)
{
    var data = new float[tokens.Length];
    for (int i = 0; i < tokens.Length; i++) data[i] = tokens[i];
    var input = ReverseGradTensor<float>.FromMatrix(data, batch, seqLen, requiresGrad: false);
    var logits = model.Forward(input);
    return logits.Data.ToArray();
}

static float[] ForwardTokenCpu(TokenClassifierModel<float> model, int[] tokens, int batch, int seqLen)
{
    var data = new float[tokens.Length];
    for (int i = 0; i < tokens.Length; i++) data[i] = tokens[i];
    var input = ReverseGradTensor<float>.FromMatrix(data, batch, seqLen, requiresGrad: false);
    var logits = model.Forward(input);
    return logits.Data.ToArray();
}

void RunTraining(Options opt)
{
    string csvPath = opt.DataPath ?? Path.Combine("samples", "data", "sentiment_data.csv");
    if (!File.Exists(csvPath))
    {
        Console.WriteLine($"Data file not found: {csvPath}");
        Console.WriteLine("Run with --command generate first, or specify --data-path.");
        return;
    }

    var (allTexts, allLabels) = DataGenerator.LoadCsv(csvPath);

    var tokenizer = TextTokenizer.FromDocuments(allTexts, maxVocabSize: opt.MaxVocab);
    Console.WriteLine($"Vocabulary size: {tokenizer.VocabSize}");
    Console.WriteLine($"Mode: {opt.Mode}");

    int trainCount = (int)(allTexts.Length * 0.8);
    var trainTexts = allTexts.AsSpan(0, trainCount).ToArray();
    var trainLabels = allLabels.AsSpan(0, trainCount).ToArray();
    var testTexts = allTexts.AsSpan(trainCount).ToArray();
    var testLabels = allLabels.AsSpan(trainCount).ToArray();

    var trainTokens = new int[trainCount * opt.MaxSeqLen];
    for (int i = 0; i < trainCount; i++)
    {
        var encoded = tokenizer.Encode(trainTexts[i], fixedLength: opt.MaxSeqLen);
        Array.Copy(encoded, 0, trainTokens, i * opt.MaxSeqLen, opt.MaxSeqLen);
    }

    var testTokens = new int[testLabels.Length * opt.MaxSeqLen];
    for (int i = 0; i < testLabels.Length; i++)
    {
        var encoded = tokenizer.Encode(testTexts[i], fixedLength: opt.MaxSeqLen);
        Array.Copy(encoded, 0, testTokens, i * opt.MaxSeqLen, opt.MaxSeqLen);
    }

    bool wantSilk = opt.Silk;
    if (wantSilk && opt.Mode == "conv")
    {
        GpuTextConvClassifier? silkConv = null;
        try
        {
            silkConv = new GpuTextConvClassifier(tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, opt.MaxSeqLen, opt.Seed);
        }
        catch (InvalidOperationException ex)
        {
            Console.Error.WriteLine($"Silk/OpenCL unavailable: {ex.Message}");
            Environment.Exit(1);
        }

        if (silkConv is not null)
        {
            Console.WriteLine("Training conv on Silk (device forward, device backward)...");
            var epochs = silkConv.Train(trainTokens, trainLabels, opt.BatchSize, opt.MaxSeqLen, opt.Epochs, (float)opt.LearningRate, opt.Seed);
            foreach (var e in epochs)
                Console.WriteLine($"  epoch {e.Epoch}: loss={e.Loss:F4} ({e.Elapsed.TotalSeconds:F1}s)");

            var layout = silkConv.ExportCpuLayout();
            var cpuModel = new ConvTextClassifierModel<float>(tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, 2, opt.MaxSeqLen);
            cpuModel.SetWeights(tokenizer.VocabSize, opt.EmbeddingDim, opt.MaxSeqLen,
                layout.Embedding, layout.Conv1W, layout.Conv1B, layout.Conv2W, layout.Conv2B,
                layout.Conv3W, layout.Conv3B, layout.Fc1W, layout.Fc1B, layout.Fc2W, layout.Fc2B);

            var convPredicted = new int[testLabels.Length];
            var convActual = new int[testLabels.Length];
            for (int i = 0; i < testLabels.Length; i++)
            {
                var encoded2 = tokenizer.Encode(testTexts[i], fixedLength: opt.MaxSeqLen);
                var preds2 = cpuModel.Predict(encoded2);
                convPredicted[i] = preds2[0];
                convActual[i] = testLabels[i];
            }
            var convMatrix = NivaraMetrics.ConfusionMatrixFrame(
                NivaraColumn.Create(convPredicted),
                NivaraColumn.Create(convActual));
            long convCorrect = 0;
            for (int r = 0; r < convMatrix.RowCount; r++)
                convCorrect += convMatrix.GetColumn<long>("Correct")[r];
            double convAccuracy = testLabels.Length > 0 ? (double)convCorrect / testLabels.Length : 0.0;
            Console.WriteLine($"Silk-trained (conv) test accuracy: {convAccuracy:P1} ({convCorrect}/{testLabels.Length})");

            if (!string.IsNullOrWhiteSpace(opt.SavePath))
            {
                ModelSerializer.Save(cpuModel, opt.SavePath);
                Console.WriteLine($"Saved model: {opt.SavePath}");
            }
            string convVocabPath = Path.Combine("samples", "data", "classifier.vocab.json");
            if (!string.IsNullOrWhiteSpace(opt.SavePath))
                convVocabPath = Path.ChangeExtension(opt.SavePath, ".vocab.json");
            tokenizer.Save(convVocabPath);
            Console.WriteLine($"Saved vocabulary: {convVocabPath}");
            silkConv.Dispose();
            Console.WriteLine("Done.");
            return;
        }
    }

    if (wantSilk)
    {
        GpuTextLinearClassifier? silkModel = null;
        try
        {
            silkModel = new GpuTextLinearClassifier(tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, opt.Seed);
        }
        catch (InvalidOperationException ex)
        {
            Console.Error.WriteLine($"Silk/OpenCL unavailable: {ex.Message}");
            Environment.Exit(1);
        }

        if (silkModel is not null)
        {
            Console.WriteLine("Training on Silk (device backward, device Adam)...");
            var epochs = silkModel.Train(trainTokens, trainLabels, opt.BatchSize, opt.MaxSeqLen, opt.Epochs, (float)opt.LearningRate, opt.Seed);
            foreach (var e in epochs)
                Console.WriteLine($"  epoch {e.Epoch}: loss={e.Loss:F4} ({e.Elapsed.TotalSeconds:F1}s)");

            var layout = silkModel.ExportCpuLayout();
            var cpuModel = new TextClassifierModel<float>(tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, 2, opt.MaxSeqLen);
            cpuModel.SetWeights(layout.Embedding, layout.Fc1W, layout.Fc1B, layout.Fc2W, layout.Fc2B);

            var gpuPredicted = new int[testLabels.Length];
            var gpuActual = new int[testLabels.Length];
            for (int i = 0; i < testLabels.Length; i++)
            {
                var encoded = tokenizer.Encode(testTexts[i], fixedLength: opt.MaxSeqLen);
                var preds = cpuModel.Predict(encoded);
                gpuPredicted[i] = preds[0];
                gpuActual[i] = testLabels[i];
            }
            var gpuMatrix = NivaraMetrics.ConfusionMatrixFrame(
                NivaraColumn.Create(gpuPredicted),
                NivaraColumn.Create(gpuActual));
            long gpuCorrect = 0;
            for (int r = 0; r < gpuMatrix.RowCount; r++)
                gpuCorrect += gpuMatrix.GetColumn<long>("Correct")[r];
            double gpuAccuracyValue = testLabels.Length > 0 ? (double)gpuCorrect / testLabels.Length : 0.0;
            Console.WriteLine($"Silk-trained test accuracy: {gpuAccuracyValue:P1} ({gpuCorrect}/{testLabels.Length})");

            if (!string.IsNullOrWhiteSpace(opt.SavePath))
            {
                ModelSerializer.Save(cpuModel, opt.SavePath);
                Console.WriteLine($"Saved model: {opt.SavePath}");
            }
            string gpuVocabPath = Path.Combine("samples", "data", "classifier.vocab.json");
            if (!string.IsNullOrWhiteSpace(opt.SavePath))
                gpuVocabPath = Path.ChangeExtension(opt.SavePath, ".vocab.json");
            tokenizer.Save(gpuVocabPath);
            Console.WriteLine($"Saved vocabulary: {gpuVocabPath}");
            silkModel.Dispose();
            Console.WriteLine("Done.");
            return;
        }
    }

    Module<float> model;
    Func<int[], int[]> predict;
    if (opt.Mode == "conv")
    {
        var conv = new ConvTextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        model = conv;
        predict = conv.Predict;
    }
    else
    {
        var linear = new TextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        model = linear;
        predict = linear.Predict;
    }

    using var optimizer = new Adam<float>(learningRate: 0.001f);
    var allParams = model.GetParameters().Values;
    optimizer.AddParameterGroup(allParams);

    var lossFn = new CrossEntropyLoss<float>();

    var trainFrame = FrameBuilder.BuildDocumentClassificationFrame(trainTokens, trainLabels, trainCount, opt.MaxSeqLen);
    var featureColumns = Enumerable.Range(0, opt.MaxSeqLen).Select(d => $"tok_{d}").ToArray();
    var trainDataset = new TensorDataset<float>(trainFrame, featureColumns, ["label"]);
    var trainLoader = new DataLoader<float>(trainDataset, opt.BatchSize, shuffle: true, seed: opt.Seed);

    Console.WriteLine($"\nTraining: {trainCount} samples, {testLabels.Length} test");
    Console.WriteLine($"Model: {tokenizer.VocabSize} vocab → {opt.EmbeddingDim} embed → {opt.HiddenDim} hidden → 2 classes ({opt.Mode})\n");

    var trainLoop = new TrainingLoop<float>(
        model, trainLoader,
        (logits, labels) =>
        {
            int batchSize = logits.Length / 2;
            var targets = new int[batchSize];
            for (int i = 0; i < batchSize; i++)
                targets[i] = int.CreateChecked(labels.Data[i]);
            return lossFn.Forward(logits, targets);
        },
        optimizer, opt.Epochs);

    var result = trainLoop.Run();
    result.PrintSummary();

    var predictedLabels = new int[testLabels.Length];
    var actualLabels = new int[testLabels.Length];
    for (int i = 0; i < testLabels.Length; i++)
    {
        var encoded = tokenizer.Encode(testTexts[i], fixedLength: opt.MaxSeqLen);
        var preds = predict(encoded);
        predictedLabels[i] = preds[0];
        actualLabels[i] = testLabels[i];
    }

    var accuracyMatrix = NivaraMetrics.ConfusionMatrixFrame(
        NivaraColumn.Create(predictedLabels),
        NivaraColumn.Create(actualLabels));
    long correct = 0;
    for (int r = 0; r < accuracyMatrix.RowCount; r++)
        correct += accuracyMatrix.GetColumn<long>("Correct")[r];

    double accuracy = testLabels.Length > 0 ? (double)correct / testLabels.Length : 0.0;
    Console.WriteLine($"\nTest accuracy: {accuracy:P1} ({correct}/{testLabels.Length})");

    if (!string.IsNullOrWhiteSpace(opt.SavePath))
    {
        ModelSerializer.Save(model, opt.SavePath);
        Console.WriteLine($"Saved model: {opt.SavePath}");
    }

    string vocabPath = Path.Combine("samples", "data", "classifier.vocab.json");
    if (!string.IsNullOrWhiteSpace(opt.SavePath))
        vocabPath = Path.ChangeExtension(opt.SavePath, ".vocab.json");
    tokenizer.Save(vocabPath);
    Console.WriteLine($"Saved vocabulary: {vocabPath}");

    if (!string.IsNullOrWhiteSpace(opt.ExportOnnxPath))
    {
        model.Eval();
        using var ms = new MemoryStream();
        OnnxExporter.Export(model, ms, new OnnxExportOptions
        {
            InputShape = new[] { 1, opt.MaxSeqLen },
        });
        var onnxBytes = ms.ToArray();
        File.WriteAllBytes(opt.ExportOnnxPath, onnxBytes);
        Console.WriteLine($"Exported ONNX: {opt.ExportOnnxPath} ({onnxBytes.Length} bytes)");
    }

    Console.WriteLine("Done.");
}

void RunPrediction(Options opt)
{
    if (!string.IsNullOrWhiteSpace(opt.LoadOnnxPath))
    {
        RunPredictionOnnx(opt);
        return;
    }

    string modelPath = opt.LoadPath ?? "classifier.model.json";
    string vocabPath = Path.ChangeExtension(modelPath, ".vocab.json");

    if (!File.Exists(modelPath))
    {
        Console.WriteLine($"Model not found: {modelPath}. Train first with --command train.");
        return;
    }
    if (!File.Exists(vocabPath))
    {
        Console.WriteLine($"Vocabulary not found: {vocabPath}.");
        return;
    }

    var tokenizer = TextTokenizer.Load(vocabPath);
    Func<int[], int[]> predict;
    IDisposable? silkGpu = null;
    Func<int[], int[]>? silkPredict = null;
    bool wantSilkPredict = opt.Silk;
    if (wantSilkPredict)
    {
        try
        {
            if (opt.Mode == "conv")
            {
                var conv = new ConvTextClassifierModel<float>(
                    tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
                ModelSerializer.Load(conv, modelPath);
                conv.Eval();

                var ps = conv.GetParameters().Values.ToArray();
                // Module_0 embedding, Module_1/2/3 conv, Module_4 fc1, Module_5 fc2
                var emb = ps[0].Tensor.Data.ToArray();
                var c1w = ps[1].Tensor.Data.ToArray();
                var c1b = ps[2].Tensor.Data.ToArray();
                var c2w = ps[3].Tensor.Data.ToArray();
                var c2b = ps[4].Tensor.Data.ToArray();
                var c3w = ps[5].Tensor.Data.ToArray();
                var c3b = ps[6].Tensor.Data.ToArray();
                var fc1wCpu = ps[7].Tensor.Data.ToArray();
                var fc1b = ps[8].Tensor.Data.ToArray();
                var fc2wCpu = ps[9].Tensor.Data.ToArray();
                var fc2b = ps[10].Tensor.Data.ToArray();

                int embed = opt.EmbeddingDim;
                int hidden = opt.HiddenDim;
                int fcIn = 64 * 3 * opt.MaxSeqLen;
                var gpuFc1 = new float[fcIn * hidden];
                for (int i = 0; i < hidden; i++)
                    for (int j = 0; j < fcIn; j++)
                        gpuFc1[j * hidden + i] = fc1wCpu[i * fcIn + j];
                var gpuFc2 = new float[hidden * 2];
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < hidden; j++)
                        gpuFc2[j * 2 + i] = fc2wCpu[i * hidden + j];

                var gpu = new GpuTextConvClassifier(tokenizer.VocabSize, embed, hidden, opt.MaxSeqLen, opt.Seed);
                silkGpu = gpu;
                gpu.SetWeights(emb, c1w, c1b, c2w, c2b, c3w, c3b, gpuFc1, fc1b, gpuFc2, fc2b);
                silkPredict = encoded => gpu.Predict(encoded, opt.MaxSeqLen);
            }
            else
            {
                var linear = new TextClassifierModel<float>(
                    tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
                ModelSerializer.Load(linear, modelPath);
                linear.Eval();

                var ps = linear.GetParameters().Values.ToArray();
                var emb = ps[0].Tensor.Data.ToArray();
                var fc1wCpu = ps[1].Tensor.Data.ToArray();
                var fc1b = ps[2].Tensor.Data.ToArray();
                var fc2wCpu = ps[3].Tensor.Data.ToArray();
                var fc2b = ps[4].Tensor.Data.ToArray();

                int embed = opt.EmbeddingDim;
                int hidden = opt.HiddenDim;
                var gpuFc1 = new float[embed * hidden];
                for (int e = 0; e < embed; e++)
                    for (int h = 0; h < hidden; h++)
                        gpuFc1[e * hidden + h] = fc1wCpu[h * embed + e];
                var gpuFc2 = new float[hidden * 2];
                for (int h = 0; h < hidden; h++)
                    for (int c = 0; c < 2; c++)
                        gpuFc2[h * 2 + c] = fc2wCpu[c * hidden + h];

                var gpu = new GpuTextLinearClassifier(tokenizer.VocabSize, embed, hidden, opt.Seed);
                silkGpu = gpu;
                gpu.SetWeights(emb, gpuFc1, fc1b, gpuFc2, fc2b);
                silkPredict = encoded => gpu.Predict(encoded, opt.MaxSeqLen);
            }
        }
        catch (InvalidOperationException ex)
        {
            Console.Error.WriteLine($"Silk/OpenCL unavailable: {ex.Message}");
            Environment.Exit(1);
        }
    }

    if (silkPredict is not null)
        predict = silkPredict;
    else if (opt.Mode == "conv")
    {
        var conv = new ConvTextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        ModelSerializer.Load(conv, modelPath);
        conv.Eval();
        predict = conv.Predict;
    }
    else
    {
        var linear = new TextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        ModelSerializer.Load(linear, modelPath);
        linear.Eval();
        predict = linear.Predict;
    }

    Console.WriteLine("Nivara Text Classifier — Interactive Prediction");
    Console.WriteLine("Type a sentence (empty line to quit):\n");

    while (true)
    {
        Console.Write("> ");
        string? line = Console.ReadLine();
        if (string.IsNullOrWhiteSpace(line)) break;

        var encoded = tokenizer.Encode(line, fixedLength: opt.MaxSeqLen);
        var preds = predict(encoded);
        string label = preds[0] == 1 ? "POSITIVE" : "NEGATIVE";
        Console.WriteLine($"  → {label}\n");
    }

    silkGpu?.Dispose();
}

void RunOnnxCompare(Options opt)
{
    string modelPath = opt.LoadPath ?? "classifier.model.json";
    string vocabPath = Path.ChangeExtension(modelPath, ".vocab.json");
    if (!File.Exists(modelPath))
    {
        Console.WriteLine($"Model not found: {modelPath}. Train first with --command train.");
        return;
    }
    if (!File.Exists(vocabPath))
    {
        Console.WriteLine($"Vocabulary not found: {vocabPath}.");
        return;
    }

    var tokenizer = TextTokenizer.Load(vocabPath);

    Module<float> model;
    Func<int[], int[]> nivaraPredict;
    if (opt.Mode == "conv")
    {
        var conv = new ConvTextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        ModelSerializer.Load(conv, modelPath);
        conv.Eval();
        model = conv;
        nivaraPredict = conv.Predict;
    }
    else
    {
        var linear = new TextClassifierModel<float>(
            tokenizer.VocabSize, opt.EmbeddingDim, opt.HiddenDim, numClasses: 2, opt.MaxSeqLen);
        ModelSerializer.Load(linear, modelPath);
        linear.Eval();
        model = linear;
        nivaraPredict = linear.Predict;
    }

    var sentences = new[]
    {
        "this movie is great and I loved it",
        "terrible waste of time and money",
        "pretty good overall",
        "awful plot and bad acting",
        "not bad at all",
        "I hate this product"
    };

    var nivaraLogitsList = new List<float[]>();
    var nivaraLabels = new List<int>();
    foreach (var s in sentences)
    {
        var encoded = tokenizer.Encode(s, fixedLength: opt.MaxSeqLen);
        var data = new float[encoded.Length];
        for (int i = 0; i < encoded.Length; i++) data[i] = encoded[i];
        var input = ReverseGradTensor<float>.FromMatrix(data, 1, opt.MaxSeqLen, requiresGrad: false);
        var logits = model.Forward(input);
        var arr = new float[logits.Length];
        logits.Data.CopyTo(arr, 0.0f);
        nivaraLogitsList.Add(arr);
        nivaraLabels.Add(nivaraPredict(encoded)[0]);
    }

    string onnxPath = !string.IsNullOrWhiteSpace(opt.ExportOnnxPath)
        ? opt.ExportOnnxPath!
        : Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", "classifier.compare.onnx");
    model.Eval();
    using (var ms = new MemoryStream())
    {
        OnnxExporter.Export(model, ms, new OnnxExportOptions
        {
            InputShape = new[] { 1, opt.MaxSeqLen },
        });
        File.WriteAllBytes(onnxPath, ms.ToArray());
    }
    Console.WriteLine($"Exported ONNX: {onnxPath}");

    using var session = new InferenceSession(onnxPath);
    string inputName = session.InputMetadata.Keys.First();
    string outputName = session.OutputMetadata.Keys.First();

    double globalMaxAbs = 0.0;
    int mismatches = 0;
    for (int i = 0; i < sentences.Length; i++)
    {
        var encoded = tokenizer.Encode(sentences[i], fixedLength: opt.MaxSeqLen);
        var tensor = new DenseTensor<float>(encoded.Select(t => (float)t).ToArray(), new[] { 1, opt.MaxSeqLen });
        using var results = session.Run(new[]
        {
            NamedOnnxValue.CreateFromTensor(inputName, tensor)
        });
        var ortLogits = results.First(v => v.Name == outputName).AsTensor<float>().ToArray();
        double maxAbs = 0.0;
        for (int j = 0; j < nivaraLogitsList[i].Length; j++)
            maxAbs = Math.Max(maxAbs, Math.Abs(ortLogits[j] - nivaraLogitsList[i][j]));
        globalMaxAbs = Math.Max(globalMaxAbs, maxAbs);
        int ortLabel = ortLogits[0] > ortLogits[1] ? 0 : 1;
        if (ortLabel != nivaraLabels[i]) mismatches++;
        Console.WriteLine($"  \"{sentences[i]}\"  nivara={LabelName(nivaraLabels[i])}  onnx={LabelName(ortLabel)}  maxAbs={maxAbs:E3}");
    }

    Console.WriteLine($"Global max abs diff: {globalMaxAbs:E3}");
    if (mismatches > 0 || globalMaxAbs > 1e-4)
    {
        Console.WriteLine($"FAIL: {mismatches} label mismatch(es), tolerance 1e-4");
        Environment.ExitCode = 1;
    }
    else
    {
        Console.WriteLine("OK: Nivara / ONNX Runtime parity within 1e-4");
    }
}

static string LabelName(int label) => label == 1 ? "POSITIVE" : "NEGATIVE";

void RunPredictionOnnx(Options opt)
{
    string onnxPath = opt.LoadOnnxPath!;
    string vocabPath = !string.IsNullOrWhiteSpace(opt.LoadPath)
        ? Path.ChangeExtension(opt.LoadPath, ".vocab.json")
        : Path.ChangeExtension(onnxPath, ".vocab.json");

    if (!File.Exists(onnxPath))
    {
        Console.WriteLine($"ONNX model not found: {onnxPath}.");
        return;
    }
    if (!File.Exists(vocabPath))
    {
        Console.WriteLine($"Vocabulary not found: {vocabPath}.");
        return;
    }

    var tokenizer = TextTokenizer.Load(vocabPath);

    using var session = new InferenceSession(onnxPath);
    string inputName = session.InputMetadata.Keys.First();
    string outputName = session.OutputMetadata.Keys.First();

    Console.WriteLine("Nivara Text Classifier (ONNX Runtime) — Interactive Prediction");
    Console.WriteLine("Type a sentence (empty line to quit):\\n");

    while (true)
    {
        Console.Write("> ");
        string? line = Console.ReadLine();
        if (string.IsNullOrWhiteSpace(line)) break;

        var encoded = tokenizer.Encode(line, fixedLength: opt.MaxSeqLen);
        var tensor = new DenseTensor<float>(encoded.Select(t => (float)t).ToArray(), new[] { 1, opt.MaxSeqLen });
        using var results = session.Run(new[]
        {
            NamedOnnxValue.CreateFromTensor(inputName, tensor)
        });
        var output = results.First(v => v.Name == outputName).AsTensor<float>().ToArray();
        int labelIdx = output[0] > output[1] ? 0 : 1;
        string label = labelIdx == 1 ? "POSITIVE" : "NEGATIVE";
        Console.WriteLine($"  → {label}\\n");
    }
}

// ── Types ───────────────────────────────────────────────────────────────────

sealed class Options
{
    public string Command { get; set; } = "train";
    public string? DataPath { get; set; }
    public string? SavePath { get; set; }
    public string? LoadPath { get; set; }
    public string? ExportOnnxPath { get; set; }
    public string? LoadOnnxPath { get; set; }
    public string? CheckpointPath { get; set; }
    public int Epochs { get; set; } = 10;
    public int BatchSize { get; set; } = 32;
    public int EmbeddingDim { get; set; } = 32;
    public int HiddenDim { get; set; } = 64;
    public int MaxSeqLen { get; set; } = 20;
    public int MaxVocab { get; set; } = 5000;
    public int NumSamples { get; set; } = 1000;
    public int NumClasses { get; set; } = 2;
    public double LearningRate { get; set; } = 0.001;
    public double Tolerance { get; set; } = 2e-4;
    public int Seed { get; set; } = 42;
    public string Mode { get; set; } = "linear";
    public string Precision { get; set; } = "f32";
    public string Quantization { get; set; } = "none";
    public bool Json { get; set; }
    public bool Help { get; set; }
    public bool Silk { get; set; }
    public bool BatchSizeExplicit { get; set; }
    public bool ParseError { get; set; }
    public HashSet<string> Supplied { get; } = new(StringComparer.Ordinal);

    public static Options Parse(string[] args)
    {
        var o = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i].ToLowerInvariant())
            {
                case "--command":
                case "-c":
                    o.Command = ReadString(args, ref i, args[i]);
                    break;
                case "--data-path":
                    o.DataPath = ReadString(args, ref i, args[i]);
                    break;
                case "--save":
                    o.SavePath = ReadString(args, ref i, args[i]);
                    break;
                case "--load":
                    o.LoadPath = ReadString(args, ref i, args[i]);
                    break;
                case "--export-onnx":
                    o.ExportOnnxPath = ReadString(args, ref i, args[i]);
                    break;
                case "--load-onnx":
                    o.LoadOnnxPath = ReadString(args, ref i, args[i]);
                    break;
                case "--checkpoint":
                    o.CheckpointPath = ReadString(args, ref i, args[i]);
                    break;
                case "--epochs":
                    o.Epochs = ReadInt(args, ref i, args[i]);
                    break;
                case "--batch-size":
                    o.BatchSize = ReadInt(args, ref i, args[i]);
                    o.BatchSizeExplicit = true;
                    break;
                case "--embedding-dim":
                    o.EmbeddingDim = ReadInt(args, ref i, args[i]);
                    break;
                case "--hidden-dim":
                    o.HiddenDim = ReadInt(args, ref i, args[i]);
                    break;
                case "--max-seq-len":
                    o.MaxSeqLen = ReadInt(args, ref i, args[i]);
                    break;
                case "--max-vocab":
                    o.MaxVocab = ReadInt(args, ref i, args[i]);
                    break;
                case "--num-samples":
                    o.NumSamples = ReadInt(args, ref i, args[i]);
                    break;
                case "--num-classes":
                    o.NumClasses = ReadInt(args, ref i, args[i]);
                    o.Supplied.Add("--num-classes");
                    break;
                case "--lr":
                    o.LearningRate = ReadDouble(args, ref i, args[i]);
                    o.Supplied.Add("--lr");
                    break;
                case "--tolerance":
                    o.Tolerance = ReadDouble(args, ref i, args[i]);
                    o.Supplied.Add("--tolerance");
                    break;
                case "--seed":
                    o.Seed = ReadInt(args, ref i, args[i]);
                    break;
                case "--mode":
                    o.Mode = ReadString(args, ref i, args[i]);
                    break;
                case "--precision":
                    o.Precision = ReadString(args, ref i, args[i]).ToLowerInvariant();
                    o.Supplied.Add("--precision");
                    break;
                case "--quantization":
                    o.Quantization = ReadString(args, ref i, args[i]).ToLowerInvariant();
                    o.Supplied.Add("--quantization");
                    break;
                case "--json":
                    o.Json = true;
                    o.Supplied.Add("--json");
                    break;
                case "--benchmark":
                    o.Command = "benchmark";
                    break;
                case "--silk":
                    o.Silk = true;
                    break;
                case "--help":
                case "-h":
                    o.Help = true;
                    break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    o.Help = true;
                    o.ParseError = true;
                    break;
            }
        }
        return o;
    }

    public static void PrintHelp()
    {
        Console.WriteLine("""
            NivaraClassifier — Word-level text sentiment classifier

            Usage:
              NivaraClassifier [options]

            Commands (via --command):
              train         Train model on generated/loaded data (default)
              predict       Interactive prediction with saved model
              generate      Generate synthetic training CSV
              benchmark     Measure CPU vs Silk forward/predict/epoch (Release builds only)
              parity        CPU↔Silk numeric parity oracle (requires --silk; deterministic logits+argmax check)
              onnx-compare  Compare Nivara vs ONNX Runtime on a few samples

            Options:
              --command, -c <cmd>     Command: train, predict, generate, benchmark, parity, onnx-compare
              --data-path <path>      CSV data file (default: samples/data/sentiment_data.csv)
              --save <path>           Save trained model
              --load <path>           Load model for prediction
              --export-onnx <path>    Export trained model to ONNX
              --load-onnx <path>      Load ONNX model for prediction (uses ORT)
              --checkpoint <path>     Nivara model for CPU↔Silk parity (parity only; records model-id/SHA-256)
              --epochs <n>            Training epochs (default: 10)
              --batch-size <n>        Batch size (default: 32; benchmark sweeps 1, 8, 32, 128 unless set)
              --embedding-dim <n>     Embedding dimension (default: 32)
              --hidden-dim <n>        Hidden layer dimension (default: 64)
              --max-seq-len <n>       Max sequence length (default: 20)
              --max-vocab <n>         Max vocabulary size (default: 5000)
              --num-samples <n>       Samples to generate (default: 1000)
              --num-classes <n>       Number of classes (parity only; default: 2)
              --lr <rate>             Learning rate (benchmark only; default: 0.001)
              --tolerance <x>         Parity max-abs logits tolerance (parity only; default: 0.0002)
              --seed <n>              Random seed (default: 42)
              --mode <mode>           Model mode: linear, conv, token, or all (default: linear; parity default: all)
              --precision <mode>      Precision: f32, bf16, fp16 (parity only; default: f32). Unsupported runtime combos fail loudly.
              --quantization <mode>   Quantization: none, int8-block32 (parity only; default: none). INT8 is weight-only block32 dequant-on-kernel runtime (F32 activations; F32 master + re-quantize after optimizer step). Unsupported runtime combos fail loudly.
              --json                  Emit machine-readable JSON (parity only)
               --silk                  Train/predict/parity on the Silk/OpenCL device (linear/conv/token where supported)
              --help, -h              Show this help
            """);
    }

    static string ReadString(string[] args, ref int i, string key)
    {
        if (i + 1 >= args.Length) throw new ArgumentException($"Missing value for {key}");
        return args[++i];
    }

    static int ReadInt(string[] args, ref int i, string key)
    {
        string val = ReadString(args, ref i, key);
        if (!int.TryParse(val, NumberStyles.Integer, CultureInfo.InvariantCulture, out int result))
            throw new ArgumentException($"Invalid integer for {key}: {val}");
        return result;
    }

    static double ReadDouble(string[] args, ref int i, string key)
    {
        string val = ReadString(args, ref i, key);
        if (!double.TryParse(val, NumberStyles.Float, CultureInfo.InvariantCulture, out double result))
            throw new ArgumentException($"Invalid number for {key}: {val}");
        return result;
    }
}

static class InteractiveWizard
{
    public static Options Run()
    {
        Console.WriteLine("NivaraClassifier — Text Sentiment Classifier\n");
        Console.WriteLine("1) Generate training data");
        Console.WriteLine("2) Train model");
        Console.WriteLine("3) Interactive prediction");
        Console.Write("\nChoice [1]: ");
        string? choice = Console.ReadLine()?.Trim();

        return choice switch
        {
            "2" => AskTrainOptions(),
            "3" => new Options { Command = "predict", LoadPath = AskString("Model path", "classifier.model.json") },
            _ => new Options { Command = "generate" }
        };
    }

    static Options AskTrainOptions()
    {
        int epochs = AskInt("Epochs", 10);
        int batchSize = AskInt("Batch size", 32);
        double lr = AskDouble("Learning rate", 0.001);
        int hiddenDim = AskInt("Hidden dim", 64);
        int numSamples = AskInt("Num samples", 1000);
        string mode = AskString("Model mode (linear/conv)", "linear");

        return new Options
        {
            Command = "train",
            Epochs = epochs,
            BatchSize = batchSize,
            LearningRate = lr,
            HiddenDim = hiddenDim,
            NumSamples = numSamples,
            Mode = mode,
            SavePath = AskString("Save model path", "classifier.model.json")
        };
    }

    static string AskString(string prompt, string defaultVal)
    {
        Console.Write($"{prompt} [{defaultVal}]: ");
        string? input = Console.ReadLine()?.Trim();
        return string.IsNullOrEmpty(input) ? defaultVal : input;
    }

    static int AskInt(string prompt, int defaultVal)
    {
        Console.Write($"{prompt} [{defaultVal}]: ");
        string? input = Console.ReadLine()?.Trim();
        return string.IsNullOrEmpty(input) ? defaultVal : int.Parse(input);
    }

    static double AskDouble(string prompt, double defaultVal)
    {
        Console.Write($"{prompt} [{defaultVal}]: ");
        string? input = Console.ReadLine()?.Trim();
        return string.IsNullOrEmpty(input) ? defaultVal : double.Parse(input);
    }
}

readonly record struct ParityResult(string Mode, int Batch, int SeqLen, float MaxAbs, int ArgmaxMismatches, bool Pass);

sealed record CheckpointParityWeights(
    int Vocab, int Embed, int Hidden, int NumClasses,
    float[] Emb,
    float[] Fc1W, float[] Fc1B, float[] Fc2W, float[] Fc2B,
    float[]? C1W, float[]? C1B, float[]? C2W, float[]? C2B, float[]? C3W, float[]? C3B);
