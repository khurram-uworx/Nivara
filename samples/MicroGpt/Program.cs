using MicroGpt;
using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Samples.Chat.Transformer;
using Nivara.Silk;
using Nivara.AutoDiff.Serialization;
using System.Diagnostics;
using System.Numerics.Tensors;

int nEmbd = 16;
int nLayer = 1;
int blockSize = 8;
int nHead = 4;
int numSteps = 1000;
int epochs = 20;
int batchSize = 64;
double learningRate = 1e-2;
double beta1 = 0.9, beta2 = 0.95, epsAdam = 1e-8;
double initStd = 0.02;
bool weightTying = true;
bool lrDecay = false;
double temperature = 1.0;
int rngSeed = 42;
int numSamples = 5;
string? dumpWeightsPath = null;
string? savePath = null;
string? loadPath = null;
bool help = false;
bool useSilk = false;

ValidateArgs(args);

nEmbd = SampleArgs.GetInt(args, "--n-embd", nEmbd);
nLayer = SampleArgs.GetInt(args, "--n-layer", nLayer);
blockSize = SampleArgs.GetInt(args, "--block-size", blockSize);
nHead = SampleArgs.GetInt(args, "--n-head", nHead);
numSteps = SampleArgs.GetInt(args, "--steps", numSteps);
epochs = SampleArgs.GetInt(args, "--epochs", epochs);
batchSize = SampleArgs.GetInt(args, "--batch-size", batchSize);
learningRate = SampleArgs.GetDouble(args, "--lr", learningRate);
beta1 = SampleArgs.GetDouble(args, "--beta1", beta1);
beta2 = SampleArgs.GetDouble(args, "--beta2", beta2);
initStd = SampleArgs.GetDouble(args, "--init-std", initStd);
if (SampleArgs.HasFlag(args, "--no-weight-tying")) weightTying = false;
if (SampleArgs.HasFlag(args, "--lr-decay")) lrDecay = true;
temperature = SampleArgs.GetDouble(args, "--temperature", temperature);
rngSeed = SampleArgs.GetInt(args, "--seed", rngSeed);
numSamples = SampleArgs.GetInt(args, "--samples", numSamples);
dumpWeightsPath = SampleArgs.Get(args, "--dump-weights") ?? dumpWeightsPath;
savePath = SampleArgs.Get(args, "--save") ?? savePath;
loadPath = SampleArgs.Get(args, "--load") ?? loadPath;
help = SampleArgs.HasFlag(args, "--help") || SampleArgs.HasFlag(args, "-h");
useSilk = SampleArgs.HasFlag(args, "--silk");

if (useSilk)
{
    if (!weightTying)
        Fail("--no-weight-tying is not supported with --silk (Silk GPT runner requires tied token/output weights).");
    if (lrDecay)
        Fail("--lr-decay is not supported with --silk (Silk GPT trainer uses constant learning rate).");
    if (HasArg(args, "--steps"))
        Fail("--steps is not used with --silk. Use --epochs and --batch-size (Silk GPT trainer is batched/epoch-based).");
    if (!string.IsNullOrWhiteSpace(dumpWeightsPath))
        Fail("--dump-weights is not supported with --silk (Silk path uses the BatchedTransformer bridge; use --save and inspect the saved model instead).");
}

if (help)
{
    Console.WriteLine("""
MicroGpt on Nivara AutoDiff

Options:
  --n-embd <int>          Embedding dimension (default: 16)
  --n-layer <int>         Number of transformer layers (default: 1)
  --block-size <int>      Context window / block size (default: 8)
  --n-head <int>          Number of attention heads (default: 4)
  --steps <int>           Training steps (default: 1000, CPU path only)
  --epochs <int>          Training epochs (default: 20, --silk path)
  --batch-size <int>      Batch size (default: 64, --silk path)
  --lr <float>            Learning rate (default: 0.01)
  --beta1 <float>         Adam beta1 (default: 0.9)
  --beta2 <float>         Adam beta2 (default: 0.95)
  --init-std <float>      Weight init std dev (default: 0.02)
  --no-weight-tying       Use separate lm_head instead of weight tying (CPU path only)
  --lr-decay              Linear LR decay to zero over steps (CPU path only)
  --temperature <float>   Sampling temperature (default: 1.0)
  --seed <int>            RNG seed (default: 42)
  --samples <int>         Number of generated samples (default: 5)
  --save <path>           Save trained model to JSON
  --load <path>           Load model from JSON
  --silk                  Use Silk/OpenCL GPT runner for training+generation (F32; requires OpenCL; fails loudly if unavailable)
  --dump-weights <path>   Dump per-parameter weight stats to JSON (CPU path only)
  --help, -h              Show this help

Karpathy defaults for A vs C comparison:
  --block-size 16 --beta1 0.85 --beta2 0.99 --init-std 0.08
  --no-weight-tying --lr-decay --temperature 0.5 --samples 20
""");
    return;
}

Console.Write("Loading names dataset... ");
var namesPath = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "samples", "data", "names.txt");
if (!File.Exists(namesPath))
    namesPath = Path.Combine("samples", "data", "names.txt");
if (!File.Exists(namesPath))
    namesPath = Path.Combine("..", "data", "names.txt");
if (!File.Exists(namesPath))
    throw new FileNotFoundException($"Could not find names.txt. Place it in samples/data/names.txt relative to the repo root.");

var namesText = await File.ReadAllTextAsync(namesPath);

var docs = namesText.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    .Where(l => l.Length > 0).ToList();

var tokenizer = new Tokenizer(docs);
Console.WriteLine($"vocab: {tokenizer.VocabSize}, docs: {docs.Count}");

if (useSilk)
{
    RunSilk(tokenizer, docs, nEmbd, nLayer, blockSize, nHead, epochs, batchSize, learningRate, beta1, beta2, temperature, rngSeed, numSamples, savePath, loadPath);
    return;
}

using var model = new MicroGptModel<float>(
    tokenizer.VocabSize, nEmbd, nLayer, blockSize, nHead, initStd, weightTying);
Console.WriteLine($"model: {nLayer}L x {nEmbd}D, {nHead} heads, block={blockSize}");

int totalParams = (tokenizer.VocabSize * nEmbd) + (blockSize * nEmbd)
    + nLayer * (4 * nEmbd * nEmbd + nEmbd * (4 * nEmbd) + (4 * nEmbd) * nEmbd);
if (!weightTying)
    totalParams += tokenizer.VocabSize * nEmbd;
Console.WriteLine($"params: {totalParams}");

if (!string.IsNullOrWhiteSpace(loadPath))
{
    // MicroGpt CPU model is not Module-based in the same way; no serializer path here.
    Fail("--load is not supported for the MicroGpt CPU path (no Module/ModelSerializer). Use --silk --load with a BatchedTransformer bridge checkpoint.");
}

var optimizer = new Adam<float>((float)learningRate, beta1, beta2, epsAdam);
optimizer.AddParameterGroup(model.Parameters, (float)learningRate);

var rng = new Random(rngSeed);
var sw = Stopwatch.StartNew();

for (int step = 0; step < numSteps; step++)
{
    var doc = docs[step % docs.Count];
    var tokens = tokenizer.Encode(doc);
    int seqLen = Math.Min(tokens.Count - 1, blockSize - 1);
    if (seqLen <= 0) continue;

    float lossVal = 0f;

    using (GradientUtils.Grad())
    {
        var keys = new List<ReverseGradTensor<float>>[nLayer];
        var values = new List<ReverseGradTensor<float>>[nLayer];
        for (int i = 0; i < nLayer; i++) { keys[i] = []; values[i] = []; }

        for (int t = 0; t < seqLen; t++)
        {
            var logits = model.Forward(tokens[t], t, keys, values);

            var logSm = ReverseGradOperations.LogSoftmax(logits);
            float[] sel = new float[tokenizer.VocabSize];
            sel[tokens[t + 1]] = 1f;
            var col = NivaraColumn.Create(sel);
            var selector = new ReverseGradTensor<float>(col, requiresGrad: false);
            selector.Reshape(tokenizer.VocabSize, 1);
            var picked = ReverseGradOperations.MatMul(logSm, selector);
            var posLoss = ReverseGradOperations.Negate(picked);
            var scaleCol = NivaraColumn.Create([1f / seqLen]);
            var scaleTensor = new ReverseGradTensor<float>(scaleCol, requiresGrad: false);
            var scaled = ReverseGradOperations.Multiply(posLoss, scaleTensor);

            scaled.Backward();
            lossVal += scaled.Data[0];
        }

        if (lrDecay)
        {
            float decayed = (float)(learningRate * (1 - (double)step / numSteps));
            optimizer.SetGroupLearningRate(0, decayed);
        }
        optimizer.Step();
        optimizer.ZeroGrad();
    }

    if ((step + 1) % Math.Max(1, numSteps / 20) == 0 || step == 0)
        Console.WriteLine($"step {step + 1} / {numSteps} | loss {lossVal:F4}");
}

sw.Stop();
Console.WriteLine($"\ntime: {sw.Elapsed.TotalSeconds:F2}s");

if (!string.IsNullOrWhiteSpace(savePath))
    Fail("--save is not supported for the MicroGpt CPU path (no Module/ModelSerializer). Use --silk --save with a BatchedTransformer bridge checkpoint.");

if (!string.IsNullOrWhiteSpace(dumpWeightsPath))
{
    Console.Write($"Dumping weights to {dumpWeightsPath}... ");
    var allWeightArrays = new List<(string name, float[] data)>();
    var paramNames = new[] { "wte", "wpe" };

    for (int pi = 0; pi < model.Parameters.Count; pi++)
    {
        var p = model.Parameters[pi];
        var data = new float[p.Length];
        p.Tensor.Data.CopyTo(data, 0f);
        string name = pi < 2 ? paramNames[pi] : $"param_{pi}";
        allWeightArrays.Add((name, data));
    }

    using (var fs = File.CreateText(dumpWeightsPath))
    {
        fs.WriteLine("{");
        for (int i = 0; i < allWeightArrays.Count; i++)
        {
            var (name, data) = allWeightArrays[i];
            float mean = TensorPrimitives.Average(data.AsSpan());
            var diff = new float[data.Length];
            TensorPrimitives.Add(data.AsSpan(), -mean, diff);
            float std = MathF.Sqrt(TensorPrimitives.Dot(diff, diff) / data.Length);
            float min = TensorPrimitives.Min(data.AsSpan());
            float max = TensorPrimitives.Max(data.AsSpan());
            float l2 = TensorPrimitives.Norm(data.AsSpan());
            fs.WriteLine($"  \"{name}\": {{\"len\":{data.Length},\"mean\":{mean:F6},\"std\":{std:F6},\"min\":{min:F6},\"max\":{max:F6},\"l2\":{l2:F4}}}{(i < allWeightArrays.Count - 1 ? "," : "")}");
        }
        fs.WriteLine("}");
    }
    Console.WriteLine("done");
}

Console.WriteLine("\n--- generation ---");
for (int i = 0; i < numSamples; i++)
{
    var name = Generate(model, tokenizer, blockSize, nLayer, nHead, nEmbd, rng, temperature);
    Console.WriteLine($"sample {i}: {name}");
}

static void RunSilk(
    Tokenizer tokenizer,
    List<string> docs,
    int nEmbd,
    int nLayer,
    int blockSize,
    int nHead,
    int epochs,
    int batchSize,
    double learningRate,
    double beta1,
    double beta2,
    double temperature,
    int rngSeed,
    int numSamples,
    string? savePath,
    string? loadPath)
{
    var config = new TinyShakespeareConfig
    {
        HiddenSize = nEmbd,
        NumHiddenLayers = nLayer,
        NumAttentionHeads = nHead,
        VocabSize = tokenizer.VocabSize,
        MaxSeqLen = blockSize,
    };

    using var bridgeModel = new BatchedTransformer<float>(tokenizer.VocabSize, nEmbd, nLayer, nHead, blockSize);

    if (!string.IsNullOrWhiteSpace(loadPath))
    {
        ModelSerializer.Load(bridgeModel, loadPath);
        Console.WriteLine($"Loaded model: {loadPath}");
    }
    else
    {
        int totalParams = 0;
        foreach (var p in bridgeModel.GetParameters().Values)
            totalParams += p.Length;
        Console.WriteLine($"model: {nLayer}L x {nEmbd}D, {nHead} heads, block={blockSize}, norm=layernorm (silk)");
        Console.WriteLine($"params: {totalParams}");

        Console.WriteLine("tokenizing...");
        var allTokens = new List<int>();
        foreach (var doc in docs)
        {
            var tokens = tokenizer.Encode(doc);
            allTokens.AddRange(tokens);
            allTokens.Add(tokenizer.EOS);
        }
        Console.WriteLine($"tokens: {allTokens.Count}");
        int nBatches = (allTokens.Count - 1) / (batchSize * blockSize);
        Console.WriteLine($"batches/epoch: {nBatches}");

        var weights = bridgeModel.ToSilkWeights();
        using var runtime = new SilkRuntime();
        using var trainer = new SilkTinyShakespeareTrainer(runtime, config, weights, maxBatch: batchSize, maxSeqLen: blockSize);
        Console.WriteLine($"  Device: {trainer.DeviceDescription}");

        var sw = Stopwatch.StartNew();
        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            var epochSw = Stopwatch.StartNew();
            float avgLoss = trainer.Train(
                allTokens.ToArray(),
                1,
                batchSize,
                blockSize,
                (float)learningRate,
                (float)beta1,
                (float)beta2,
                rngSeed + epoch);
            epochSw.Stop();
            Console.WriteLine($"epoch {epoch}/{epochs} | loss {avgLoss:F4} | {epochSw.Elapsed.TotalSeconds:F1}s");
        }
        sw.Stop();
        var exported = trainer.ExportCheckpoint();
        bridgeModel.LoadFromSilkWeights(exported);
        Console.WriteLine($"\ntime: {sw.Elapsed.TotalSeconds:F2}s");
    }

    if (!string.IsNullOrWhiteSpace(savePath))
    {
        ModelSerializer.Save(bridgeModel, savePath);
        Console.WriteLine($"Saved model: {savePath}");
    }

    Console.WriteLine("\n--- generation (silk) ---");
    var silkWeights = bridgeModel.ToSilkWeights();
    using var session = SilkTinyShakespeareSession.Open(config, silkWeights);
    Console.WriteLine($"  Device: {session.DeviceDescription}");

    var rng = new Random(rngSeed);
    for (int i = 0; i < numSamples; i++)
    {
        var name = GenerateSilk(session, tokenizer, blockSize, rng, temperature);
        Console.WriteLine($"sample {i}: {name}");
    }
}

static string GenerateSilk(
    SilkTinyShakespeareSession session,
    Tokenizer tokenizer,
    int blockSize,
    Random rng,
    double temperature)
{
    var context = new List<int> { tokenizer.BOS };
    for (int pos = 0; pos < blockSize; pos++)
    {
        int start = Math.Max(0, context.Count - blockSize);
        int count = Math.Min(context.Count, blockSize);
        var window = context.GetRange(start, count);
        session.ResetCache();
        var logits = session.ForwardPrefill(window.ToArray());

        // Silk runner returns flattened logits; take the last token's vocab slice.
        int offset = Math.Max(0, logits.Length - tokenizer.VocabSize);
        var lastPosLogits = new float[tokenizer.VocabSize];
        for (int v = 0; v < tokenizer.VocabSize && offset + v < logits.Length; v++)
            lastPosLogits[v] = logits[offset + v];

        int next = SampleFromLogits(lastPosLogits, tokenizer.VocabSize, (float)temperature, rng);
        context.Add(next);
        if (next == tokenizer.EOS) break;
    }

    var sb = new System.Text.StringBuilder();
    foreach (var t in context.Skip(1))
    {
        if (t == tokenizer.EOS) break;
        sb.Append(tokenizer.Decode(t));
    }
    return sb.ToString();
}

static int SampleFromLogits(float[] logits, int vocabSize, float temperature, Random rng)
{
    if (temperature <= 0f)
    {
        int argmax = 0;
        float best = logits[0];
        for (int i = 1; i < vocabSize; i++) { if (logits[i] > best) { best = logits[i]; argmax = i; } }
        return argmax;
    }

    var scaled = new float[vocabSize];
    for (int i = 0; i < vocabSize; i++) scaled[i] = logits[i] / temperature;
    float max = scaled.Max();
    double sum = 0;
    var probs = new double[vocabSize];
    for (int i = 0; i < vocabSize; i++) { probs[i] = Math.Exp(scaled[i] - max); sum += probs[i]; }
    double r = rng.NextDouble() * sum;
    double cum = 0;
    for (int i = 0; i < vocabSize; i++) { cum += probs[i]; if (r <= cum) return i; }
    return vocabSize - 1;
}

static string Generate(
    MicroGptModel<float> model, Tokenizer tokenizer,
    int blockSize, int nLayer, int nHead, int nEmbd, Random rng, double temperature)
{
    var keys = new List<ReverseGradTensor<float>>[nLayer];
    var values = new List<ReverseGradTensor<float>>[nLayer];
    for (int i = 0; i < nLayer; i++) { keys[i] = []; values[i] = []; }

    var tokens = new List<int> { tokenizer.BOS };
    for (int pos = 0; pos < blockSize; pos++)
    {
        var logits = model.Forward(tokens[pos], pos, keys, values);
        var buf = new float[tokenizer.VocabSize];
        logits.Data.CopyTo(buf.AsSpan(), 0f);

        // Softmax with temperature
        float max = TensorPrimitives.Max(buf.AsSpan());
        var shifted = new float[buf.Length];
        TensorPrimitives.Add(buf.AsSpan(), -max, shifted);
        TensorPrimitives.Divide(shifted.AsSpan(), (float)temperature, shifted);
        var exps = new float[buf.Length];
        TensorPrimitives.Exp(shifted, exps);
        float sum = TensorPrimitives.Sum(exps);
        TensorPrimitives.Divide(exps, sum, exps);

        double d = rng.NextDouble(), cum = 0;
        int next = exps.Length - 1;
        for (int j = 0; j < exps.Length; j++) { cum += exps[j]; if (d < cum) { next = j; break; } }

        tokens.Add(next);
        if (next == tokenizer.EOS) break;
    }

    var res = "";
    foreach (var t in tokens.Skip(1))
    {
        if (t == tokenizer.EOS) break;
        res += tokenizer.Decode(t);
    }
    return res;
}

static void ValidateArgs(string[] args)
{
    var valueFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "--n-embd", "--n-layer", "--block-size", "--n-head", "--steps", "--epochs", "--batch-size",
        "--lr", "--beta1", "--beta2", "--init-std", "--temperature", "--seed", "--samples",
        "--dump-weights", "--save", "--load"
    };
    var boolFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "--no-weight-tying", "--lr-decay", "--silk", "--help", "-h"
    };

    for (int i = 0; i < args.Length; i++)
    {
        var token = args[i];
        if (!token.StartsWith("-", StringComparison.Ordinal))
            Fail($"Unexpected argument '{token}'.");

        if (boolFlags.Contains(token))
            continue;

        if (valueFlags.Contains(token))
        {
            if (i + 1 >= args.Length || args[i + 1].StartsWith("-", StringComparison.Ordinal))
                Fail($"Missing value for {token}.");
            i++;
            continue;
        }

        Fail($"Unknown option '{token}'.");
    }
}

static bool HasArg(string[] args, string name)
    => args.Any(a => a.Equals(name, StringComparison.OrdinalIgnoreCase));

static void Fail(string message)
{
    Console.Error.WriteLine($"Error: {message}");
    Environment.Exit(2);
}

