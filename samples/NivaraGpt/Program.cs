using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Samples.Chat.Transformer;
using Nivara.Silk;
using NivaraGpt;
using System.Diagnostics;
using System.Numerics.Tensors;

int nEmbd = 64;
int nLayer = 2;
int blockSize = 32;
int nHead = 4;
int epochs = 20;
int batchSize = 64;
double learningRate = 3e-3;
double beta1 = 0.9, beta2 = 0.95;
double initStd = 0.02;
bool weightTying = true;
bool lrDecay = false;
double temperature = 0.8;
int topK = 0;
double dropout = 0.1;
int rngSeed = 42;
int numSamples = 10;
string? savePath = null;
string? loadPath = null;
string? dumpWeightsPath = null;
string normTypeStr = "rmsnorm";
bool help = false;
bool useSilk = false;

ValidateArgs(args);

nEmbd = SampleArgs.GetInt(args, "--n-embd", nEmbd);
nLayer = SampleArgs.GetInt(args, "--n-layer", nLayer);
blockSize = SampleArgs.GetInt(args, "--block-size", blockSize);
nHead = SampleArgs.GetInt(args, "--n-head", nHead);
epochs = SampleArgs.GetInt(args, "--epochs", epochs);
batchSize = SampleArgs.GetInt(args, "--batch-size", batchSize);
learningRate = SampleArgs.GetDouble(args, "--lr", learningRate);
beta1 = SampleArgs.GetDouble(args, "--beta1", beta1);
beta2 = SampleArgs.GetDouble(args, "--beta2", beta2);
initStd = SampleArgs.GetDouble(args, "--init-std", initStd);
dropout = SampleArgs.GetDouble(args, "--dropout", dropout);
if (SampleArgs.HasFlag(args, "--no-weight-tying")) weightTying = false;
if (SampleArgs.HasFlag(args, "--lr-decay")) lrDecay = true;
temperature = SampleArgs.GetDouble(args, "--temperature", temperature);
topK = SampleArgs.GetInt(args, "--top-k", topK);
if (SampleArgs.HasFlag(args, "--no-dropout")) dropout = 0.0;
rngSeed = SampleArgs.GetInt(args, "--seed", rngSeed);
numSamples = SampleArgs.GetInt(args, "--samples", numSamples);
savePath = SampleArgs.Get(args, "--save") ?? savePath;
loadPath = SampleArgs.Get(args, "--load") ?? loadPath;
dumpWeightsPath = SampleArgs.Get(args, "--dump-weights") ?? dumpWeightsPath;
normTypeStr = (SampleArgs.Get(args, "--norm-type") ?? normTypeStr).ToLowerInvariant();
help = SampleArgs.HasFlag(args, "--help") || SampleArgs.HasFlag(args, "-h");
useSilk = SampleArgs.HasFlag(args, "--silk");

if (useSilk)
{
    if (!weightTying)
        Fail("--no-weight-tying is not supported with --silk (Silk GPT runner requires tied token/output weights).");
    if (HasArg(args, "--dropout") && dropout > 0.0)
        Fail("--dropout > 0 is not supported with --silk (Silk GPT runner has no dropout). Use --no-dropout or omit --dropout.");
    if (HasArg(args, "--norm-type") && normTypeStr != "layernorm")
        Fail($"--norm-type {normTypeStr} is not supported with --silk. Silk GPT runner uses LayerNorm; pass --norm-type layernorm or omit --norm-type.");
    if (lrDecay)
        Fail("--lr-decay is not supported with --silk (Silk GPT trainer uses constant learning rate).");
    if (!string.IsNullOrWhiteSpace(dumpWeightsPath))
        Fail("--dump-weights is not supported with --silk (Silk path uses the BatchedTransformer bridge; use --save and inspect the saved model instead).");
}

if (help)
{
    Console.WriteLine("""
NivaraGpt - Character-level Transformer on Nivara AutoDiff

Options:
  --n-embd <int>          Embedding dimension (default: 64)
  --n-layer <int>         Number of transformer layers (default: 2)
  --block-size <int>      Context window / max sequence length (default: 32)
  --n-head <int>          Number of attention heads (default: 4)
  --dropout <float>       Dropout probability (default: 0.1; CPU path only)
  --epochs <int>          Training epochs (default: 20)
  --batch-size <int>      Batch size (default: 64)
  --lr <float>            Learning rate (default: 3e-3)
  --beta1 <float>         Adam beta1 (default: 0.9)
  --beta2 <float>         Adam beta2 (default: 0.95)
  --init-std <float>      Weight init std dev (default: 0.02)
  --no-weight-tying       Use separate lm_head instead of weight tying (CPU path only)
  --norm-type <type>      Normalization: rmsnorm (default, CPU path) or layernorm
  --lr-decay              Linear LR decay to zero over epochs
  --temperature <float>   Sampling temperature (default: 0.8)
  --top-k <int>           Top-k sampling, 0 = disabled (default: 0)
  --no-dropout            Disable all dropout
  --silk                  Use Silk/OpenCL GPT runner for training+generation (F32; requires OpenCL; fails loudly if unavailable)
  --save <path>           Save trained model to JSON
  --load <path>           Load model from JSON
  --samples <int>         Number of generated samples (default: 10)
  --seed <int>            RNG seed (default: 42)
  --help, -h              Show this help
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
    RunSilk(tokenizer, docs, nEmbd, nLayer, blockSize, nHead, epochs, batchSize, learningRate, beta1, beta2, lrDecay, temperature, topK, rngSeed, numSamples, savePath, loadPath);
    return;
}

using var model = new NivaraGptModel<float>(
    tokenizer.VocabSize, nEmbd, nLayer, blockSize, nHead,
    dropout: dropout, weightTying: weightTying, initStd: initStd,
    normType: normTypeStr == "layernorm" ? NormType.LayerNorm : NormType.RMSNorm);

if (!string.IsNullOrWhiteSpace(loadPath))
{
    ModelSerializer.Load(model, loadPath);
    Console.WriteLine($"Loaded model: {loadPath}");
}
else
{
    int totalParams = 0;
    foreach (var p in model.GetParameters().Values)
        totalParams += p.Length;
    Console.WriteLine($"model: {nLayer}L x {nEmbd}D, {nHead} heads, block={blockSize}, norm={normTypeStr}, dropout={dropout}");
    Console.WriteLine($"params: {totalParams}");

    Train(model, tokenizer, docs, epochs, batchSize, learningRate, beta1, beta2, lrDecay, rngSeed, blockSize);
}

if (!string.IsNullOrWhiteSpace(savePath))
{
    ModelSerializer.Save(model, savePath);
    Console.WriteLine($"Saved model: {savePath}");
}

if (!string.IsNullOrWhiteSpace(dumpWeightsPath))
{
    DumpWeights(model, dumpWeightsPath);
}

Console.WriteLine("\n--- generation ---");
var rng = new Random(rngSeed);
for (int i = 0; i < numSamples; i++)
{
    var name = Generate(model, tokenizer, blockSize, rng, temperature, topK);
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
    bool lrDecay,
    double temperature,
    int topK,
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
        // Load CPU-side bridge weights (same shape) then run on Silk.
        ModelSerializer.Load(bridgeModel, loadPath);
        Console.WriteLine($"Loaded model: {loadPath}");
    }
    else
    {
        int totalParams = 0;
        foreach (var p in bridgeModel.GetParameters().Values)
            totalParams += p.Length;
        Console.WriteLine($"model: {nLayer}L x {nEmbd}D, {nHead} heads, block={blockSize}, norm=layernorm, dropout=0.0 (silk)");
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
        var name = GenerateSilk(session, tokenizer, blockSize, rng, temperature, topK);
        Console.WriteLine($"sample {i}: {name}");
    }
}

static string GenerateSilk(
    SilkTinyShakespeareSession session,
    Tokenizer tokenizer,
    int blockSize,
    Random rng,
    double temperature,
    int topK)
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

        // Reuse sampler-like behavior: temperature + optional top-k.
        int next = SampleFromLogits(lastPosLogits, tokenizer.VocabSize, (float)temperature, topK, rng);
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

static int SampleFromLogits(float[] logits, int vocabSize, float temperature, int topK, Random rng)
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

    if (topK > 0 && topK < vocabSize)
    {
        // Keep top-k, mask rest to -inf.
        var idx = Enumerable.Range(0, vocabSize).OrderByDescending(i => scaled[i]).ToArray();
        var masked = Enumerable.Repeat(float.NegativeInfinity, vocabSize).ToArray();
        for (int i = 0; i < topK; i++) masked[idx[i]] = scaled[idx[i]];
        scaled = masked;
    }

    float max = scaled.Max();
    double sum = 0;
    var probs = new double[vocabSize];
    for (int i = 0; i < vocabSize; i++) { probs[i] = Math.Exp(scaled[i] - max); sum += probs[i]; }
    double r = rng.NextDouble() * sum;
    double cum = 0;
    for (int i = 0; i < vocabSize; i++) { cum += probs[i]; if (r <= cum) return i; }
    return vocabSize - 1;
}

static void Train(NivaraGptModel<float> model, Tokenizer tokenizer, List<string> docs,
    int epochs, int batchSize, double learningRate, double beta1, double beta2,
    bool lrDecay, int rngSeed, int blockSize)
{
    Console.WriteLine("tokenizing...");
    var allTokens = new List<int>();
    foreach (var doc in docs)
    {
        var tokens = tokenizer.Encode(doc);
        allTokens.AddRange(tokens);
        allTokens.Add(tokenizer.EOS);
    }
    int nTokens = allTokens.Count;
    Console.WriteLine($"tokens: {nTokens}");

    int nBatches = (nTokens - 1) / (batchSize * blockSize);
    Console.WriteLine($"batches/epoch: {nBatches}");

    var lossFn = new CrossEntropyLoss<float>();
    var optimizer = new Adam<float>((float)learningRate, beta1, beta2);
    optimizer.AddParameterGroup(model.GetParameters().Values);

    var rng = new Random(rngSeed);
    var sw = Stopwatch.StartNew();

    for (int epoch = 1; epoch <= epochs; epoch++)
    {
        double epochLoss = 0;
        int batchCount = 0;
        var epochSw = Stopwatch.StartNew();

        for (int batchIdx = 0; batchIdx < nBatches; batchIdx++)
        {
            using var gradScope = GradientUtils.Grad();

            var inputFloats = new float[batchSize * blockSize];
            var targetFloats = new float[batchSize * blockSize];

            for (int b = 0; b < batchSize; b++)
            {
                int start = rng.Next(nTokens - blockSize - 1);
                for (int t = 0; t < blockSize; t++)
                {
                    inputFloats[b * blockSize + t] = allTokens[start + t];
                    targetFloats[b * blockSize + t] = allTokens[start + t + 1];
                }
            }

            var inputCol = NivaraColumn.Create(inputFloats);
            var inputTensor = new ReverseGradTensor<float>(inputCol, requiresGrad: false);

            var logits = model.Forward(inputTensor);

            var targets = new int[batchSize * blockSize];
            for (int i = 0; i < targets.Length; i++)
                targets[i] = (int)targetFloats[i];

            var loss = lossFn.Forward(logits, targets);

            float lossVal = float.CreateChecked(loss[0]);
            if (float.IsNaN(lossVal) || float.IsInfinity(lossVal))
            {
                Console.WriteLine($"  NaN at epoch {epoch} batch {batchIdx}! loss={lossVal}");
                break;
            }

            loss.Backward();

            optimizer.Step();
            optimizer.ZeroGrad();

            epochLoss += lossVal;
            batchCount++;
        }

        epochSw.Stop();

        if (lrDecay)
        {
            float decayed = (float)(learningRate * (1.0 - (double)epoch / epochs));
            optimizer.SetGroupLearningRate(0, decayed);
        }

        double avgLoss = batchCount > 0 ? epochLoss / batchCount : 0;
        double tokPerSec = (double)batchCount * batchSize * blockSize / epochSw.Elapsed.TotalSeconds;
        Console.WriteLine($"epoch {epoch}/{epochs} | loss {avgLoss:F4} | {epochSw.Elapsed.TotalSeconds:F1}s | {tokPerSec:F0} tok/s");
    }

    sw.Stop();
    Console.WriteLine($"\ntime: {sw.Elapsed.TotalSeconds:F2}s");
}

static string Generate(NivaraGptModel<float> model, Tokenizer tokenizer,
    int blockSize, Random rng, double temperature, int topK)
{
    model.Eval();
    var sampler = new Sampler<float>();

    var context = new List<int> { tokenizer.BOS };
    for (int pos = 0; pos < blockSize; pos++)
    {
        var data = new float[blockSize];
        int start = Math.Max(0, context.Count - blockSize);
        int count = Math.Min(context.Count, blockSize);
        for (int i = 0; i < count; i++)
            data[i] = context[start + i];

        var col = NivaraColumn.Create(data);
        var input = new ReverseGradTensor<float>(col, requiresGrad: false);

        var logits = model.Forward(input);

        int lastIdx = count - 1;
        var lastPosLogits = new float[tokenizer.VocabSize];
        int logitOffset = lastIdx * tokenizer.VocabSize;
        for (int v = 0; v < tokenizer.VocabSize; v++)
            lastPosLogits[v] = float.CreateChecked(logits[logitOffset + v]);

        var logitsTensor = new ReverseGradTensor<float>(
            NivaraColumn.Create(lastPosLogits), requiresGrad: false);
        logitsTensor.Reshape(tokenizer.VocabSize);

        int next = sampler.Sample(logitsTensor, temperature, topK);
        context.Add(next);
        if (next == tokenizer.EOS) break;
    }

    model.Train();

    var sb = new System.Text.StringBuilder();
    foreach (var t in context.Skip(1))
    {
        if (t == tokenizer.EOS) break;
        sb.Append(tokenizer.Decode(t));
    }
    return sb.ToString();
}

static void DumpWeights(NivaraGptModel<float> model, string dumpWeightsPath)
{
    Console.Write($"Dumping weights to {dumpWeightsPath}... ");
    var parameters = model.GetParameters();
    using (var fs = File.CreateText(dumpWeightsPath))
    {
        fs.WriteLine("{");
        int idx = 0;
        foreach (var kvp in parameters)
        {
            int len = kvp.Value.Length;
            var data = new float[len];
            kvp.Value.Tensor.Data.CopyTo(data, 0f);
            float mean = TensorPrimitives.Average(data.AsSpan());
            var diff = new float[data.Length];
            TensorPrimitives.Add(data.AsSpan(), -mean, diff);
            float std = MathF.Sqrt(TensorPrimitives.Dot(diff, diff) / data.Length);
            float min = TensorPrimitives.Min(data.AsSpan());
            float max = TensorPrimitives.Max(data.AsSpan());
            float l2 = TensorPrimitives.Norm(data.AsSpan());
            idx++;
            string comma = idx < parameters.Count ? "," : "";
            fs.WriteLine($"  \"{kvp.Key}\": {{\"len\":{data.Length},\"mean\":{mean:F6},\"std\":{std:F6},\"min\":{min:F6},\"max\":{max:F6},\"l2\":{l2:F4}}}{comma}");
        }
        fs.WriteLine("}");
    }
    Console.WriteLine("done");
}

static void ValidateArgs(string[] args)
{
    var valueFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "--n-embd", "--n-layer", "--block-size", "--n-head", "--dropout", "--epochs", "--batch-size",
        "--lr", "--beta1", "--beta2", "--init-std", "--norm-type", "--temperature", "--top-k",
        "--seed", "--samples", "--save", "--load", "--dump-weights"
    };
    var boolFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "--no-weight-tying", "--lr-decay", "--no-dropout", "--silk", "--help", "-h"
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





