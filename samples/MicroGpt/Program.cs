using MicroGpt;
using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using System.Diagnostics;
using System.Numerics.Tensors;

int nEmbd = 16;
int nLayer = 1;
int blockSize = 8;
int nHead = 4;
int numSteps = 1000;
double learningRate = 1e-2;
double beta1 = 0.9, beta2 = 0.95, epsAdam = 1e-8;
double initStd = 0.02;
bool weightTying = true;
bool lrDecay = false;
double temperature = 1.0;
int rngSeed = 42;
int numSamples = 5;
string? dumpWeightsPath = null;
bool help = false;

ValidateArgs(args);

nEmbd = SampleArgs.GetInt(args, "--n-embd", nEmbd);
nLayer = SampleArgs.GetInt(args, "--n-layer", nLayer);
blockSize = SampleArgs.GetInt(args, "--block-size", blockSize);
nHead = SampleArgs.GetInt(args, "--n-head", nHead);
numSteps = SampleArgs.GetInt(args, "--steps", numSteps);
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
help = SampleArgs.HasFlag(args, "--help") || SampleArgs.HasFlag(args, "-h");

if (help)
{
    Console.WriteLine("""
MicroGpt on Nivara AutoDiff (faithful Karpathy CPU-only reference)

Options:
  --n-embd <int>          Embedding dimension (default: 16)
  --n-layer <int>         Number of transformer layers (default: 1)
  --block-size <int>      Context window / block size (default: 8)
  --n-head <int>          Number of attention heads (default: 4)
  --steps <int>           Training steps (default: 1000)
  --lr <float>            Learning rate (default: 0.01)
  --beta1 <float>         Adam beta1 (default: 0.9)
  --beta2 <float>         Adam beta2 (default: 0.95)
  --init-std <float>      Weight init std dev (default: 0.02)
  --no-weight-tying       Use separate lm_head instead of weight tying
  --lr-decay              Linear LR decay to zero over steps
  --temperature <float>   Sampling temperature (default: 1.0)
  --seed <int>            RNG seed (default: 42)
  --samples <int>         Number of generated samples (default: 5)
  --dump-weights <path>   Dump per-parameter weight stats to JSON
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

using var model = new MicroGptModel<float>(
    tokenizer.VocabSize, nEmbd, nLayer, blockSize, nHead, initStd, weightTying);
Console.WriteLine($"model: {nLayer}L x {nEmbd}D, {nHead} heads, block={blockSize}");

int totalParams = (tokenizer.VocabSize * nEmbd) + (blockSize * nEmbd)
    + nLayer * (4 * nEmbd * nEmbd + nEmbd * (4 * nEmbd) + (4 * nEmbd) * nEmbd);
if (!weightTying)
    totalParams += tokenizer.VocabSize * nEmbd;
Console.WriteLine($"params: {totalParams}");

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
        "--n-embd", "--n-layer", "--block-size", "--n-head", "--steps",
        "--lr", "--beta1", "--beta2", "--init-std", "--temperature", "--seed", "--samples",
        "--dump-weights"
    };
    var boolFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "--no-weight-tying", "--lr-decay", "--help", "-h"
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

static void Fail(string message)
{
    Console.Error.WriteLine($"Error: {message}");
    Environment.Exit(2);
}
