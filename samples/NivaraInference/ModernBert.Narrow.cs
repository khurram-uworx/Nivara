using System.Diagnostics;
using System.Numerics;

namespace NivaraInference;

public static partial class ModernBert
{
    public static int RunGpu(
        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors,
        string modelDir)
    {
        var config = LoadConfig(modelDir);
        var tokenizer = LoadTokenizer(modelDir, config);

        Console.WriteLine($"=== {ModelTypeName} Inference (GPU) ===");
        PrintConfig(config);
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        using var session = Nivara.AI.GpuSeamFactories.ModernBertBf16(config, tensors);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}, precision BFloat16");
        Console.WriteLine($"GPU model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Parameters: {tensors.Values.Sum(t => t.Data.Length):N0} " +
                          $"({tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0):F1} MB as BFloat16)");
        Console.WriteLine();

        Console.WriteLine($"Sentences ({SampleSentences.Length}), last_hidden_state stats per run:");
        Console.WriteLine();
        for (int i = 0; i < SampleSentences.Length; i++)
        {
            var ids = Encode(tokenizer, SampleSentences[i]);
            int validLength = ids.Length;

            var sw = Stopwatch.StartNew();
            var hidden = session.Forward(ids, validLength);
            sw.Stop();

            var stats = SpanStats(hidden.AsSpan(0, validLength * config.HiddenSize));
            Console.WriteLine(
                $"  [{i}] {stats.Min,9:F3} {stats.Max,9:F3} {stats.Mean,8:F4} {stats.StdDev,8:F4}  " +
                $"{sw.ElapsedMilliseconds,5} ms  {validLength,3} tok  {Truncate(SampleSentences[i], 58)}");
        }

        Console.WriteLine();
        Console.WriteLine("The encoder emits no logits — it is the trunk a masked-LM or embedding model " +
                          "sits on. Run 'modernbert --silk compare' for the GPU-vs-CPU parity gate.");
        return 0;
    }

    public static int RunGpu(
        Dictionary<string, (Half[] Data, int[] Shape)> tensors,
        string modelDir)
    {
        var config = LoadConfig(modelDir);
        var tokenizer = LoadTokenizer(modelDir, config);

        Console.WriteLine($"=== {ModelTypeName} Inference (GPU) ===");
        PrintConfig(config);
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        using var session = Nivara.AI.GpuSeamFactories.ModernBertFp16(config, tensors);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}, precision Half");
        Console.WriteLine($"GPU model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Parameters: {tensors.Values.Sum(t => t.Data.Length):N0} " +
                          $"({tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0):F1} MB as Half)");
        Console.WriteLine();

        Console.WriteLine($"Sentences ({SampleSentences.Length}), last_hidden_state stats per run:");
        Console.WriteLine();
        for (int i = 0; i < SampleSentences.Length; i++)
        {
            var ids = Encode(tokenizer, SampleSentences[i]);
            int validLength = ids.Length;

            var sw = Stopwatch.StartNew();
            var hidden = session.Forward(ids, validLength);
            sw.Stop();

            var stats = SpanStats(hidden.AsSpan(0, validLength * config.HiddenSize));
            Console.WriteLine(
                $"  [{i}] {stats.Min,9:F3} {stats.Max,9:F3} {stats.Mean,8:F4} {stats.StdDev,8:F4}  " +
                $"{sw.ElapsedMilliseconds,5} ms  {validLength,3} tok  {Truncate(SampleSentences[i], 58)}");
        }

        Console.WriteLine();
        Console.WriteLine("The encoder emits no logits - it is the trunk a masked-LM or embedding model " +
                          "sits on. Run 'modernbert --silk compare' for the GPU-vs-CPU parity gate.");
        return 0;
    }

    public static int BenchmarkGpu(
        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors,
        string modelDir,
        int[]? requestedSeqLengths,
        int warmup,
        int iterations,
        Nivara.AI.OpenModernBertSessionBf16 open)
        => BenchmarkGpuNarrow(tensors, modelDir, requestedSeqLengths, warmup, iterations, open.Invoke, "BFloat16");

    public static int BenchmarkGpu(
        Dictionary<string, (Half[] Data, int[] Shape)> tensors,
        string modelDir,
        int[]? requestedSeqLengths,
        int warmup,
        int iterations,
        Nivara.AI.OpenModernBertSessionFp16 open)
        => BenchmarkGpuNarrow(tensors, modelDir, requestedSeqLengths, warmup, iterations, open.Invoke, "Half");

    static int BenchmarkGpuNarrow<TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        string modelDir,
        int[]? requestedSeqLengths,
        int warmup,
        int iterations,
        Func<Nivara.AI.ModernBertConfig, Dictionary<string, (TWeight[] Data, int[] Shape)>, Nivara.AI.IModernBertGpuSession> open,
        string precisionLabel)
    {
        ArgumentNullException.ThrowIfNull(open);
        var config = LoadConfig(modelDir);
        var tokenizer = LoadTokenizer(modelDir, config);

        Console.WriteLine($"=== {ModelTypeName} Benchmark (GPU) ===");
        PrintConfig(config);
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        using var session = open(config, tensors);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}, precision {precisionLabel}");
        Console.WriteLine($"GPU model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        string text = SampleSentences[0];
        Console.WriteLine($"{warmup} warmup + {iterations} timed passes, median reported.");
        if (warmup != 3 || iterations != 10)
        {
            Console.WriteLine("Not the 3 + 10 the DistilBERT/MiniLM GPU benchmarks use, and those report an average where");
            Console.WriteLine("this table reports a median, so the rows are not directly comparable to those tables.");
        }
        Console.WriteLine();

        foreach (int maxLength in requestedSeqLengths ?? GpuBenchmarkSeqLengths)
        {
            if (maxLength > config.MaxPositionEmbeddings)
            {
                Console.WriteLine(
                    $"skipping seq={maxLength}: above the model's max_position_embeddings=" +
                    $"{config.MaxPositionEmbeddings}.");
                continue;
            }

            var (ids, validLength) = PadTo(tokenizer, text, maxLength, config.PadTokenId);

            for (int i = 0; i < warmup; i++)
                session.Forward(ids, validLength);

            var timings = new double[iterations];
            for (int i = 0; i < iterations; i++)
            {
                var sw = Stopwatch.StartNew();
                session.Forward(ids, validLength);
                sw.Stop();
                timings[i] = sw.Elapsed.TotalMilliseconds;
            }

            var (median, min) = Summarize(timings);
            double tokensPerSecond = validLength / (median / 1000.0);

            Console.WriteLine(
                $"seq={maxLength,4} (valid {validLength,3})  median {median,8:F1} ms  " +
                $"min {min,8:F1} ms  {tokensPerSecond,9:F1} tok/s  " +
                $"~{median / config.NumHiddenLayers:F2} ms/layer");
        }

        Console.WriteLine();
        Console.WriteLine("Each pass encodes the full padded sequence - this mode has no KV cache, so " +
                          "cost scales with sequence length, not with tokens generated.");
        return 0;
    }

    public static int CompareGpu(
        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors,
        string modelDir,
        Nivara.AI.OpenModernBertSessionBf16 open)
        => CompareGpuNarrow(tensors, modelDir, open.Invoke, "BFloat16");

    public static int CompareGpu(
        Dictionary<string, (Half[] Data, int[] Shape)> tensors,
        string modelDir,
        Nivara.AI.OpenModernBertSessionFp16 open)
        => CompareGpuNarrow(tensors, modelDir, open.Invoke, "Half");

    static int CompareGpuNarrow<TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        string modelDir,
        Func<Nivara.AI.ModernBertConfig, Dictionary<string, (TWeight[] Data, int[] Shape)>, Nivara.AI.IModernBertGpuSession> open,
        string precisionLabel)
        where TWeight : struct, System.Numerics.IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(open);

        string metaPath = Path.Combine(modelDir, "compare_meta.json");
        if (!File.Exists(metaPath))
        {
            Console.Error.WriteLine($"Reference file not found: {metaPath}");
            return 1;
        }

        using var metaDoc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(metaPath));
        var meta = metaDoc.RootElement;
        string text = meta.GetProperty("text").GetString()!;
        int maxLength = meta.GetProperty("max_length").GetInt32();
        int validLength = meta.GetProperty("valid_len").GetInt32();
        int refCols = meta.GetProperty("hidden_shape")[1].GetInt32();

        var config = LoadConfig(modelDir);
        var tokenizer = LoadTokenizer(modelDir, config);
        var (ids, _) = PadTo(tokenizer, text, maxLength, config.PadTokenId);

        Console.WriteLine($"=== {ModelTypeName} GPU vs CPU Gate ({precisionLabel}) ===");
        Console.WriteLine($"Reference: the in-process CPU ModernBERT encoder in {precisionLabel} mode (same-dtype, no silent widen).");
        Console.WriteLine($"Input: \"{Truncate(text, 58)}\" ({ids.Length} positions, {validLength} valid)");
        Console.WriteLine();
        PrintConfig(config);
        Console.WriteLine();

        var cpuSw = Stopwatch.StartNew();
        var encoder = Nivara.AI.ModernBertEncoder<TWeight, TWeight>.LoadWeights(tensors, config);
        encoder.Eval();
        var cpuHidden = ToFloats(encoder.Forward(ids, validLength));
        cpuSw.Stop();
        Console.WriteLine($"CPU reference forward: {cpuSw.ElapsedMilliseconds} ms");

        var buildSw = Stopwatch.StartNew();
        using var session = open(config, tensors);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}, precision {precisionLabel}");
        Console.WriteLine($"GPU model build: {buildSw.ElapsedMilliseconds} ms");

        var fwdSw = Stopwatch.StartNew();
        var gpuHidden = session.Forward(ids, validLength);
        fwdSw.Stop();
        Console.WriteLine($"GPU forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        if (gpuHidden.Length != cpuHidden.Length)
        {
            Console.Error.WriteLine($"Shape mismatch: GPU returned {gpuHidden.Length} values, CPU {cpuHidden.Length}.");
            return 1;
        }

        int validValues = validLength * refCols;
        int beyondGate = 0, padBeyondGate = 0;
        double maxAbs = 0.0, maxRel = 0.0, padMaxAbs = 0.0, padMaxRel = 0.0;
        const double significantFloor = 1e-2;
        for (int i = 0; i < gpuHidden.Length; i++)
        {
            double diff = Math.Abs(gpuHidden[i] - cpuHidden[i]);
            double magnitude = Math.Abs(cpuHidden[i]);
            bool beyond = diff > GateRelTol * (1.0 + magnitude);
            if (i < validValues)
            {
                if (diff > maxAbs) maxAbs = diff;
                if (beyond) beyondGate++;
                if (magnitude >= significantFloor) maxRel = Math.Max(maxRel, diff / magnitude);
            }
            else
            {
                if (diff > padMaxAbs) padMaxAbs = diff;
                if (beyond) padBeyondGate++;
                if (magnitude >= significantFloor) padMaxRel = Math.Max(padMaxRel, diff / magnitude);
            }
        }

        double cosine = System.Numerics.Tensors.TensorPrimitives.CosineSimilarity(gpuHidden.AsSpan(0, validValues), cpuHidden.AsSpan(0, validValues));
        int nonFiniteGpu = CountNonFinite(gpuHidden);
        int nonFiniteCpu = CountNonFinite(cpuHidden);
        int padValues = gpuHidden.Length - validValues;

        Console.WriteLine($"Valid-region parity ({validLength} rows x {refCols} cols = {validValues:N0} values):");
        Console.WriteLine($"  max abs diff: {maxAbs:E3}");
        Console.WriteLine($"  max rel diff (|cpu| >= {significantFloor}): {maxRel:E3}");
        Console.WriteLine($"  cosine similarity: {cosine:F10}");
        Console.WriteLine($"  non-finite: gpu {nonFiniteGpu}, cpu {nonFiniteCpu}");
        Console.WriteLine($"Padding-region parity ({padValues:N0} values past validLength = {validLength}):");
        Console.WriteLine($"  max abs diff: {padMaxAbs:E3}");
        Console.WriteLine($"  max rel diff (|cpu| >= {significantFloor}): {padMaxRel:E3}");
        Console.WriteLine();

        Console.Write("GPU [:10]: [");
        PrintSlice(gpuHidden, 10);
        Console.WriteLine();
        Console.Write("CPU [:10]: [");
        PrintSlice(cpuHidden, 10);
        Console.WriteLine();
        Console.WriteLine();

        bool valuesOk = beyondGate == 0 && padBeyondGate == 0;
        bool clampOk = nonFiniteGpu == 0 && nonFiniteCpu == 0;
        Console.WriteLine($"Value parity: {(valuesOk ? "PASS" : $"FAIL ({beyondGate} valid, {padBeyondGate} padding values beyond {GateRelTol:F0} relative)")}");
        Console.WriteLine($"Mask clamp:   {(clampOk ? "PASS" : "FAIL (a fully-masked row produced a non-finite value)")}");

        if (!valuesOk || !clampOk) return 1;

        Console.WriteLine();
        Console.WriteLine($"Gate passed. ModernBERT-large GPU output matches the CPU {precisionLabel} encoder.");
        return 0;
    }
}
