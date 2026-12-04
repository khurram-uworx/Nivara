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
        Console.WriteLine($"Device: session.DeviceDescription, precision BFloat16");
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
        Console.WriteLine($"Device: session.DeviceDescription, precision Half");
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
}
