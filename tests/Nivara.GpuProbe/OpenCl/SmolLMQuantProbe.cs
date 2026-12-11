using Nivara.Silk;
using System.Diagnostics;

namespace Nivara.GpuProbe.OpenCl;

/// <summary>
/// End-to-end SmolLM decode A/B probe for Silk weight quantization modes.
/// Uses deterministic synthetic weights (no model download) and reports tok/s.
/// </summary>
internal static class SmolLMQuantProbe
{
    internal sealed record Options(int WarmupTokens, int DecodeTokens, int Rounds, int Seed);

    public static int Run(Options options)
    {
        Console.WriteLine("--- SmolLM synthetic-weights quantization A/B (end-to-end decode) ---");
        Console.WriteLine($"warmupTokens={options.WarmupTokens} decodeTokens={options.DecodeTokens} rounds={options.Rounds} seed={options.Seed}");

        var config = new SmolLMConfig
        {
            HiddenSize = 576,
            NumHiddenLayers = 30,
            NumAttentionHeads = 9,
            NumKeyValueHeads = 3,
            IntermediateSize = 1536,
            VocabSize = 49152,
            MaxPositionEmbeddings = 2048,
            RmsNormEps = 1e-5f,
            RopeTheta = 10000f,
            AttentionBias = false,
        };

        Console.WriteLine($"config: hidden={config.HiddenSize} layers={config.NumHiddenLayers} heads={config.NumAttentionHeads}/{config.NumKeyValueHeads} inter={config.IntermediateSize} vocab={config.VocabSize} maxPos={config.MaxPositionEmbeddings}");
        Console.WriteLine("building synthetic weights...");

        var tensors = MakeSyntheticWeights(config, options.Seed);
        long totalFloats = 0;
        foreach (var kv in tensors) totalFloats += kv.Value.Data.Length;
        Console.WriteLine($"synthetic tensors: {tensors.Count} tensors, {totalFloats / 1_000_000.0:F1}M float values ({totalFloats * 4L / 1024 / 1024} MiB fp32 source)");

        var modes = new[]
        {
            SilkWeightQuantization.None,
            SilkWeightQuantization.Int8Block32,
            SilkWeightQuantization.Int4Block32,
        };

        var results = new List<Row>();
        foreach (var mode in modes)
        {
            try
            {
                var row = RunMode(config, tensors, mode, options);
                results.Add(row);
                PrintRow(row);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"  [{mode}] FAILED: {ex.GetType().Name}: {ex.Message}");
                results.Add(new Row(mode.ToString(), false, 0, 0, 0, 0, ex.Message));
            }
        }

        Console.WriteLine();
        Console.WriteLine("Summary (median of rounds):");
        Console.WriteLine($"  {"mode",-14} {"status",-8} {"ms/tok",10} {"tok/s",10} {"prefill ms",12} {"first tok",12}");
        foreach (var r in results)
        {
            if (!r.Ok)
                Console.WriteLine($"  {r.Mode,-14} {"FAIL",-8} {"-",-10} {"-",-10} {"-",-12} {"-",-12}  {r.Note}");
            else
                Console.WriteLine($"  {r.Mode,-14} {"OK",-8} {r.MsPerTok,10:F2} {r.TokPerSec,10:F2} {r.PrefillMs,12:F1} {r.FirstToken,12}");
        }

        return results.All(r => r.Ok) ? 0 : 1;
    }

    private sealed record Row(string Mode, bool Ok, double MsPerTok, double TokPerSec, double PrefillMs, int FirstToken, string? Note = null);

    private static void PrintRow(Row r)
    {
        if (!r.Ok)
            Console.WriteLine($"  [{r.Mode}] FAIL: {r.Note}");
        else
            Console.WriteLine($"  [{r.Mode}] median {r.TokPerSec:F2} tok/s ({r.MsPerTok:F2} ms/tok), prefill {r.PrefillMs:F1} ms, firstTok={r.FirstToken}");
    }

    private static Row RunMode(SmolLMConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, SilkWeightQuantization mode, Options options)
    {
        Console.WriteLine();
        Console.WriteLine($"[{mode}] creating session...");
        var sw = Stopwatch.StartNew();
        using var session = new SilkSmolLMSession(config, tensors, enableQueueProfiling: false, quantization: mode);
        sw.Stop();
        Console.WriteLine($"  session ready in {sw.ElapsedMilliseconds} ms | device={session.DeviceName}");

        int promptToken = 1;
        int[] prompt = [promptToken];

        // Warmup (prefill + a few decode steps)
        session.ResetCache();
        int tok = session.ForwardPrefillArgmax(prompt);
        for (int i = 0; i < Math.Max(1, options.WarmupTokens); i++)
        {
            tok = session.ForwardCachedArgmax(tok, 1 + i);
            if (tok < 0 || tok >= config.VocabSize)
                throw new InvalidOperationException($"Warmup produced invalid token id {tok}.");
        }

        var tokPerSecSamples = new List<double>(options.Rounds);
        var msPerTokSamples = new List<double>(options.Rounds);
        var prefillSamples = new List<double>(options.Rounds);
        int reportedFirstToken = tok;

        for (int round = 0; round < options.Rounds; round++)
        {
            session.ResetCache();
            var prefillSw = Stopwatch.StartNew();
            int next = session.ForwardPrefillArgmax(prompt);
            prefillSw.Stop();
            reportedFirstToken = next;
            if (next < 0 || next >= config.VocabSize)
                throw new InvalidOperationException($"Prefill produced invalid token id {next}.");

            var decodeSw = Stopwatch.StartNew();
            int pos = 1;
            for (int i = 0; i < options.DecodeTokens; i++)
            {
                next = session.ForwardCachedArgmax(next, pos++);
                if (next < 0 || next >= config.VocabSize)
                    throw new InvalidOperationException($"Decode produced invalid token id {next} at step {i}.");
            }
            decodeSw.Stop();

            double msPerTok = decodeSw.Elapsed.TotalMilliseconds / options.DecodeTokens;
            double tokPerSec = options.DecodeTokens / decodeSw.Elapsed.TotalSeconds;
            tokPerSecSamples.Add(tokPerSec);
            msPerTokSamples.Add(msPerTok);
            prefillSamples.Add(prefillSw.Elapsed.TotalMilliseconds);
            Console.WriteLine($"  round {round + 1}/{options.Rounds}: decode {options.DecodeTokens} tok in {decodeSw.Elapsed.TotalMilliseconds:F1} ms => {tokPerSec:F2} tok/s ({msPerTok:F2} ms/tok), prefill {prefillSw.Elapsed.TotalMilliseconds:F1} ms");
        }

        tokPerSecSamples.Sort();
        msPerTokSamples.Sort();
        prefillSamples.Sort();
        double medianTokPerSec = Median(tokPerSecSamples);
        double medianMsPerTok = Median(msPerTokSamples);
        double medianPrefill = Median(prefillSamples);
        return new Row(mode.ToString(), true, medianMsPerTok, medianTokPerSec, medianPrefill, reportedFirstToken);
    }

    private static double Median(List<double> sorted)
    {
        int n = sorted.Count;
        if (n == 0) return 0;
        if ((n % 2) == 1) return sorted[n / 2];
        return (sorted[(n / 2) - 1] + sorted[n / 2]) / 2.0;
    }

    private static Dictionary<string, (float[] Data, int[] Shape)> MakeSyntheticWeights(SmolLMConfig config, int seed)
    {
        var rng = new Random(seed);
        var dict = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
        int h = config.HiddenSize;
        int i = config.IntermediateSize;
        int v = config.VocabSize;
        int kv = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        int q = config.NumAttentionHeads * (config.HiddenSize / config.NumAttentionHeads);

        Add(dict, "model.embed_tokens.weight", Rand(rng, v * h, 0.02f), [v, h]);
        Add(dict, "model.norm.weight", Ones(h), [h]);

        for (int layer = 0; layer < config.NumHiddenLayers; layer++)
        {
            string p = $"model.layers.{layer}";
            Add(dict, $"{p}.input_layernorm.weight", Ones(h), [h]);
            Add(dict, $"{p}.post_attention_layernorm.weight", Ones(h), [h]);
            Add(dict, $"{p}.self_attn.q_proj.weight", Rand(rng, q * h, 0.02f), [q, h]);
            Add(dict, $"{p}.self_attn.k_proj.weight", Rand(rng, kv * h, 0.02f), [kv, h]);
            Add(dict, $"{p}.self_attn.v_proj.weight", Rand(rng, kv * h, 0.02f), [kv, h]);
            Add(dict, $"{p}.self_attn.o_proj.weight", Rand(rng, h * q, 0.02f), [h, q]);
            Add(dict, $"{p}.mlp.gate_proj.weight", Rand(rng, i * h, 0.02f), [i, h]);
            Add(dict, $"{p}.mlp.up_proj.weight", Rand(rng, i * h, 0.02f), [i, h]);
            Add(dict, $"{p}.mlp.down_proj.weight", Rand(rng, h * i, 0.02f), [h, i]);
        }

        return dict;
    }

    private static void Add(Dictionary<string, (float[] Data, int[] Shape)> dict, string name, float[] data, int[] shape)
        => dict[name] = (data, shape);

    private static float[] Rand(Random rng, int count, float scale)
    {
        var data = new float[count];
        for (int idx = 0; idx < data.Length; idx++)
        {
            // Deterministic uniform in [-scale, scale]
            data[idx] = (((float)rng.NextDouble() * 2f) - 1f) * scale;
        }
        return data;
    }

    private static float[] Ones(int count)
    {
        var data = new float[count];
        Array.Fill(data, 1f);
        return data;
    }
}
