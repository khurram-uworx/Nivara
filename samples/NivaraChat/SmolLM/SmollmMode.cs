using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using Nivara.Samples.Chat.Helpers;
using Nivara.Silk;
using System.Diagnostics;
using System.Numerics;

namespace NivaraChat.SmolLM;

/// <summary>
/// The <c>--smollm</c> mode (Stage A): loads the pretrained SmolLM-135M-Instruct causal LM and
/// serves it as an <see cref="IChatClient"/> via <see cref="SmolLMChatClient{TModel, TWeight}"/>. Two sub-modes:
/// <c>chat</c> (interactive REPL or single prompt) and <c>plain</c> (single-shot, no REPL).
/// Plain-chat only in Stage A (no tools).
/// </summary>
public static class SmollmMode
{
    public static async Task Run(string[] args)
    {
        var options = ParseArgs(args);
        if (options.ShowHelp)
        {
            PrintHelp();
            return;
        }

        await Execute(options);
    }

    /// <summary>Interactive-menu entry point: prompts for generation options, loads the model, and enters the REPL.</summary>
    public static async Task RunInteractive()
    {
        Console.WriteLine("\n=== SmolLM-135M-Instruct — causal LM as IChatClient ===\n");

        Console.Write("Temperature (0 = greedy, >0 = sampling) [0]: ");
        var tempStr = Console.ReadLine()?.Trim();
        float? temp = float.TryParse(tempStr, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float t) ? t : null;

        Console.Write("Top-p nucleus cutoff (0–1, default 1) [1]: ");
        var topPStr = Console.ReadLine()?.Trim();
        float? topP = float.TryParse(topPStr, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float p) ? p : null;

        Console.Write("Seed (blank = 0): ");
        var seedStr = Console.ReadLine()?.Trim();
        int? seed = int.TryParse(seedStr, out int s) ? s : null;

        Console.Write("KV cache? (y/n, default y) [y]: ");
        var cacheStr = Console.ReadLine()?.Trim();
        bool useKvCache = !string.Equals(cacheStr, "n", StringComparison.OrdinalIgnoreCase);

        Console.Write("Max tokens [64]: ");
        var maxStr = Console.ReadLine()?.Trim();
        int maxNewTokens = int.TryParse(maxStr, out int m) && m > 0 ? m : 64;

        Console.WriteLine();

        await Execute(new SmollmOptions
        {
            Mode = "chat",
            Temperature = temp,
            TopP = topP ?? 1f,
            HasTopP = topP.HasValue,
            Seed = seed,
            UseKvCache = useKvCache,
            MaxNewTokens = maxNewTokens,
        });
    }

    static SmollmOptions ParseArgs(string[] args)
    {
        var options = new SmollmOptions();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--model-dir": options.ModelDir = NextValue(args, ref i, "--model-dir"); break;
                case "--max-new-tokens": options.MaxNewTokens = ParseInt(NextValue(args, ref i, "--max-new-tokens"), "--max-new-tokens"); break;
                case "--temperature": options.Temperature = ParseFloat(NextValue(args, ref i, "--temperature"), "--temperature"); break;
                case "--top-p":
                    options.TopP = ParseFloat(NextValue(args, ref i, "--top-p"), "--top-p");
                    options.HasTopP = true;
                    break;
                case "--seed": options.Seed = ParseInt(NextValue(args, ref i, "--seed"), "--seed"); break;
                case "--kv-cache": options.UseKvCache = true; break;
                case "--no-kv-cache": options.UseKvCache = false; break;
                case "--silk": options.UseSilk = true; break;
                case "--quantization": options.Quantization = NextValue(args, ref i, "--quantization"); break;
                case "--adapter": options.AdapterPath = NextValue(args, ref i, "--adapter"); break;
                case "--merge-adapter": options.MergeAdapterPath = NextValue(args, ref i, "--merge-adapter"); break;
                case "--text": options.Text = NextValue(args, ref i, "--text"); break;
                case "--help": options.ShowHelp = true; break;
                case "-h": options.ShowHelp = true; break;
                default:
                    if (args[i].StartsWith("-", StringComparison.Ordinal))
                    {
                        Console.Error.WriteLine($"Error: unknown option '{args[i]}' for --smollm.");
                        Environment.Exit(1);
                    }
                    else if (options.Mode.Length == 0)
                    {
                        options.Mode = args[i];
                    }
                    else
                    {
                        Console.Error.WriteLine($"Error: unexpected argument '{args[i]}' for --smollm.");
                        Environment.Exit(1);
                    }
                    break;
            }
        }
        return options;
    }

    static string NextValue(string[] args, ref int i, string name)
    {
        if (i + 1 >= args.Length || args[i + 1].StartsWith("-", StringComparison.Ordinal))
        {
            Console.Error.WriteLine($"Error: missing value for {name}.");
            Environment.Exit(1);
        }
        return args[++i];
    }

    static int ParseInt(string value, string name)
    {
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
        {
            Console.Error.WriteLine($"Error: invalid value '{value}' for {name}. Expected an integer.");
            Environment.Exit(1);
        }
        return parsed;
    }

    static float ParseFloat(string value, string name)
    {
        if (!float.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
        {
            Console.Error.WriteLine($"Error: invalid value '{value}' for {name}. Expected a number.");
            Environment.Exit(1);
        }
        return parsed;
    }

    static SilkWeightQuantization ResolveQuantization(string value, bool useSilk)
    {
        var normalized = value.Trim().ToLowerInvariant();
        SilkWeightQuantization quantization = normalized switch
        {
            "none" => SilkWeightQuantization.None,
            "int8" => SilkWeightQuantization.Int8Block32,
            "int4" => SilkWeightQuantization.Int4Block32,
            _ => SilkWeightQuantization.None
        };

        if (normalized is not ("none" or "int8" or "int4"))
        {
            Console.Error.WriteLine($"Error: invalid value '{value}' for --quantization. Expected: none, int8, int4.");
            Environment.Exit(1);
        }

        if (quantization != SilkWeightQuantization.None && !useSilk)
        {
            Console.Error.WriteLine("Error: --quantization (non-none) requires --silk.");
            Environment.Exit(1);
        }

        return quantization;
    }

    static async Task Execute(SmollmOptions options)
    {
        if (options.Mode is not ("chat" or "plain"))
        {
            Console.Error.WriteLine("Error: --smollm requires submode 'chat' or 'plain'.");
            PrintHelp();
            Environment.Exit(1);
            return;
        }

        _ = ResolveQuantization(options.Quantization, options.UseSilk);

        var modelDir = options.ModelDir ?? Path.Combine(GetRepoRoot(), "samples", "data", "smollm-135m");
        var missing = MissingModelFiles(modelDir);
        if (missing.Count > 0)
        {
            Console.Error.WriteLine($"SmolLM model files not found in '{modelDir}'. Missing: {string.Join(", ", missing)}.");
            Console.Error.WriteLine("Download SmolLM-135M-Instruct first:");
            Console.Error.WriteLine("  hf download HuggingFaceTB/SmolLM-135M-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt --local-dir samples/data/smollm-135m");
            Environment.Exit(1);
        }

        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var tokenizer = new Gpt2BpeTokenizer(
            Path.Combine(modelDir, "vocab.json"), Path.Combine(modelDir, "merges.txt"));

        Console.WriteLine($"Loading SmolLM-135M-Instruct (BFloat16 storage / F32 compute){(options.UseSilk ? " via Silk/OpenCL" : "")}...");
        BackendMatrixPrinter.Print(new BackendMatrix(
            new ComponentBackend("embeddings", "not used", "n/a"),
            new ComponentBackend("llm", options.UseSilk ? "Silk (OpenCL)" : "CPU", "BF16 storage / F32"),
            [],
            new ComponentBackend("laya-encoder", "not used", "n/a"),
            new ComponentBackend("laya-head-training", "not used", "n/a")));
        var loadSw = Stopwatch.StartNew();
        if (options.UseSilk)
            await RunSilk(config, tokenizer, modelDir, options);
        else
            await Run(config, tokenizer, modelDir, options);
        loadSw.Stop();
        Console.WriteLine($"Model ready in {loadSw.ElapsedMilliseconds} ms.");
    }

    static List<string> MissingModelFiles(string modelDir)
    {
        var required = new[] { "model.safetensors", "tokenizer.json", "config.json", "vocab.json", "merges.txt" };
        var missing = new List<string>();
        foreach (var name in required)
        {
            if (!File.Exists(Path.Combine(modelDir, name)))
                missing.Add(name);
        }

        return missing;
    }

    static async Task Run(
        LlamaConfig config,
        Gpt2BpeTokenizer tokenizer,
        string modelDir,
        SmollmOptions options)
    {
        var tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
        var model = LlamaLoader.Load<float, BFloat16>(config, tensors);

        if (!string.IsNullOrWhiteSpace(options.AdapterPath) && string.IsNullOrWhiteSpace(options.MergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {options.AdapterPath}...");
            ApplyCpuAdapter(model, options.AdapterPath);
            Console.WriteLine("  Adapter applied.");
        }

        if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {options.MergeAdapterPath}...");
            ApplyCpuAdapter(model, options.MergeAdapterPath);
            model.MergeAllAdapters();
            Console.WriteLine("  Adapter merged into base weights.");
        }

        using var client = new SmolLMChatClient<float, BFloat16>(
            model, tokenizer, config,
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.HasTopP ? options.TopP : null,
            seed: options.Seed,
            useKvCache: options.UseKvCache);

        if (options.Mode == "plain" || !string.IsNullOrEmpty(options.Text))
        {
            await RunSingleTurn(client, options.Text ?? "The capital of France is");
            return;
        }

        await RunRepl(client);
    }

    static async Task RunSingleTurn(IChatClient client, string text)
    {
        Console.WriteLine($"\nYou: {text}");
        Console.Write("SmolLM: ");
        var sw = Stopwatch.StartNew();
        int tokens = 0;
        await foreach (var update in client.GetStreamingResponseAsync([new ChatMessage(ChatRole.User, text)]))
        {
            if (update.Text is not null)
            {
                Console.Write(update.Text);
                tokens++;
            }
        }
        sw.Stop();
        Console.WriteLine($"\n\n[streamed {tokens} tokens in {sw.ElapsedMilliseconds} ms — {TokensPerSecond(tokens, sw.Elapsed)}]\n");
    }

    static string TokensPerSecond(int tokens, TimeSpan elapsed)
    {
        if (tokens <= 0 || elapsed.TotalSeconds <= 0) return "0 tok/s";
        return $"{tokens / elapsed.TotalSeconds:F1} tok/s";
    }

    static async Task RunRepl(IChatClient client)
    {
        Console.WriteLine("Interactive chat (type 'quit' or 'exit' to leave).\n");
        var history = new List<ChatMessage>();
        while (true)
        {
            Console.Write("You: ");
            var input = Console.ReadLine()?.Trim();
            if (input is null || input.Equals("quit", StringComparison.OrdinalIgnoreCase)
                || input.Equals("exit", StringComparison.OrdinalIgnoreCase))
                break;

            if (string.IsNullOrEmpty(input))
            {
                Console.WriteLine("(empty prompt, try a question)\n");
                continue;
            }

            history.Add(new ChatMessage(ChatRole.User, input));
            Console.Write("SmolLM: ");

            var updates = new List<ChatResponseUpdate>();
            var sw = Stopwatch.StartNew();
            int tokens = 0;
            await foreach (var update in client.GetStreamingResponseAsync(history))
            {
                if (update.Text is not null)
                {
                    Console.Write(update.Text);
                    updates.Add(update);
                    tokens++;
                }
            }
            sw.Stop();
            Console.WriteLine($"\n[{tokens} tokens in {sw.ElapsedMilliseconds} ms — {TokensPerSecond(tokens, sw.Elapsed)}]\n");
            history.AddMessages(updates);
        }
    }

    static async Task RunSilk(
        LlamaConfig config,
        Gpt2BpeTokenizer tokenizer,
        string modelDir,
        SmollmOptions options)
    {
        var tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
        Dictionary<string, (BFloat16[] Data, int[] Shape)> sessionTensors;
        if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
        {
            Console.WriteLine($"Materializing merged adapter from {options.MergeAdapterPath} (CPU merge) for Silk...");
            sessionTensors = MaterializeMergedSmolLmBf16(config, tensors, options.MergeAdapterPath);
            Console.WriteLine("  Merged weights ready; loading into Silk session.");
        }
        else
        {
            sessionTensors = tensors;
        }

        var quantization = ResolveQuantization(options.Quantization, options.UseSilk);
        var session = new SilkSmolLMSession(ToSilkConfig(config), sessionTensors,
            enableQueueProfiling: false, quantization, SilkFlashDecodeMode.Off, 256);
        if (quantization != SilkWeightQuantization.None)
            Console.WriteLine($"  Quantization: {options.Quantization.Trim().ToLowerInvariant()}");
        try
        {
            if (!string.IsNullOrWhiteSpace(options.AdapterPath) && string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.WriteLine($"Applying LoRA adapter from {options.AdapterPath}...");
                session.LoadAdapterBundle(options.AdapterPath);
                Console.WriteLine("  Adapter applied.");
            }
            else if (!string.IsNullOrWhiteSpace(options.AdapterPath) && !string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using merged path from --merge-adapter (runtime --adapter skipped).");
            }
        }
        catch
        {
            session.Dispose();
            throw;
        }
        Console.WriteLine($"  Device:    {session.DeviceDescription}");
        using var client = new SilkSmolLMChatClient(
            session,
            tokenizer,
            config,
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.HasTopP ? options.TopP : null,
            seed: options.Seed,
            useKvCache: options.UseKvCache);

        if (options.Mode == "plain" || !string.IsNullOrEmpty(options.Text))
        {
            await RunSingleTurn(client, options.Text ?? "The capital of France is");
            return;
        }

        await RunRepl(client);
    }

    static Nivara.Silk.SmolLMConfig ToSilkConfig(LlamaConfig config) => new()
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

    static string GetRepoRoot()
        => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));

    static void ApplyCpuAdapter<TWeight>(LlamaForCausalLM<float, TWeight> model, string adapterPath)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
        ApplyCpuAdapterFromArtifact(model, artifact);
    }

    static void ApplyCpuAdapterFromArtifact<TWeight>(LlamaForCausalLM<float, TWeight> model, LoraAdapterArtifact artifact)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var adapters = model.AttachLora(artifact);
        Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> MaterializeMergedSmolLmBf16(
        LlamaConfig config,
        Dictionary<string, (BFloat16[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, CloneBf16TensorDict(baseTensors));
        ApplyCpuAdapterFromArtifact(cpuModel, artifact);
        cpuModel.MergeAllAdapters();
        return cpuModel.ExportToTensorDict(baseTensors);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> CloneBf16TensorDict(Dictionary<string, (BFloat16[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
            dst[key] = ((BFloat16[])value.Data.Clone(), (int[])value.Shape.Clone());
        return dst;
    }



    static void PrintHelp()
    {
        Console.WriteLine("""
            NivaraChat --smollm — serve the pretrained SmolLM-135M-Instruct causal LM as an IChatClient

            Usage:
              dotnet run --project samples/NivaraChat -- --smollm chat    [--text "prompt"]
              dotnet run --project samples/NivaraChat -- --smollm plain   [--text "prompt"]

            Sub-modes (Stage A):
              chat   Interactive REPL (default) or single prompt with --text
              plain  Single-shot plain-text reply, no REPL

            Options:
              --model-dir <path>     Model directory (default samples/data/smollm-135m)
              --max-new-tokens <n>   Max tokens to generate (default 64)
              --temperature <t>      Sampling temperature; >0 enables sampling (default 0 = greedy)
              --top-p <p>            Nucleus (top-p) cutoff for sampling, 0-1 (default 1 = off)
              --seed <n>             RNG seed for reproducible sampling (default 0)
              --kv-cache             Use the KV cache for faster generation (default)
              --no-kv-cache          Re-run the full forward per token (no cache)
              --silk                 Use Silk OpenCL backend for SmolLM chat/plain generation
              --quantization <mode>  Silk weight quantization: none (default), int8, int4 (experimental). Requires --silk.
              --adapter <path>       Optional LoRA adapter to apply (canonical .nva, GGUF .gguf, or PEFT directory)
                                     (CPU and Silk paths; FT showcase touchpoint, not RAG-vs-FT)
              --merge-adapter <path> Load adapter then merge into base weights (deployment path). With --silk, this uses CPU materialization (load+apply+merge on CPU, then run on Silk); no runtime adapter buffers are loaded into Silk.
              --text <string>        Single-shot prompt (skips REPL)
              -h, --help             Show this help
            """);
    }

    sealed class SmollmOptions
    {
        public string Mode { get; set; } = "";
        public string? ModelDir { get; set; }
        public int MaxNewTokens { get; set; } = 64;
        public float? Temperature { get; set; }
        public float TopP { get; set; } = 1f;
        public bool HasTopP { get; set; }
        public int? Seed { get; set; }
        public bool UseKvCache { get; set; } = true;
        public string? Text { get; set; }
        public string? AdapterPath { get; set; }
        public string? MergeAdapterPath { get; set; }
        public bool ShowHelp { get; set; }
        public bool UseSilk { get; set; }
        public string Quantization { get; set; } = "none";
    }
}
