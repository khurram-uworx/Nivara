using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using Nivara.Samples.Chat.Helpers;
using Nivara.Samples.Chat.Modes;
using Nivara.Samples.Chat.Qwen;
using Nivara.Silk;
using NivaraChat.Modes;
using NivaraChat.Tools;
using System.Diagnostics;
using System.Numerics;

namespace NivaraChat.Qwen;

/// <summary>
/// The <c>--qwen</c> mode (issue #382 Phase 3): serves Qwen2.5-0.5B-Instruct as an
/// <see cref="IChatClient"/> via <see cref="QwenChatClient{TModel, TWeight}"/>. Sub-modes:
/// <c>tools-weather</c> runs the native function-calling loop (<c>&lt;tool_call&gt;</c> emitted by
/// the model, executed by <c>FunctionInvokingChatClient</c>, result fed back as
/// <c>&lt;tool_response&gt;</c>, capped at <see cref="MaxToolLoopIterations"/>), while
/// <c>chat</c> / <c>plain</c> are plain text (streaming) with no tools. The <c>--smollm</c> mode
/// is untouched.
/// </summary>
public static class QwenMode
{
    const int MaxToolLoopIterations = 3;

    public static async Task Run(string[] args)
    {
        var options = ParseArgs(args);
        if (options.ShowHelp)
        {
            PrintHelp();
            return;
        }

        if (options.Mode is not ("tools-weather" or "tools-nivara" or "tools-space" or "chat" or "plain" or "ecommerce-extract" or "worklog"))
        {
            Console.WriteLine("Usage: --qwen {tools-weather|tools-nivara|tools-space|chat|plain|ecommerce-extract|worklog} [--text \"...\"] [options]");
            PrintHelp();
            return;
        }

        if (options.Mode == "ecommerce-extract")
        {
            if (!options.UseSilk)
            {
                Console.Error.WriteLine("Error: --qwen ecommerce-extract is a Silk-only showcase. Add --silk.");
                Environment.Exit(1);
            }

            if (string.IsNullOrWhiteSpace(options.AdapterPath) && string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.Error.WriteLine("Error: --qwen ecommerce-extract requires --adapter or --merge-adapter <peft-dir|.nva|.gguf>.");
                Environment.Exit(1);
            }

            if (string.IsNullOrWhiteSpace(options.Text))
            {
                Console.Error.WriteLine("Error: --qwen ecommerce-extract requires --text \"<e-commerce query>\".");
                Environment.Exit(1);
            }
        }

        ValidateWorklogOptions(options);
        ResolveWorklogInputs(options);
        _ = ResolveQuantization(options.Quantization, options.UseSilk);
        var flashDecode = ResolveFlashDecode(options);
        var precision = ResolvePrecision(options);

        var modelDir = options.ModelDir ?? Path.Combine(GetRepoRoot(), "samples", "data", "qwen2.5-0.5b-instruct");
        var missing = MissingModelFiles(modelDir);
        if (missing.Count > 0)
        {
            Console.Error.WriteLine($"Qwen model files not found in '{modelDir}'. Missing: {string.Join(", ", missing)}.");
            Console.Error.WriteLine("Download the base model first, for example:");
            Console.Error.WriteLine("  hf download Qwen/Qwen2.5-0.5B-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt --local-dir samples/data/qwen2.5-0.5b-instruct");
            Environment.Exit(1);
        }

        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var tokenizer = new Gpt2BpeTokenizer(
            Path.Combine(modelDir, "vocab.json"),
            Path.Combine(modelDir, "merges.txt"),
            tokenizerJsonPath: Path.Combine(modelDir, "tokenizer.json"));

        Console.WriteLine($"Loading Qwen2.5-0.5B-Instruct ({PrecisionLabel(precision)}){(options.UseSilk ? " via Silk/OpenCL" : "")}...");
        var loadSw = Stopwatch.StartNew();
        if (options.UseSilk)
        {
            await ExecuteSilk(config, tokenizer, modelDir, options, precision, flashDecode);
        }
        else
        {
            await ExecuteCpu(config, tokenizer, modelDir, options, precision);
        }
        loadSw.Stop();
        Console.WriteLine($"Model ready in {loadSw.ElapsedMilliseconds} ms.");
    }

    static string PrecisionLabel(string precision) => precision switch
    {
        "native" => "BF16 storage / F32 compute",
        "bf16" => "BFloat16",
        "fp16" => "Half",
        "f32" => "F32",
        _ => precision
    };

    static async Task ExecuteCpu(
        LlamaConfig config,
        Gpt2BpeTokenizer tokenizer,
        string modelDir,
        QwenOptions options,
        string precision)
    {
        switch (precision)
        {
            case "native":
                {
                    var tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
                    await Execute<float, BFloat16>(config, tokenizer, modelDir, options, tensors);
                    return;
                }
            case "f32":
                {
                    var tensors = ToFloatTensorDict(SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors")));
                    await Execute<float, float>(config, tokenizer, modelDir, options, tensors);
                    return;
                }
            default:
                // bf16/fp16 rejected by ResolvePrecision for CPU qwen modes.
                Console.Error.WriteLine($"Error: unsupported --precision '{precision}' for --qwen on CPU.");
                Environment.Exit(1);
                return;
        }
    }

    static async Task Execute<TModel, TWeight>(
        LlamaConfig config,
        Gpt2BpeTokenizer tokenizer,
        string modelDir,
        QwenOptions options,
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var model = LlamaLoader.Load<TModel, TWeight>(config, tensors);

        if (options.Mode == "worklog")
        {
            if (typeof(TModel) != typeof(float))
                throw new NotSupportedException("The worklog LoRA showcase requires float compute type.");
            await WorklogShowcase.RunCpu(
                (LlamaForCausalLM<float, TWeight>)(object)model, tokenizer, config, options);
            return;
        }

        if (!string.IsNullOrWhiteSpace(options.AdapterPath) && string.IsNullOrWhiteSpace(options.MergeAdapterPath))
        {
            if (typeof(TModel) != typeof(float))
                throw new NotSupportedException("LoRA adapter loading requires float compute type.");
            Console.WriteLine($"Applying LoRA adapter from {options.AdapterPath}...");
            ApplyCpuAdapter((LlamaForCausalLM<float, TWeight>)(object)model, options.AdapterPath);
            Console.WriteLine("  Adapter applied.");
        }

        if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
        {
            if (typeof(TModel) != typeof(float))
                throw new NotSupportedException("LoRA adapter merging requires float compute type.");
            Console.WriteLine($"Merging LoRA adapter from {options.MergeAdapterPath}...");
            ApplyCpuAdapter((LlamaForCausalLM<float, TWeight>)(object)model, options.MergeAdapterPath);
            ((LlamaForCausalLM<float, TWeight>)(object)model).MergeAllAdapters();
            Console.WriteLine("  Adapter merged into base weights.");
        }

        string[]? knownNames = null;
        List<AIFunction>? nivaraTools = null;
        TextClassifierModel<float>? nivaraSentimentModel = null;
        TextTokenizer? nivaraSentimentTok = null;
        TokenClassifierModel<float>? nivaraEntityModel = null;
        TextTokenizer? nivaraEntityTok = null;
        TextClassifierModel<float>? nivaraValidatorModel = null;
        TextTokenizer? nivaraValidatorTok = null;

        if (options.Mode == "tools-weather")
        {
            knownNames = [QwenSampleTools.WeatherToolName];
        }
        else if (options.Mode == "tools-nivara")
        {
            var nivaraModelsDir = Path.Combine(GetRepoRoot(), "samples", "data", "nivarachat");
            if (!File.Exists(Path.Combine(nivaraModelsDir, "sentiment_model.json")))
            {
                Console.Error.WriteLine($"Nivara models not found in '{nivaraModelsDir}'. Run --train first.");
                Environment.Exit(1);
            }
            (nivaraSentimentModel, nivaraSentimentTok) = ModeHelpers.LoadSentimentModel(nivaraModelsDir);
            (nivaraEntityModel, nivaraEntityTok) = ModeHelpers.LoadEntityModel(nivaraModelsDir);
            (nivaraValidatorModel, nivaraValidatorTok) = ModeHelpers.LoadValidatorModel(nivaraModelsDir);
            var sentimentSilk = options.UseSilk ? SilkTextClassifier.Create(nivaraSentimentModel, 20, 3) : null;
            var validatorSilk = options.UseSilk ? SilkTextClassifier.Create(nivaraValidatorModel, 40, 2) : null;
            var entitySilk = options.UseSilk ? SilkTokenClassifier.Create(nivaraEntityModel, 20, 5) : null;
            var silk = options.UseSilk ? "Silk (OpenCL)" : "CPU";
            BackendMatrixPrinter.Print(new BackendMatrix(
                new ComponentBackend("embeddings", "not used", "n/a"),
                new ComponentBackend("llm", options.UseSilk ? "Silk (OpenCL)" : "CPU", "BF16 storage / F32"),
                [
                    new ComponentBackend("sentiment", sentimentSilk is not null ? silk : "CPU", "F32"),
        new ComponentBackend("validator", validatorSilk is not null ? silk : "CPU", "F32"),
        new ComponentBackend("entity", entitySilk is not null ? silk : "CPU", "F32"),
                ],
                new ComponentBackend("laya-encoder", "not used", "n/a"),
                new ComponentBackend("laya-head-training", "not used", "n/a")));
            NivaraToolFunctions.Initialize(nivaraSentimentModel, nivaraSentimentTok, nivaraEntityModel, nivaraEntityTok, nivaraValidatorModel, nivaraValidatorTok, sentimentSilk, validatorSilk, entitySilk);

            nivaraTools = NivaraAIFunctions.CreateRegistered(
                nivaraSentimentModel, nivaraSentimentTok,
                nivaraEntityModel, nivaraEntityTok,
                nivaraValidatorModel, nivaraValidatorTok,
                options.NivaraTools ?? "all").ToList();
            knownNames = nivaraTools.Select(t => t.Name).ToArray();
        }

        using var client = new QwenChatClient<TModel, TWeight>(
            model, tokenizer, config,
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.HasTopP ? options.TopP : null,
            seed: options.Seed,
            useKvCache: options.UseKvCache,
            knownToolNames: knownNames);

        if (options.Mode == "tools-weather")
        {
            await RunToolsWeather(client, options.Text);
            return;
        }

        if (options.Mode == "tools-nivara")
        {
            try
            {
                await RunToolsNivara(client, options.Text, nivaraTools!);
            }
            finally
            {
                nivaraSentimentModel?.Dispose();
                nivaraEntityModel?.Dispose();
                nivaraValidatorModel?.Dispose();
            }
            return;
        }

        if (options.Mode == "tools-space")
        {
            var ragCtx = BuildRagContext(options);
            using var index = await RagIndex.BuildAsync(ragCtx);
            if (index is null)
                return;
            if (index.Frame is null)
            {
                Console.Error.WriteLine("Error: --qwen tools-space requires an indexed frame with embeddings.");
                return;
            }
            var spaceTools = index.CreateSpaceOpsTools(defaultTopN: Math.Max(1, options.TopK));
            await RunToolsSpace(client, options.Text, spaceTools);
            return;
        }

        if (options.Mode == "plain" || !string.IsNullOrEmpty(options.Text))
        {
            await RunSingleTurn(client, options.Text ?? "The capital of France is");
            return;
        }

        await RunRepl(client);
    }

    /// <summary>
    /// Native function-calling demo: the model generates a <c>&lt;tool_call&gt;</c>, the framework
    /// executes <c>GetWeather</c>, the result is fed back as a <c>&lt;tool_response&gt;</c> user
    /// turn, and the model produces the final answer. The loop is capped at
    /// <see cref="MaxToolLoopIterations"/> so a model that never answers still exits cleanly.
    /// </summary>
    static async Task RunToolsWeather(IChatClient client, string? initialText)
    {
        var weather = QwenSampleTools.CreateWeatherTool();
        var history = new List<ChatMessage>
        {
            new(ChatRole.System, Nivara.Samples.QwenChatTemplate.BuildToolsSystemMessage([weather])),
        };
        using var loop = new FunctionInvokingChatClient(client)
        {
            MaximumIterationsPerRequest = MaxToolLoopIterations,
        };

        Console.WriteLine($"Native Qwen tool calling (GetWeather; loop cap {MaxToolLoopIterations}).\n");

        string? prompt = initialText;
        while (true)
        {
            if (prompt is null)
            {
                Console.Write("You: ");
                var input = Console.ReadLine()?.Trim();
                if (input is null || input is "quit" or "exit")
                    break;
                if (input.Length == 0)
                    continue;
                prompt = input;
            }

            history.Add(new ChatMessage(ChatRole.User, prompt));
            Console.WriteLine($"You: {prompt}");

            var sw = Stopwatch.StartNew();
            var response = await loop.GetResponseAsync(history, new ChatOptions { Tools = [weather] });
            sw.Stop();

            foreach (var message in response.Messages)
            {
                history.Add(message);
                PrintTurn(message);
            }
            Console.WriteLine($"[{response.Messages.Count} turn(s) in {sw.ElapsedMilliseconds} ms]\n");

            var final = response.Messages.LastOrDefault(m => m.Role == ChatRole.Assistant);
            if (final is null || string.IsNullOrWhiteSpace(final.Text))
                Console.WriteLine("(no final text answer produced — tool loop hit the iteration cap)");

            if (initialText is not null)
                break;
            prompt = null;
        }
    }

    static async Task RunToolsNivara(IChatClient client, string? initialText, IReadOnlyList<AIFunction> tools)
    {
        var history = new List<ChatMessage>
        {
            new(ChatRole.System, Nivara.Samples.QwenChatTemplate.BuildToolsSystemMessage(tools)),
        };
        using var loop = new FunctionInvokingChatClient(client)
        {
            MaximumIterationsPerRequest = MaxToolLoopIterations,
        };

        Console.WriteLine($"Native Qwen tool calling (Nivara: {string.Join(", ", tools.Select(t => t.Name))}; loop cap {MaxToolLoopIterations}).\n");

        string? prompt = initialText ?? "Analyze the sentiment of: 'I absolutely love this product, it works great!'";
        while (true)
        {
            if (prompt is null)
            {
                Console.Write("You: ");
                var input = Console.ReadLine()?.Trim();
                if (input is null || input is "quit" or "exit")
                    break;
                if (input.Length == 0)
                    continue;
                prompt = input;
            }

            history.Add(new ChatMessage(ChatRole.User, prompt));
            Console.WriteLine($"You: {prompt}");

            var sw = Stopwatch.StartNew();
            var response = await loop.GetResponseAsync(history, new ChatOptions { Tools = tools.Cast<AITool>().ToList() });
            sw.Stop();

            foreach (var message in response.Messages)
            {
                history.Add(message);
                PrintTurn(message);
            }
            Console.WriteLine($"[{response.Messages.Count} turn(s) in {sw.ElapsedMilliseconds} ms]\n");

            var final = response.Messages.LastOrDefault(m => m.Role == ChatRole.Assistant);
            if (final is null || string.IsNullOrWhiteSpace(final.Text))
                Console.WriteLine("(no final text answer produced - tool loop hit the iteration cap)");

            if (initialText is not null)
                break;
            prompt = null;
        }
    }

    static async Task RunToolsSpace(IChatClient client, string? initialText, IReadOnlyList<AIFunction> tools)
    {
        var history = new List<ChatMessage>
        {
            new(ChatRole.System,
                Nivara.Samples.QwenChatTemplate.BuildToolsSystemMessage(tools) +
                "\nYou inspect a RAG corpus with SpaceOps geometry tools. " +
                "Always call a relevant tool before making a claim. " +
                "Report caveats when relevant: geometric/not a posterior, and p-value is not P(shifted)."),
        };
        using var loop = new FunctionInvokingChatClient(client)
        {
            MaximumIterationsPerRequest = MaxToolLoopIterations,
            AllowConcurrentInvocation = false,
            IncludeDetailedErrors = true,
        };

        var knownNames = tools.Select(t => t.Name).ToArray();
        Console.WriteLine($"Registered tools: {string.Join(", ", knownNames)}");
        Console.WriteLine("Caveats: geometric signals only; not posteriors; p-value is not P(shifted).");
        Console.WriteLine("Commands: /exit, /clear. Or just type a question.\n");

        string? prompt = initialText;
        while (true)
        {
            if (prompt is null)
            {
                Console.Write("You: ");
                prompt = Console.ReadLine();
                if (prompt is null)
                    break;
                prompt = prompt.Trim();
                if (string.Equals(prompt, "/exit", StringComparison.OrdinalIgnoreCase))
                    break;
                if (string.Equals(prompt, "/clear", StringComparison.OrdinalIgnoreCase))
                {
                    history.Clear();
                    history.Add(new ChatMessage(ChatRole.System,
                        Nivara.Samples.QwenChatTemplate.BuildToolsSystemMessage(tools) +
                        "\nYou inspect a RAG corpus with SpaceOps geometry tools. " +
                        "Always call a relevant tool before making a claim. " +
                        "Report caveats when relevant: geometric/not a posterior, and p-value is not P(shifted)."));
                    Console.WriteLine("(history cleared)\n");
                    prompt = null;
                    continue;
                }
                if (prompt.Length == 0)
                {
                    prompt = null;
                    continue;
                }
            }

            history.Add(new ChatMessage(ChatRole.User, prompt));
            Console.WriteLine($"You: {prompt}");

            var sw = Stopwatch.StartNew();
            var response = await loop.GetResponseAsync(history, new ChatOptions { Tools = [.. tools] });
            sw.Stop();

            foreach (var message in response.Messages)
            {
                history.Add(message);
                PrintTurn(message);
            }
            Console.WriteLine($"[{response.Messages.Count} turn(s) in {sw.ElapsedMilliseconds} ms]\n");

            var final = response.Messages.LastOrDefault(m => m.Role == ChatRole.Assistant);
            if (final is null || string.IsNullOrWhiteSpace(final.Text))
                Console.WriteLine("(no final text answer produced - tool loop hit the iteration cap)");

            if (initialText is not null)
                break;
            prompt = null;
        }
    }

    static ModeContext BuildRagContext(QwenOptions options)
    {
        var modelsDir = options.EmbedderModelDir
            ?? Path.Combine(ModeHelpers.GetRepoRoot(), "samples", "data", "minilm");
        return new ModeContext(
            modelsDir,
            "http://localhost:11434/",
            "llama3.2",
            false,
            options.Text,
            0.8f,
            options.DocsDir,
            options.TopK,
            UseSilk: options.UseSilk,
            AclGroup: options.AclGroup,
            Store: options.Store,
            Index: options.Index,
            Rebuild: options.Rebuild,
            NoCache: options.NoCache,
            BatchSize: options.BatchSize,
            ChunkSize: options.ChunkSize);
    }

    static void PrintTurn(ChatMessage message)
    {
        var calls = message.Contents?.OfType<FunctionCallContent>().ToArray() ?? [];
        if (message.Role == ChatRole.Tool)
        {
            var result = message.Contents?.OfType<FunctionResultContent>().LastOrDefault()?.Result?.ToString() ?? "";
            Console.WriteLine($"[tool] {result}");
        }
        else if (calls.Length > 0)
        {
            foreach (var call in calls)
            {
                var argsText = call.Arguments is null
                    ? "{}"
                    : string.Join(", ", call.Arguments.Select(kv => $"{kv.Key}: {kv.Value}"));
                Console.WriteLine($"[assistant → {call.Name}({argsText})]");
            }
        }
        else if (message.Role == ChatRole.Assistant && !string.IsNullOrWhiteSpace(message.Text))
        {
            Console.WriteLine($"Qwen: {message.Text}");
        }
    }

    static async Task RunSingleTurn(IChatClient client, string text)
    {
        Console.WriteLine($"\nYou: {text}");
        Console.Write("Qwen: ");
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
            Console.Write("Qwen: ");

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


    static async Task RunEcommerceExtract(IChatClient client, string query, string? schemaOverride)
    {
        var schema = string.IsNullOrWhiteSpace(schemaOverride)
            ? DefaultEcommerceSchema
            : schemaOverride;
        const string system = "You extract structured filters from e-commerce search queries.\nReturn only one valid JSON object, with no markdown or explanation.\nYour output must validate against the supplied JSON Schema: include every required key, preserve nesting, do not add keys, and keep arrays as arrays.\nFill values only when stated or clearly implied by the query. Use JSON null for a required scalar field whose value is not available in the query.\nPreserve the exact spelling and capitalization of every JSON key.";
        var user = $"E-commerce query:\n{query}\n\nJSON Schema:\n{schema}";
        var messages = new List<ChatMessage>
        {
            new(ChatRole.System, system),
            new(ChatRole.User, user)
        };

        Console.WriteLine($"Query: {query}");
        Console.Write("Extraction: ");
        var sw = Stopwatch.StartNew();
        int tokens = 0;
        await foreach (var update in client.GetStreamingResponseAsync(messages))
        {
            if (update.Text is not null)
            {
                Console.Write(update.Text);
                tokens++;
            }
        }
        sw.Stop();
        Console.WriteLine();
        Console.WriteLine($"[{tokens} tokens in {sw.ElapsedMilliseconds} ms - {TokensPerSecond(tokens, sw.Elapsed)}]");
    }

    const string DefaultEcommerceSchema = "{\"type\":\"object\",\"properties\":{\"product_type\":{\"type\":[\"string\",\"null\"]},\"brand\":{\"type\":[\"string\",\"null\"]},\"color\":{\"type\":[\"string\",\"null\"]},\"price_max\":{\"type\":[\"number\",\"null\"]}},\"required\":[\"product_type\",\"brand\",\"color\",\"price_max\"],\"additionalProperties\":false}";

    static string TokensPerSecond(int tokens, TimeSpan elapsed)
    {
        if (tokens <= 0 || elapsed.TotalSeconds <= 0) return "0 tok/s";
        return $"{tokens / elapsed.TotalSeconds:F1} tok/s";
    }

    static string GetRepoRoot()
        => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));

    static void ValidateWorklogOptions(QwenOptions options)
    {
        if (options.Mode == "worklog")
        {
            if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.Error.WriteLine("Error: --merge-adapter is not supported with --qwen worklog (the showcase keeps the base weights and compares base vs adapted).");
                Environment.Exit(1);
            }

            if (options.Temperature.HasValue || options.HasTopP || options.Seed.HasValue)
            {
                Console.Error.WriteLine("Error: --qwen worklog is greedy/deterministic (temperature 0); --temperature, --top-p and --seed are not valid.");
                Environment.Exit(1);
            }

            if (options.MaxCases < 1)
            {
                Console.Error.WriteLine("Error: --max-cases must be >= 1.");
                Environment.Exit(1);
            }

            return;
        }

        if (options.WorklogData is not null || options.MaxCasesExplicit)
        {
            Console.Error.WriteLine("Error: --worklog-data and --max-cases are only valid for --qwen worklog.");
            Environment.Exit(1);
        }
    }

    static void ResolveWorklogInputs(QwenOptions options)
    {
        if (options.Mode != "worklog")
            return;

        options.AdapterPath ??= Path.Combine(GetRepoRoot(), "samples", "data", "worklog", "lora-adapter.nva");
        options.WorklogData ??= Path.Combine(GetRepoRoot(), "samples", "data", "worklog", "test.jsonl");

        if (!File.Exists(options.AdapterPath))
        {
            Console.Error.WriteLine($"Error: LoRA adapter not found: {options.AdapterPath}");
            Console.Error.WriteLine("  Use --adapter <path> to point at a canonical .nva adapter.");
            Environment.Exit(1);
        }

        if (!File.Exists(options.WorklogData))
        {
            Console.Error.WriteLine($"Error: worklog dataset not found: {options.WorklogData}");
            Console.Error.WriteLine("  Use --worklog-data <path> to point at a worklog JSONL split.");
            Environment.Exit(1);
        }
    }

    static async Task ExecuteSilk(
        LlamaConfig config,
        Gpt2BpeTokenizer tokenizer,
        string modelDir,
        QwenOptions options,
        string precision,
        SilkFlashDecodeMode flashDecodeMode)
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

        var quantization = ResolveQuantization(options.Quantization, options.UseSilk);
        SilkQwenSession session;
        if (precision == "f32")
        {
            Dictionary<string, (float[] Data, int[] Shape)> sessionTensors;
            if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.WriteLine($"Materializing merged adapter from {options.MergeAdapterPath} (CPU merge) for Silk...");
                var bf16Tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
                var mergedBf16 = MaterializeMergedQwenBf16(config, bf16Tensors, options.MergeAdapterPath);
                sessionTensors = ToFloatTensorDict(mergedBf16);
                Console.WriteLine("  Merged weights ready; loading into Silk session.");
            }
            else
            {
                sessionTensors = ToFloatTensorDict(SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors")));
            }

            session = new SilkQwenSession(silkConfig, sessionTensors,
                enableQueueProfiling: false, quantization, flashDecodeMode, options.FlashDecodeKvChunkSize);
        }
        else
        {
            // native/bf16: keep BF16 weights on device (F32 compute) — canonical contract.
            Dictionary<string, (BFloat16[] Data, int[] Shape)> sessionTensors;
            if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath))
            {
                Console.WriteLine($"Materializing merged adapter from {options.MergeAdapterPath} (CPU merge) for Silk...");
                var bf16Tensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
                sessionTensors = MaterializeMergedQwenBf16(config, bf16Tensors, options.MergeAdapterPath);
                Console.WriteLine("  Merged weights ready; loading into Silk session.");
            }
            else
            {
                sessionTensors = SafeTensorsLoader.Read<BFloat16>(Path.Combine(modelDir, "model.safetensors"));
            }

            session = new SilkQwenSession(silkConfig, sessionTensors,
                enableQueueProfiling: false, quantization, flashDecodeMode, options.FlashDecodeKvChunkSize);
        }

        if (quantization != SilkWeightQuantization.None)
            Console.WriteLine($"  Quantization: {options.Quantization.Trim().ToLowerInvariant()}");
        if (flashDecodeMode != SilkFlashDecodeMode.Off)
            Console.WriteLine($"  FlashDecode: {flashDecodeMode} (kv-chunk={options.FlashDecodeKvChunkSize})");

        if (options.Mode == "worklog")
        {
            try
            {
                await WorklogShowcase.RunSilk(session, tokenizer, config, options);
            }
            finally
            {
                session.Dispose();
            }
            return;
        }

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

        if (options.Mode == "ecommerce-extract")
        {
            using var client = new SilkQwenChatClient(
                session,
                tokenizer,
                config,
                maxNewTokens: options.MaxNewTokens,
                temperature: options.Temperature,
                topP: options.HasTopP ? options.TopP : null,
                seed: options.Seed,
                useKvCache: options.UseKvCache,
                knownToolNames: null);

            await RunEcommerceExtract(client, options.Text ?? string.Empty, options.Schema);
            return;
        }

        if (options.Mode == "tools-weather")
        {
            using var client = new SilkQwenChatClient(
                session,
                tokenizer,
                config,
                maxNewTokens: options.MaxNewTokens,
                temperature: options.Temperature,
                topP: options.HasTopP ? options.TopP : null,
                seed: options.Seed,
                useKvCache: options.UseKvCache,
                knownToolNames: new[] { QwenSampleTools.WeatherToolName });

            await RunToolsWeather(client, options.Text);
            return;
        }

        if (options.Mode == "tools-nivara")
        {
            var nivaraModelsDir = Path.Combine(GetRepoRoot(), "samples", "data", "nivarachat");
            if (!File.Exists(Path.Combine(nivaraModelsDir, "sentiment_model.json")))
            {
                Console.Error.WriteLine($"Nivara models not found in '{nivaraModelsDir}'. Run --train first.");
                Environment.Exit(1);
            }
            var (sentimentModel, sentimentTok) = ModeHelpers.LoadSentimentModel(nivaraModelsDir);
            var (entityModel, entityTok) = ModeHelpers.LoadEntityModel(nivaraModelsDir);
            var (validatorModel, validatorTok) = ModeHelpers.LoadValidatorModel(nivaraModelsDir);
            var sentimentSilk = options.UseSilk ? SilkTextClassifier.Create(sentimentModel, 20, 3) : null;
            var validatorSilk = options.UseSilk ? SilkTextClassifier.Create(validatorModel, 40, 2) : null;
            var entitySilk = options.UseSilk ? SilkTokenClassifier.Create(entityModel, 20, 5) : null;
            BackendMatrixPrinter.Print(new BackendMatrix(
                new ComponentBackend("embeddings", "not used", "n/a"),
                new ComponentBackend("llm", "Silk (OpenCL)", "BF16 storage / F32"),
                [
                    new ComponentBackend("sentiment", sentimentSilk is not null ? "Silk (OpenCL)" : "CPU", "F32"),
                    new ComponentBackend("validator", validatorSilk is not null ? "Silk (OpenCL)" : "CPU", "F32"),
                    new ComponentBackend("entity", entitySilk is not null ? "Silk (OpenCL)" : "CPU", "F32"),
                ],
                new ComponentBackend("laya-encoder", "not used", "n/a"),
                new ComponentBackend("laya-head-training", "not used", "n/a")));
            NivaraToolFunctions.Initialize(sentimentModel, sentimentTok, entityModel, entityTok, validatorModel, validatorTok, sentimentSilk, validatorSilk, entitySilk);

            var tools = NivaraAIFunctions.CreateRegistered(
                sentimentModel, sentimentTok,
                entityModel, entityTok,
                validatorModel, validatorTok,
                options.NivaraTools ?? "all").ToList();

            using (var client = new SilkQwenChatClient(
                session,
                tokenizer,
                config,
                maxNewTokens: options.MaxNewTokens,
                temperature: options.Temperature,
                topP: options.HasTopP ? options.TopP : null,
                seed: options.Seed,
                useKvCache: options.UseKvCache,
                knownToolNames: tools.Select(t => t.Name).ToArray()))
            {
                await RunToolsNivara(client, options.Text, tools);
            }

            sentimentModel.Dispose();
            entityModel.Dispose();
            validatorModel.Dispose();
            return;
        }

        if (options.Mode == "tools-space")
        {
            var ragCtx = BuildRagContext(options);
            using var index = await RagIndex.BuildAsync(ragCtx);
            if (index is null)
                return;
            if (index.Frame is null)
            {
                Console.Error.WriteLine("Error: --qwen tools-space requires an indexed frame with embeddings.");
                return;
            }
            var spaceTools = index.CreateSpaceOpsTools(defaultTopN: Math.Max(1, options.TopK));
            using (var client = new SilkQwenChatClient(
                session,
                tokenizer,
                config,
                maxNewTokens: options.MaxNewTokens,
                temperature: options.Temperature,
                topP: options.HasTopP ? options.TopP : null,
                seed: options.Seed,
                useKvCache: options.UseKvCache,
                knownToolNames: spaceTools.Select(t => t.Name).ToArray()))
            {
                await RunToolsSpace(client, options.Text, spaceTools);
            }
            return;
        }

        using (var client = new SilkQwenChatClient(
            session,
            tokenizer,
            config,
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.HasTopP ? options.TopP : null,
            seed: options.Seed,
            useKvCache: options.UseKvCache,
            knownToolNames: null))
        {
            if (options.Mode == "plain" || !string.IsNullOrEmpty(options.Text))
            {
                await RunSingleTurn(client, options.Text ?? "The capital of France is");
                return;
            }

            await RunRepl(client);
        }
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

    static QwenOptions ParseArgs(string[] args)
    {
        var options = new QwenOptions();
        for (int i = 1; i < args.Length; i++)
        {
            if (args[i] == "--model-dir") options.ModelDir = NextValue(args, ref i, "--model-dir");
            else if (args[i] == "--max-new-tokens") options.MaxNewTokens = ParseInt(NextValue(args, ref i, "--max-new-tokens"), "--max-new-tokens");
            else if (args[i] == "--temperature") options.Temperature = ParseFloat(NextValue(args, ref i, "--temperature"), "--temperature");
            else if (args[i] == "--top-p") { options.TopP = ParseFloat(NextValue(args, ref i, "--top-p"), "--top-p"); options.HasTopP = true; }
            else if (args[i] == "--seed") options.Seed = ParseInt(NextValue(args, ref i, "--seed"), "--seed");
            else if (args[i] == "--kv-cache") options.UseKvCache = true;
            else if (args[i] == "--no-kv-cache") options.UseKvCache = false;
            else if (args[i] == "--text") options.Text = NextValue(args, ref i, "--text");
            else if (args[i] == "--schema") options.Schema = NextValue(args, ref i, "--schema");
            else if (args[i] == "--nivara-tools") options.NivaraTools = NextValue(args, ref i, "--nivara-tools");
            else if (args[i] == "--worklog-data") options.WorklogData = NextValue(args, ref i, "--worklog-data");
            else if (args[i] == "--max-cases")
            {
                options.MaxCases = ParseInt(NextValue(args, ref i, "--max-cases"), "--max-cases");
                options.MaxCasesExplicit = true;
            }
            else if (args[i] == "--silk") options.UseSilk = true;
            else if (args[i] == "--quantization") options.Quantization = NextValue(args, ref i, "--quantization");
            else if (args[i] == "--flash-decode")
            {
                options.FlashDecode = NextValue(args, ref i, "--flash-decode");
                options.FlashDecodeSet = true;
            }
            else if (args[i] == "--flash-decode-kv-chunk")
            {
                options.FlashDecodeKvChunkSize = ParsePositiveInt(NextValue(args, ref i, "--flash-decode-kv-chunk"), "--flash-decode-kv-chunk");
                options.FlashDecodeKvChunkSizeSet = true;
            }
            else if (args[i] == "--precision")
            {
                options.Precision = NormalizePrecision(NextValue(args, ref i, "--precision"));
                options.PrecisionSet = true;
            }
            else if (args[i] == "--adapter") options.AdapterPath = NextValue(args, ref i, "--adapter");
            else if (args[i] == "--merge-adapter") options.MergeAdapterPath = NextValue(args, ref i, "--merge-adapter");
            else if (args[i] == "--docs-dir") options.DocsDir = NextValue(args, ref i, "--docs-dir");
            else if (args[i] == "--embedder") options.Embedder = NextValue(args, ref i, "--embedder");
            else if (args[i] == "--embedder-model-dir") options.EmbedderModelDir = NextValue(args, ref i, "--embedder-model-dir");
            else if (args[i] == "--top-k") options.TopK = ParseInt(NextValue(args, ref i, "--top-k"), "--top-k");
            else if (args[i] == "--acl-group") options.AclGroup = NextValue(args, ref i, "--acl-group");
            else if (args[i] == "--store") options.Store = NextValue(args, ref i, "--store");
            else if (args[i] == "--index") options.Index = NextValue(args, ref i, "--index");
            else if (args[i] == "--rebuild") options.Rebuild = true;
            else if (args[i] == "--no-cache") options.NoCache = true;
            else if (args[i] == "--batch-size") options.BatchSize = ParseInt(NextValue(args, ref i, "--batch-size"), "--batch-size");
            else if (args[i] == "--chunk-size") options.ChunkSize = ParseInt(NextValue(args, ref i, "--chunk-size"), "--chunk-size");
            else if (args[i] is "-h" or "--help") options.ShowHelp = true;
            else if (args[i].StartsWith("-", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"Error: unknown option '{args[i]}' for --qwen.");
                Environment.Exit(1);
            }
            else
            {
                Console.Error.WriteLine($"Error: unexpected argument '{args[i]}' for --qwen.");
                Environment.Exit(1);
            }
        }
        options.Mode = args.Length > 0 ? args[0] : "";
        if (options.Mode == "ecommerce-extract" && options.MaxNewTokens == 128)
            options.MaxNewTokens = 256;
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

    static int ParsePositiveInt(string value, string name)
    {
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed) || parsed <= 0)
        {
            Console.Error.WriteLine($"Error: invalid value '{value}' for {name}. Expected a positive integer.");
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

    static string NormalizePrecision(string value)
    {
        var normalized = value.Trim().ToLowerInvariant() switch
        {
            "f32" or "float" => "f32",
            "bf16" or "bfloat16" => "bf16",
            "fp16" or "f16" or "half" => "fp16",
            "native" => "native",
            _ => value.Trim().ToLowerInvariant()
        };

        if (normalized is not ("f32" or "bf16" or "fp16" or "native"))
        {
            Console.Error.WriteLine($"Error: invalid value '{value}' for --precision. Expected: f32, bf16, fp16, native.");
            Environment.Exit(1);
        }

        return normalized;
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

    static SilkFlashDecodeMode ResolveFlashDecode(QwenOptions options)
    {
        if (options.FlashDecodeSet || options.FlashDecodeKvChunkSizeSet)
        {
            if (!options.UseSilk)
            {
                Console.Error.WriteLine("Error: --flash-decode/--flash-decode-kv-chunk require --silk (Silk decode attention path only).");
                Environment.Exit(1);
            }

            if (options.FlashDecodeKvChunkSizeSet && !options.FlashDecodeSet)
            {
                Console.Error.WriteLine("Error: --flash-decode-kv-chunk requires --flash-decode on|off to be set explicitly; refusing silent default.");
                Environment.Exit(1);
            }
        }

        var normalized = options.FlashDecode.Trim().ToLowerInvariant();
        var mode = normalized switch
        {
            "off" => SilkFlashDecodeMode.Off,
            "on" => SilkFlashDecodeMode.On,
            _ => SilkFlashDecodeMode.Off
        };

        if (normalized is not ("off" or "on"))
        {
            Console.Error.WriteLine($"Error: invalid value '{options.FlashDecode}' for --flash-decode. Expected: on, off.");
            Environment.Exit(1);
        }

        if (mode == SilkFlashDecodeMode.Off && options.FlashDecodeKvChunkSizeSet)
        {
            Console.Error.WriteLine("Error: --flash-decode-kv-chunk was set but --flash-decode is off; refusing silent ignore. Set --flash-decode on or drop --flash-decode-kv-chunk.");
            Environment.Exit(1);
        }

        return mode;
    }

    static string ResolvePrecision(QwenOptions options)
    {
        var precision = options.Precision;

        if (precision == "fp16")
        {
            Console.Error.WriteLine("Error: Qwen2.5 precision error: fp16 is not supported for the qwen mode - Half's range/precision (5-bit exponent) is insufficient for the Qwen2.5-0.5B activations/RoPE/logits, and no fp16 parity path exists. Use --precision f32 (default; BF16-on-disk widened to F32 at load) or --precision bf16 (native BFloat16; benchmark/--synthetic-weights only).");
            Environment.Exit(1);
        }

        if (precision == "bf16" && !options.UseSilk)
        {
            Console.Error.WriteLine("Error: Qwen2.5 precision error: bf16 supports only the 'benchmark' and 'distill' modes; tools/default run F32 or native.");
            Environment.Exit(1);
        }

        // bf16/native/f32 are accepted on Silk; f32/native accepted on CPU.
        return precision;
    }

    static void ApplyCpuAdapter<TWeight>(LlamaForCausalLM<float, TWeight> model, string adapterPath)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
        ApplyCpuAdapterFromArtifact(model, artifact);
    }

    internal static void ApplyCpuAdapterFromArtifact<TWeight>(LlamaForCausalLM<float, TWeight> model, LoraAdapterArtifact artifact)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var adapters = model.AttachLora(artifact);
        Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
    }

    static Dictionary<string, (float[] Data, int[] Shape)> ToFloatTensorDict(Dictionary<string, (BFloat16[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
        {
            var data = new float[value.Data.Length];
            for (int i = 0; i < data.Length; i++)
                data[i] = (float)value.Data[i];
            dst[key] = (data, value.Shape);
        }
        return dst;
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> ToBf16TensorDict(Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
        {
            var data = new BFloat16[value.Data.Length];
            for (int i = 0; i < data.Length; i++)
                data[i] = (BFloat16)value.Data[i];
            dst[key] = (data, value.Shape);
        }
        return dst;
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> MaterializeMergedQwenBf16(
        LlamaConfig config,
        Dictionary<string, (BFloat16[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = LoraAdapterIO.LoadAuto(adapterPath);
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
            NivaraChat --qwen — native function calling with Qwen2.5-0.5B-Instruct (issue #382)

            Usage:
              dotnet run --project samples/NivaraChat -- --qwen ecommerce-extract --silk --adapter <peft-dir|.nva|.gguf> --text "men's Nike running shoes in red under $100"
              dotnet run --project samples/NivaraChat -- --qwen ecommerce-extract --silk --merge-adapter <peft-dir|.nva|.gguf> --text "men's Nike running shoes in red under $100"
              dotnet run --project samples/NivaraChat -- --qwen tools-weather [--text "prompt"]
              dotnet run --project samples/NivaraChat -- --qwen tools-nivara [--text "prompt"] [--nivara-tools sentiment,entities,validate]
              dotnet run --project samples/NivaraChat -- --qwen tools-space  [--text "prompt"] [--docs-dir docs] [--embedder minilm] [--top-k 5] [--silk]
              dotnet run --project samples/NivaraChat -- --qwen chat         [--text "prompt"]
              dotnet run --project samples/NivaraChat -- --qwen plain        [--text "prompt"]
              dotnet run --project samples/NivaraChat -- --qwen worklog      [--max-cases 4] [--text "prompt"] [--silk]

            Sub-modes:
              ecommerce-extract  Silk-only PEFT showcase: load a HF PEFT LoRA adapter and
                             extract structured ecommerce filters as JSON (greedy, --silk required).
              tools-weather  Native <tool_call> → GetWeather → <tool_response> → final answer,
                             loop capped at 3 iterations
              tools-nivara   Native <tool_call> → Nivara tools (analyzeSentiment, extractEntities,
                             validateResponse) → <tool_response> → final answer, loop capped at 3
              chat           Interactive REPL (or single prompt with --text)
              plain          Single-shot plain-text reply, no REPL
              worklog        Committed worklog LoRA adapter (.nva): base vs adapted on the worklog
                             prompts, with the adapted LogTime call executed as an AIFunction

            Options:
              --model-dir <path>     Model directory (default samples/data/qwen2.5-0.5b-instruct)
              --max-new-tokens <n>   Max tokens to generate per turn (default 128)
              --temperature <t>      Sampling temperature; >0 enables sampling (default 0 = greedy)
              --top-p <p>            Nucleus (top-p) cutoff for sampling, 0-1 (default 1 = off)
              --seed <n>             RNG seed for reproducible sampling (default 0)
              --kv-cache             Use the KV cache for faster generation (default)
              --no-kv-cache          Re-run the full forward per token (no cache)
              --text <string>        Single-shot prompt (skips REPL; worklog: custom input)
              --worklog-data <path>  Worklog JSONL split for the worklog showcase
                                     (default samples/data/worklog/test.jsonl)
              --max-cases <n>        Worklog showcase cases to run (default 6, must be >= 1)
              --silk                 Use Silk/OpenCL backend for generation (plain/chat/tools/worklog)
              --precision <p>        Precision: f32, bf16, fp16, native (default: native = BF16 storage / F32 compute). fp16 is unsupported for Qwen; bf16 is rejected on CPU for chat/plain/tools/worklog (use native/f32 on CPU; bf16 is supported on --silk).
              --quantization <mode>  Silk weight quantization: none (default), int8, int4 (experimental). Requires --silk.
              --flash-decode <mode>  Silk decode attention: on or off (default: off). Requires --silk.
              --flash-decode-kv-chunk <n>  KV chunk size for flash-decode on (positive integer, default 256). Requires --silk and --flash-decode on|off set explicitly.
              --adapter <path>       LoRA adapter: canonical .nva, GGUF (.gguf), or Hugging Face PEFT
                                     adapter directory (adapter_config.json + adapter_model.safetensors).
                                     Worklog defaults to the committed samples/data/worklog/lora-adapter.nva
              --merge-adapter <path> Load adapter then merge into base weights (deployment path). With --silk, this uses CPU materialization (load+apply+merge on CPU, then run on Silk); no runtime adapter buffers are loaded into Silk. Not valid with worklog.
              --schema <json>        JSON Schema for ecommerce-extract (default: card example schema)
              -h, --help             Show this help
            """);
    }

    internal sealed class QwenOptions
    {
        public string Mode { get; set; } = "";
        public string? ModelDir { get; set; }
        public int MaxNewTokens { get; set; } = 128;
        public float? Temperature { get; set; }
        public float TopP { get; set; } = 1f;
        public bool HasTopP { get; set; }
        public int? Seed { get; set; }
        public bool UseKvCache { get; set; } = true;
        public bool UseSilk { get; set; }
        public string Quantization { get; set; } = "none";
        public string? Text { get; set; }
        public string? Schema { get; set; }
        public string? NivaraTools { get; set; }
        public string? WorklogData { get; set; }
        public int MaxCases { get; set; } = 6;
        public bool MaxCasesExplicit { get; set; }
        public string? AdapterPath { get; set; }
        public string? MergeAdapterPath { get; set; }
        public bool ShowHelp { get; set; }
        public string? DocsDir { get; set; }
        public string? Embedder { get; set; }
        public string? EmbedderModelDir { get; set; }
        public int TopK { get; set; } = 5;
        public string? AclGroup { get; set; }
        public string Store { get; set; } = "frame";
        public string? Index { get; set; }
        public bool Rebuild { get; set; }
        public bool NoCache { get; set; }
        public int BatchSize { get; set; } = 32;
        public int ChunkSize { get; set; } = 500;
        public string Precision { get; set; } = "native";
        public bool PrecisionSet { get; set; }
        public string FlashDecode { get; set; } = "off";
        public bool FlashDecodeSet { get; set; }
        public int FlashDecodeKvChunkSize { get; set; } = 256;
        public bool FlashDecodeKvChunkSizeSet { get; set; }
    }
}
