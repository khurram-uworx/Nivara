using Microsoft.Extensions.AI;
using Nivara.AI;
using System.Diagnostics;

namespace NivaraChat.Modes;

internal static class ChatMode
{
    public static async Task Run(string[] args)
    {
        var options = ParseArgs(args);
        if (options.ShowHelp)
        {
            PrintHelp();
            return;
        }

        ValidateOptions(options);

        Console.WriteLine($"Loading local model ({options.ModelPath})...");
        var sw = Stopwatch.StartNew();
        using var bundle = LoadBundle(options);
        sw.Stop();
        Console.WriteLine($"  Source:    {bundle.Spec.SourceKind} ({bundle.Spec.Architecture})");
        Console.WriteLine($"  Template:  {bundle.TemplateKind}");
        Console.WriteLine($"  Device:    {bundle.DeviceDescription}");
        Console.WriteLine($"  Context:   {bundle.MaxPositionEmbeddings} tokens");
        Console.WriteLine($"  Vocab:     {bundle.VocabSize}");
        Console.WriteLine($"  Loaded in  {sw.ElapsedMilliseconds} ms.");
        Console.WriteLine();

        IChatClient client = bundle.AsChatClient(
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.TopP,
            seed: options.Seed,
            useKvCache: options.UseKvCache);

        if (!string.IsNullOrEmpty(options.Text))
        {
            await RunSingleTurn(client, options.Text);
            return;
        }

        await RunRepl(client);
    }

    static LocalSilkChatBundle LoadBundle(ChatCliOptions options)
    {
        try
        {
            return LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
            {
                ModelPath = options.ModelPath!,
                TokenizerPath = options.TokenizerPath,
                Template = options.Template,
                RequireSilk = true
            });
        }
        catch (Exception ex) when (ex is ArgumentException or FileNotFoundException or DirectoryNotFoundException
            or NotSupportedException or InvalidOperationException)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            Environment.Exit(1);
            return null!;
        }
    }

    static async Task RunSingleTurn(IChatClient client, string text)
    {
        Console.WriteLine($"You: {text}");
        Console.Write("Assistant: ");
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
        Console.WriteLine();
        Console.WriteLine();
        Console.WriteLine($"[streamed {tokens} tokens in {sw.ElapsedMilliseconds} ms - {TokensPerSecond(tokens, sw.Elapsed)}]");
    }

    static async Task RunRepl(IChatClient client)
    {
        Console.WriteLine("Interactive chat (type 'quit' or 'exit' to leave).");
        Console.WriteLine();
        var history = new List<ChatMessage>();
        while (true)
        {
            Console.Write("You: ");
            var input = Console.ReadLine();
            if (input is null)
                break;

            var trimmed = input.Trim();
            if (trimmed.Equals("quit", StringComparison.OrdinalIgnoreCase)
                || trimmed.Equals("exit", StringComparison.OrdinalIgnoreCase))
                break;

            if (string.IsNullOrEmpty(trimmed))
            {
                Console.WriteLine("(empty prompt, try a question)");
                Console.WriteLine();
                continue;
            }

            history.Add(new ChatMessage(ChatRole.User, input));
            Console.Write("Assistant: ");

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
            Console.WriteLine();
            Console.WriteLine($"[{tokens} tokens in {sw.ElapsedMilliseconds} ms - {TokensPerSecond(tokens, sw.Elapsed)}]");
            Console.WriteLine();
            history.AddMessages(updates);
        }
    }

    static string TokensPerSecond(int tokens, TimeSpan elapsed)
    {
        if (tokens <= 0 || elapsed.TotalSeconds <= 0) return "0 tok/s";
        return $"{tokens / elapsed.TotalSeconds:F1} tok/s";
    }

    static void ValidateOptions(ChatCliOptions options)
    {
        if (!options.UseSilk)
            Fail("--chat is Silk-only. Add --silk (CPU chat is not supported).");

        if (string.IsNullOrWhiteSpace(options.ModelPath))
            Fail("missing required --model <path> for --chat. Provide a .gguf file or an HF model directory.");

        if (options.MaxNewTokens <= 0)
            Fail($"invalid value '{options.MaxNewTokens}' for --max-new-tokens. Expected a positive integer.");

        if (options.Temperature < 0)
            Fail($"invalid value '{options.Temperature.ToString(System.Globalization.CultureInfo.InvariantCulture)}' for --temperature. Expected >= 0.");

        if (options.TopP < 0 || options.TopP > 1)
            Fail($"invalid value '{options.TopP.ToString(System.Globalization.CultureInfo.InvariantCulture)}' for --top-p. Expected a number between 0 and 1.");

        var template = options.Template.Trim().ToLowerInvariant();
        if (template is not ("auto" or "qwen" or "llama"))
            Fail($"invalid value '{options.Template}' for --template. Expected: auto, qwen, llama.");
    }

    static ChatCliOptions ParseArgs(string[] args)
    {
        var options = new ChatCliOptions();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--model": options.ModelPath = NextValue(args, ref i, "--model"); break;
                case "--tokenizer": options.TokenizerPath = NextValue(args, ref i, "--tokenizer"); break;
                case "--template": options.Template = NextValue(args, ref i, "--template"); break;
                case "--text": options.Text = NextValue(args, ref i, "--text"); break;
                case "--max-new-tokens": options.MaxNewTokens = ParseInt(NextValue(args, ref i, "--max-new-tokens"), "--max-new-tokens"); break;
                case "--temperature": options.Temperature = ParseFloat(NextValue(args, ref i, "--temperature"), "--temperature"); break;
                case "--top-p": options.TopP = ParseFloat(NextValue(args, ref i, "--top-p"), "--top-p"); break;
                case "--seed": options.Seed = ParseInt(NextValue(args, ref i, "--seed"), "--seed"); break;
                case "--kv-cache": options.UseKvCache = true; break;
                case "--no-kv-cache": options.UseKvCache = false; break;
                case "--silk": options.UseSilk = true; break;
                case "--help":
                case "-h":
                    options.ShowHelp = true;
                    break;
                default:
                    if (args[i].StartsWith("-", StringComparison.Ordinal))
                        Fail($"unknown option '{args[i]}' for --chat.");
                    else
                        Fail($"unexpected argument '{args[i]}' for --chat.");
                    break;
            }
        }

        return options;
    }

    static string NextValue(string[] args, ref int i, string name)
    {
        if (i + 1 >= args.Length || args[i + 1].StartsWith("-", StringComparison.Ordinal))
            Fail($"missing value for {name}.");
        return args[++i];
    }

    static int ParseInt(string value, string name)
    {
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
            Fail($"invalid value '{value}' for {name}. Expected an integer.");
        return parsed;
    }

    static float ParseFloat(string value, string name)
    {
        if (!float.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
            Fail($"invalid value '{value}' for {name}. Expected a number.");
        return parsed;
    }

    static void Fail(string message)
    {
        Console.Error.WriteLine($"Error: {message}");
        Environment.Exit(1);
    }

    static void PrintHelp()
    {
        Console.WriteLine("""
            NivaraChat --chat - local GGUF/HF chat (Silk-only)

            Usage:
              dotnet run --project samples/NivaraChat -- --chat --model <path> --silk [options]

            Options:
              --model <path>         Model path: .gguf file or HF model directory (required)
              --tokenizer <dir>      HF tokenizer/config dir (optional for GGUF when embedded tokenizer metadata is supported; explicit override when provided)
              --template <name>      Chat template: auto|qwen|llama (default: auto)
              --text "<prompt>"      Single-shot prompt (omit for interactive REPL)
              --max-new-tokens <n>   Max tokens to generate (default: 256)
              --temperature <f>      Sampling temperature, 0 = greedy (default: 0)
              --top-p <f>            Nucleus sampling cutoff, 0-1 (default: 1)
              --seed <n>             RNG seed for sampling (default: 0)
              --kv-cache             Enable KV cache (default)
              --no-kv-cache          Disable KV cache
              --silk                 Use Silk/OpenCL backend (REQUIRED)
              --help, -h             Show this help

            Notes:
              - Silk-only: missing --silk fails loudly.
              - GGUF without --tokenizer works when embedded tokenizer metadata is supported (e.g. gpt2 BPE with tokens+merges+token_type+known pre). Missing/unsupported embedded tokenizer metadata fails loudly.
              - --tokenizer <hf-dir> remains supported for GGUF models as an explicit tokenizer override.
              - Unsupported model features / templates / tokenizer files fail loudly.
            """);
    }

    sealed class ChatCliOptions
    {
        public string? ModelPath { get; set; }
        public string? TokenizerPath { get; set; }
        public string Template { get; set; } = "auto";
        public string? Text { get; set; }
        public int MaxNewTokens { get; set; } = 256;
        public float Temperature { get; set; }
        public float TopP { get; set; } = 1f;
        public int Seed { get; set; }
        public bool UseKvCache { get; set; } = true;
        public bool UseSilk { get; set; }
        public bool ShowHelp { get; set; }
    }
}

