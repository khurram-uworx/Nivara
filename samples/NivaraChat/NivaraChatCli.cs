using Nivara.Samples;

namespace NivaraChat;

internal static class NivaraChatCli
{
    internal sealed record ModeSpec(
        string Name,
        bool RequiresOllama,
        bool DelegatesArgs,
        HashSet<string> AllowedFlags);

    static readonly HashSet<string> CommonFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--text", "--silk"
    };

    static readonly HashSet<string> LlmFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--ollama", "--model", "--api-key"
    };

    static readonly HashSet<string> EmbedderFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--embedder", "--embedder-model-dir", "--model-dir"
    };

    static readonly HashSet<string> RagFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--docs-dir", "--top-k", "--acl-group", "--roundtrip", "--store", "--index", "--rebuild",
        "--no-cache", "--batch-size", "--chunk-size"
    };

    static readonly HashSet<string> RagMultiviewFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--explore", "--report", "--weights"
    };

    static readonly HashSet<string> RagLearnFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--labels", "--epochs", "--lr", "--weight-decay", "--patience", "--gate", "--loss",
        "--candidates", "--seed", "--train-queries", "--k", "--baseline", "--queries",
        "--weights-file", "--fold"
    };

    static readonly HashSet<string> RagEvalFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--queries", "--runs", "--temperature", "--grade-all", "--verbose", "--offline",
        "--report", "--max-queries", "--regenerate", "--force", "--weights-file", "--fold", "--seed"
    };

    static readonly HashSet<string> RagAdaptiveEvalFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--max-queries", "--max-examples", "--head-weights", "--head-epochs", "--head-lr",
        "--update-batch", "--resume", "--no-persist", "--queries", "--labels", "--seed", "--top-k"
    };

    static readonly HashSet<string> IntentFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--threshold"
    };

    static readonly Dictionary<string, ModeSpec> Modes = BuildModes();

    static Dictionary<string, ModeSpec> BuildModes()
    {
        ModeSpec M(string name, bool requiresOllama, bool delegatesArgs, IEnumerable<string> allowed)
            => new(name, requiresOllama, delegatesArgs, new HashSet<string>(allowed, StringComparer.OrdinalIgnoreCase));

        var llm = CommonFlags.Concat(LlmFlags);
        var ragBase = CommonFlags.Concat(EmbedderFlags).Concat(RagFlags);
        var ragWithLlm = ragBase.Concat(LlmFlags);

        return new Dictionary<string, ModeSpec>(StringComparer.OrdinalIgnoreCase)
        {
            ["--train"] = M("--train", false, false, CommonFlags),
            ["--workflow"] = M("--workflow", false, false, llm),
            ["--interactive"] = M("--interactive", false, false, llm),
            ["--agents"] = M("--agents", false, false, llm),
            ["--handoff"] = M("--handoff", true, false, llm.Concat(IntentFlags)),
            ["--tools"] = M("--tools", true, false, llm),
            ["--critic"] = M("--critic", true, false, llm),
            ["--embed"] = M("--embed", false, false, CommonFlags.Concat(EmbedderFlags)),
            ["--rag"] = M("--rag", false, false, ragWithLlm),
            ["--rag-adaptive"] = M("--rag-adaptive", false, false, ragWithLlm),
            ["--rag-adaptive-eval"] = M("--rag-adaptive-eval", false, false,
                ragBase.Concat(RagAdaptiveEvalFlags).Concat(new[] { "--ollama", "--model", "--api-key" })),
            ["--rag-agent"] = M("--rag-agent", false, false, ragWithLlm),
            ["--rag-multiview"] = M("--rag-multiview", false, false, ragBase.Concat(RagMultiviewFlags).Concat(new[] { "--queries" })),
            ["--rag-eval"] = M("--rag-eval", true, false, ragBase.Concat(LlmFlags).Concat(RagEvalFlags)),
            ["--rag-learn"] = M("--rag-learn", false, false, ragBase.Concat(RagLearnFlags).Concat(RagMultiviewFlags)),
            ["--rag-space"] = M("--rag-space", true, false, ragWithLlm),
            ["--intent-train"] = M("--intent-train", false, false, CommonFlags),
            ["--intent"] = M("--intent", true, false, llm.Concat(IntentFlags).Concat(EmbedderFlags)),
            ["--online-learning"] = M("--online-learning", true, false, llm.Concat(IntentFlags)),
            ["--tinyshakespeare"] = M("--tinyshakespeare", false, true, []),
            ["--smollm"] = M("--smollm", false, true, []),
            ["--qwen"] = M("--qwen", false, true, []),
        };
    }

    // Flags that take a value (the next token). --ollama is special (optional value).
    static readonly HashSet<string> ValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--ollama", "--model", "--api-key", "--text", "--threshold", "--docs-dir", "--top-k",
        "--acl-group", "--store", "--index", "--batch-size", "--chunk-size", "--report", "--weights",
        "--weights-file", "--fold", "--runs", "--temperature", "--queries", "--labels", "--epochs",
        "--lr", "--weight-decay", "--patience", "--gate", "--loss", "--candidates", "--seed",
        "--train-queries", "--k", "--baseline", "--regenerate", "--max-queries", "--max-examples",
        "--head-weights", "--head-epochs", "--head-lr", "--update-batch", "--embedder",
        "--embedder-model-dir", "--model-dir"
    };

    static readonly HashSet<string> BoolFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--silk", "--roundtrip", "--rebuild", "--no-cache", "--explore", "--offline", "--grade-all",
        "--verbose", "--resume", "--no-persist", "--force"
    };

    public static string? Validate(string[] args)
    {
        if (args.Length == 0)
            return null;

        var mode = args[0];
        if (!Modes.TryGetValue(mode, out var spec))
            return $"Unknown mode '{mode}'. Run with no arguments to see usage.";

        if (spec.DelegatesArgs)
            return null; // sub-CLI validates its own args

        // Unknown flag check and applicability check.
        for (int i = 1; i < args.Length; i++)
        {
            var token = args[i];
            if (!token.StartsWith("-", StringComparison.Ordinal))
            {
                // Non-flag token: only allowed as optional value for --ollama.
                if (i > 0 && args[i - 1].Equals("--ollama", StringComparison.OrdinalIgnoreCase))
                    continue;
                return $"Unexpected argument '{token}' for mode {mode}.";
            }

            if (token.Equals("--ollama", StringComparison.OrdinalIgnoreCase))
            {
                if (!spec.AllowedFlags.Contains("--ollama"))
                    return $"Option --ollama is not valid for mode {mode}.";
                // Optional value: consume next token if it is not a flag.
                if (i + 1 < args.Length && !args[i + 1].StartsWith("-", StringComparison.Ordinal))
                    i++;
                continue;
            }

            if (BoolFlags.Contains(token))
            {
                if (!spec.AllowedFlags.Contains(token))
                    return $"Option {token} is not valid for mode {mode}.";
                continue;
            }

            if (ValueFlags.Contains(token))
            {
                if (!spec.AllowedFlags.Contains(token))
                    return $"Option {token} is not valid for mode {mode}.";
                if (i + 1 >= args.Length || args[i + 1].StartsWith("-", StringComparison.Ordinal))
                    return $"Missing value for {token}.";
                i++; // consume value
                continue;
            }

            return $"Unknown option '{token}' for mode {mode}.";
        }

        // Required flags.
        if (spec.RequiresOllama && !SampleArgs.HasFlag(args, "--ollama"))
            return $"Mode {mode} requires --ollama.";

        if ((mode.Equals("--embed", StringComparison.OrdinalIgnoreCase) || mode.Equals("--intent", StringComparison.OrdinalIgnoreCase))
            && string.IsNullOrWhiteSpace(SampleArgs.Get(args, "--embedder")))
        {
            return $"Missing required --embedder for {mode}. Choose one: --embedder minilm | --embedder embeddinggemma2.";
        }

        // Value validation.
        string? err;
        if ((err = ValidateChoice(args, "--store", "frame", "inmemory")) != null) return err;
        if ((err = ValidateChoice(args, "--gate", "stats", "embed", "none")) != null) return err;
        if ((err = ValidateChoice(args, "--loss", "listwise", "pairwise")) != null) return err;
        if ((err = ValidateChoice(args, "--labels", "judge", "auto", "fixture")) != null) return err;
        if ((err = ValidateChoice(args, "--regenerate", "queries", "judge", "all")) != null) return err;

        if ((err = ValidatePositiveInt(args, "--top-k")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--batch-size")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--chunk-size")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--runs")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--epochs")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--patience")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--head-epochs")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--update-batch")) != null) return err;
        if ((err = ValidateNonNegativeInt(args, "--candidates")) != null) return err;
        if ((err = ValidateNonNegativeInt(args, "--train-queries")) != null) return err;
        if ((err = ValidateNonNegativeInt(args, "--max-queries")) != null) return err;
        if ((err = ValidateNonNegativeInt(args, "--max-examples")) != null) return err;
        if ((err = ValidateNonNegativeInt(args, "--seed")) != null) return err;
        if ((err = ValidatePositiveInt(args, "--k")) != null) return err;

        if ((err = ValidateFloatRange(args, "--threshold", 0f, 1f)) != null) return err;
        if ((err = ValidateFloatRange(args, "--lr", 0f, float.MaxValue, exclusiveMin: true)) != null) return err;
        if ((err = ValidateFloatRange(args, "--head-lr", 0f, float.MaxValue, exclusiveMin: true)) != null) return err;
        if ((err = ValidateFloatRange(args, "--weight-decay", 0f, float.MaxValue)) != null) return err;
        if ((err = ValidateDoubleRange(args, "--temperature", 0d, double.MaxValue)) != null) return err;

        if (SampleArgs.HasFlag(args, "--rebuild") && SampleArgs.HasFlag(args, "--no-cache"))
            return "Options --rebuild and --no-cache cannot be used together.";

        if (mode.Equals("--rag-space", StringComparison.OrdinalIgnoreCase))
        {
            var store = SampleArgs.Get(args, "--store");
            if (store is not null && store.Equals("inmemory", StringComparison.OrdinalIgnoreCase))
                return "Option --store inmemory is not valid for mode --rag-space. SpaceOps tools require the frame store.";
        }

        return null;
    }

    static string? ValidateChoice(string[] args, string name, params string[] allowed)
    {
        var value = SampleArgs.Get(args, name);
        if (value is null) return null;
        if (allowed.Any(a => a.Equals(value, StringComparison.OrdinalIgnoreCase))) return null;
        return $"Invalid value '{value}' for {name}. Allowed: {string.Join(", ", allowed)}.";
    }

    static string? ValidatePositiveInt(string[] args, string name)
    {
        var value = SampleArgs.Get(args, name);
        if (value is null) return null;
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed) || parsed <= 0)
            return $"Invalid value '{value}' for {name}. Expected a positive integer.";
        return null;
    }

    static string? ValidateNonNegativeInt(string[] args, string name)
    {
        var value = SampleArgs.Get(args, name);
        if (value is null) return null;
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed) || parsed < 0)
            return $"Invalid value '{value}' for {name}. Expected a non-negative integer.";
        return null;
    }

    static string? ValidateFloatRange(string[] args, string name, float min, float max, bool exclusiveMin = false)
    {
        var value = SampleArgs.Get(args, name);
        if (value is null) return null;
        if (!float.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
            return $"Invalid value '{value}' for {name}. Expected a number.";
        var belowMin = exclusiveMin ? parsed <= min : parsed < min;
        if (belowMin || parsed > max)
            return $"Invalid value '{value}' for {name}. Expected {(exclusiveMin ? "> " : ">= ")}{min}{(max < float.MaxValue ? $" and <= {max}" : "")}.";
        return null;
    }

    static string? ValidateDoubleRange(string[] args, string name, double min, double max)
    {
        var value = SampleArgs.Get(args, name);
        if (value is null) return null;
        if (!double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var parsed))
            return $"Invalid value '{value}' for {name}. Expected a number.";
        if (parsed < min || parsed > max)
            return $"Invalid value '{value}' for {name}. Expected >= {min}.";
        return null;
    }

    public static void ValidateOrExit(string[] args)
    {
        var error = Validate(args);
        if (error is null) return;
        Console.Error.WriteLine($"Error: {error}");
        Environment.Exit(1);
    }
}
