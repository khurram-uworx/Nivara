using Nivara.Silk;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Loads a capability-gated local GGUF/HF Llama-family model into a runnable Silk chat bundle.
/// </summary>
public static class LocalSilkChatLoader
{
    /// <summary>
    /// Loads a local model into a Silk chat bundle.
    /// </summary>
    /// <param name="options">Load options.</param>
    /// <returns>A runnable Silk chat bundle. Caller owns disposal.</returns>
    /// <exception cref="ArgumentException">Required options are missing.</exception>
    /// <exception cref="FileNotFoundException">Model/tokenizer files are missing.</exception>
    /// <exception cref="DirectoryNotFoundException">Model/tokenizer directory is missing.</exception>
    /// <exception cref="NotSupportedException">The model, tokenizer, template, or runtime is unsupported.</exception>
    /// <exception cref="InvalidOperationException">Silk/OpenCL is unavailable for a Silk-required load.</exception>
    public static LocalSilkChatBundle Load(LocalSilkChatLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.ModelPath);

        var (spec, tokenizer, chatTemplateText) = LoadSpecAndTokenizer(options);
        var templateKind = LocalChatTemplateResolver.Resolve(spec, options.Template, chatTemplateText, tokenizer);
        var stopTokenIds = ResolveStopTokenIds(spec, templateKind, tokenizer);

        if (!options.RequireSilk)
        {
            throw new NotSupportedException(
                "Local GGUF/HF chat is Silk-only. CPU chat is deferred. Set RequireSilk=true (default) and run on a machine with a usable Silk/OpenCL runtime.");
        }

        try
        {
            return spec.SourceKind switch
            {
                LocalModelSourceKind.Gguf => LoadGguf(spec, templateKind, tokenizer, stopTokenIds),
                LocalModelSourceKind.HfDirectory => LoadHf(spec, templateKind, tokenizer, stopTokenIds),
                _ => throw new NotSupportedException($"Unsupported model source kind '{spec.SourceKind}'.")
            };
        }
        catch (Exception ex) when (ex is not NotSupportedException and not ArgumentException and not FileNotFoundException
            and not DirectoryNotFoundException and not InvalidOperationException)
        {
            throw new InvalidOperationException(
                $"Failed to load Silk chat bundle for '{spec.SourcePath}'. Requires a usable Silk/OpenCL runtime and a supported Llama-family model. " +
                $"Underlying error: {ex.Message}", ex);
        }
    }

    static (LocalLlamaModelSpec Spec, ILocalChatTokenizer Tokenizer, string? ChatTemplateText) LoadSpecAndTokenizer(LocalSilkChatLoadOptions options)
    {
        string modelPath = options.ModelPath;
        if (File.Exists(modelPath) && modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            return LoadGgufSpecAndTokenizer(options);

        var spec = GgufModelProbe.Probe(modelPath);
        if (spec.SourceKind == LocalModelSourceKind.HfDirectory)
        {
            var tokenizer = LoadTokenizer(spec.SourcePath);
            return (spec, tokenizer, ReadChatTemplateText(spec.SourcePath));
        }

        throw new NotSupportedException($"Unsupported model source '{spec.SourcePath}'. Expected a .gguf file or an HF model directory.");
    }

    static (LocalLlamaModelSpec Spec, ILocalChatTokenizer Tokenizer, string? ChatTemplateText) LoadGgufSpecAndTokenizer(LocalSilkChatLoadOptions options)
    {
        string ggufPath = options.ModelPath;
        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, ggufPath);
        var spec = GgufModelProbe.ProbeGguf(container, ggufPath);

        if (!string.IsNullOrWhiteSpace(options.TokenizerPath))
        {
            string tokenizerDir = options.TokenizerPath;
            if (!Directory.Exists(tokenizerDir))
            {
                throw new DirectoryNotFoundException(
                    $"Tokenizer directory not found: '{tokenizerDir}'. GGUF model '{spec.SourcePath}' requires --tokenizer <hf-dir> containing vocab.json and merges.txt.");
            }

            ValidateTokenizerFiles(tokenizerDir, spec.SourcePath);
            var tokenizer = LoadTokenizer(tokenizerDir);
            return (spec, tokenizer, ReadChatTemplateText(tokenizerDir));
        }

        if (!spec.EmbeddedTokenizer.IsSupported)
        {
            throw new NotSupportedException(
                $"GGUF model '{spec.SourcePath}' cannot be loaded without --tokenizer because embedded tokenizer metadata is not usable: {spec.EmbeddedTokenizer.Reason} " +
                "Provide --tokenizer <hf-dir> with a matching HF tokenizer directory (vocab.json + merges.txt, and tokenizer.json/tokenizer_config.json when available) as an explicit override.");
        }

        var embeddedTokenizer = GgufTokenizerBuilder.BuildEmbeddedTokenizer(container.Metadata, ggufPath);
        var chatTemplate = GgufTokenizerBuilder.ReadChatTemplate(container.Metadata);
        return (spec, embeddedTokenizer, chatTemplate);
    }

    static void ValidateTokenizerFiles(string tokenizerDir, string modelSource)
    {
        string vocab = Path.Combine(tokenizerDir, "vocab.json");
        string merges = Path.Combine(tokenizerDir, "merges.txt");
        string tokenizerJson = Path.Combine(tokenizerDir, "tokenizer.json");
        if ((File.Exists(vocab) && File.Exists(merges)) || File.Exists(tokenizerJson))
            return;

        throw new FileNotFoundException(
            $"Tokenizer directory '{tokenizerDir}' is missing required tokenizer files for model '{modelSource}'. " +
            "Expected 'vocab.json'+'merges.txt' or 'tokenizer.json' (BPE). " +
            "Provide --tokenizer <hf-dir> with matching tokenizer files.");
    }

    static Gpt2BpeTokenizer LoadTokenizer(string tokenizerDir)
    {
        ValidateTokenizerFiles(tokenizerDir, tokenizerDir);
        string vocabPath = Path.Combine(tokenizerDir, "vocab.json");
        string mergesPath = Path.Combine(tokenizerDir, "merges.txt");
        string tokenizerJsonPath = Path.Combine(tokenizerDir, "tokenizer.json");

        if (File.Exists(vocabPath) && File.Exists(mergesPath))
        {
            if (File.Exists(tokenizerJsonPath))
            {
                return new Gpt2BpeTokenizer(
                    vocabPath,
                    mergesPath,
                    tokenizerJsonPath: tokenizerJsonPath);
            }

            return new Gpt2BpeTokenizer(vocabPath, mergesPath);
        }

        string unkToken = ReadTokenizerConfigString(tokenizerDir, "unk_token") ?? "<|endoftext|>";
        return Gpt2BpeTokenizer.LoadFromTokenizerJson(tokenizerJsonPath, unkToken: unkToken);
    }

    static string? ReadChatTemplateText(string tokenizerDir)
    {
        // Prefer tokenizer_config.json (Qwen2.5 stores chat_template there); fallback to tokenizer.json.
        string configPath = Path.Combine(tokenizerDir, "tokenizer_config.json");
        string? fromConfig = ReadChatTemplateFromJsonFile(configPath);
        if (!string.IsNullOrWhiteSpace(fromConfig))
            return fromConfig;

        string tokenizerJson = Path.Combine(tokenizerDir, "tokenizer.json");
        return ReadChatTemplateFromJsonFile(tokenizerJson);
    }

    static string? ReadTokenizerConfigString(string tokenizerDir, string propertyName)
    {
        string configPath = Path.Combine(tokenizerDir, "tokenizer_config.json");
        if (!File.Exists(configPath))
            return null;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
            if (doc.RootElement.TryGetProperty(propertyName, out var value) && value.ValueKind == JsonValueKind.String)
                return value.GetString();
        }
        catch (JsonException)
        {
        }
        return null;
    }

    static string? ReadChatTemplateFromJsonFile(string path)
    {
        if (!File.Exists(path))
            return null;

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            if (doc.RootElement.TryGetProperty("chat_template", out var ct))
            {
                if (ct.ValueKind == JsonValueKind.String)
                    return ct.GetString();
                // Some tokenizers store a list of templates; pick the first string/name=default.
                if (ct.ValueKind == JsonValueKind.Array)
                {
                    foreach (var item in ct.EnumerateArray())
                    {
                        if (item.ValueKind == JsonValueKind.String)
                            return item.GetString();
                        if (item.ValueKind == JsonValueKind.Object &&
                            item.TryGetProperty("template", out var tpl) &&
                            tpl.ValueKind == JsonValueKind.String)
                        {
                            return tpl.GetString();
                        }
                    }
                }
            }
        }
        catch (JsonException)
        {
            // Ignore malformed optional template metadata; template resolution will validate tokens.
        }

        return null;
    }

    static IReadOnlyList<int> ResolveStopTokenIds(LocalLlamaModelSpec spec, LocalChatTemplateKind templateKind, ILocalChatTokenizer tokenizer)
    {
        if (templateKind == LocalChatTemplateKind.Qwen)
        {
            // Qwen2.5 generation_config uses [<|im_end|>, <|endoftext|>].
            var stops = new List<int>(2);
            AddTokenIdIfPresent(stops, tokenizer, "<|im_end|>");
            AddTokenIdIfPresent(stops, tokenizer, "<|endoftext|>");
            if (stops.Count == 0)
                stops.Add(spec.EosTokenId);
            return stops;
        }

        var llamaStops = new List<int>(2);
        AddTokenIdIfPresent(llamaStops, tokenizer, "<|im_end|>");
        if (spec.EosTokenId >= 0 && !llamaStops.Contains(spec.EosTokenId))
            llamaStops.Add(spec.EosTokenId);
        if (llamaStops.Count == 0)
            llamaStops.Add(spec.EosTokenId);
        return llamaStops;
    }

    static void AddTokenIdIfPresent(List<int> ids, ILocalChatTokenizer tokenizer, string token)
    {
        int id = tokenizer.TokenId(token);
        if (id >= 0 && !ids.Contains(id))
            ids.Add(id);
    }

    static LocalSilkChatBundle LoadGguf(LocalLlamaModelSpec spec, LocalChatTemplateKind templateKind, ILocalChatTokenizer tokenizer, IReadOnlyList<int> stopTokenIds)
    {
        var config = ToQwenSilkConfig(spec);
        SilkQwenSession session;
        try
        {
            session = SilkQwenSession.OpenGguf(config, spec.SourcePath);
        }
        catch (Exception ex) when (ex is not NotSupportedException)
        {
            throw new InvalidOperationException(
                $"Failed to open GGUF model '{spec.SourcePath}' on Silk/OpenCL. Phase 1 requires a usable Silk/OpenCL runtime and a supported GGUF tensor set. " +
                $"Underlying error: {ex.Message}", ex);
        }

        return new LocalSilkChatBundle(
            spec,
            templateKind,
            tokenizer,
            stopTokenIds,
            config.MaxPositionEmbeddings,
            config.VocabSize,
            session.DeviceDescription,
            dispose: session.Dispose,
            prefill: session.ForwardPrefill,
            cached: session.ForwardCached,
            lastLogits: session.ForwardLastLogits,
            resetCache: session.ResetCache,
            isStopToken: id => stopTokenIds.Contains(id),
            prefillArgmax: session.ForwardPrefillArgmax,
            cachedArgmax: session.ForwardCachedArgmax,
            lastLogitsArgmax: session.ForwardLastArgmax);
    }

    static LocalSilkChatBundle LoadHf(LocalLlamaModelSpec spec, LocalChatTemplateKind templateKind, ILocalChatTokenizer tokenizer, IReadOnlyList<int> stopTokenIds)
    {
        string modelPath = Path.Combine(spec.SourcePath, "model.safetensors");
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"HF model directory '{spec.SourcePath}' is missing required file 'model.safetensors'.", modelPath);

        // Reuse existing BF16 loader path (same as Qwen/SmolLM modes).
        var tensors = SafeTensorsLoader.Read<System.Numerics.BFloat16>(modelPath);

        if (templateKind == LocalChatTemplateKind.Qwen || spec.Architecture == "qwen2")
        {
            var config = ToQwenSilkConfig(spec);
            SilkQwenSession session;
            try
            {
                session = new SilkQwenSession(config, tensors);
            }
            catch (Exception ex) when (ex is not NotSupportedException)
            {
                throw new InvalidOperationException(
                    $"Failed to open HF model '{spec.SourcePath}' on Silk/OpenCL. Phase 1 requires a usable Silk/OpenCL runtime. " +
                    $"Underlying error: {ex.Message}", ex);
            }

            return new LocalSilkChatBundle(
                spec,
                templateKind,
                tokenizer,
                stopTokenIds,
                config.MaxPositionEmbeddings,
                config.VocabSize,
                session.DeviceDescription,
                dispose: session.Dispose,
                prefill: session.ForwardPrefill,
                cached: session.ForwardCached,
                lastLogits: session.ForwardLastLogits,
                resetCache: session.ResetCache,
                isStopToken: id => stopTokenIds.Contains(id),
                prefillArgmax: session.ForwardPrefillArgmax,
                cachedArgmax: session.ForwardCachedArgmax,
                lastLogitsArgmax: session.ForwardLastArgmax);
        }

        var smolConfig = ToSmolLMConfig(spec);
        SilkSmolLMSession smolSession;
        try
        {
            smolSession = new SilkSmolLMSession(smolConfig, tensors);
        }
        catch (Exception ex) when (ex is not NotSupportedException)
        {
            throw new InvalidOperationException(
                $"Failed to open HF model '{spec.SourcePath}' on Silk/OpenCL. Phase 1 requires a usable Silk/OpenCL runtime. " +
                $"Underlying error: {ex.Message}", ex);
        }

        return new LocalSilkChatBundle(
            spec,
            templateKind,
            tokenizer,
            stopTokenIds,
            smolConfig.MaxPositionEmbeddings,
            smolConfig.VocabSize,
            smolSession.DeviceDescription,
            dispose: smolSession.Dispose,
            prefill: smolSession.ForwardPrefill,
            cached: smolSession.ForwardCached,
            lastLogits: smolSession.ForwardLastLogits,
            resetCache: smolSession.ResetCache,
            isStopToken: id => stopTokenIds.Contains(id),
            prefillArgmax: smolSession.ForwardPrefillArgmax,
            cachedArgmax: smolSession.ForwardCachedArgmax,
            lastLogitsArgmax: smolSession.ForwardLastArgmax);
    }

    static QwenSilkConfig ToQwenSilkConfig(LocalLlamaModelSpec spec) => new()
    {
        HiddenSize = spec.HiddenSize,
        NumHiddenLayers = spec.NumHiddenLayers,
        NumAttentionHeads = spec.NumAttentionHeads,
        NumKeyValueHeads = spec.NumKeyValueHeads,
        IntermediateSize = spec.IntermediateSize,
        VocabSize = spec.VocabSize,
        MaxPositionEmbeddings = spec.MaxPositionEmbeddings,
        RmsNormEps = spec.RmsNormEps,
        RopeTheta = spec.RopeTheta,
        SlidingWindow = spec.SlidingWindow
    };

    static SmolLMConfig ToSmolLMConfig(LocalLlamaModelSpec spec) => new()
    {
        HiddenSize = spec.HiddenSize,
        NumHiddenLayers = spec.NumHiddenLayers,
        NumAttentionHeads = spec.NumAttentionHeads,
        NumKeyValueHeads = spec.NumKeyValueHeads,
        IntermediateSize = spec.IntermediateSize,
        VocabSize = spec.VocabSize,
        MaxPositionEmbeddings = spec.MaxPositionEmbeddings,
        RmsNormEps = spec.RmsNormEps,
        RopeTheta = spec.RopeTheta
    };
}
