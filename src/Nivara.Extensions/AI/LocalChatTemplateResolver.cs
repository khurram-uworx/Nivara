using Microsoft.Extensions.AI;
using System.Text;

namespace Nivara.AI;

/// <summary>
/// Resolves and validates the chat template family for a local Llama-family model.
/// </summary>
public static class LocalChatTemplateResolver
{
    /// <summary>
    /// Resolves the template kind for <paramref name="spec"/> and validates tokenizer/template compatibility.
    /// </summary>
    /// <param name="spec">Capability-gated model spec.</param>
    /// <param name="templateOverride">Template override: <c>auto</c>, <c>qwen</c>, or <c>llama</c>.</param>
    /// <param name="chatTemplateText">Optional tokenizer chat template text (from tokenizer_config.json/tokenizer.json).</param>
    /// <param name="tokenizer">Loaded tokenizer.</param>
    /// <returns>The resolved template kind.</returns>
    /// <exception cref="NotSupportedException">The template cannot be resolved safely or is unsupported.</exception>
    public static LocalChatTemplateKind Resolve(
        LocalLlamaModelSpec spec,
        string? templateOverride,
        string? chatTemplateText,
        Gpt2BpeTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tokenizer);

        string option = string.IsNullOrWhiteSpace(templateOverride) ? "auto" : templateOverride.Trim();
        LocalChatTemplateKind kind = option.ToLowerInvariant() switch
        {
            "auto" => ResolveAuto(spec),
            "qwen" => LocalChatTemplateKind.Qwen,
            "llama" or "smollm" => LocalChatTemplateKind.Llama,
            _ => throw new NotSupportedException(
                $"Unsupported chat template '{templateOverride}'. Supported values: auto, qwen, llama.")
        };

        ValidateTokenizerTokens(spec, kind, tokenizer);
        ValidateTemplateText(spec, kind, option, chatTemplateText);
        return kind;
    }

    static LocalChatTemplateKind ResolveAuto(LocalLlamaModelSpec spec)
    {
        return spec.Architecture switch
        {
            "qwen2" => LocalChatTemplateKind.Qwen,
            "llama" => LocalChatTemplateKind.Llama,
            _ => throw new NotSupportedException(
                $"Cannot auto-detect chat template for architecture '{spec.Architecture}' in '{spec.SourcePath}'. Provide an explicit template override (qwen|llama) only when the model is known compatible.")
        };
    }

    static void ValidateTokenizerTokens(LocalLlamaModelSpec spec, LocalChatTemplateKind kind, Gpt2BpeTokenizer tokenizer)
    {
        // Both supported Phase 1 templates are ChatML-based.
        RequireToken(spec, tokenizer, "<|im_start|>");
        RequireToken(spec, tokenizer, "<|im_end|>");

        if (kind == LocalChatTemplateKind.Qwen)
        {
            // Qwen generation commonly stops on endoftext too; require token presence for safe stop-id resolution.
            RequireToken(spec, tokenizer, "<|endoftext|>");
        }
    }

    static void RequireToken(LocalLlamaModelSpec spec, Gpt2BpeTokenizer tokenizer, string token)
    {
        if (tokenizer.TokenId(token) < 0)
        {
            throw new NotSupportedException(
                $"Tokenizer for model '{spec.SourcePath}' is missing required special token '{token}' for {spec.Architecture} chat. " +
                "For GGUF models, pass --tokenizer <hf-dir> pointing to a matching HF tokenizer directory.");
        }
    }

    static void ValidateTemplateText(LocalLlamaModelSpec spec, LocalChatTemplateKind kind, string option, string? chatTemplateText)
    {
        if (string.IsNullOrWhiteSpace(chatTemplateText))
            return;

        string t = chatTemplateText;

        bool hasChatMl = t.Contains("<|im_start|>", StringComparison.Ordinal) && t.Contains("<|im_end|>", StringComparison.Ordinal);
        bool hasLlamaInst = t.Contains("[INST]", StringComparison.Ordinal) || t.Contains("<<SYS>>", StringComparison.Ordinal) || t.Contains("<|start_header_id|>", StringComparison.Ordinal);
        bool hasGemma = t.Contains("<start_of_turn>", StringComparison.Ordinal);

        if (hasGemma)
        {
            throw new NotSupportedException(
                $"Unsupported chat template for model '{spec.SourcePath}': template contains Gemma-style markers, which are not supported by the Phase 1 Llama-family chat runtime.");
        }

        if (hasLlamaInst && kind == LocalChatTemplateKind.Qwen)
        {
            throw new NotSupportedException(
                $"Chat template conflict for model '{spec.SourcePath}': template contains Llama-inst markers but resolved template is 'qwen'. Provide the correct --template or a matching tokenizer.");
        }

        if (hasLlamaInst && !hasChatMl)
        {
            throw new NotSupportedException(
                $"Unsupported chat template for model '{spec.SourcePath}': template uses Llama [INST]/header markers, which are not supported by the Phase 1 ChatML runtime. Use a model/tokenizer with ChatML (<|im_start|>/<|im_end|>) or add template support.");
        }

        // For auto resolution, require the template to be recognizably ChatML when present.
        if (option.Equals("auto", StringComparison.OrdinalIgnoreCase) && !hasChatMl)
        {
            throw new NotSupportedException(
                $"Cannot safely auto-detect a supported chat template for model '{spec.SourcePath}'. The tokenizer chat_template is present but does not contain ChatML markers (<|im_start|>/<|im_end|>). Provide --template qwen|llama only when the model is known compatible.");
        }
    }

    /// <summary>
    /// Renders a plain chat prompt for the resolved template kind.
    /// </summary>
    public static string RenderPrompt(LocalChatTemplateKind kind, IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true)
    {
        ArgumentNullException.ThrowIfNull(messages);

        return kind switch
        {
            LocalChatTemplateKind.Qwen => RenderQwen(messages, addGenerationPrompt),
            LocalChatTemplateKind.Llama => RenderLlama(messages, addGenerationPrompt),
            _ => throw new NotSupportedException($"Unsupported chat template kind '{kind}'.")
        };
    }

    static string RenderQwen(IEnumerable<ChatMessage> messages, bool addGenerationPrompt)
    {
        const string imStart = "<|im_start|>";
        const string imEnd = "<|im_end|>";
        const string defaultSystem = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

        var list = messages.Where(m => m is not null).ToArray();
        var sb = new StringBuilder();
        if (list.Length == 0 || list[0].Role != ChatRole.System)
        {
            sb.Append(imStart).Append("system\n").Append(defaultSystem).Append(imEnd).Append('\n');
        }

        foreach (var message in list)
        {
            string role = message.Role == ChatRole.System ? "system"
                : message.Role == ChatRole.User ? "user"
                : "assistant";
            sb.Append(imStart).Append(role).Append('\n');
            sb.Append(message.Text ?? string.Empty);
            sb.Append(imEnd).Append('\n');
        }

        if (addGenerationPrompt)
            sb.Append(imStart).Append("assistant\n");
        return sb.ToString();
    }

    static string RenderLlama(IEnumerable<ChatMessage> messages, bool addGenerationPrompt)
    {
        const string imStart = "<|im_start|>";
        const string imEnd = "<|im_end|>";
        var sb = new StringBuilder();
        foreach (var message in messages)
        {
            if (message is null || string.IsNullOrEmpty(message.Text))
                continue;

            string role = message.Role == ChatRole.System ? "system"
                : message.Role == ChatRole.User ? "user"
                : "assistant";
            sb.Append(imStart).Append(role).Append('\n');
            sb.Append(message.Text).Append('\n');
            sb.Append(imEnd).Append('\n');
        }

        if (addGenerationPrompt)
            sb.Append(imStart).Append("assistant\n");
        return sb.ToString();
    }
}
