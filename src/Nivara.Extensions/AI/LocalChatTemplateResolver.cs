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
        ILocalChatTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tokenizer);

        string option = string.IsNullOrWhiteSpace(templateOverride) ? "auto" : templateOverride.Trim();
        LocalChatTemplateKind kind = option.ToLowerInvariant() switch
        {
            "auto" => ResolveAuto(spec, tokenizer, chatTemplateText),
            "qwen" => LocalChatTemplateKind.Qwen,
            "llama" or "smollm" => LocalChatTemplateKind.Llama,
            "mistral" => LocalChatTemplateKind.Mistral,
            _ => throw new NotSupportedException(
                $"Unsupported chat template '{templateOverride}'. Supported values: auto, qwen, llama, mistral.")
        };

        ValidateTokenizerTokens(spec, kind, tokenizer);
        ValidateTemplateText(spec, kind, option, chatTemplateText);
        return kind;
    }

    static LocalChatTemplateKind ResolveAuto(LocalLlamaModelSpec spec, ILocalChatTokenizer tokenizer, string? chatTemplateText)
    {
        if (spec.Architecture == "qwen2")
            return LocalChatTemplateKind.Qwen;
        if (spec.Architecture == "mistral")
            return LocalChatTemplateKind.Mistral;
        if (spec.Architecture == "llama")
        {
            // Llama arch covers both ChatML-tuned models and Mistral-instruct models.
            bool hasChatMlTokens = tokenizer.TokenId("<|im_start|>") >= 0 && tokenizer.TokenId("<|im_end|>") >= 0;
            if (hasChatMlTokens)
                return LocalChatTemplateKind.Llama;

            bool hasMistralMarkers = !string.IsNullOrWhiteSpace(chatTemplateText)
                && (chatTemplateText.Contains("[INST]", StringComparison.Ordinal) || chatTemplateText.Contains("[/INST]", StringComparison.Ordinal));
            bool hasEos = spec.EosTokenId >= 0 || tokenizer.TokenId("</s>") >= 0;
            if (hasMistralMarkers || hasEos)
                return LocalChatTemplateKind.Mistral;

            return LocalChatTemplateKind.Llama;
        }

        throw new NotSupportedException(
            $"Cannot auto-detect chat template for architecture '{spec.Architecture}' in '{spec.SourcePath}'. Provide an explicit template override (qwen|llama|mistral) only when the model is known compatible.");
    }

    static void ValidateTokenizerTokens(LocalLlamaModelSpec spec, LocalChatTemplateKind kind, ILocalChatTokenizer tokenizer)
    {
        if (kind == LocalChatTemplateKind.Mistral)
        {
            // Mistral instruct uses [INST]/[/INST] markers (tokenized as normal pieces) and BOS/EOS.
            // Require EOS for safe stop.
            if (spec.EosTokenId < 0 && tokenizer.TokenId("</s>") < 0)
                throw new NotSupportedException($"Tokenizer for model '{spec.SourcePath}' is missing EOS token required for mistral chat.");
            return;
        }

        // ChatML-based templates.
        RequireToken(spec, tokenizer, "<|im_start|>");
        RequireToken(spec, tokenizer, "<|im_end|>");

        if (kind == LocalChatTemplateKind.Qwen)
        {
            // Qwen generation commonly stops on endoftext too; require token presence for safe stop-id resolution.
            RequireToken(spec, tokenizer, "<|endoftext|>");
        }
    }

    static void RequireToken(LocalLlamaModelSpec spec, ILocalChatTokenizer tokenizer, string token)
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
            if (kind == LocalChatTemplateKind.Mistral)
                return;

            throw new NotSupportedException(
                $"Unsupported chat template for model '{spec.SourcePath}': template uses Llama [INST]/header markers, which are not supported by the Phase 1 ChatML runtime. Use a model/tokenizer with ChatML (<|im_start|>/<|im_end|>) or add template support.");
        }

        // For auto resolution, require the template to be recognizably ChatML when present.
        if (option.Equals("auto", StringComparison.OrdinalIgnoreCase) && !hasChatMl)
        {
            if (kind == LocalChatTemplateKind.Mistral)
                return;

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
            LocalChatTemplateKind.Mistral => RenderMistral(messages, addGenerationPrompt),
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

    static string RenderMistral(IEnumerable<ChatMessage> messages, bool addGenerationPrompt)
    {
        // Mistral instruct format: <s>[INST] {prompt} [/INST] (single-turn friendly).
        var list = messages.Where(m => m is not null && !string.IsNullOrEmpty(m.Text)).ToArray();
        var sb = new StringBuilder();
        string? system = null;
        int start = 0;
        if (list.Length > 0 && list[0].Role == ChatRole.System)
        {
            system = list[0].Text;
            start = 1;
        }

        bool firstUser = true;
        for (int i = start; i < list.Length; i++)
        {
            var m = list[i];
            if (m.Role == ChatRole.User)
            {
                string content = m.Text ?? string.Empty;
                if (firstUser && !string.IsNullOrEmpty(system))
                    content = system + "\n\n" + content;
                sb.Append("<s>[INST] ").Append(content).Append(" [/INST]");
                firstUser = false;
            }
            else if (m.Role == ChatRole.Assistant)
            {
                sb.Append(' ').Append(m.Text ?? string.Empty).Append("</s>");
            }
        }

        // If no user message was seen but we have system-only, emit it as instruction.
        if (firstUser && !string.IsNullOrEmpty(system))
            sb.Append("<s>[INST] ").Append(system).Append(" [/INST]");

        // addGenerationPrompt: for Mistral the prompt already ends at [/INST].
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
