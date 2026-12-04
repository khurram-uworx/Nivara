using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Nivara.Samples.Inference;

/// <summary>
/// Renders the Qwen2.5 ChatML tool-calling prompt byte-for-byte identical to HuggingFace's
/// <c>apply_chat_template</c> for this checkpoint. This is the MEAI-free replica of the
/// NivaraChat <c>QwenChatTemplate</c> (the sample must not depend on Microsoft.Extensions.AI);
/// the whitespace/JSON layout is pinned against the ground-truth fixtures
/// <c>qwen_tool_prompt.txt</c> / <c>qwen_tool_final_prompt.txt</c>.
/// </summary>
static class QwenChatTemplate
{
    public const string DefaultSystem = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

    static readonly JsonSerializerOptions RelaxedJson = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    static string JsonStr(string s) => JsonSerializer.Serialize(s, RelaxedJson);

    /// <summary>Bakes the tool-mode system turn, identical to the checkpoint's <c>{%- if tools %}</c> branch.</summary>
    public static string BuildToolsSystemMessage(string toolJson)
    {
        return DefaultSystem +
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" +
            toolJson +
            "\n</tools>\n\nFor each function call, return a json object with function name and " +
            "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n" +
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
    }

    /// <summary>Emits a <c>{"type":"function","function":{...}}</c> declaration with Jinja-<c>tojson</c>
    /// spacing (spaces after <c>:</c>/<c>,</c>, literal non-ASCII and <c>'</c>).</summary>
    public static string ToolJson(string name, string description, IReadOnlyList<(string Param, string Type, string? Desc, bool Required)> props)
    {
        var sb = new StringBuilder();
        sb.Append("{\"type\": \"function\", \"function\": {");
        sb.Append("\"name\": ").Append(JsonStr(name)).Append(", ");
        sb.Append("\"description\": ").Append(JsonStr(description)).Append(", ");
        sb.Append("\"parameters\": {\"type\": \"object\", \"properties\": {");
        for (int i = 0; i < props.Count; i++)
        {
            if (i > 0) sb.Append(", ");
            sb.Append(JsonStr(props[i].Param)).Append(": {\"type\": ").Append(JsonStr(props[i].Type));
            if (props[i].Desc is { } desc)
                sb.Append(", \"description\": ").Append(JsonStr(desc));
            sb.Append('}');
        }
        sb.Append('}');
        var required = props.Where(p => p.Required).Select(p => p.Param).ToArray();
        if (required.Length > 0)
        {
            sb.Append(", \"required\": [");
            for (int i = 0; i < required.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(JsonStr(required[i]));
            }
            sb.Append(']');
        }
        sb.Append("}}}");
        return sb.ToString();
    }

    /// <summary>Renders the full prompt: system (tools) + user + assistant tool-call turn + tool
    /// result + <c>&lt;|im_start|&gt;assistant\n</c> generation prompt.</summary>
    public static string RenderToolLoop(
        string systemMessage,
        string userText,
        string? decodedAssistantToolTurn,
        string? toolResult)
    {
        var sb = new StringBuilder();
        sb.Append("<|im_start|>system\n").Append(systemMessage).Append("<|im_end|>\n");
        sb.Append("<|im_start|>user\n").Append(userText).Append("<|im_end|>\n");
        if (decodedAssistantToolTurn != null)
            sb.Append("<|im_start|>assistant\n").Append(decodedAssistantToolTurn).Append("<|im_end|>\n");
        if (toolResult != null)
            sb.Append("<|im_start|>user\n<tool_response>\n").Append(toolResult)
              .Append("\n</tool_response><|im_end|>\n");
        sb.Append("<|im_start|>assistant\n");
        return sb.ToString();
    }

    /// <summary>First-turn prompt (system + user + generation prompt), used for the tool-call turn.</summary>
    public static string RenderFirstTurn(string systemMessage, string userText)
        => RenderToolLoop(systemMessage, userText, null, null);

    /// <summary>Plain (no-tools) single-turn prompt: default Qwen system turn + user + generation
    /// prompt. Byte-identical to the checkpoint's <c>{%- if tools %}{%- else %}</c> branch (which
    /// always emits the default system turn) and to NivaraChat's
    /// <c>QwenChatTemplate.Render([user], addGenerationPrompt: true)</c>.</summary>
    public static string RenderPlain(string userText)
        => "<|im_start|>system\n" + DefaultSystem + "<|im_end|>\n" +
           "<|im_start|>user\n" + userText + "<|im_end|>\n" +
           "<|im_start|>assistant\n";
}

/// <summary>Parses a single <c>&lt;tool_call&gt;{json}&lt;/tool_call&gt;</c> block from generated text.</summary>
static class QwenToolParser
{
    static readonly System.Text.RegularExpressions.Regex Block = new(
        "<tool_call>(.*?)</tool_call>",
        System.Text.RegularExpressions.RegexOptions.Compiled
        | System.Text.RegularExpressions.RegexOptions.Singleline
        | System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    /// <summary>Returns the parsed JSON root of the first tool-call block, or null.</summary>
    public static JsonElement? TryParseToolCall(string text)
    {
        var m = Block.Match(text);
        if (!m.Success) return null;
        try
        {
            using var doc = JsonDocument.Parse(m.Groups[1].Value);
            return doc.RootElement.Clone();
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static string? JsonString(JsonElement? root, string property)
    {
        if (root is not { } r || r.ValueKind != JsonValueKind.Object) return null;
        return r.TryGetProperty(property, out var el) && el.ValueKind == JsonValueKind.String ? el.GetString() : null;
    }

    /// <summary>Extracts <c>arguments.&lt;name&gt;</c> as a string from a parsed tool-call root.</summary>
    public static string? ArgumentString(JsonElement? root, string argName)
    {
        if (root is not { } r || r.ValueKind != JsonValueKind.Object) return null;
        if (!r.TryGetProperty("arguments", out var args) || args.ValueKind != JsonValueKind.Object) return null;
        return args.TryGetProperty(argName, out var el) && el.ValueKind == JsonValueKind.String ? el.GetString() : null;
    }
}
