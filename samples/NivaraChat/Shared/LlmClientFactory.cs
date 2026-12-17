using Microsoft.Extensions.AI;
using Nivara.Samples.Chat.Modes;
using OllamaSharp;
using OpenAI;
using System.ClientModel;

namespace NivaraChat.Shared;

/// <summary>
/// Builds the <see cref="IChatClient"/> used by the plain-chat modes from a <see cref="ModeContext"/>.
/// Uses OllamaSharp (native MEAI <see cref="IChatClient"/>) for Ollama endpoints, and the OpenAI
/// chat-completions protocol for generic OpenAI-compatible endpoints that require an API key.
/// </summary>
static class LlmClientFactory
{
    public static IChatClient? Create(ModeContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        if (!ctx.UseOllama) return null;

        var baseUrl = string.IsNullOrWhiteSpace(ctx.OllamaUrl) ? "http://localhost:11434" : ctx.OllamaUrl!.TrimEnd('/');

        if (ctx.ApiKeyEnvVar is { Length: > 0 })
        {
            var envKey = Environment.GetEnvironmentVariable(ctx.ApiKeyEnvVar);
            if (string.IsNullOrWhiteSpace(envKey))
                throw new InvalidOperationException($"API key environment variable '{ctx.ApiKeyEnvVar}' is not set.");

            var openAiBaseUrl = baseUrl.EndsWith("/v1", StringComparison.OrdinalIgnoreCase) ? baseUrl : baseUrl + "/v1";
            var options = new OpenAIClientOptions { Endpoint = new Uri(openAiBaseUrl) };
            var openAIClient = new OpenAIClient(new ApiKeyCredential(envKey), options);

            if (ctx.ModelName is { Length: > 0 })
                return openAIClient.GetChatClient(ctx.ModelName).AsIChatClient();

            return null;
        }

        if (ctx.ModelName is { Length: > 0 })
            return new OllamaApiClient(new Uri(baseUrl), ctx.ModelName);

        return new OllamaApiClient(new Uri(baseUrl));
    }
}
