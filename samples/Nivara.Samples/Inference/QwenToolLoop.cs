using Nivara.Silk;
using System.Numerics;

namespace Nivara.Samples.Inference;

/// <summary>
/// Result of a single Silk Qwen weather-tool loop (tool-call turn + tool execution + final answer).
/// </summary>
internal sealed record QwenWeatherToolLoopResult(
    string UserText,
    int PromptTokenCount,
    string ToolTurnText,
    int ToolTurnTokenCount,
    long ToolTurnMs,
    string ToolName,
    string City,
    string WeatherResult,
    string FinalAnswer,
    int FinalTurnTokenCount,
    long FinalTurnMs)
{
    public bool Success => FinalAnswer.Contains("partly cloudy", StringComparison.OrdinalIgnoreCase);
}

/// <summary>
/// Narrow reusable Silk Qwen tool-loop helper promoted from NivaraInference so Nivara.Tests
/// can depend on Nivara.Samples instead of the CLI project (issue #1625).
/// </summary>
internal static class QwenToolLoop
{
    internal const int MaxNewTokens = 160;
    const string WeatherToolName = "getWeather";
    const string WeatherToolDesc = "Gets the current weather for a city. Returns a short description like 'Sunny, 22\u00b0C'.";
    const string CityParamDesc = "The city name, e.g. 'Paris' or 'New York'";

    internal static string GoGetWeather(string city)
    {
        return city.Trim().Equals("Paris", StringComparison.OrdinalIgnoreCase)
            ? "Partly cloudy, 18\u00b0C. Light breeze from the northwest."
            : $"Partly cloudy, {12 + Math.Abs(city.Trim().Length) % 10}\u00b0C. Light breeze from the northwest.";
    }

    internal static QwenWeatherToolLoopResult RunWeatherToolLoopSilk<T>(
        Dictionary<string, (T[] Data, int[] Shape)> tensors,
        string modelDir,
        bool useKvCache,
        string text,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        string? adapterPath = null,
        string? mergeAdapterPath = null)
        where T : struct, IFloatingPointIeee754<T>
    {
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        using var session = SilkQwenSession.Open(ToSilkConfig(config), (dynamic)tensors, enableQueueProfiling: false, flashDecodeMode: flashDecodeMode, flashDecodeKvChunkSize: flashDecodeKvChunkSize);
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath} on Silk...");
            session.LoadAdapterBundle(mergeAdapterPath);
            session.MergeLoadedAdapter();
            Console.WriteLine("  Adapter merged into Silk runtime weights.");
        }
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        else if (!string.IsNullOrWhiteSpace(adapterPath) && !string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (runtime --adapter skipped).");
        }

        string userText = string.IsNullOrWhiteSpace(text) ? "What's the weather in Paris?" : text;
        string toolJson = QwenChatTemplate.ToolJson(
            WeatherToolName, WeatherToolDesc,
            [("city", "string", CityParamDesc, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);

        string firstPrompt = QwenChatTemplate.RenderFirstTurn(systemMessage, userText);
        var firstPromptIds = tokenizer.Encode(firstPrompt).ToList();

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var toolTurnIds = QwenHelpers.GenerateSilk(session, config, firstPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        long toolTurnMs = sw.ElapsedMilliseconds;
        string toolTurnText = tokenizer.Decode(toolTurnIds);

        var parsed = QwenToolParser.TryParseToolCall(toolTurnText);
        string toolName = QwenToolParser.JsonString(parsed, "name") ?? WeatherToolName;
        string city = QwenToolParser.ArgumentString(parsed, "city") ?? "Paris";

        string weatherResult = GoGetWeather(city);

        string finalPrompt = QwenChatTemplate.RenderToolLoop(systemMessage, userText, toolTurnText, weatherResult);
        var finalPromptIds = tokenizer.Encode(finalPrompt).ToList();

        sw.Restart();
        var finalTurnIds = QwenHelpers.GenerateSilk(session, config, finalPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        long finalTurnMs = sw.ElapsedMilliseconds;
        string finalAnswer = tokenizer.Decode(finalTurnIds);

        return new QwenWeatherToolLoopResult(
            userText,
            firstPromptIds.Count,
            toolTurnText,
            toolTurnIds.Count,
            toolTurnMs,
            toolName,
            city,
            weatherResult,
            finalAnswer,
            finalTurnIds.Count,
            finalTurnMs);
    }

    static Nivara.Silk.QwenSilkConfig ToSilkConfig(LlamaConfig config) => new()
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
}
