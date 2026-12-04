using System.Text.Json;
using System.Text.Json.Serialization;

namespace NivaraFineTuning;

/// <summary>
/// Training-state checkpoint for the Worklog LoRA SFT proving-ground flow.
/// Stores adapter weights, optimizer state, and epoch/loss metadata so training
/// can be resumed deterministically on CPU.
/// </summary>
public sealed class WorklogLoraTrainingCheckpoint
{
    public const string FormatId = "nivara-worklog-lora-training-checkpoint-v1";

    [JsonPropertyName("format")]
    public string Format { get; set; } = FormatId;

    [JsonPropertyName("epoch")]
    public int Epoch { get; set; }

    [JsonPropertyName("initialValLoss")]
    public float InitialValLoss { get; set; }

    [JsonPropertyName("bestValLoss")]
    public float BestValLoss { get; set; }

    [JsonPropertyName("bestEpoch")]
    public int BestEpoch { get; set; }

    [JsonPropertyName("epochsWithoutImprovement")]
    public int EpochsWithoutImprovement { get; set; }

    [JsonPropertyName("trainLossPerEpoch")]
    public List<float> TrainLossPerEpoch { get; set; } = [];

    [JsonPropertyName("valLossPerEpoch")]
    public List<float> ValLossPerEpoch { get; set; } = [];

    [JsonPropertyName("seed")]
    public int Seed { get; set; }

    [JsonPropertyName("completedEpochs")]
    public int CompletedEpochs { get; set; }

    [JsonPropertyName("optimizerState")]
    public Dictionary<string, string> OptimizerState { get; set; } = [];

    [JsonPropertyName("adapters")]
    public WorklogLoraTrainingAdapterEntry[] Adapters { get; set; } = [];

    [JsonPropertyName("bestAdapters")]
    public WorklogLoraTrainingAdapterEntry[] BestAdapters { get; set; } = [];

    public static JsonSerializerOptions SerializerOptions { get; } = new()
    {
        WriteIndented = true,
    };

    public static void Save(string path, WorklogLoraTrainingCheckpoint checkpoint)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(checkpoint);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(checkpoint, SerializerOptions));
    }

    public static WorklogLoraTrainingCheckpoint Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Worklog LoRA training checkpoint not found: {path}", path);

        var checkpoint = JsonSerializer.Deserialize<WorklogLoraTrainingCheckpoint>(File.ReadAllText(path), SerializerOptions)
            ?? throw new InvalidOperationException("Failed to deserialize Worklog LoRA training checkpoint.");

        if (checkpoint.Format != FormatId)
            throw new InvalidOperationException(
                $"Unsupported Worklog LoRA training checkpoint format '{checkpoint.Format}'. Expected '{FormatId}'.");

        if (checkpoint.OptimizerState is null)
            throw new InvalidOperationException("Training checkpoint is missing optimizerState.");
        if (checkpoint.Adapters is null)
            throw new InvalidOperationException("Training checkpoint is missing adapters.");
        if (checkpoint.BestAdapters is null)
            throw new InvalidOperationException("Training checkpoint is missing bestAdapters.");

        return checkpoint;
    }
}

public sealed class WorklogLoraTrainingAdapterEntry
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("aShape")]
    public int[] AShape { get; set; } = [];

    [JsonPropertyName("bShape")]
    public int[] BShape { get; set; } = [];

    [JsonPropertyName("a")]
    public string A { get; set; } = "";

    [JsonPropertyName("b")]
    public string B { get; set; } = "";
}
