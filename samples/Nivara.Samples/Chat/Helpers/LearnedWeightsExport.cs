using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.Samples.Chat.Helpers;

public sealed record LearnedWeightsExport(
    int SchemaVersion,
    string ModelKind,
    int Seed,
    string? FoldId,
    string? LabelFileFingerprint,
    float[] GlobalLogits,
    GateFeatureKind? GateKind,
    int GateFeatureCount,
    float[]? GateWeight,
    float[]? GateBias,
    LearnedWeightsHyperparameters Hyperparameters,
    LearnedWeightsTrainingSummary? GlobalTraining,
    LearnedWeightsTrainingSummary? GatedTraining)
{
    public const int CurrentSchemaVersion = 1;

    static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public void Save(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOptions));
    }

    public static LearnedWeightsExport Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var json = File.ReadAllText(path);
        var export = JsonSerializer.Deserialize<LearnedWeightsExport>(json, JsonOptions)
            ?? throw new InvalidOperationException($"Failed to deserialize learned weights from '{path}'.");
        export.Validate();
        return export;
    }

    public void Validate()
    {
        if (SchemaVersion != CurrentSchemaVersion)
            throw new InvalidOperationException($"Unsupported learned weights schema version {SchemaVersion}; expected {CurrentSchemaVersion}.");
        if (GlobalLogits is null || GlobalLogits.Length != TrainingSetBuilder.ViewCount)
            throw new InvalidOperationException($"GlobalLogits must have {TrainingSetBuilder.ViewCount} entries.");
        if (GateKind is not null)
        {
            if (GateFeatureCount <= 0) throw new InvalidOperationException("GateFeatureCount must be positive when GateKind is set.");
            if (GateWeight is null || GateWeight.Length != TrainingSetBuilder.ViewCount * GateFeatureCount)
                throw new InvalidOperationException("GateWeight length does not match GateFeatureCount.");
            if (GateBias is null || GateBias.Length != TrainingSetBuilder.ViewCount)
                throw new InvalidOperationException($"GateBias must have {TrainingSetBuilder.ViewCount} entries.");
        }
    }

    public FusionModel CreateGlobalRanker() => FusionModel.FromLogits(GlobalLogits);

    public GatedFusionModel? CreateGatedRanker()
    {
        if (GateKind is null) return null;
        return GatedFusionModel.FromParameters(GateKind.Value, GateFeatureCount, GateWeight!, GateBias!);
    }

    public static string ComputeFileFingerprint(string path)
    {
        if (!File.Exists(path)) return "missing";
        var bytes = File.ReadAllBytes(path);
        var hash = System.Security.Cryptography.SHA256.HashData(bytes);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }
}

public sealed record LearnedWeightsHyperparameters(
    int Epochs,
    float LearningRate,
    float WeightDecay,
    int Patience,
    int Seed,
    string Loss);

public sealed record LearnedWeightsTrainingSummary(
    int BestEpoch,
    double BestValidationNdcg,
    double BestTrainLoss,
    int OptimizerSteps,
    int QueriesUsed,
    bool StoppedEarly);
