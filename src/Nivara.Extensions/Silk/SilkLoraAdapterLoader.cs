using Nivara.AI;
using System.Runtime.InteropServices;

namespace Nivara.Silk;

/// <summary>
/// Validates canonical LoRA adapter artifacts against Silk Llama-family layer expectations.
/// </summary>
public static class SilkLoraAdapterLoader
{
    /// <summary>Expected adapter slot shape for one model projection.</summary>
    public readonly record struct ExpectedSlot(int Layer, SilkLlamaLoRATarget Target, int InFeatures, int OutFeatures);

    /// <summary>Parsed A/B adapter matrices for one slot.</summary>
    public readonly record struct ParsedAdapter(float[] A, float[] B);

    /// <summary>
    /// Builds the expected slot list for the selected targets and model dimensions.
    /// </summary>
    public static IReadOnlyList<ExpectedSlot> BuildExpectedSlots(SilkLlamaLoRATarget targets, int numLayers, int hiddenDim, int qDim, int kvDim, int intermediateDim)
    {
        var slots = new List<ExpectedSlot>();
        for (int i = 0; i < numLayers; i++)
        {
            if (targets.HasFlag(SilkLlamaLoRATarget.Q)) slots.Add(new(i, SilkLlamaLoRATarget.Q, hiddenDim, qDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.K)) slots.Add(new(i, SilkLlamaLoRATarget.K, hiddenDim, kvDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.V)) slots.Add(new(i, SilkLlamaLoRATarget.V, hiddenDim, kvDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.O)) slots.Add(new(i, SilkLlamaLoRATarget.O, qDim, hiddenDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.Gate)) slots.Add(new(i, SilkLlamaLoRATarget.Gate, hiddenDim, intermediateDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.Up)) slots.Add(new(i, SilkLlamaLoRATarget.Up, hiddenDim, intermediateDim));
            if (targets.HasFlag(SilkLlamaLoRATarget.Down)) slots.Add(new(i, SilkLlamaLoRATarget.Down, intermediateDim, hiddenDim));
        }

        return slots;
    }

    /// <summary>
    /// Parses canonical target names into Silk target flags.
    /// </summary>
    public static SilkLlamaLoRATarget ParseTargets(string targets)
    {
        var normalized = LoraAdapterIO.ParseTargets(targets);
        return ParseNormalizedTargets(normalized);
    }

    /// <summary>
    /// Parses canonical target names into Silk target flags.
    /// </summary>
    public static SilkLlamaLoRATarget ParseTargets(IReadOnlyList<string> targets)
    {
        var normalized = LoraAdapterIO.NormalizeTargets(targets);
        return ParseNormalizedTargets(normalized);
    }

    static SilkLlamaLoRATarget ParseNormalizedTargets(IReadOnlyList<string> normalized)
    {
        var result = SilkLlamaLoRATarget.None;
        foreach (var part in normalized)
        {
            result |= part switch
            {
                "q" => SilkLlamaLoRATarget.Q,
                "k" => SilkLlamaLoRATarget.K,
                "v" => SilkLlamaLoRATarget.V,
                "o" => SilkLlamaLoRATarget.O,
                "gate" => SilkLlamaLoRATarget.Gate,
                "up" => SilkLlamaLoRATarget.Up,
                "down" => SilkLlamaLoRATarget.Down,
                "ffn" => SilkLlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{part}'. Expected q,k,v,o,gate,up,down,ffn.")
            };
        }

        if (result == SilkLlamaLoRATarget.None)
            result = SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V;

        return result;
    }

    /// <summary>
    /// Validates a loaded canonical adapter artifact against expected Silk slots and returns decoded A/B matrices.
    /// </summary>
    public static ParsedAdapter[] ValidateAndParse(LoraAdapterArtifact artifact, IReadOnlyList<ExpectedSlot> expected)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(expected);
        LoraAdapterIO.Validate(artifact);

        if (artifact.Slots.Count != expected.Count)
            throw new InvalidOperationException($"Adapter count mismatch: artifact has {artifact.Slots.Count}, model has {expected.Count}.");

        var parsed = new ParsedAdapter[expected.Count];
        for (int i = 0; i < expected.Count; i++)
        {
            var slot = artifact.Slots[i];
            var exp = expected[i];

            if (slot.Index != i)
                throw new InvalidOperationException($"Adapter index mismatch at position {i}: file index={slot.Index}.");

            if (slot.Layer != exp.Layer)
                throw new InvalidOperationException($"Adapter {i} layer mismatch: expected {exp.Layer}, got {slot.Layer}.");

            if (!string.Equals(slot.Target, TargetName(exp.Target), StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Adapter {i} target mismatch: expected {TargetName(exp.Target)}, got {slot.Target}.");

            if (slot.InFeatures != exp.InFeatures || slot.OutFeatures != exp.OutFeatures)
                throw new InvalidOperationException($"Adapter {i} shape mismatch.");

            if (slot.A.Length != exp.InFeatures * artifact.Manifest.Rank || slot.B.Length != artifact.Manifest.Rank * exp.OutFeatures)
                throw new InvalidOperationException($"Adapter {i} data length mismatch.");

            parsed[i] = new ParsedAdapter(slot.A.ToArray(), slot.B.ToArray());
        }

        return parsed;
    }

    static string TargetName(SilkLlamaLoRATarget target) => target switch
    {
        SilkLlamaLoRATarget.Q => "q",
        SilkLlamaLoRATarget.K => "k",
        SilkLlamaLoRATarget.V => "v",
        SilkLlamaLoRATarget.O => "o",
        SilkLlamaLoRATarget.Gate => "gate",
        SilkLlamaLoRATarget.Up => "up",
        SilkLlamaLoRATarget.Down => "down",
        _ => throw new ArgumentOutOfRangeException(nameof(target), target, "Unsupported single target.")
    };
}
