using Nivara.Silk;

namespace Nivara.Samples;

/// <summary>
/// Canonical quantization knob parsing/resolution for Nivara samples.
/// Keeps --quantization naming, env fallback, and validation semantics consistent across
/// NivaraChat, NivaraInference, and NivaraFineTuning (no silent fallback/drift).
/// </summary>
public static class QuantizationKnob
{
    public const string QuantizationOption = "--quantization";
    public const string QuantInt8AliasOption = "--quant-int8";
    public const string NoQuantInt8AliasOption = "--no-quant-int8";
    public const string EnvVarName = "NIVARA_QUANT_INT8";

    public static readonly string[] AllowedValues = ["none", "int8", "int4"];

    public static bool IsEnvInt8Enabled(string? envValue = null)
    {
        string? env = envValue ?? Environment.GetEnvironmentVariable(EnvVarName);
        return env is not null && (env == "1" || env.Equals("true", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// Parses a canonical --quantization value (none|int8|int4). Throws ArgumentException with a clear message on invalid input.
    /// Q4K is intentionally not a generic CLI value (GGUF-specific path).
    /// </summary>
    public static SilkWeightQuantization Parse(string value, string optionName = QuantizationOption)
    {
        ArgumentNullException.ThrowIfNull(value);
        var normalized = value.Trim().ToLowerInvariant();
        return normalized switch
        {
            "none" => SilkWeightQuantization.None,
            "int8" => SilkWeightQuantization.Int8Block32,
            "int4" => SilkWeightQuantization.Int4Block32,
            _ => throw new ArgumentException($"invalid value '{value}' for {optionName}. Expected: {string.Join(", ", AllowedValues)}.")
        };
    }

    /// <summary>
    /// Resolves quantization with canonical precedence:
    /// explicit --quantization > explicit --quant-int8/--no-quant-int8 alias > NIVARA_QUANT_INT8 env fallback > none.
    /// Explicit CLI wins over env (including explicit none).
    /// </summary>
    public static SilkWeightQuantization Resolve(
        string? quantizationValue,
        bool quantizationSpecified,
        bool? quantInt8AliasSpecified = null,
        string? envValue = null)
    {
        SilkWeightQuantization? explicitValue = null;
        if (quantizationSpecified)
        {
            if (quantizationValue is null)
                throw new ArgumentException($"missing value for {QuantizationOption}. Expected: {string.Join(", ", AllowedValues)}.");
            explicitValue = Parse(quantizationValue);
        }

        SilkWeightQuantization? aliasValue = quantInt8AliasSpecified switch
        {
            true => SilkWeightQuantization.Int8Block32,
            false => SilkWeightQuantization.None,
            null => null
        };

        if (explicitValue.HasValue && aliasValue.HasValue && explicitValue.Value != aliasValue.Value)
        {
            string aliasName = aliasValue.Value == SilkWeightQuantization.Int8Block32 ? QuantInt8AliasOption : NoQuantInt8AliasOption;
            throw new ArgumentException($"Conflicting quantization options: {QuantizationOption} {ToCliValue(explicitValue.Value)} and {aliasName} disagree. Specify only one.");
        }

        if (explicitValue.HasValue)
            return explicitValue.Value;
        if (aliasValue.HasValue)
            return aliasValue.Value;
        if (IsEnvInt8Enabled(envValue))
            return SilkWeightQuantization.Int8Block32;
        return SilkWeightQuantization.None;
    }

    public static string ToCliValue(SilkWeightQuantization quantization) => quantization switch
    {
        SilkWeightQuantization.None => "none",
        SilkWeightQuantization.Int8Block32 => "int8",
        SilkWeightQuantization.Int4Block32 => "int4",
        SilkWeightQuantization.Q4K => "q4k",
        _ => quantization.ToString()
    };

    public static void ValidateRequiresSilk(SilkWeightQuantization quantization, bool useSilk, string optionName = QuantizationOption)
    {
        if (quantization != SilkWeightQuantization.None && !useSilk)
            throw new ArgumentException($"{optionName} (non-none) requires --silk.");
    }

    public static void ValidateFineTuningScope(SilkWeightQuantization quantization, bool useSilk, string mode)
    {
        if (quantization == SilkWeightQuantization.None)
            return;

        if (!useSilk || mode != "ft-lora")
            throw new ArgumentException($"{QuantizationOption} / {QuantInt8AliasOption} / {EnvVarName} is supported only for --silk ft-lora in this path. No silent fallback to float or CPU quantization.");

        if (quantization is not SilkWeightQuantization.Int8Block32)
            throw new ArgumentException($"Fine-tuning Silk LoRA quantization supports only 'int8' (INT8 block-32) in this path. Got '{ToCliValue(quantization)}'. No silent fallback.");
    }

    public static void ValidateInferenceCpuQuantization(SilkWeightQuantization quantization)
    {
        if (quantization is SilkWeightQuantization.None or SilkWeightQuantization.Int8Block32)
            return;
        throw new ArgumentException($"CPU quantization supports only 'int8' (INT8 block-32) for this model path. Got '{ToCliValue(quantization)}'. Use --silk for int4, or no silent fallback.");
    }
}
