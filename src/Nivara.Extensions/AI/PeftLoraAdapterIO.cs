using Nivara.IO;
using System.Globalization;
using System.Numerics;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Imports and exports Hugging Face PEFT LoRA adapters (safetensors) for Llama-family models.
/// </summary>
/// <remarks>
/// <para>Supported subset: <c>adapter_config.json</c> + <c>adapter_model.safetensors</c>, <c>peft_type=LORA</c>,
/// <c>bias=none</c>, target modules mapped to Nivara canonical targets (<c>q,k,v,o,gate,up,down</c>).</para>
/// <para>PEFT tensor shapes are transposed on import to Nivara layout: A <c>[r,in] -> [in,r]</c>, B <c>[out,r] -> [r,out]</c>.</para>
/// </remarks>
public static class PeftLoraAdapterIO
{
    const string ConfigFileName = "adapter_config.json";
    const string WeightsFileName = "adapter_model.safetensors";
    const string LegacyWeightsFileName = "adapter_model.bin";
    const string UnknownBaseModelId = "unknown";

    static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    /// <summary>
    /// Loads a PEFT LoRA adapter directory into a canonical Nivara LoRA adapter artifact.
    /// </summary>
    /// <param name="adapterDirectory">Directory containing <c>adapter_config.json</c> and <c>adapter_model.safetensors</c>.</param>
    /// <returns>The imported adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string adapterDirectory)
        => Load(adapterDirectory, requireBaseModelNameOrPath: false);

    /// <summary>
    /// Loads a PEFT LoRA adapter directory into a canonical Nivara LoRA adapter artifact.
    /// </summary>
    /// <param name="adapterDirectory">Directory containing <c>adapter_config.json</c> and <c>adapter_model.safetensors</c>.</param>
    /// <param name="requireBaseModelNameOrPath">When <see langword="true"/>, rejects adapters missing <c>base_model_name_or_path</c> (or using the unknown sentinel) to enforce provenance.</param>
    /// <returns>The imported adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string adapterDirectory, bool requireBaseModelNameOrPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterDirectory);
        if (!Directory.Exists(adapterDirectory))
            throw new DirectoryNotFoundException($"PEFT LoRA adapter directory not found: {adapterDirectory}");

        var configPath = Path.Combine(adapterDirectory, ConfigFileName);
        var weightsPath = Path.Combine(adapterDirectory, WeightsFileName);
        return Load(configPath, weightsPath, requireBaseModelNameOrPath);
    }

    /// <summary>
    /// Loads a PEFT LoRA adapter config + safetensors weights into a canonical Nivara LoRA adapter artifact.
    /// </summary>
    /// <param name="configPath">Path to <c>adapter_config.json</c>.</param>
    /// <param name="weightsPath">Path to <c>adapter_model.safetensors</c>.</param>
    /// <returns>The imported adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string configPath, string weightsPath)
        => Load(configPath, weightsPath, requireBaseModelNameOrPath: false);

    /// <summary>
    /// Loads a PEFT LoRA adapter config + safetensors weights into a canonical Nivara LoRA adapter artifact.
    /// </summary>
    /// <param name="configPath">Path to <c>adapter_config.json</c>.</param>
    /// <param name="weightsPath">Path to <c>adapter_model.safetensors</c>.</param>
    /// <param name="requireBaseModelNameOrPath">When <see langword="true"/>, rejects adapters missing <c>base_model_name_or_path</c> (or using the unknown sentinel) to enforce provenance.</param>
    /// <returns>The imported adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string configPath, string weightsPath, bool requireBaseModelNameOrPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(configPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(weightsPath);

        if (!File.Exists(configPath))
            throw new FileNotFoundException($"PEFT LoRA adapter config not found: {configPath}", configPath);
        if (!File.Exists(weightsPath))
        {
            var legacy = Path.Combine(Path.GetDirectoryName(configPath) ?? string.Empty, LegacyWeightsFileName);
            if (string.Equals(Path.GetFileName(weightsPath), WeightsFileName, StringComparison.OrdinalIgnoreCase) && File.Exists(legacy))
                throw new NotSupportedException($"PEFT LoRA adapter weights '{legacy}' use PyTorch .bin format, which is not supported. Provide '{WeightsFileName}'.");
            throw new FileNotFoundException($"PEFT LoRA adapter weights not found: {weightsPath}", weightsPath);
        }

        var config = ReadConfig(configPath);
        var (rank, alpha, targets, baseModelId) = ValidateConfig(config, configPath, requireBaseModelNameOrPath);

        var tensors = SafeTensorsReader.Read<float>(weightsPath);
        var slots = BuildSlots(tensors, targets, rank, weightsPath);

        var manifest = new LoraAdapterBundle
        {
            Format = LoraAdapterIO.FormatName,
            Kind = LoraAdapterIO.Kind,
            Version = LoraAdapterIO.Version,
            BaseModelId = baseModelId,
            Rank = rank,
            Alpha = alpha,
            Targets = targets,
            Slots = slots.Select((s, i) => new LoraAdapterSlot
            {
                Index = i,
                Layer = s.Layer,
                Target = s.Target,
                InFeatures = s.InFeatures,
                OutFeatures = s.OutFeatures,
                A = new LoraAdapterTensorEntry { DType = "float32", Shape = [s.InFeatures, rank] },
                B = new LoraAdapterTensorEntry { DType = "float32", Shape = [rank, s.OutFeatures] }
            }).ToList()
        };

        // Persist through the canonical writer so manifest block metadata matches payload exactly.
        var tempPath = Path.Combine(Path.GetTempPath(), $"nivara-peft-import-{Guid.NewGuid():N}.nva");
        try
        {
            LoraAdapterIO.Save(tempPath, baseModelId, rank, alpha, targets, slots);
            return LoraAdapterIO.Load(tempPath);
        }
        finally
        {
            try { if (File.Exists(tempPath)) File.Delete(tempPath); } catch { }
        }
    }

    /// <summary>
    /// Exports a canonical Nivara LoRA adapter artifact to a PEFT adapter directory (float32 weights).
    /// </summary>
    /// <param name="artifact">The canonical adapter artifact.</param>
    /// <param name="adapterDirectory">Destination directory (created if missing).</param>
    public static void Save(LoraAdapterArtifact artifact, string adapterDirectory)
        => Save(artifact, adapterDirectory, PeftLoraWeightDType.Float32);

    /// <summary>
    /// Exports a canonical Nivara LoRA adapter artifact to a PEFT adapter directory.
    /// </summary>
    /// <param name="artifact">The canonical adapter artifact.</param>
    /// <param name="adapterDirectory">Destination directory (created if missing).</param>
    /// <param name="weightDType">Weight dtype for <c>adapter_model.safetensors</c>. Float16 is ecosystem-friendly; Float32 is lossless for Nivara float32 adapters.</param>
    public static void Save(LoraAdapterArtifact artifact, string adapterDirectory, PeftLoraWeightDType weightDType)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterDirectory);
        LoraAdapterIO.Validate(artifact);
        ValidateArtifactForExport(artifact);

        Directory.CreateDirectory(adapterDirectory);

        var targets = LoraAdapterIO.NormalizeTargets(artifact.Manifest.Targets ?? []);
        var config = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["peft_type"] = "LORA",
            ["task_type"] = "CAUSAL_LM",
            ["base_model_name_or_path"] = artifact.Manifest.BaseModelId,
            ["r"] = artifact.Manifest.Rank,
            ["lora_alpha"] = artifact.Manifest.Alpha,
            ["lora_dropout"] = 0.0f,
            ["bias"] = "none",
            ["target_modules"] = targets.Select(ToPeftTargetName).ToArray(),
            ["fan_in_fan_out"] = false,
            ["modules_to_save"] = Array.Empty<string>(),
            ["inference_mode"] = true,
            ["use_rslora"] = false,
            ["revision"] = null
        };

        var configPath = Path.Combine(adapterDirectory, ConfigFileName);
        var configJson = JsonSerializer.Serialize(config, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(configPath, configJson);

        var weightsPath = Path.Combine(adapterDirectory, WeightsFileName);
        switch (weightDType)
        {
            case PeftLoraWeightDType.Float32:
                SafeTensorsWriter.Write(weightsPath, BuildExportTensors(artifact, static values => values));
                break;
            case PeftLoraWeightDType.Float16:
                SafeTensorsWriter.Write(weightsPath, BuildExportTensors(artifact, static values =>
                {
                    var converted = new Half[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        converted[i] = (Half)values[i];
                    return converted;
                }));
                break;
            case PeftLoraWeightDType.BFloat16:
                SafeTensorsWriter.Write(weightsPath, BuildExportTensors(artifact, static values =>
                {
                    var converted = new BFloat16[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        converted[i] = (BFloat16)values[i];
                    return converted;
                }));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(weightDType), weightDType, "Unsupported PEFT LoRA weight dtype.");
        }
    }

    static Dictionary<string, (T[] Data, int[] Shape)> BuildExportTensors<T>(LoraAdapterArtifact artifact, Func<float[], T[]> convert)
    {
        var tensors = new Dictionary<string, (T[] Data, int[] Shape)>(StringComparer.Ordinal);
        foreach (var slot in artifact.Slots.OrderBy(s => s.Index))
        {
            var module = ToPeftModuleName(slot.Target);
            var prefix = $"base_model.model.model.layers.{slot.Layer}.{module}";
            tensors[$"{prefix}.lora_A.weight"] = (convert(Transpose(slot.A, slot.InFeatures, artifact.Manifest.Rank)), [artifact.Manifest.Rank, slot.InFeatures]);
            tensors[$"{prefix}.lora_B.weight"] = (convert(Transpose(slot.B, artifact.Manifest.Rank, slot.OutFeatures)), [slot.OutFeatures, artifact.Manifest.Rank]);
        }

        return tensors;
    }

    static PeftLoraAdapterConfig ReadConfig(string configPath)
    {
        string json;
        try
        {
            json = File.ReadAllText(configPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            throw new InvalidOperationException($"Failed to read PEFT LoRA adapter config '{configPath}': {ex.Message}", ex);
        }

        PeftLoraAdapterConfig? config;
        try
        {
            config = JsonSerializer.Deserialize<PeftLoraAdapterConfig>(json, JsonOptions);
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Invalid PEFT LoRA adapter config JSON '{configPath}': {ex.Message}", ex);
        }

        return config ?? throw new InvalidOperationException($"PEFT LoRA adapter config '{configPath}' is empty.");
    }

    static (int Rank, float Alpha, string[] Targets, string BaseModelId) ValidateConfig(PeftLoraAdapterConfig config, string source, bool requireBaseModelNameOrPath)
    {
        if (!string.IsNullOrWhiteSpace(config.PeftType) && !string.Equals(config.PeftType, "LORA", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"Unsupported PEFT adapter type '{config.PeftType}' in '{source}'. Expected 'LORA'.");

        if (!string.IsNullOrWhiteSpace(config.Bias) && !string.Equals(config.Bias, "none", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"Unsupported PEFT LoRA bias mode '{config.Bias}' in '{source}'. Only bias='none' is supported.");

        if (config.ModulesToSave is { Count: > 0 } modulesToSave && modulesToSave.Any(m => !string.IsNullOrWhiteSpace(m)))
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' contains modules_to_save, which is not supported.");

        if (config.FanInFanOut == true)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' sets fan_in_fan_out=true, which is not supported.");

        if (config.UseRsLora == true)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' sets use_rslora=true, which is not supported.");

        // lora_dropout is a training-time regularization parameter; it has no effect during inference.
        // Real PEFT adapters (e.g. Ionio ecommerce-extraction, r=32) may carry non-zero dropout, so accept and ignore it.

        if (config.Rank is null || config.Rank.Value <= 0)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' has invalid rank '{config.Rank?.ToString(CultureInfo.InvariantCulture) ?? "<missing>"}'. Rank must be > 0.");

        var alpha = config.LoraAlpha ?? config.Alpha;
        if (alpha is null || !float.IsFinite(alpha.Value) || alpha.Value <= 0f)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' has invalid lora_alpha '{alpha?.ToString(CultureInfo.InvariantCulture) ?? "<missing>"}'. Alpha must be finite and > 0.");

        if (config.TargetModules is null || config.TargetModules.Count == 0)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' is missing target_modules.");

        var targets = NormalizeTargets(config.TargetModules, source);
        if (requireBaseModelNameOrPath && string.IsNullOrWhiteSpace(config.BaseModelNameOrPath))
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' is missing base_model_name_or_path. Provide the base model id/path in the adapter config, or load with requireBaseModelNameOrPath: false when provenance is intentionally unknown.");
        if (requireBaseModelNameOrPath && string.Equals(config.BaseModelNameOrPath?.Trim(), UnknownBaseModelId, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' uses the '{UnknownBaseModelId}' sentinel for base_model_name_or_path. Provide the base model id/path in the adapter config, or load with requireBaseModelNameOrPath: false when provenance is intentionally unknown.");
        var baseModelId = string.IsNullOrWhiteSpace(config.BaseModelNameOrPath) ? UnknownBaseModelId : config.BaseModelNameOrPath!;
        return (config.Rank.Value, alpha.Value, targets, baseModelId);
    }

    static string[] NormalizeTargets(IReadOnlyList<string> targets, string source)
        => LoraTargetMapping.NormalizePeftTargets(targets, source);

    static string NormalizeTargetName(string target)
        => LoraTargetMapping.NormalizePeftTargetName(target);

    static List<LoraAdapterSlotData> BuildSlots(Dictionary<string, (float[] Data, int[] Shape)> tensors, string[] targets, int rank, string source)
    {
        var parsed = new Dictionary<(int Layer, string Target, char Matrix), (float[] Data, int[] Shape, string Name)>();
        var unexpectedLoraTensors = new List<string>();

        foreach (var (name, value) in tensors)
        {
            if (!TryParseTensorKey(name, out var layer, out var target, out var matrix))
            {
                if (name.Contains("lora_", StringComparison.Ordinal))
                    unexpectedLoraTensors.Add(name);
                continue;
            }

            var key = (layer, target, matrix);
            if (!parsed.TryAdd(key, (value.Data, value.Shape, name)))
                throw new InvalidOperationException($"Duplicate PEFT LoRA tensor '{name}' for layer {layer} target '{target}' in '{source}'.");
        }

        if (unexpectedLoraTensors.Count > 0)
        {
            unexpectedLoraTensors.Sort(StringComparer.Ordinal);
            throw new InvalidOperationException(
                $"PEFT LoRA adapter '{source}' contains unsupported or unrecognized LoRA tensor(s): {string.Join(", ", unexpectedLoraTensors.Take(5))}. " +
                "Supported Llama-family targets are q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj.");
        }

        if (parsed.Count == 0)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' does not contain supported LoRA tensors.");

        var layers = parsed.Keys.Select(k => k.Layer).Distinct().OrderBy(x => x).ToArray();
        if (layers[0] != 0 || layers.Last() != layers.Length - 1)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' has non-contiguous layer indices [{string.Join(", ", layers)}]. Expected contiguous layers starting at 0.");

        var slots = new List<LoraAdapterSlotData>(layers.Length * targets.Length);
        int index = 0;
        foreach (var layer in layers)
        {
            foreach (var target in targets)
            {
                if (!parsed.TryGetValue((layer, target, 'A'), out var a))
                    throw new InvalidOperationException($"PEFT LoRA adapter '{source}' is missing lora_A.weight for layer {layer} target '{ToPeftTargetName(target)}'.");
                if (!parsed.TryGetValue((layer, target, 'B'), out var b))
                    throw new InvalidOperationException($"PEFT LoRA adapter '{source}' is missing lora_B.weight for layer {layer} target '{ToPeftTargetName(target)}'.");

                var (inFeatures, outFeatures) = ValidateAndInferShape(a, b, rank, layer, target, source);

                var aNivara = Transpose(a.Data, rank, inFeatures);      // PEFT [r, in] -> Nivara [in, r]
                var bNivara = Transpose(b.Data, outFeatures, rank);      // PEFT [out, r] -> Nivara [r, out]

                slots.Add(new LoraAdapterSlotData(index++, layer, target, inFeatures, outFeatures, aNivara, bNivara));
            }
        }

        // Reject tensors for targets not requested by config (no silent partial/extra load).
        var unexpectedTargets = parsed.Keys
            .Select(k => k.Target)
            .Distinct(StringComparer.Ordinal)
            .Where(t => !targets.Contains(t, StringComparer.Ordinal))
            .OrderBy(t => t, StringComparer.Ordinal)
            .ToArray();
        if (unexpectedTargets.Length > 0)
        {
            throw new InvalidOperationException(
                $"PEFT LoRA adapter '{source}' contains tensors for targets [{string.Join(", ", unexpectedTargets.Select(ToPeftTargetName))}] not declared in target_modules [{string.Join(", ", targets.Select(ToPeftTargetName))}].");
        }

        return slots;
    }

    static (int InFeatures, int OutFeatures) ValidateAndInferShape((float[] Data, int[] Shape, string Name) a, (float[] Data, int[] Shape, string Name) b, int rank, int layer, string target, string source)
    {
        if (a.Shape.Length != 2)
            throw new InvalidOperationException($"PEFT LoRA tensor '{a.Name}' in '{source}' must be rank-2 [r,in], got rank {a.Shape.Length}.");
        if (b.Shape.Length != 2)
            throw new InvalidOperationException($"PEFT LoRA tensor '{b.Name}' in '{source}' must be rank-2 [out,r], got rank {b.Shape.Length}.");

        if (a.Shape[0] != rank)
            throw new InvalidOperationException($"PEFT LoRA tensor '{a.Name}' in '{source}' has rank dimension {a.Shape[0]} but config rank is {rank}.");
        if (b.Shape[1] != rank)
            throw new InvalidOperationException($"PEFT LoRA tensor '{b.Name}' in '{source}' has rank dimension {b.Shape[1]} but config rank is {rank}.");

        var inFeatures = a.Shape[1];
        var outFeatures = b.Shape[0];
        if (inFeatures <= 0 || outFeatures <= 0)
            throw new InvalidOperationException($"PEFT LoRA tensor shapes for layer {layer} target '{ToPeftTargetName(target)}' in '{source}' are invalid.");

        var expectedA = checked(rank * inFeatures);
        var expectedB = checked(outFeatures * rank);
        if (a.Data.Length != expectedA)
            throw new InvalidOperationException($"PEFT LoRA tensor '{a.Name}' in '{source}' has data length {a.Data.Length} but expected {expectedA} for shape [{a.Shape[0]}, {a.Shape[1]}].");
        if (b.Data.Length != expectedB)
            throw new InvalidOperationException($"PEFT LoRA tensor '{b.Name}' in '{source}' has data length {b.Data.Length} but expected {expectedB} for shape [{b.Shape[0]}, {b.Shape[1]}].");

        return (inFeatures, outFeatures);
    }

    static bool TryParseTensorKey(string name, out int layer, out string target, out char matrix)
    {
        layer = -1;
        target = string.Empty;
        matrix = default;

        var parts = name.Split('.', StringSplitOptions.RemoveEmptyEntries);
        // Expected suffix: layers.{L}.{self_attn|mlp}.{proj}.lora_{A|B}.weight
        if (parts.Length < 7)
            return false;

        if (!string.Equals(parts[^1], "weight", StringComparison.Ordinal))
            return false;

        var matrixPart = parts[^2];
        if (string.Equals(matrixPart, "lora_A", StringComparison.Ordinal))
            matrix = 'A';
        else if (string.Equals(matrixPart, "lora_B", StringComparison.Ordinal))
            matrix = 'B';
        else
            return false;

        var proj = parts[^3];
        var moduleGroup = parts[^4];
        if (!int.TryParse(parts[^5], NumberStyles.Integer, CultureInfo.InvariantCulture, out layer) || layer < 0)
            return false;

        if (!string.Equals(parts[^6], "layers", StringComparison.OrdinalIgnoreCase))
            return false;

        if (!LoraTargetMapping.TryParsePeftTensorTarget(proj, moduleGroup, out var canonical))
            return false;

        // Accept common prefixes (base_model.model.model.layers..., model.layers..., layers...).
        // No extra unsupported tokens between "layers" and end were present by construction.
        target = canonical;
        return true;
    }

    static float[] Transpose(float[] source, int rows, int cols)
    {
        if (source.Length != checked(rows * cols))
            throw new InvalidOperationException($"Cannot transpose tensor: data length {source.Length} does not match shape [{rows}, {cols}].");

        var result = new float[source.Length];
        for (int r = 0; r < rows; r++)
        {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++)
                result[c * rows + r] = source[rowOffset + c];
        }

        return result;
    }

    static string ToPeftTargetName(string canonical) => LoraTargetMapping.ToPeftTargetName(canonical);

    static string ToPeftModuleName(string canonical) => LoraTargetMapping.ToPeftModuleName(canonical);

    static void ValidateArtifactForExport(LoraAdapterArtifact artifact)
    {
        var m = artifact.Manifest ?? throw new InvalidOperationException("PEFT LoRA export requires a manifest.");
        if (m.Rank <= 0)
            throw new InvalidOperationException("PEFT LoRA export requires rank > 0.");
        if (!float.IsFinite(m.Alpha) || m.Alpha <= 0f)
            throw new InvalidOperationException("PEFT LoRA export requires alpha > 0.");

        var targets = LoraAdapterIO.NormalizeTargets(m.Targets ?? []);
        if (artifact.Slots is null || artifact.Slots.Count == 0)
            throw new InvalidOperationException("PEFT LoRA export requires at least one slot.");
        if (m.Slots is null || m.Slots.Count != artifact.Slots.Count)
            throw new InvalidOperationException("PEFT LoRA export manifest slot count mismatch.");

        var seen = new HashSet<(int Layer, string Target)>();
        for (int i = 0; i < artifact.Slots.Count; i++)
        {
            var s = artifact.Slots[i] ?? throw new InvalidOperationException($"Adapter slot {i} is null.");
            if (s.Index != i)
                throw new InvalidOperationException($"Adapter slot index mismatch at position {i}: slot index={s.Index}.");
            if (s.Layer < 0)
                throw new InvalidOperationException($"Adapter slot {i} has invalid layer {s.Layer}.");
            var target = LoraAdapterIO.NormalizeTargets([s.Target]).Single();
            if (!targets.Contains(target, StringComparer.Ordinal))
                throw new InvalidOperationException($"Adapter slot {i} target '{s.Target}' is not declared in manifest targets.");
            if (!seen.Add((s.Layer, target)))
                throw new InvalidOperationException($"PEFT LoRA export found duplicate slot for layer {s.Layer} target '{target}'.");
            if (s.InFeatures <= 0 || s.OutFeatures <= 0)
                throw new InvalidOperationException($"Adapter slot {i} has invalid features in={s.InFeatures} out={s.OutFeatures}.");
            if (s.A is null || s.A.Length != checked(s.InFeatures * m.Rank))
                throw new InvalidOperationException($"Adapter slot {i} tensor A length mismatch.");
            if (s.B is null || s.B.Length != checked(m.Rank * s.OutFeatures))
                throw new InvalidOperationException($"Adapter slot {i} tensor B length mismatch.");
        }

        var layers = seen.Select(x => x.Layer).Distinct().OrderBy(x => x).ToArray();
        if (layers.Length == 0 || layers[0] != 0 || layers[^1] != layers.Length - 1)
            throw new InvalidOperationException($"PEFT LoRA export requires contiguous layer indices starting at 0. Found [{string.Join(", ", layers)}].");

        foreach (var layer in layers)
        {
            foreach (var target in targets)
            {
                if (!seen.Contains((layer, target)))
                    throw new InvalidOperationException(
                        $"PEFT LoRA export requires a slot for every declared target in every layer. Missing slot for layer {layer} target '{target}'.");
            }
        }
    }
}
