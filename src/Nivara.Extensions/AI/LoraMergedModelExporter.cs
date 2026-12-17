using Nivara.AutoDiff.Nn;
using Nivara.IO;
using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Merges LoRA adapters into a Llama-family base model and exports merged base weights as SafeTensors.
/// </summary>
/// <remarks>
/// Scope: promoted one-shot workflow for the supported Llama-family reference model path. The caller
/// loads the base model and provides the actual base checkpoint tensor dictionary as the template.
/// The template must contain every model-owned tensor with its exact shape; template-only keys are
/// rejected except for <c>lm_head.weight</c> on a tied model, which is derived from the embedding
/// weights. Validation (dtype support, provenance, adapter/model compatibility, and template contract)
/// runs before the model is mutated. Merged export is single-shot: a model that already has adapters
/// attached or merged is rejected. After validation, the adapter is applied and merged and the merged
/// state is written to a SafeTensors file; a failure while writing the output leaves the model merged.
/// </remarks>
public static class LoraMergedModelExporter
{
    /// <summary>
    /// Loads a LoRA adapter, validates it and the export contract, applies and merges it into
    /// <paramref name="model"/>, then exports the merged base weights to a SafeTensors file.
    /// </summary>
    /// <typeparam name="TModel">Compute dtype.</typeparam>
    /// <typeparam name="TWeight">Weight/storage dtype (must match the template and SafeTensors writer support).</typeparam>
    /// <param name="model">Loaded base model to merge into.</param>
    /// <param name="adapterPath">Adapter path (.nva, PEFT directory/config, or GGUF) loadable by <see cref="LoraAdapterIO.LoadAuto"/>.</param>
    /// <param name="template">Base checkpoint tensor dictionary used to preserve key names and shapes.</param>
    /// <param name="outputPath">Destination SafeTensors file path.</param>
    /// <param name="expectedBaseModelId">Optional expected base model id validated against the adapter manifest.</param>
    /// <param name="expectedTargets">Optional expected canonical target names validated against the adapter manifest.</param>
    /// <returns>The loaded adapter artifact.</returns>
    public static LoraAdapterArtifact SaveMergedSafeTensors<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        string adapterPath,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string outputPath,
        string? expectedBaseModelId = null,
        IReadOnlyList<string>? expectedTargets = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(template);
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        EnsureSupportedWeightType<TWeight>();
        var artifact = LoraAdapterIO.LoadAuto(adapterPath);
        SaveMergedSafeTensorsCore(model, artifact, template, outputPath, expectedBaseModelId, expectedTargets,
            ResolveAdapterSourceName(adapterPath));
        return artifact;
    }

    /// <summary>
    /// Validates the export contract, applies and merges a loaded LoRA adapter into
    /// <paramref name="model"/>, then exports the merged base weights to a SafeTensors file.
    /// </summary>
    /// <typeparam name="TModel">Compute dtype.</typeparam>
    /// <typeparam name="TWeight">Weight/storage dtype (must match the template and SafeTensors writer support).</typeparam>
    /// <param name="model">Loaded base model to merge into.</param>
    /// <param name="artifact">Loaded canonical LoRA adapter artifact.</param>
    /// <param name="template">Base checkpoint tensor dictionary used to preserve key names and shapes.</param>
    /// <param name="outputPath">Destination SafeTensors file path.</param>
    /// <param name="expectedBaseModelId">Optional expected base model id validated against the adapter manifest.</param>
    /// <param name="expectedTargets">Optional expected canonical target names validated against the adapter manifest.</param>
    public static void SaveMergedSafeTensors<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        LoraAdapterArtifact artifact,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string outputPath,
        string? expectedBaseModelId = null,
        IReadOnlyList<string>? expectedTargets = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(template);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        EnsureSupportedWeightType<TWeight>();
        SaveMergedSafeTensorsCore(model, artifact, template, outputPath, expectedBaseModelId, expectedTargets,
            adapterSourceName: null);
    }

    static void SaveMergedSafeTensorsCore<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        LoraAdapterArtifact artifact,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string outputPath,
        string? expectedBaseModelId,
        IReadOnlyList<string>? expectedTargets,
        string? adapterSourceName)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var targets = artifact.Manifest.Targets ?? throw new InvalidOperationException("Adapter manifest targets are missing.");
        LoraAdapterIO.Validate(artifact, expectedBaseModelId, expectedTargets);
        model.EnsureNoAdaptersAttached();
        model.ValidateExportTemplate(template);

        var parsedTargets = LlamaLoraExtensions.ParseLoraTargets(targets);
        LlamaLoraExtensions.ValidateLoraArtifactForModel(model, artifact, parsedTargets);
        var metadata = BuildProvenanceMetadata(artifact, adapterSourceName);

        var adapters = model.AttachLora(parsedTargets, artifact.Manifest.Rank, TModel.CreateChecked(artifact.Manifest.Alpha));
        LoraCpuApplier.Apply(adapters, artifact, expectedBaseModelId, expectedTargets);
        model.MergeAllAdapters();

        var merged = model.ExportToTensorDict(template);
        WriteSafeTensors(outputPath, merged, metadata);
    }

    static string? ResolveAdapterSourceName(string adapterPath)
    {
        var trimmed = Path.TrimEndingDirectorySeparator(adapterPath);
        var name = Path.GetFileName(trimmed);
        return string.IsNullOrWhiteSpace(name) ? null : name;
    }

    static Dictionary<string, string> BuildProvenanceMetadata(LoraAdapterArtifact artifact, string? adapterSourceName)
    {
        var manifest = artifact.Manifest;
        var targets = LoraAdapterIO.NormalizeTargets(manifest.Targets ?? []);
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["nivara.provenance.kind"] = "lora_merged",
            ["nivara.provenance.version"] = "1",
            ["nivara.base_model_id"] = manifest.BaseModelId!,
            ["nivara.adapter.format"] = manifest.Format!,
            ["nivara.adapter.kind"] = manifest.Kind!,
            ["nivara.adapter.version"] = manifest.Version.ToString(CultureInfo.InvariantCulture),
            ["nivara.adapter.rank"] = manifest.Rank.ToString(CultureInfo.InvariantCulture),
            ["nivara.adapter.alpha"] = manifest.Alpha.ToString("R", CultureInfo.InvariantCulture),
            ["nivara.adapter.targets"] = JsonSerializer.Serialize(targets),
            ["nivara.adapter.content_sha256"] = ComputeAdapterContentSha256(artifact, targets),
        };
        if (!string.IsNullOrWhiteSpace(adapterSourceName))
            metadata["nivara.adapter.source"] = adapterSourceName;
        return metadata;
    }

    static string ComputeAdapterContentSha256(LoraAdapterArtifact artifact, string[] targets)
    {
        var manifest = artifact.Manifest;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, "nivara.lora_adapter.content.v1");
        AppendString(hash, manifest.Format!);
        AppendString(hash, manifest.Kind!);
        AppendInt32(hash, manifest.Version);
        AppendString(hash, manifest.BaseModelId!);
        AppendInt32(hash, manifest.Rank);
        AppendFloat(hash, manifest.Alpha);
        AppendInt32(hash, targets.Length);
        foreach (string target in targets)
            AppendString(hash, target);

        AppendInt32(hash, artifact.Slots.Count);
        foreach (var slot in artifact.Slots)
        {
            AppendInt32(hash, slot.Index);
            AppendInt32(hash, slot.Layer);
            AppendString(hash, LoraAdapterIO.NormalizeTargets([slot.Target])[0]);
            AppendInt32(hash, slot.InFeatures);
            AppendInt32(hash, slot.OutFeatures);
            AppendFloats(hash, slot.A);
            AppendFloats(hash, slot.B);
        }

        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    static void AppendString(IncrementalHash hash, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        AppendInt32(hash, bytes.Length);
        hash.AppendData(bytes);
    }

    static void AppendInt32(IncrementalHash hash, int value)
    {
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        hash.AppendData(buffer);
    }

    static void AppendFloat(IncrementalHash hash, float value)
    {
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, BitConverter.SingleToInt32Bits(value));
        hash.AppendData(buffer);
    }

    static void AppendFloats(IncrementalHash hash, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty)
            return;
        if (BitConverter.IsLittleEndian)
        {
            hash.AppendData(MemoryMarshal.AsBytes(values));
            return;
        }

        foreach (float value in values)
            AppendFloat(hash, value);
    }

    static void EnsureSupportedWeightType<TWeight>()
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (typeof(TWeight) == typeof(float) || typeof(TWeight) == typeof(Half) || typeof(TWeight) == typeof(BFloat16))
            return;

        throw new NotSupportedException(
            $"SafeTensors export for merged LoRA models supports float, Half, and BFloat16 weight tensors, but got '{typeof(TWeight).Name}'.");
    }

    static void WriteSafeTensors<TWeight>(
        string outputPath,
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (typeof(TWeight) == typeof(float))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (float[] Data, int[] Shape)>)(object)tensors, metadata);
            return;
        }

        if (typeof(TWeight) == typeof(Half))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (Half[] Data, int[] Shape)>)(object)tensors, metadata);
            return;
        }

        if (typeof(TWeight) == typeof(BFloat16))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (BFloat16[] Data, int[] Shape)>)(object)tensors, metadata);
            return;
        }

        throw new NotSupportedException(
            $"SafeTensors export for merged LoRA models supports float, Half, and BFloat16 weight tensors, but got '{typeof(TWeight).Name}'.");
    }
}
