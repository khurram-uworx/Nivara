using Nivara.AutoDiff.Nn;
using Nivara.IO;
using System.Numerics;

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
        SaveMergedSafeTensors(model, artifact, template, outputPath, expectedBaseModelId, expectedTargets);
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

        var targets = artifact.Manifest.Targets ?? throw new InvalidOperationException("Adapter manifest targets are missing.");
        LoraAdapterIO.Validate(artifact, expectedBaseModelId, expectedTargets);
        model.EnsureNoAdaptersAttached();
        model.ValidateExportTemplate(template);

        var parsedTargets = LlamaLoraExtensions.ParseLoraTargets(targets);
        LlamaLoraExtensions.ValidateLoraArtifactForModel(model, artifact, parsedTargets);

        var adapters = model.AttachLora(parsedTargets, artifact.Manifest.Rank, TModel.CreateChecked(artifact.Manifest.Alpha));
        LoraCpuApplier.Apply(adapters, artifact, expectedBaseModelId, expectedTargets);
        model.MergeAllAdapters();

        var merged = model.ExportToTensorDict(template);
        WriteSafeTensors(outputPath, merged);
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
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (typeof(TWeight) == typeof(float))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (float[] Data, int[] Shape)>)(object)tensors);
            return;
        }

        if (typeof(TWeight) == typeof(Half))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (Half[] Data, int[] Shape)>)(object)tensors);
            return;
        }

        if (typeof(TWeight) == typeof(BFloat16))
        {
            SafeTensorsWriter.Write(outputPath, (Dictionary<string, (BFloat16[] Data, int[] Shape)>)(object)tensors);
            return;
        }

        throw new NotSupportedException(
            $"SafeTensors export for merged LoRA models supports float, Half, and BFloat16 weight tensors, but got '{typeof(TWeight).Name}'.");
    }
}
