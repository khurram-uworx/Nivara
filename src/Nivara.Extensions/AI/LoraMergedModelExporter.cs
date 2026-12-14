using Nivara.AutoDiff.Nn;
using Nivara.IO;
using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// Merges LoRA adapters into a Llama-family base model and exports merged base weights as SafeTensors.
/// </summary>
/// <remarks>
/// Scope: promoted one-shot workflow for the supported Llama-family reference model path. The caller
/// loads the base model and provides a template tensor dictionary (keys/shapes/dtype matching the base
/// checkpoint). This helper applies the adapter, merges it into base weights, exports the merged state,
/// and writes a SafeTensors file.
/// </remarks>
public static class LoraMergedModelExporter
{
    /// <summary>
    /// Loads a LoRA adapter, applies and merges it into <paramref name="model"/>, then exports the merged
    /// base weights to a SafeTensors file.
    /// </summary>
    /// <typeparam name="TModel">Compute dtype.</typeparam>
    /// <typeparam name="TWeight">Weight/storage dtype (must match the template and SafeTensors writer support).</typeparam>
    /// <param name="model">Loaded base model to merge into.</param>
    /// <param name="adapterPath">Adapter path (.nva, PEFT directory/config, or GGUF) loadable by <see cref="LoraAdapterIO.LoadAuto"/>.</param>
    /// <param name="template">Base tensor template used to preserve key names and shapes.</param>
    /// <param name="outputPath">Destination SafeTensors file path.</param>
    /// <returns>The loaded adapter artifact.</returns>
    public static LoraAdapterArtifact SaveMergedSafeTensors<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        string adapterPath,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string outputPath)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterPath);
        var artifact = LoraAdapterIO.LoadAuto(adapterPath);
        SaveMergedSafeTensors(model, artifact, template, outputPath);
        return artifact;
    }

    /// <summary>
    /// Applies and merges a loaded LoRA adapter into <paramref name="model"/>, then exports the merged
    /// base weights to a SafeTensors file.
    /// </summary>
    /// <typeparam name="TModel">Compute dtype.</typeparam>
    /// <typeparam name="TWeight">Weight/storage dtype (must match the template and SafeTensors writer support).</typeparam>
    /// <param name="model">Loaded base model to merge into.</param>
    /// <param name="artifact">Loaded canonical LoRA adapter artifact.</param>
    /// <param name="template">Base tensor template used to preserve key names and shapes.</param>
    /// <param name="outputPath">Destination SafeTensors file path.</param>
    public static void SaveMergedSafeTensors<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        LoraAdapterArtifact artifact,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string outputPath)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(template);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

        var adapters = model.AttachLora(artifact);
        LoraCpuApplier.Apply(adapters, artifact);
        model.MergeAllAdapters();

        var merged = model.ExportToTensorDict(template);
        WriteSafeTensors(outputPath, merged);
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
