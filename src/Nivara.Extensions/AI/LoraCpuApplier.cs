using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;

namespace Nivara.AI;

/// <summary>
/// Applies canonical LoRA adapter artifacts to CPU <see cref="LoRALinear{TModel, TWeight}"/> adapters.
/// </summary>
public static class LoraCpuApplier
{
    /// <summary>
    /// Loads and applies a canonical LoRA adapter artifact to attached mixed-dtype adapters.
    /// </summary>
    /// <param name="adapters">Adapters in the same order as the artifact slots.</param>
    /// <param name="artifactPath">Path to the canonical LoRA adapter artifact.</param>
    /// <param name="expectedBaseModelId">Optional expected base model id.</param>
    /// <param name="expectedTargets">Optional expected canonical targets.</param>
    /// <returns>The loaded artifact.</returns>
    public static LoraAdapterArtifact Apply<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        string artifactPath,
        string? expectedBaseModelId = null,
        IReadOnlyList<string>? expectedTargets = null)
        where TModel : struct, System.Numerics.IFloatingPointIeee754<TModel>
        where TWeight : struct, System.Numerics.IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(adapters);
        var artifact = LoraAdapterIO.Load(artifactPath);
        Apply(adapters, artifact, expectedBaseModelId, expectedTargets);
        return artifact;
    }

    /// <summary>
    /// Applies a loaded canonical LoRA adapter artifact to attached mixed-dtype adapters.
    /// </summary>
    /// <param name="adapters">Adapters in the same order as the artifact slots.</param>
    /// <param name="artifact">Loaded adapter artifact.</param>
    /// <param name="expectedBaseModelId">Optional expected base model id.</param>
    /// <param name="expectedTargets">Optional expected canonical targets.</param>
    public static void Apply<TModel, TWeight>(
        IReadOnlyList<LoRALinear<TModel, TWeight>> adapters,
        LoraAdapterArtifact artifact,
        string? expectedBaseModelId = null,
        IReadOnlyList<string>? expectedTargets = null)
        where TModel : struct, System.Numerics.IFloatingPointIeee754<TModel>
        where TWeight : struct, System.Numerics.IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(adapters);
        ArgumentNullException.ThrowIfNull(artifact);
        LoraAdapterIO.Validate(artifact, expectedBaseModelId, expectedTargets);

        if (artifact.Slots.Count != adapters.Count)
            throw new InvalidOperationException($"Adapter count mismatch: artifact has {artifact.Slots.Count}, model has {adapters.Count}.");

        for (int i = 0; i < adapters.Count; i++)
        {
            var slot = artifact.Slots[i];
            var adapter = adapters[i] ?? throw new InvalidOperationException($"Adapter {i} is null.");

            if (adapter.Rank != artifact.Manifest.Rank)
                throw new InvalidOperationException($"Adapter rank mismatch at slot {i}: artifact rank={artifact.Manifest.Rank}, model rank={adapter.Rank}.");

            var expectedAlpha = TModel.CreateChecked(artifact.Manifest.Alpha);
            if (!TModel.IsFinite(expectedAlpha) || expectedAlpha <= TModel.Zero || TModel.Abs(expectedAlpha - adapter.Alpha) > TModel.CreateChecked(1e-6f))
                throw new InvalidOperationException($"Adapter alpha mismatch at slot {i}: artifact alpha={artifact.Manifest.Alpha}, model alpha={adapter.Alpha}.");

            var inFeatures = adapter.Base.InFeatures;
            var outFeatures = adapter.Base.OutFeatures;
            if (slot.InFeatures != inFeatures || slot.OutFeatures != outFeatures)
                throw new InvalidOperationException($"Adapter {i} feature mismatch: artifact in/out={slot.InFeatures}/{slot.OutFeatures}, model in/out={inFeatures}/{outFeatures}.");

            if (slot.A.Length != adapter.A.Tensor.Length || slot.B.Length != adapter.B.Tensor.Length)
                throw new InvalidOperationException($"Adapter {i} data length mismatch.");

            adapter.A.Tensor = ReverseGradTensor<TModel>.FromMatrix(ToTypedArray<TModel>(slot.A), adapter.A.Tensor.Shape[0], adapter.A.Tensor.Shape[1], requiresGrad: true);
            adapter.B.Tensor = ReverseGradTensor<TModel>.FromMatrix(ToTypedArray<TModel>(slot.B), adapter.B.Tensor.Shape[0], adapter.B.Tensor.Shape[1], requiresGrad: true);
        }
    }

    /// <summary>
    /// Merges all attached adapters into their base weights.
    /// </summary>
    public static void MergeAll<TModel, TWeight>(IReadOnlyList<LoRALinear<TModel, TWeight>> adapters)
        where TModel : struct, System.Numerics.IFloatingPointIeee754<TModel>
        where TWeight : struct, System.Numerics.IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(adapters);
        foreach (var adapter in adapters)
        {
            if (adapter is null) continue;
            if (!adapter.IsMerged)
                adapter.Merge();
        }
    }

    static T[] ToTypedArray<T>(float[] source) where T : struct, System.Numerics.IFloatingPointIeee754<T>
    {
        if (typeof(T) == typeof(float))
            return (T[])(object)source.ToArray();

        var result = new T[source.Length];
        for (int i = 0; i < source.Length; i++)
            result[i] = T.CreateChecked(source[i]);
        return result;
    }
}
