using Nivara.AutoDiff.Nn;
using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// Extension methods for attaching LoRA adapters to the supported Llama-family reference model.
/// </summary>
public static class LlamaLoraExtensions
{
    /// <summary>
    /// Attaches low-rank adapters to the projections named by canonical LoRA target names.
    /// Accepts the same target vocabulary used by <see cref="LoraAdapterArtifact"/>
    /// (<c>q</c>, <c>k</c>, <c>v</c>, <c>o</c>, <c>gate</c>, <c>up</c>, <c>down</c>, <c>ffn</c>).
    /// </summary>
    /// <param name="model">The reference model to attach adapters to.</param>
    /// <param name="targets">Canonical target names (e.g. from a loaded adapter manifest).</param>
    /// <param name="rank">Adapter rank.</param>
    /// <param name="alpha">Adapter scaling factor.</param>
    /// <returns>The created adapters, one per selected projection per layer.</returns>
    /// <remarks>
    /// Attachment only: this creates adapter modules on the reference model. Load weights with
    /// <see cref="LoraCpuApplier.Apply{TModel, TWeight}(IReadOnlyList{LoRALinear{TModel, TWeight}}, LoraAdapterArtifact, string?, IReadOnlyList{string}?)"/>.
    /// The reference model represents FFN adapters as a unit (<see cref="LlamaLoRATarget.FFN"/> = gate+up+down);
    /// requesting only part of the FFN trio is rejected.
    /// </remarks>
    public static IReadOnlyList<LoRALinear<TModel, TWeight>> AttachLora<TModel, TWeight>(
        this LlamaForCausalLM<TModel, TWeight> model,
        IReadOnlyList<string> targets,
        int rank,
        float alpha)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(targets);
        var parsed = ParseLoraTargets(targets);
        return model.AttachLora(parsed, rank, TModel.CreateChecked(alpha));
    }

    /// <summary>
    /// Attaches low-rank adapters described by a canonical LoRA adapter artifact.
    /// Reads targets, rank, and alpha from the artifact manifest; does not load adapter weights.
    /// </summary>
    /// <param name="model">The reference model to attach adapters to.</param>
    /// <param name="artifact">Loaded adapter artifact.</param>
    /// <returns>The created adapters, one per selected projection per layer.</returns>
    /// <remarks>
    /// Typical consumption: <c>var artifact = LoraAdapterIO.LoadAuto(path);</c>
    /// <c>var adapters = model.AttachLora(artifact);</c>
    /// <c>LoraCpuApplier.Apply(adapters, artifact);</c>
    /// </remarks>
    public static IReadOnlyList<LoRALinear<TModel, TWeight>> AttachLora<TModel, TWeight>(
        this LlamaForCausalLM<TModel, TWeight> model,
        LoraAdapterArtifact artifact)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(artifact);
        var targets = artifact.Manifest.Targets ?? throw new ArgumentException("Adapter manifest targets are missing.", nameof(artifact));
        return model.AttachLora(targets, artifact.Manifest.Rank, artifact.Manifest.Alpha);
    }

    static LlamaLoRATarget ParseLoraTargets(IReadOnlyList<string> targets)
    {
        var normalized = LoraAdapterIO.NormalizeTargets(targets);
        var result = LlamaLoRATarget.None;
        bool hasGate = false;
        bool hasUp = false;
        bool hasDown = false;
        bool hasFfn = false;

        foreach (var name in normalized)
        {
            switch (name)
            {
                case "q":
                    result |= LlamaLoRATarget.Q;
                    break;
                case "k":
                    result |= LlamaLoRATarget.K;
                    break;
                case "v":
                    result |= LlamaLoRATarget.V;
                    break;
                case "o":
                    result |= LlamaLoRATarget.O;
                    break;
                case "gate":
                    hasGate = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "up":
                    hasUp = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "down":
                    hasDown = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "ffn":
                    hasFfn = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                default:
                    throw new ArgumentException($"Unknown LoRA target '{name}'.", nameof(targets));
            }
        }

        if (!hasFfn && (hasGate || hasUp || hasDown) && !(hasGate && hasUp && hasDown))
            throw new ArgumentException("Partial FFN target selection is not supported by the reference model: specify gate,up,down together (or ffn).", nameof(targets));

        if (result == LlamaLoRATarget.None)
            throw new ArgumentException("At least one LoRA target must be specified.", nameof(targets));

        return result;
    }
}
