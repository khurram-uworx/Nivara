using System.Numerics;

namespace Nivara.AutoDiff.Serialization;

/// <summary>
/// A snapshot of a model and optimizer state at a point in training, produced by
/// <see cref="ModelSerializer.LoadCheckpoint{T}"/>.
/// </summary>
public sealed class Checkpoint<T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>Gets the checkpoint format version.</summary>
    public int Version { get; init; } = 1;

    /// <summary>Gets the model compute dtype name recorded in the checkpoint.</summary>
    public string ModelDType { get; init; } = typeof(T).Name;

    /// <summary>The epoch recorded at save time.</summary>
    public int Epoch { get; init; }

    /// <summary>The loss recorded at save time.</summary>
    public double Loss { get; init; }

    /// <summary>The model parameters keyed by logical name.</summary>
    public IReadOnlyDictionary<string, ParameterData<T>> Parameters { get; init; }
        = new Dictionary<string, ParameterData<T>>();

    /// <summary>The optimizer state buffers keyed by name.</summary>
    public IReadOnlyDictionary<string, T[]> OptimizerState { get; init; }
        = new Dictionary<string, T[]>();
}

/// <summary>Serialized shape, values, and metadata for a single model parameter.</summary>
public sealed class ParameterData<T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>The parameter's tensor shape.</summary>
    public int[] Shape { get; init; } = [];

    /// <summary>The parameter's element values.</summary>
    public T[] Values { get; init; } = [];

    /// <summary>The element dtype name for <see cref="Values"/>.</summary>
    public string DType { get; init; } = typeof(T).Name;

    /// <summary>
    /// The parameter role: <c>parameter</c> for ordinary same-T parameters or
    /// <c>trainableMixedMaster</c> for a Tier A trainable mixed master parameter.
    /// </summary>
    public string Role { get; init; } = "parameter";

    /// <summary>Whether the parameter requires gradients.</summary>
    public bool RequiresGrad { get; init; } = true;

    /// <summary>Optional synced native storage for a trainable mixed master parameter.</summary>
    public NativeParameterData? Native { get; init; }
}

/// <summary>Serialized native storage for a Tier A trainable mixed parameter.</summary>
public sealed class NativeParameterData
{
    /// <summary>The native tensor shape.</summary>
    public int[] Shape { get; init; } = [];

    /// <summary>The native storage dtype name.</summary>
    public string DType { get; init; } = "";

    /// <summary>Whether the native tensor requires gradients (normally false).</summary>
    public bool RequiresGrad { get; init; }

    /// <summary>The base64-encoded binary payload.</summary>
    public string Data { get; init; } = "";
}
