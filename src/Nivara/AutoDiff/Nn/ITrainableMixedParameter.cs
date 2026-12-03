using System.Numerics;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Non-generic view of a trainable mixed-dtype parameter pair: an authoritative
/// <typeparamref name="TModel"/> master and a synced native <c>TWeight</c> storage tensor.
/// Modules use this for enumeration, sync, freeze/unfreeze, and disposal without knowing the
/// native weight type at compile time.
/// </summary>
public interface ITrainableMixedParameter : IDisposable
{
    /// <summary>Gets the logical parameter name (used for module state identity).</summary>
    string Name { get; }

    /// <summary>Gets the parameter shape.</summary>
    int[] Shape { get; }

    /// <summary>Gets whether the parameter is currently frozen (no gradient tracking).</summary>
    bool IsFrozen { get; }

    /// <summary>Gets the compute/master element type.</summary>
    Type MasterDType { get; }

    /// <summary>Gets the native storage element type.</summary>
    Type NativeDType { get; }

    /// <summary>Gets the authoritative master parameter as an object.</summary>
    object MasterParameter { get; }

    /// <summary>Gets the native storage parameter as an object.</summary>
    object NativeParameter { get; }

    /// <summary>
    /// Narrows the authoritative master values into native storage. This is the allowed Tier A
    /// narrowing boundary; it must not be used for per-micrograd accumulation.
    /// </summary>
    void SyncNativeFromMaster();

    /// <summary>
    /// Sets gradient tracking for this trainable mixed parameter. When freezing, implementations
    /// must leave native storage consistent with the master.
    /// </summary>
    /// <param name="requiresGrad">Whether gradients should be tracked.</param>
    void SetRequiresGrad(bool requiresGrad);

    /// <summary>Disables gradient tracking and leaves native storage synced.</summary>
    void Freeze();

    /// <summary>Enables gradient tracking for the master parameter.</summary>
    void Unfreeze();
}
