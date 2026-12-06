using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// Represents laya head layer.
/// </summary>
public sealed class LayaHeadLayer<T> : LayaHeadLayer<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="LayaHeadLayer{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="intermediateSize">The intermediate size.</param>
    /// <param name="numHeads">The num heads.</param>
    /// <param name="eps">The eps.</param>
    public LayaHeadLayer(int hiddenSize, int intermediateSize, int numHeads, float eps)
        : base(hiddenSize, intermediateSize, numHeads, eps) { }
}

/// <summary>
/// Represents laya decision head.
/// </summary>
public sealed class LayaDecisionHead<T> : LayaDecisionHead<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="LayaDecisionHead{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="headLayerCount">The head layer count.</param>
    /// <param name="actClassCount">The act class count.</param>
    /// <param name="eps">The eps.</param>
    public LayaDecisionHead(int hiddenSize, int headLayerCount = 2, int actClassCount = 2, float eps = 1e-5f)
        : base(hiddenSize, headLayerCount, actClassCount, eps) { }
}
