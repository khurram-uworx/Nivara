using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// Represents modern bert attention.
/// </summary>
public sealed class ModernBertAttention<T> : ModernBertAttention<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="ModernBertAttention{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="ropeTheta">The rope theta.</param>
    public ModernBertAttention(ModernBertConfig config, float ropeTheta) : base(config, ropeTheta) { }
}

/// <summary>
/// Represents modern bert mlp.
/// </summary>
public sealed class ModernBertMlp<T> : ModernBertMlp<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="ModernBertMlp{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    public ModernBertMlp(ModernBertConfig config) : base(config) { }
}

/// <summary>
/// Represents modern bert layer.
/// </summary>
public sealed class ModernBertLayer<T> : ModernBertLayer<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="ModernBertLayer{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="layerIndex">The layer index.</param>
    public ModernBertLayer(ModernBertConfig config, int layerIndex) : base(config, layerIndex) { }
}

/// <summary>
/// Represents modern bert encoder.
/// </summary>
public sealed class ModernBertEncoder<T> : ModernBertEncoder<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="ModernBertEncoder{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    public ModernBertEncoder(ModernBertConfig config) : base(config) { }
}
