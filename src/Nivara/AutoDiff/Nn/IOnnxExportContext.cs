using System.Numerics;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Minimal ONNX export context used by <see cref="Module{T}"/> implementations to emit
/// nodes into a graph without taking a dependency on the ONNX protobuf layer in core.
/// </summary>
/// <typeparam name="T">The numeric type used by exported module parameters and activations.</typeparam>
public interface IOnnxExportContext<T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Exports a linear module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The linear module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Linear(string inputName, Linear<T> module);

    /// <summary>
    /// Exports a linear module with a distinct weight type and returns the output tensor name.
    /// </summary>
    /// <typeparam name="TWeight">The weight type used by the module.</typeparam>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The linear module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Linear<TWeight>(string inputName, Linear<T, TWeight> module)
        where TWeight : struct, IFloatingPointIeee754<TWeight>;

    /// <summary>
    /// Exports a 1D convolution module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The convolution module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Conv1d(string inputName, Conv1d<T> module);

    /// <summary>
    /// Exports a 2D convolution module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The convolution module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Conv2d(string inputName, Conv2d<T> module);

    /// <summary>
    /// Exports an embedding module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The embedding module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Embedding(string inputName, Embedding<T> module);

    /// <summary>
    /// Exports an embedding module with a distinct weight type and returns the output tensor name.
    /// </summary>
    /// <typeparam name="TWeight">The weight type used by the module.</typeparam>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The embedding module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Embedding<TWeight>(string inputName, Embedding<T, TWeight> module)
        where TWeight : struct, IFloatingPointIeee754<TWeight>;

    /// <summary>
    /// Exports a 1D batch normalization module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The batch normalization module to export.</param>
    /// <returns>The output tensor name.</returns>
    string BatchNorm1d(string inputName, BatchNorm1d<T> module);

    /// <summary>
    /// Exports a 2D batch normalization module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The batch normalization module to export.</param>
    /// <param name="n">Optional batch dimension size.</param>
    /// <param name="h">Optional height dimension size.</param>
    /// <param name="w">Optional width dimension size.</param>
    /// <returns>The output tensor name.</returns>
    string BatchNorm2d(string inputName, BatchNorm2d<T> module, int? n = null, int? h = null, int? w = null);

    /// <summary>
    /// Exports a layer normalization module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The layer normalization module to export.</param>
    /// <returns>The output tensor name.</returns>
    string LayerNorm(string inputName, LayerNorm<T> module);

    /// <summary>
    /// Exports an RMS normalization module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The RMS normalization module to export.</param>
    /// <returns>The output tensor name.</returns>
    string RMSNorm(string inputName, RMSNorm<T> module);

    /// <summary>
    /// Exports a transformer block module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The transformer block module to export.</param>
    /// <param name="sequenceLength">The sequence length used by the export.</param>
    /// <returns>The output tensor name.</returns>
    string TransformerBlock(string inputName, TransformerBlock<T> module, int sequenceLength);

    /// <summary>
    /// Exports a multi-head attention module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The multi-head attention module to export.</param>
    /// <returns>The output tensor name.</returns>
    string MultiheadAttention(string inputName, MultiheadAttention<T> module);

    /// <summary>
    /// Exports a sequential module and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="module">The sequential module to export.</param>
    /// <returns>The output tensor name.</returns>
    string Sequential(string inputName, Sequential<T> module);

    /// <summary>
    /// Exports a ReLU activation and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <returns>The output tensor name.</returns>
    string Relu(string inputName);

    /// <summary>
    /// Exports a GELU activation and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <returns>The output tensor name.</returns>
    string Gelu(string inputName);

    /// <summary>
    /// Exports a sigmoid activation and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <returns>The output tensor name.</returns>
    string Sigmoid(string inputName);

    /// <summary>
    /// Exports a tanh activation and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <returns>The output tensor name.</returns>
    string Tanh(string inputName);

    /// <summary>
    /// Exports an element-wise addition and returns the output tensor name.
    /// </summary>
    /// <param name="left">The left input tensor name.</param>
    /// <param name="right">The right input tensor name.</param>
    /// <returns>The output tensor name.</returns>
    string Add(string left, string right);

    /// <summary>
    /// Exports an axis transposition and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="perm">The permutation of axes.</param>
    /// <returns>The output tensor name.</returns>
    string TransposeAxes(string inputName, int[] perm);

    /// <summary>
    /// Exports a reshape operation and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="newShape">The target shape.</param>
    /// <returns>The output tensor name.</returns>
    string Reshape(string inputName, int[] newShape);

    /// <summary>
    /// Exports a concatenation operation and returns the output tensor name.
    /// </summary>
    /// <param name="inputNames">The input tensor names.</param>
    /// <param name="axis">The axis along which to concatenate.</param>
    /// <returns>The output tensor name.</returns>
    string Concat(string[] inputNames, int axis);

    /// <summary>
    /// Exports a mean reduction and returns the output tensor name.
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="axes">The axes to reduce.</param>
    /// <param name="keepDims">Whether to keep reduced dimensions.</param>
    /// <returns>The output tensor name.</returns>
    string ReduceMean(string inputName, int[] axes, bool keepDims = false);
}
