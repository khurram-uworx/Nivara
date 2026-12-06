using Nivara.Primitives;
using Nivara.Tensors;
using System.Buffers;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Nivara.AutoDiff.Operations;

/// <summary>
/// Pure span-in/span-out numerical kernels for the AutoDiff domain.
/// ADR-001: the AutoDiff domain is non-nullable, so these kernels perform no
/// null checks, no mask propagation, and reference no columnar types.
/// Kernels are vectorized through generic <see cref="TensorPrimitives"/>
/// overloads; scalar loops are used only where no platform primitive maps
/// (erf-based GELU, row-reduction gradients).
/// </summary>
internal static class GradKernels
{
    // ═══════════════════════════════════════════════════════════════
    //  Activations
    // ═══════════════════════════════════════════════════════════════

    public static void Sigmoid<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Sigmoid(input, output);
    }

    public static void SigmoidGradient<T>(ReadOnlySpan<T> sigmoidOutput, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (sigmoidOutput.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        TensorPrimitives.Subtract(T.One, sigmoidOutput, output);
        TensorPrimitives.Multiply(output, sigmoidOutput, output);
        TensorPrimitives.Multiply(output, gradOutput, output);
    }

    public static void Tanh<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Tanh(input, output);
    }

    public static void TanhGradient<T>(ReadOnlySpan<T> tanhOutput, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (tanhOutput.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        TensorPrimitives.Multiply(tanhOutput, tanhOutput, output);
        TensorPrimitives.Subtract(T.One, output, output);
        TensorPrimitives.Multiply(output, gradOutput, output);
    }

    public static void Relu<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Max(input, T.Zero, output);
    }

    public static void ReluGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        for (int i = 0; i < input.Length; i++)
            output[i] = input[i] > T.Zero ? gradOutput[i] : T.Zero;
    }

    public static void LeakyRelu<T>(ReadOnlySpan<T> input, T negativeSlope, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        for (int i = 0; i < input.Length; i++)
            output[i] = input[i] > T.Zero ? input[i] : negativeSlope * input[i];
    }

    public static void LeakyReluGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, T negativeSlope, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        for (int i = 0; i < input.Length; i++)
            output[i] = input[i] > T.Zero ? gradOutput[i] : negativeSlope * gradOutput[i];
    }

    public static void Gelu<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        T sqrt2OverPi = T.CreateChecked(0.7978845608028654);
        T coeff = T.CreateChecked(0.044715);
        T half = T.CreateChecked(0.5);
        int n = input.Length;
        var x3Arr = ArrayPool<T>.Shared.Rent(n);
        var innerArr = ArrayPool<T>.Shared.Rent(n);
        try
        {
            var x3 = x3Arr.AsSpan(0, n);
            var inner = innerArr.AsSpan(0, n);
            TensorPrimitives.Multiply(input, input, x3);
            TensorPrimitives.Multiply(x3, input, x3);
            TensorPrimitives.MultiplyAdd(x3, coeff, input, inner);
            TensorPrimitives.Multiply(inner, sqrt2OverPi, inner);
            TensorPrimitives.Tanh(inner, output);
            TensorPrimitives.Add(output, T.One, output);
            TensorPrimitives.Multiply(input, half, inner);
            TensorPrimitives.Multiply(inner, output, output);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(x3Arr);
            ArrayPool<T>.Shared.Return(innerArr);
        }
    }

    public static void GeluGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        T sqrt2OverPi = T.CreateChecked(0.7978845608028654);
        T coeff = T.CreateChecked(0.044715);
        T half = T.CreateChecked(0.5);
        T one = T.One;
        T threeCoeff = T.CreateChecked(3) * coeff;
        int n = input.Length;
        var buf1Arr = ArrayPool<T>.Shared.Rent(n);
        var buf2Arr = ArrayPool<T>.Shared.Rent(n);
        var buf3Arr = ArrayPool<T>.Shared.Rent(n);
        try
        {
            var buf1 = buf1Arr.AsSpan(0, n);
            var buf2 = buf2Arr.AsSpan(0, n);
            var buf3 = buf3Arr.AsSpan(0, n);

            TensorPrimitives.Multiply(input, input, buf1);
            TensorPrimitives.Multiply(buf1, input, buf2);

            TensorPrimitives.MultiplyAdd(buf2, coeff, input, buf3);
            TensorPrimitives.Multiply(buf3, sqrt2OverPi, buf3);

            TensorPrimitives.Tanh(buf3, output);

            TensorPrimitives.Multiply(output, output, buf3);
            TensorPrimitives.Negate(buf3, buf3);
            TensorPrimitives.Add(buf3, one, buf3);

            TensorPrimitives.Multiply(buf1, threeCoeff, buf1);
            TensorPrimitives.Add(buf1, one, buf1);
            TensorPrimitives.Multiply(buf1, sqrt2OverPi, buf1);

            TensorPrimitives.Multiply(input, buf3, buf2);
            TensorPrimitives.Multiply(buf2, buf1, buf2);
            TensorPrimitives.Multiply(buf2, half, buf2);

            TensorPrimitives.Add(output, one, buf3);
            TensorPrimitives.Multiply(buf3, half, buf3);

            TensorPrimitives.Add(buf3, buf2, buf1);
            TensorPrimitives.Multiply(buf1, gradOutput, output);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(buf1Arr);
            ArrayPool<T>.Shared.Return(buf2Arr);
            ArrayPool<T>.Shared.Return(buf3Arr);
        }
    }

    public static void Silu<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Sigmoid(input, output);
        TensorPrimitives.Multiply(input, output, output);
    }

    public static void SiluGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        int n = input.Length;
        var sigArr = ArrayPool<T>.Shared.Rent(n);
        try
        {
            var sig = sigArr.AsSpan(0, n);
            // d/dx silu(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
            TensorPrimitives.Sigmoid(input, sig);
            TensorPrimitives.Negate(sig, output);
            TensorPrimitives.Add(output, T.One, output);
            TensorPrimitives.Multiply(output, input, output);
            TensorPrimitives.Add(output, T.One, output);
            TensorPrimitives.Multiply(output, sig, output);
            TensorPrimitives.Multiply(output, gradOutput, output);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(sigArr);
        }
    }

    public static void GeluExact<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        T invSqrt2 = T.CreateChecked(0.7071067811865475);
        for (int i = 0; i < input.Length; i++)
        {
            T v = input[i];
            output[i] = T.CreateChecked(0.5) * v * (T.One + Erf(v * invSqrt2));
        }
    }

    public static void GeluExactGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        T invSqrt2 = T.CreateChecked(0.7071067811865475);
        T invSqrt2Pi = T.CreateChecked(0.3989422804014327);
        for (int i = 0; i < input.Length; i++)
        {
            T v = input[i];
            T cdf = T.CreateChecked(0.5) * (T.One + Erf(v * invSqrt2));
            T pdf = T.Exp(-T.CreateChecked(0.5) * v * v) * invSqrt2Pi;
            output[i] = (cdf + v * pdf) * gradOutput[i];
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  Rotary position embeddings (RoPE)
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Performs the half-split rotary rotation (HF <c>rotate_half</c>) for a single position.
    /// cos/sin hold <c>headDim/2</c> values each, one per frequency index <c>i</c>; index
    /// <c>i</c> pairs columns <c>i</c> and <c>i + headDim/2</c>.
    /// </summary>
    public static void RotaryForward<T>(ReadOnlySpan<T> x, ReadOnlySpan<T> cos, ReadOnlySpan<T> sin, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (x.Length != output.Length) throw new ArgumentException("Input and output spans must match length.");
        if (cos.Length != sin.Length || cos.Length * 2 != x.Length)
            throw new ArgumentException("cos/sin must each hold headDim/2 values matching half the input width.");
        for (int i = 0; i < cos.Length; i++)
        {
            int i0 = i;
            int i1 = i + cos.Length;
            T c = cos[i];
            T s = sin[i];
            T x0 = x[i0];
            T x1 = x[i1];
            output[i0] = x0 * c - x1 * s;
            output[i1] = x0 * s + x1 * c;
        }
    }

    /// <summary>
    /// Backward through the half-split rotary rotation (HF <c>rotate_half</c>) for a single
    /// position.
    /// </summary>
    public static void RotaryBackward<T>(ReadOnlySpan<T> gradOut, ReadOnlySpan<T> cos, ReadOnlySpan<T> sin, Span<T> gradX)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (gradOut.Length != gradX.Length) throw new ArgumentException("Gradient spans must match length.");
        if (cos.Length != sin.Length || cos.Length * 2 != gradOut.Length)
            throw new ArgumentException("cos/sin must each hold headDim/2 values matching half the input width.");
        for (int i = 0; i < cos.Length; i++)
        {
            int i0 = i;
            int i1 = i + cos.Length;
            T c = cos[i];
            T s = sin[i];
            T go0 = gradOut[i0];
            T go1 = gradOut[i1];
            gradX[i0] = go0 * c + go1 * s;
            gradX[i1] = -go0 * s + go1 * c;
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  Element-wise math
    // ═══════════════════════════════════════════════════════════════

    public static void Exp<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Exp(input, output);
    }

    public static void Log<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Log(input, output);
    }

    public static void LogGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        TensorPrimitives.Divide(gradOutput, input, output);
    }

    public static void Abs<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Abs(input, output);
    }

    public static void AbsGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        for (int i = 0; i < input.Length; i++)
            output[i] = T.CreateChecked(T.Sign(input[i])) * gradOutput[i];
    }

    public static void Clamp<T>(ReadOnlySpan<T> input, T min, T max, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Clamp(input, min, max, output);
    }

    public static void ClipGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, T min, T max, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        for (int i = 0; i < input.Length; i++)
            output[i] = input[i] >= min && input[i] <= max ? gradOutput[i] : T.Zero;
    }

    public static void Negate<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        TensorPrimitives.Negate(input, output);
    }

    public static void Divide<T>(ReadOnlySpan<T> numerator, ReadOnlySpan<T> denominator, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (numerator.Length != denominator.Length || output.Length < denominator.Length)
            throw new ArgumentException("All spans must have the same length.");
        TensorPrimitives.Divide(numerator, denominator, output);
    }

    // ═══════════════════════════════════════════════════════════════
    //  Softmax / LogSoftmax
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Row-wise softmax over a flat row-major span with <paramref name="classCount"/>
    /// elements per row. When <paramref name="classCount"/> is not a valid row
    /// width (≤ 0 or ≥ input length), the whole input is treated as one row.
    /// </summary>
    public static void Softmax<T>(ReadOnlySpan<T> input, Span<T> output, int classCount)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        if (classCount <= 0 || classCount >= input.Length)
        {
            SoftmaxSingle(input, output);
            return;
        }
        int rows = input.Length / classCount;
        for (int r = 0; r < rows; r++)
            SoftmaxSingle(input.Slice(r * classCount, classCount), output.Slice(r * classCount, classCount));
    }

    /// <summary>
    /// In-place row-wise softmax (max subtraction, exp, normalize) over a
    /// row-major span with <paramref name="cols"/> elements per row. Delegates
    /// per row to <see cref="SoftmaxSingle{T}"/> with overlapping input/output
    /// spans — safe because the max scan precedes any mutation and the
    /// TensorPrimitives ops are in-place capable. Allocates nothing, so it can
    /// run on rented buffers.
    /// </summary>
    public static void SoftmaxRowsInPlace<T>(Span<T> x, int rows, int cols)
        where T : struct, IFloatingPointIeee754<T>
    {
        for (int r = 0; r < rows; r++)
            SoftmaxSingle(x.Slice(r * cols, cols), x.Slice(r * cols, cols));
    }

    /// <summary>
    /// Softmax backward: dS[i,j] = P[i,j] * (dP[i,j] - dot(P_i, dP_i)), over a row-major span with
    /// <paramref name="classCount"/> elements per row.
    /// </summary>
    /// <param name="softmaxOutput">Row-major softmax output <c>P</c>.</param>
    /// <param name="gradOutput">Row-major upstream gradient <c>dP</c>.</param>
    /// <param name="output">Destination span receiving the gradient <c>dS</c>.</param>
    /// <param name="classCount">Number of elements per row.</param>
    /// <param name="independentRows">
    /// Per-row flag where <c>true</c> means the row's input no longer depends on the original
    /// value, so its gradient is exactly zero. Required to have length
    /// <c>softmaxOutput.Length / classCount</c>. Pass <c>default</c> to ignore.
    /// </param>
    public static void SoftmaxGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount,
                                         ReadOnlySpan<bool> independentRows = default)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (softmaxOutput.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        int rows = classCount > 0 ? softmaxOutput.Length / classCount : 0;

        // Per-cell annihilation mask: length rows*classCount. Computed normally first, then
        // dead cells are zeroed, because their pre-softmax score no longer depends on input.
        bool cellMode = !independentRows.IsEmpty && classCount > 0
            && independentRows.Length == rows * classCount;
        bool rowMode = !independentRows.IsEmpty && !cellMode;

        if (classCount <= 0 || rows < 2)
        {
            if (rowMode && independentRows.Length > 0 && independentRows[0])
            {
                // Only the row itself, not the whole output: output may be longer than one row.
                output.Slice(0, softmaxOutput.Length).Clear();
                return;
            }
            SoftmaxGradientSingle(softmaxOutput, gradOutput, output);
            if (cellMode)
                for (int i = 0; i < independentRows.Length && i < output.Length; i++)
                    if (independentRows[i]) output[i] = default;
            return;
        }

        if (rowMode && independentRows.Length != rows)
            throw new ArgumentException(
                $"Row flags length {independentRows.Length} does not match rows {rows}.", nameof(independentRows));

        for (int r = 0; r < rows; r++)
        {
            int start = r * classCount;
            if (rowMode && independentRows[r])
            {
                output.Slice(start, classCount).Clear();
                continue;
            }
            SoftmaxGradientSingle(softmaxOutput.Slice(start, classCount), gradOutput.Slice(start, classCount), output.Slice(start, classCount));
        }

        if (cellMode)
            for (int i = 0; i < independentRows.Length && i < output.Length; i++)
                if (independentRows[i]) output[i] = default;
    }

    // Bitmask (per-row, classCount <= 64) overloads.
    public static void SoftmaxGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount,
                                         ReadOnlySpan<int> deadCellMask)
        where T : struct, IFloatingPointIeee754<T>
        => SoftmaxGradientBitmask(softmaxOutput, gradOutput, output, classCount, deadCellMask);
    public static void SoftmaxGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount,
                                         ReadOnlySpan<uint> deadCellMask)
        where T : struct, IFloatingPointIeee754<T>
        => SoftmaxGradientBitmask(softmaxOutput, gradOutput, output, classCount, deadCellMask);
    public static void SoftmaxGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount,
                                         ReadOnlySpan<long> deadCellMask)
        where T : struct, IFloatingPointIeee754<T>
        => SoftmaxGradientBitmask(softmaxOutput, gradOutput, output, classCount, deadCellMask);
    public static void SoftmaxGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount,
                                         ReadOnlySpan<ulong> deadCellMask)
        where T : struct, IFloatingPointIeee754<T>
        => SoftmaxGradientBitmask(softmaxOutput, gradOutput, output, classCount, deadCellMask);

    static void SoftmaxGradientBitmask<T, TMask>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount, ReadOnlySpan<TMask> deadCellMask)
        where T : struct, IFloatingPointIeee754<T>
        where TMask : struct
    {
        if (softmaxOutput.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        int rows = classCount > 0 ? softmaxOutput.Length / classCount : 0;
        if (deadCellMask.IsEmpty)
        {
            SoftmaxGradient<T>(softmaxOutput, gradOutput, output, classCount);
            return;
        }
        if (classCount <= 0) throw new ArgumentOutOfRangeException(nameof(classCount));
        if (rows < 1) throw new ArgumentOutOfRangeException(nameof(classCount));
        if (deadCellMask.Length != rows) throw new ArgumentException($"Dead-cell mask length {deadCellMask.Length} does not match rows {rows}.", nameof(deadCellMask));
        if (classCount > 64) throw new ArgumentOutOfRangeException(nameof(classCount), "Bitmask form supports classCount <= 64.");
        SoftmaxGradient<T>(softmaxOutput, gradOutput, output, classCount, ReadOnlySpan<bool>.Empty);
        for (int r = 0; r < rows; r++)
        {
            ulong bits = Convert.ToUInt64(deadCellMask[r]);
            for (int c = 0; c < classCount; c++)
                if (((bits >> c) & 1UL) != 0) output[r * classCount + c] = default;
        }
    }

    /// <summary>
    /// Row-wise log-softmax: log(exp(x - max) / sum(exp(x - max))) computed with
    /// double intermediates for numerical stability, matching the historic
    /// column-extension numerics.
    /// </summary>
    public static void LogSoftmax<T>(ReadOnlySpan<T> input, Span<T> output, int classCount)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        if (classCount <= 0 || classCount >= input.Length)
        {
            LogSoftmaxSingle(input, output);
            return;
        }
        int rows = input.Length / classCount;
        for (int r = 0; r < rows; r++)
            LogSoftmaxSingle(input.Slice(r * classCount, classCount), output.Slice(r * classCount, classCount));
    }

    /// <summary>
    /// Gradient of log-softmax given the original (pre-softmax) input:
    /// dy - softmax(x) * sum(dy), computed per row.
    /// </summary>
    public static void LogSoftmaxGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output, int classCount)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        if (classCount <= 0 || classCount >= input.Length)
        {
            LogSoftmaxGradientSingle(input, gradOutput, output);
            return;
        }
        int rows = input.Length / classCount;
        for (int r = 0; r < rows; r++)
        {
            int start = r * classCount;
            LogSoftmaxGradientSingle(input.Slice(start, classCount), gradOutput.Slice(start, classCount), output.Slice(start, classCount));
        }
    }

    static void SoftmaxSingle<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        T max = input[0];
        for (int i = 1; i < input.Length; i++)
            if (input[i] > max) max = input[i];

        // A row whose entries are all -inf (an attention query with every key suppressed by an
        // additive -inf mask) has an undefined distribution: max is -inf, so the usual x - max is
        // NaN. PyTorch's _safe_softmax - the one scaled_dot_product_attention uses - clamps exactly
        // this case to zeros, so match it and a fully-masked row stays finite instead of poisoning
        // the layers above it.
        //
        // The test is `max == -inf` and deliberately NOT `!max.IsFinite`. A row max of NaN or +inf
        // means the model has already diverged upstream, and PyTorch propagates both to NaN
        // (verified against torch 2.x: _safe_softmax returns NaN for a +inf or NaN row). Zeroing
        // those instead would delete the most useful diagnostic a diverging run produces, and would
        // silently answer a wrong-but-finite question. So only the -inf row is clamped.
        if (max == T.NegativeInfinity)
        {
            output.Clear();
            return;
        }

        TensorPrimitives.Subtract(input, max, output);
        TensorPrimitives.Exp(output, output);
        TensorPrimitives.Divide(output, TensorPrimitives.Sum(output), output);
    }

    static void SoftmaxGradientSingle<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        double dot = 0.0;
        for (int i = 0; i < softmaxOutput.Length; i++)
            dot += double.CreateChecked(softmaxOutput[i]) * double.CreateChecked(gradOutput[i]);
        for (int i = 0; i < softmaxOutput.Length; i++)
        {
            double s = double.CreateChecked(softmaxOutput[i]);
            double dy = double.CreateChecked(gradOutput[i]);
            output[i] = T.CreateChecked(s * (dy - dot));
        }
    }

    static void LogSoftmaxSingle<T>(ReadOnlySpan<T> input, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < input.Length; i++)
        {
            double val = double.CreateChecked(input[i]);
            if (val > max) max = val;
        }
        double sum = 0.0;
        for (int i = 0; i < input.Length; i++)
            sum += Math.Exp(double.CreateChecked(input[i]) - max);
        double logSum = Math.Log(sum);
        for (int i = 0; i < input.Length; i++)
            output[i] = T.CreateChecked(double.CreateChecked(input[i]) - max - logSum);
    }

    static void LogSoftmaxGradientSingle<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output)
        where T : struct, IFloatingPointIeee754<T>
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < input.Length; i++)
        {
            double val = double.CreateChecked(input[i]);
            if (val > max) max = val;
        }
        double sumExp = 0.0;
        double sumGrad = 0.0;
        for (int i = 0; i < input.Length; i++)
        {
            sumExp += Math.Exp(double.CreateChecked(input[i]) - max);
            sumGrad += double.CreateChecked(gradOutput[i]);
        }
        for (int i = 0; i < input.Length; i++)
        {
            double soft = Math.Exp(double.CreateChecked(input[i]) - max) / sumExp;
            output[i] = T.CreateChecked(double.CreateChecked(gradOutput[i]) - soft * sumGrad);
        }
    }

    // ─────────────────────────────────────────────────────────────
    //  Dim-aware (strided) Softmax / LogSoftmax
    //
    //  A row-major tensor of shape S, normalized along dimension d,
    //  splits into `outer` * `inner` slices, each with `classCount`
    //  elements spaced `inner` apart:
    //    outer     = Π S[0..d)
    //    classCount= S[d]
    //    inner     = Π S[d+1..)
    //    slice(b,o) = input[b * classCount * inner + o + k * inner]
    //  When inner == 1 the contiguous kernels above are the fast path.
    // ─────────────────────────────────────────────────────────────

    static void ValidateDimLayout(int inputLength, int outer, int classCount, int inner)
    {
        if (outer < 1 || classCount < 1 || inner < 1)
            throw new ArgumentException("outer, classCount, and inner must all be positive.", nameof(inner));
        long sliceLength = (long)classCount * inner;
        if ((long)outer * sliceLength != inputLength)
            throw new ArgumentException(
                $"Dim layout mismatch: input length {inputLength} does not equal outer ({outer}) * classCount ({classCount}) * inner ({inner}).");
    }

    public static void SoftmaxDim<T>(ReadOnlySpan<T> input, Span<T> output, int outer, int classCount, int inner)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        ValidateDimLayout(input.Length, outer, classCount, inner);

        var temp = classCount <= 1024 ? new T[classCount] : ArrayPool<T>.Shared.Rent(classCount);
        try
        {
            int sliceLength = classCount * inner;
            for (int b = 0; b < outer; b++)
            {
                int baseIndex = b * sliceLength;
                for (int o = 0; o < inner; o++)
                    SoftmaxSingleStrided(input, output, temp, baseIndex + o, inner, classCount);
            }
        }
        finally
        {
            if (classCount > 1024)
                ArrayPool<T>.Shared.Return(temp);
        }
    }

    static void SoftmaxSingleStrided<T>(ReadOnlySpan<T> input, Span<T> output, T[] temp, int start, int stride, int count)
        where T : struct, IFloatingPointIeee754<T>
    {
        T max = input[start];
        for (int k = 1; k < count; k++)
        {
            T value = input[start + k * stride];
            if (value > max) max = value;
        }

        // See SoftmaxSingle: only an all -inf row is clamped to zeros, matching PyTorch's
        // _safe_softmax. A NaN or +inf row max propagates rather than being zeroed.
        if (max == T.NegativeInfinity)
        {
            for (int k = 0; k < count; k++)
                output[start + k * stride] = T.Zero;
            return;
        }

        for (int k = 0; k < count; k++)
            temp[k] = input[start + k * stride] - max;
        TensorPrimitives.Exp(temp.AsSpan(0, count), temp.AsSpan(0, count));
        T sum = TensorPrimitives.Sum(temp.AsSpan(0, count));
        for (int k = 0; k < count; k++)
            output[start + k * stride] = temp[k] / sum;
    }

    public static void SoftmaxDimGradient<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int outer, int classCount, int inner)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (softmaxOutput.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        ValidateDimLayout(softmaxOutput.Length, outer, classCount, inner);

        int sliceLength = classCount * inner;
        for (int b = 0; b < outer; b++)
        {
            int baseIndex = b * sliceLength;
            for (int o = 0; o < inner; o++)
                SoftmaxGradientSingleStrided(softmaxOutput, gradOutput, output, baseIndex + o, inner, classCount);
        }
    }

    static void SoftmaxGradientSingleStrided<T>(ReadOnlySpan<T> softmaxOutput, ReadOnlySpan<T> gradOutput, Span<T> output, int start, int stride, int count)
        where T : struct, IFloatingPointIeee754<T>
    {
        double dot = 0.0;
        for (int k = 0; k < count; k++)
        {
            int idx = start + k * stride;
            dot += double.CreateChecked(softmaxOutput[idx]) * double.CreateChecked(gradOutput[idx]);
        }
        for (int k = 0; k < count; k++)
        {
            int idx = start + k * stride;
            double s = double.CreateChecked(softmaxOutput[idx]);
            double dy = double.CreateChecked(gradOutput[idx]);
            output[idx] = T.CreateChecked(s * (dy - dot));
        }
    }

    public static void LogSoftmaxDim<T>(ReadOnlySpan<T> input, Span<T> output, int outer, int classCount, int inner)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (output.Length < input.Length)
            throw new ArgumentException($"Output span length ({output.Length}) must be at least the input length ({input.Length}).", nameof(output));
        ValidateDimLayout(input.Length, outer, classCount, inner);

        int sliceLength = classCount * inner;
        for (int b = 0; b < outer; b++)
        {
            int baseIndex = b * sliceLength;
            for (int o = 0; o < inner; o++)
                LogSoftmaxSingleStrided(input, output, baseIndex + o, inner, classCount);
        }
    }

    static void LogSoftmaxSingleStrided<T>(ReadOnlySpan<T> input, Span<T> output, int start, int stride, int count)
        where T : struct, IFloatingPointIeee754<T>
    {
        double max = double.NegativeInfinity;
        for (int k = 0; k < count; k++)
        {
            double val = double.CreateChecked(input[start + k * stride]);
            if (val > max) max = val;
        }
        double sum = 0.0;
        for (int k = 0; k < count; k++)
            sum += Math.Exp(double.CreateChecked(input[start + k * stride]) - max);
        double logSum = Math.Log(sum);
        for (int k = 0; k < count; k++)
            output[start + k * stride] = T.CreateChecked(double.CreateChecked(input[start + k * stride]) - max - logSum);
    }

    public static void LogSoftmaxDimGradient<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output, int outer, int classCount, int inner)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (input.Length != gradOutput.Length || output.Length < gradOutput.Length)
            throw new ArgumentException("All spans must have the same length.");
        ValidateDimLayout(input.Length, outer, classCount, inner);

        int sliceLength = classCount * inner;
        for (int b = 0; b < outer; b++)
        {
            int baseIndex = b * sliceLength;
            for (int o = 0; o < inner; o++)
                LogSoftmaxGradientSingleStrided(input, gradOutput, output, baseIndex + o, inner, classCount);
        }
    }

    static void LogSoftmaxGradientSingleStrided<T>(ReadOnlySpan<T> input, ReadOnlySpan<T> gradOutput, Span<T> output, int start, int stride, int count)
        where T : struct, IFloatingPointIeee754<T>
    {
        double max = double.NegativeInfinity;
        for (int k = 0; k < count; k++)
        {
            double val = double.CreateChecked(input[start + k * stride]);
            if (val > max) max = val;
        }
        double sumExp = 0.0;
        double sumGrad = 0.0;
        for (int k = 0; k < count; k++)
        {
            int idx = start + k * stride;
            sumExp += Math.Exp(double.CreateChecked(input[idx]) - max);
            sumGrad += double.CreateChecked(gradOutput[idx]);
        }
        for (int k = 0; k < count; k++)
        {
            int idx = start + k * stride;
            double soft = Math.Exp(double.CreateChecked(input[idx]) - max) / sumExp;
            output[idx] = T.CreateChecked(double.CreateChecked(gradOutput[idx]) - soft * sumGrad);
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  Mixed-precision matrix operations (float acts × narrow weights)
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// <c>A[aRows,aCols] @ B[bCols,aCols]^T -> C[aRows,bCols]</c> with B stored as
    /// BF16 (widened inside the kernel). Forward pass for BF16-weighted layers.
    /// </summary>
    public static void MatMulTransposedB(
        ReadOnlySpan<float> a, ReadOnlySpan<BFloat16> b, float[] output,
        int aRows, int aCols, int bCols)
        => NarrowFloatKernels.MatMulTransposedB(a, b, output.AsSpan(), aRows, aCols, bCols);

    /// <summary>Plain matmul A[aRows,aCols] @ B[aCols,bCols] with B stored as BF16.</summary>
    public static void MatMul(
        ReadOnlySpan<float> a, ReadOnlySpan<BFloat16> b, float[] output,
        int aRows, int aCols, int bCols)
        => NarrowFloatKernels.MatMul(a, b, output.AsSpan(), aRows, aCols, bCols);

    /// <summary>Plain matmul A[aRows,aCols] @ B[aCols,bCols] with B stored as Half (scalar path).</summary>
    public static void MatMul(
        ReadOnlySpan<float> a, ReadOnlySpan<Half> b, float[] output,
        int aRows, int aCols, int bCols)
        => NarrowFloatKernels.MatMul(a, b, output.AsSpan(), aRows, aCols, bCols);

    /// <summary>
    /// <c>A[aRows,aCols] @ B[bCols,aCols]^T -> C[aRows,bCols]</c> with B stored as Half.
    /// </summary>
    public static void MatMulTransposedB(
        ReadOnlySpan<float> a, ReadOnlySpan<Half> b, float[] output,
        int aRows, int aCols, int bCols)
        => NarrowFloatKernels.MatMulTransposedB(a, b, output.AsSpan(), aRows, aCols, bCols);

    /// <summary>
    /// <c>A[aRows,aCols] @ B[bCols,aCols]^T -> C[aRows,bCols]</c> with independent compute
    /// (<typeparamref name="TModel"/>) and weight (<typeparamref name="TWeight"/>) types. Same
    /// types take the plain kernel; <c>float</c> activations over BF16/Half weights widen
    /// in-register; any other pairing widens the weight block once into a temporary. The output
    /// stays in the compute dtype, so a narrow weight never widens the activations.
    /// </summary>
    public static void MixedMatMulTransposedB<TModel, TWeight>(
        ReadOnlySpan<TModel> a, ReadOnlySpan<TWeight> b, TModel[] output,
        int aRows, int aCols, int bCols)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (typeof(TWeight) == typeof(TModel))
        {
            MatMulTransposedB<TModel>(a, MemoryMarshal.Cast<TWeight, TModel>(b), output, aRows, aCols, bCols);
            return;
        }
        if (typeof(TWeight) == typeof(BFloat16) && typeof(TModel) == typeof(float))
        {
            NarrowFloatKernels.MatMulTransposedB(
                MemoryMarshal.Cast<TModel, float>(a),
                MemoryMarshal.Cast<TWeight, BFloat16>(b),
                MemoryMarshal.Cast<TModel, float>(output.AsSpan()),
                aRows, aCols, bCols);
            return;
        }
        if (typeof(TWeight) == typeof(Half) && typeof(TModel) == typeof(float))
        {
            NarrowFloatKernels.MatMulTransposedB(
                MemoryMarshal.Cast<TModel, float>(a),
                MemoryMarshal.Cast<TWeight, Half>(b),
                MemoryMarshal.Cast<TModel, float>(output.AsSpan()),
                aRows, aCols, bCols);
            return;
        }

        var widened = Array.ConvertAll(b.ToArray(), x => TModel.CreateChecked(x));
        MatMulTransposedB<TModel>(a, widened, output, aRows, aCols, bCols);
    }

    /// <summary>
    /// <c>A[aRows,aCols] @ B[aCols,bCols] -> C[aRows,bCols]</c> with independent compute and
    /// weight dtypes. Mirrors <see cref="MixedMatMulTransposedB{TModel,TWeight}"/>: same types
    /// take the plain kernel, <c>float</c> activations over BF16 weights widen in-register, and
    /// any other pairing (including Half) widens the weight block once.
    /// </summary>
    public static void MixedMatMul<TModel, TWeight>(
        ReadOnlySpan<TModel> a, ReadOnlySpan<TWeight> b, TModel[] output,
        int aRows, int aCols, int bCols)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (typeof(TWeight) == typeof(TModel))
        {
            MatMul<TModel>(a, MemoryMarshal.Cast<TWeight, TModel>(b), output, aRows, aCols, bCols);
            return;
        }
        if (typeof(TWeight) == typeof(BFloat16) && typeof(TModel) == typeof(float))
        {
            NarrowFloatKernels.MatMul(
                MemoryMarshal.Cast<TModel, float>(a),
                MemoryMarshal.Cast<TWeight, BFloat16>(b),
                MemoryMarshal.Cast<TModel, float>(output.AsSpan()),
                aRows, aCols, bCols);
            return;
        }
        if (typeof(TWeight) == typeof(Half) && typeof(TModel) == typeof(float))
        {
            NarrowFloatKernels.MatMul(
                MemoryMarshal.Cast<TModel, float>(a),
                MemoryMarshal.Cast<TWeight, Half>(b),
                MemoryMarshal.Cast<TModel, float>(output.AsSpan()),
                aRows, aCols, bCols);
            return;
        }

        var widened = Array.ConvertAll(b.ToArray(), x => TModel.CreateChecked(x));
        MatMul<TModel>(a, widened, output, aRows, aCols, bCols);
    }

    // ═══════════════════════════════════════════════════════════════
    //  Matrix operations
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Dense matmul of flat row-major matrices. The output buffer is an array
    /// because the underlying parallel tiled kernel requires a captured array
    /// (spans cannot cross <see cref="Parallel"/> lambda boundaries).
    /// </summary>
    public static void MatMul<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, T[] output, int aRows, int aCols, int bCols)
        where T : struct, IFloatingPointIeee754<T>
        => TensorsHelper.MultiplyCore(a, b, output, aRows, aCols, bCols);

    public static void MatMulTransposedB<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, T[] output, int aRows, int aCols, int bCols)
        where T : struct, IFloatingPointIeee754<T>
        => TensorsHelper.MultiplyCore(a, b, output, aRows, aCols, bCols, bTransposed: true);

    public static void Transpose<T>(ReadOnlySpan<T> src, Span<T> dst, int rows, int cols)
        where T : struct, IFloatingPointIeee754<T>
        => TensorsHelper.Transpose(src, dst, rows, cols);

    // ═══════════════════════════════════════════════════════════════
    //  GQA head repeat / scatter
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Repeats grouped key/value heads so Q/K/V share an equal head count (GQA).
    /// Input is <c>[L, numKvHeads * headDim]</c> with one head per contiguous
    /// <c>headDim</c> block; output is <c>[L, numHeads * headDim]</c> where logical head
    /// <c>g</c> copies source KV head <c>g / repeat</c> (repeat = numHeads / numKvHeads).
    /// </summary>
    public static void HeadRepeat<T>(
        ReadOnlySpan<T> src, Span<T> dst, int seqLen, int numKvHeads, int numHeads, int headDim)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads}).");
        int repeat = numHeads / numKvHeads;
        for (int l = 0; l < seqLen; l++)
        {
            int srcBase = l * numKvHeads * headDim;
            int dstBase = l * numHeads * headDim;
            for (int h = 0; h < numKvHeads; h++)
            {
                for (int r = 0; r < repeat; r++)
                {
                    int g = h * repeat + r;
                    src.Slice(srcBase + h * headDim, headDim).CopyTo(dst.Slice(dstBase + g * headDim, headDim));
                }
            }
        }
    }

    /// <summary>
    /// Backward through <see cref="HeadRepeat"/>: the gradient of each source KV head is the
    /// sum of the gradients of all logical heads that copied from it.
    /// </summary>
    public static void HeadRepeatBackward<T>(
        ReadOnlySpan<T> gradLogical, Span<T> gradSrc, int seqLen, int numKvHeads, int numHeads, int headDim)
        where T : struct, IFloatingPointIeee754<T>
    {
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads}).");
        int repeat = numHeads / numKvHeads;
        for (int l = 0; l < seqLen; l++)
        {
            for (int h = 0; h < numKvHeads; h++)
            {
                var acc = gradSrc.Slice(l * numKvHeads * headDim + h * headDim, headDim);
                for (int d = 0; d < headDim; d++)
                    acc[d] = default(T);
                for (int r = 0; r < repeat; r++)
                {
                    int g = h * repeat + r;
                    var src = gradLogical.Slice(l * numHeads * headDim + g * headDim, headDim);
                    for (int d = 0; d < headDim; d++)
                        acc[d] += src[d];
                }
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  Erf (Abramowitz–Stegun 7.1.26 approximation)
    // ═══════════════════════════════════════════════════════════════

    static T Erf<T>(T x)
        where T : struct, IFloatingPointIeee754<T>
    {
        T az = T.Abs(x);
        T t = T.One / (T.One + T.CreateChecked(0.3275911) * az);
        T p = T.FusedMultiplyAdd(T.CreateChecked(1.061405429), t, T.CreateChecked(-1.453152027));
        p = T.FusedMultiplyAdd(p, t, T.CreateChecked(1.421413741));
        p = T.FusedMultiplyAdd(p, t, T.CreateChecked(-0.284496736));
        p = T.FusedMultiplyAdd(p, t, T.CreateChecked(0.254829592));
        T erfAbs = T.One - p * t * T.Exp(-az * az);
        return x < T.Zero ? -erfAbs : erfAbs;
    }
}
