using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using System.Numerics;
using System.Numerics.Tensors;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Global average pooling over 2D spatial dimensions. Accepts a 4D input
/// <c>[N, C, H, W]</c> and writes each channel's spatial mean into every cell of
/// that channel's <c>[outputSize, outputSize]</c> grid. <c>outputSize</c> of 1 is
/// adaptive average pooling, which is the shape the vision models and the Silk
/// kernel use. A larger grid repeats the same mean; it does not window the input.
/// </summary>
public sealed class AdaptiveAvgPool2d<T> : Module<T> where T : struct, IFloatingPointIeee754<T>
{
    readonly int outputSize;

    /// <summary>Gets the height and width of the square output grid.</summary>
    public int OutputSize => outputSize;

    /// <summary>
    /// Creates an adaptive average pooling layer.
    /// </summary>
    /// <param name="outputSize">The height/width of the square output grid (must be positive). 1 is global pooling.</param>
    public AdaptiveAvgPool2d(int outputSize)
    {
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        this.outputSize = outputSize;
    }

    /// <summary>
    /// Pools a 4D input <c>[N, C, H, W]</c> into <c>[N, C, outputSize, outputSize]</c>
    /// by repeating each channel's spatial mean.
    /// </summary>
    /// <param name="input">The input tensor (rank 4)</param>
    /// <returns>The pooled tensor</returns>
    public override ReverseGradTensor<T> Forward(ReverseGradTensor<T> input)
    {
        ArgumentNullException.ThrowIfNull(input);

        if (input.Shape.Length != 4)
            throw new InvalidOperationException(
                $"AdaptiveAvgPool2d expects 4D input [N, C, H, W], got {input.Shape.Length}D.");

        int n = input.Shape[0], c = input.Shape[1], h = input.Shape[2], w = input.Shape[3];
        int outH = outputSize, outW = outputSize;
        int outputLen = n * c * outH * outW;
        var outputData = new T[outputLen];

        ReadOnlySpan<T> inputSpan = input.Data.TryGetSpan(out var iSpan)
            ? iSpan
            : ModuleHelpers<T>.CopyToTemp(input.Data, n * c * h * w);

        AdaptiveAvgForwardKernel(inputSpan, outputData, n, c, h, w, outH, outW);

        var outShape = new[] { n, c, outH, outW };
        var result = NivaraColumn<T>.CreateFromOwnedArray(outputData);
        bool shouldTrack = GradientUtils.ShouldTrackGrad(input);
        var resultTensor = new ReverseGradTensor<T>(result, shouldTrack, outShape);

        if (shouldTrack)
        {
            var gradFn = new OpNode<T>("AdaptiveAvgPool2d", [input], (gradOutput) =>
            {
                var inputGrad = new T[n * c * h * w];
                var gradOutData = new T[outputLen];
                gradOutput.CopyTo(gradOutData, T.Zero);

                AdaptiveAvgBackwardKernel(gradOutData, inputGrad, n, c, h, w, outH, outW);

                ReverseGradOperations.AccumulateGradient(input, NivaraColumn<T>.CreateFromOwnedArray(inputGrad));
            });

            ComputationGraph.AddNode(resultTensor, gradFn);
        }

        return resultTensor;
    }



    static void AdaptiveAvgForwardKernel(
        ReadOnlySpan<T> input, Span<T> output,
        int n, int c, int h, int w, int outH, int outW)
    {
        int spatialIn = h * w;
        int spatialOut = outH * outW;
        T scale = T.CreateChecked(1.0) / T.CreateChecked(spatialIn);

        for (int batch = 0; batch < n; batch++)
        {
            for (int ch = 0; ch < c; ch++)
            {
                int inBase = (batch * c + ch) * spatialIn;
                int outBase = (batch * c + ch) * spatialOut;
                T mean = TensorPrimitives.Sum(input.Slice(inBase, spatialIn)) * scale;
                output.Slice(outBase, spatialOut).Fill(mean);
            }
        }
    }

    static void AdaptiveAvgBackwardKernel(
        ReadOnlySpan<T> gradOut, Span<T> inputGrad,
        int n, int c, int h, int w, int outH, int outW)
    {
        int spatialIn = h * w;
        int spatialOut = outH * outW;
        T scale = T.CreateChecked(1.0) / T.CreateChecked(spatialIn);

        for (int batch = 0; batch < n; batch++)
        {
            for (int ch = 0; ch < c; ch++)
            {
                int inBase = (batch * c + ch) * spatialIn;
                int outBase = (batch * c + ch) * spatialOut;
                T addend = TensorPrimitives.Sum(gradOut.Slice(outBase, spatialOut)) * scale;
                inputGrad.Slice(inBase, spatialIn).Fill(addend);
            }
        }
    }
}
