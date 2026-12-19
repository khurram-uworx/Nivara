using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;

namespace Nivara.Samples;

/// <summary>
/// Shared logit parity statistics and default tolerances for the vision CPU↔Silk gates.
/// Tolerances are scaled residuals: |actual - reference| / (1 + |reference|).
/// </summary>
internal static class VisionParity
{
    // Measured on the local OpenCL device (2026-12-19): MobileNetV2 1.582e-5, ResNet18 3.385e-6.
    // 2e-4 keeps >10x headroom over the worst observed summation-order residual.
    public const double F32MaxScaledResidual = 2e-4;
    // Narrow bounds are weight-quantization-dominated (CPU reference consumes F32 weights).
    // Measured 2026-12-19: BF16 0.2472 (MobileNetV2) / 0.0782 (ResNet18);
    // FP16 0.0261 (MobileNetV2) / 0.0071 (ResNet18). ~2x headroom on each worst case.
    public const double Bf16MaxScaledResidual = 0.5;
    public const double Fp16MaxScaledResidual = 0.05;

    public readonly record struct Stats(double MaxAbs, double MaxRel, int ArgmaxMismatches, int Length);

    public static Stats Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> reference)
    {
        if (actual.Length != reference.Length)
            throw new ArgumentException($"Logit length mismatch: actual={actual.Length}, reference={reference.Length}.");

        double maxAbs = 0, maxRel = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double abs = Math.Abs(actual[i] - reference[i]);
            double rel = abs / (1.0 + Math.Abs(reference[i]));
            if (abs > maxAbs) maxAbs = abs;
            if (rel > maxRel) maxRel = rel;
        }

        return new Stats(maxAbs, maxRel, ArgMax(actual) == ArgMax(reference) ? 0 : 1, reference.Length);
    }

    public static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    public static float[] CpuLogits(Module<float> model, float[] nchw, int imageSize = 224)
    {
        var tensor = ReverseGradTensor<float>.FromMatrix(nchw, 1, 3 * imageSize * imageSize);
        tensor.Reshape(1, 3, imageSize, imageSize);
        var output = model.Forward(tensor);

        var logits = new float[output.Shape[^1]];
        if (output.Data.TryGetSpan(out var span) && !span.IsEmpty)
            span[..logits.Length].CopyTo(logits);
        else
            output.Data.CopyTo(logits, 0f);
        return logits;
    }
}
