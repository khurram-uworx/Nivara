namespace Nivara.Samples;

/// <summary>
/// Shared logit parity statistics and default tolerances for the vision CPU↔Silk gates.
/// Tolerances are scaled residuals: |actual - reference| / (1 + |reference|).
/// </summary>
internal static class VisionParity
{
    // Measured on the local OpenCL device (2026-12-19): MobileNetV2 3.385e-6, ResNet18 1.582e-5.
    // 2e-4 keeps >10x headroom over the worst observed summation-order residual.
    public const double F32MaxScaledResidual = 2e-4;
    public const double Bf16MaxScaledResidual = 0.3;
    public const double Fp16MaxScaledResidual = 0.3;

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
}
