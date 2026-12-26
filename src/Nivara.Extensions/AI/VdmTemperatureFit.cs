using System.Buffers;
using System.Numerics;
using System.Threading.Tasks;

namespace Nivara.AI;

/// <summary>
/// Shared temperature fit for VDM choice heads. Minimizes mean negative log-likelihood
/// on inverse temperature <c>u = 1/T</c> in <c>[exp(-5), exp(5)]</c>. The objective is
/// convex in <c>u</c>. The search is a deterministic bisection on the derivative sign.
/// </summary>
static class VdmTemperatureFit
{
    const double LogTemperatureMin = -5.0;
    const double LogTemperatureMax = 5.0;
    const int BisectionIterations = 60;
    const int ParallelElementThreshold = 8192;
    const int StackRowLimit = 256;

    internal readonly record struct Fit(double Temperature, double NegativeLogLikelihood, double BaselineNegativeLogLikelihood);

    internal static Fit Solve(float[] logits, int columns, int[] labels)
        => Solve(u => EvaluateRectangular(logits, columns, labels, u));

    internal static Fit Solve(double[][] rows, int[] labels)
    {
        int count = labels.Length;
        var offsets = new int[count + 1];
        for (int i = 0; i < count; i++)
            offsets[i + 1] = offsets[i] + rows[i].Length;

        var packed = new double[offsets[count]];
        for (int i = 0; i < count; i++)
            rows[i].AsSpan().CopyTo(packed.AsSpan(offsets[i], offsets[i + 1] - offsets[i]));

        return Solve(u => EvaluateJagged(packed, offsets, labels, u));
    }

    static Fit Solve(Func<double, (double Nll, double Grad)> evaluate)
    {
        double uLo = Math.Exp(LogTemperatureMin);
        double uHi = Math.Exp(LogTemperatureMax);
        var atLo = evaluate(uLo);
        var atHi = evaluate(uHi);
        var atOne = evaluate(1.0);
        if (!double.IsFinite(atOne.Nll))
            throw new InvalidOperationException("Temperature calibration produced a non-finite negative log-likelihood.");

        double u;
        if (!(atLo.Grad < 0d))
            u = uLo;
        else if (!(atHi.Grad > 0d))
            u = uHi;
        else
        {
            double lo = uLo;
            double hi = uHi;
            for (int iteration = 0; iteration < BisectionIterations && hi - lo > 1e-12 * (1d + lo); iteration++)
            {
                double mid = 0.5 * (lo + hi);
                double grad = evaluate(mid).Grad;
                if (grad > 0d)
                    hi = mid;
                else
                    lo = mid;
            }

            u = 0.5 * (lo + hi);
        }

        var candidate = evaluate(u);
        if (!double.IsFinite(candidate.Nll) || !(candidate.Nll < atOne.Nll))
            return new Fit(1.0, atOne.Nll, atOne.Nll);

        return new Fit(1.0 / u, candidate.Nll, atOne.Nll);
    }

    static (double Nll, double Grad) EvaluateRectangular(float[] logits, int columns, int[] labels, double u)
    {
        int rows = labels.Length;
        if ((long)rows * columns < ParallelElementThreshold)
            return SumSerial(rows, i => Row(logits.AsSpan(i * columns, columns), labels[i], u));

        return SumParallel(rows, i => Row(logits.AsSpan(i * columns, columns), labels[i], u));
    }

    static (double Nll, double Grad) EvaluateJagged(double[] packed, int[] offsets, int[] labels, double u)
    {
        int rows = labels.Length;
        if (offsets[rows] < ParallelElementThreshold)
            return SumSerial(rows, i => Row(packed.AsSpan(offsets[i], offsets[i + 1] - offsets[i]), labels[i], u));

        return SumParallel(rows, i => Row(packed.AsSpan(offsets[i], offsets[i + 1] - offsets[i]), labels[i], u));
    }

    static (double Nll, double Grad) SumSerial(int rows, Func<int, (double Nll, double Grad)> row)
    {
        double nll = 0.0;
        double grad = 0.0;
        for (int i = 0; i < rows; i++)
        {
            var stat = row(i);
            nll += stat.Nll;
            grad += stat.Grad;
        }

        return (nll / rows, grad / rows);
    }

    static (double Nll, double Grad) SumParallel(int rows, Func<int, (double Nll, double Grad)> row)
    {
        // Independent row stats, then a left-to-right sum, so the mean matches the serial scan.
        var pool = ArrayPool<double>.Shared;
        double[] nlls = pool.Rent(rows);
        double[] grads = pool.Rent(rows);
        try
        {
            Parallel.For(0, rows, i =>
            {
                var stat = row(i);
                nlls[i] = stat.Nll;
                grads[i] = stat.Grad;
            });

            double nll = 0.0;
            double grad = 0.0;
            for (int i = 0; i < rows; i++)
            {
                nll += nlls[i];
                grad += grads[i];
            }

            return (nll / rows, grad / rows);
        }
        finally
        {
            pool.Return(nlls);
            pool.Return(grads);
        }
    }

    static (double Nll, double Grad) Row<T>(ReadOnlySpan<T> row, int label, double u)
        where T : struct, IFloatingPointIeee754<T>
    {
        int n = row.Length;
        if (n <= StackRowLimit)
        {
            Span<double> exps = stackalloc double[n];
            return Row(row, label, u, exps);
        }

        return Row(row, label, u, new double[n]);
    }

    static (double Nll, double Grad) Row<T>(ReadOnlySpan<T> row, int label, double u, Span<double> exps)
        where T : struct, IFloatingPointIeee754<T>
    {
        double max = double.NegativeInfinity;
        for (int k = 0; k < row.Length; k++)
        {
            double scaled = double.CreateChecked(row[k]) * u;
            if (scaled > max) max = scaled;
        }

        double sumExp = 0.0;
        for (int k = 0; k < row.Length; k++)
        {
            double exp = Math.Exp(double.CreateChecked(row[k]) * u - max);
            exps[k] = exp;
            sumExp += exp;
        }

        double labelLogit = double.CreateChecked(row[label]);
        double nll = Math.Log(sumExp) + max - labelLogit * u;
        double expected = 0.0;
        for (int k = 0; k < row.Length; k++)
            expected += (exps[k] / sumExp) * double.CreateChecked(row[k]);

        return (nll, expected - labelLogit);
    }
}
