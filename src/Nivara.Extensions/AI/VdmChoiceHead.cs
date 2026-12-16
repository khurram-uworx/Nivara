using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;

namespace Nivara.AI;

/// <summary>
/// Venn-VDM-like linear choice family: multinomial logistic regression over frozen embedding vectors.
/// Reader is frozen (MEAI); only this head learns. Mirrors Venn's linear family:
/// scores per named option via a linear map, softmax probabilities. Supports an explicit
/// "none/no_match" option (Venn-style abstention path) when included in options, an inference-time
/// softmax temperature, and an optional confidence abstention threshold.
/// </summary>
public sealed class VdmLinearChoiceHead : IVdmChoiceHead, IDisposable
{
    const double FitLogTemperatureMin = -5.0;
    const double FitLogTemperatureMax = 5.0;
    const int FitGridSteps = 200;
    const int FitRefineIterations = 80;

    readonly Linear<float> linear;
    readonly Adam<float> optimizer;
    readonly CrossEntropyLoss<float> lossFn = new(Reduction.Mean);

    double temperature;
    bool isCalibrated;

    /// <summary>
    /// Initializes a new linear choice head.
    /// </summary>
    /// <param name="dimensions">Embedding dimension.</param>
    /// <param name="options">Named options the head scores.</param>
    /// <param name="learningRate">Adam learning rate used by <see cref="Train"/>.</param>
    /// <param name="includeNone">Whether to append an explicit <c>none</c> option when none is listed.</param>
    /// <param name="temperature">Positive finite softmax temperature applied to logits at prediction time. Defaults to <c>1.0</c> (unscaled).</param>
    /// <param name="abstentionThreshold">Optional confidence threshold in <c>[0, 1]</c>; predictions whose top probability is strictly below it abstain. Defaults to disabled.</param>
    public VdmLinearChoiceHead(
        int dimensions,
        IReadOnlyList<string> options,
        float learningRate = 0.01f,
        bool includeNone = false,
        double temperature = 1.0,
        double? abstentionThreshold = null)
    {
        if (dimensions <= 0) throw new ArgumentOutOfRangeException(nameof(dimensions));
        ArgumentNullException.ThrowIfNull(options);
        ValidateTemperature(temperature, nameof(temperature));
        if (abstentionThreshold.HasValue)
            ValidateAbstentionThreshold(abstentionThreshold.Value, nameof(abstentionThreshold));
        var list = options.ToList();
        if (includeNone && !list.Any(o => IsNone(o)))
            list.Add("none");
        if (list.Count < 2) throw new ArgumentException("At least two options are required.", nameof(options));

        Dimensions = dimensions;
        Options = list.ToArray();
        this.temperature = temperature;
        AbstentionThreshold = abstentionThreshold;
        linear = new Linear<float>(dimensions, Options.Count);
        optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(linear.GetParameters().Values);
    }

    /// <summary>Gets the embedding dimension.</summary>
    public int Dimensions { get; }
    /// <summary>Gets the named options.</summary>
    public IReadOnlyList<string> Options { get; }
    /// <summary>Gets the active softmax temperature applied to logits at prediction time.</summary>
    public double Temperature => temperature;
    /// <summary>Gets the confidence abstention threshold, or <c>null</c> when disabled.</summary>
    public double? AbstentionThreshold { get; }
    /// <summary>
    /// Gets a value indicating whether a temperature calibration transform has been fitted and applied to this head.
    /// This means calibrated temperature scaling is applied; it does not claim ECE/bootstrap/report-backed certification.
    /// </summary>
    public bool IsCalibrated => isCalibrated;

    /// <summary>Predicts a Venn-like choice answer (probabilities conditioned on listed options).</summary>
    public VdmChoiceDecision Predict(ReadOnlyMemory<float> embedding)
    {
        var logits = ForwardLogits(embedding);
        var probs = Softmax(logits, temperature);
        int best = ArgMax(probs);
        var probabilities = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < Options.Count; i++)
            probabilities[Options[i]] = probs[i];

        string bestOption = Options[best];
        double confidence = probs[best];
        double noneProbability = 0.0;
        int noneIndex = -1;
        for (int i = 0; i < Options.Count; i++)
        {
            if (IsNone(Options[i]))
            {
                noneProbability = probs[i];
                noneIndex = i;
            }
        }

        bool belowThreshold = AbstentionThreshold.HasValue && confidence < AbstentionThreshold.Value;
        bool abstained = IsNone(bestOption) || belowThreshold;
        string choice = belowThreshold && noneIndex >= 0 ? Options[noneIndex] : bestOption;

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: abstained,
            Calibrated: isCalibrated);
    }

    ValueTask<VdmChoiceDecision?> IVdmChoiceHead.DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();

        if (!context.Options.All(option => Options.Contains(option.Id, StringComparer.Ordinal)))
            return ValueTask.FromResult<VdmChoiceDecision?>(null);

        return ValueTask.FromResult<VdmChoiceDecision?>(Predict(context.StateEmbedding));
    }

    /// <summary>
    /// Fits a post-hoc temperature scaling transform on labeled examples by minimizing mean negative
    /// log-likelihood over <c>log(temperature)</c> in <c>[-5, 5]</c>. Pass held-out examples (not the
    /// training set) for an honest fit. Temperature is inference-only; <see cref="Train"/> is unchanged.
    /// </summary>
    /// <param name="examples">Labeled examples used to fit the temperature; each option must be one of <see cref="Options"/>.</param>
    /// <param name="apply">When <c>true</c>, sets <see cref="Temperature"/> and marks the head calibrated; when <c>false</c>, the head is not modified.</param>
    /// <returns>The fitted temperature, example count, fitted and baseline negative log-likelihood, and whether it was applied.</returns>
    public VdmTemperatureCalibration CalibrateTemperature(IReadOnlyList<LabeledExample> examples, bool apply = true)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two examples.", nameof(examples));

        var logits = new float[examples.Count][];
        var labels = new int[examples.Count];
        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", nameof(examples));

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", nameof(examples));

            logits[i] = ForwardLogits(example.Embedding);
            labels[i] = label;
            distinctLabels.Add(label);
        }
        if (distinctLabels.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two distinct target labels.", nameof(examples));

        double baselineNll = NegativeLogLikelihood(logits, labels, 1.0);
        double bestLogTemperature = 0.0;
        double bestNll = baselineNll;
        double step = (FitLogTemperatureMax - FitLogTemperatureMin) / FitGridSteps;
        for (int i = 0; i <= FitGridSteps; i++)
        {
            double logTemperature = FitLogTemperatureMin + i * step;
            double nll = NegativeLogLikelihood(logits, labels, Math.Exp(logTemperature));
            if (nll < bestNll)
            {
                bestNll = nll;
                bestLogTemperature = logTemperature;
            }
        }

        double lo = Math.Max(FitLogTemperatureMin, bestLogTemperature - step);
        double hi = Math.Min(FitLogTemperatureMax, bestLogTemperature + step);
        double refinedLogTemperature = RefineLogTemperature(logits, labels, lo, hi);
        double fittedTemperature = Math.Exp(refinedLogTemperature);
        double fittedNll = NegativeLogLikelihood(logits, labels, fittedTemperature);
        if (!(fittedNll <= bestNll))
        {
            fittedTemperature = Math.Exp(bestLogTemperature);
            fittedNll = bestNll;
        }

        if (apply)
        {
            temperature = fittedTemperature;
            isCalibrated = true;
        }

        return new VdmTemperatureCalibration(
            Temperature: fittedTemperature,
            ExampleCount: examples.Count,
            NegativeLogLikelihood: fittedNll,
            BaselineNegativeLogLikelihood: baselineNll,
            Applied: apply);
    }

    /// <summary>Computes logits for an embedding.</summary>
    public float[] ForwardLogits(ReadOnlyMemory<float> embedding)
    {
        if (embedding.Length != Dimensions)
            throw new ArgumentException($"Embedding dimension {embedding.Length} does not match head dimension {Dimensions}.");

        var input = ReverseGradTensor<float>.FromMatrix(embedding.ToArray(), 1, Dimensions, requiresGrad: false);
        var logits = linear.Forward(input);
        return logits.Data.ToArray();
    }

    /// <summary>
    /// Trains on labeled (embedding, option) examples with cross-entropy.
    /// Frozen reader, learned head (Venn linear family shape).
    /// </summary>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs = 200)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count == 0) throw new ArgumentException("Training requires at least one example.", nameof(examples));

        float lastLoss = 0f;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float epochLoss = 0f;
            foreach (var ex in examples)
            {
                if (ex.Embedding.Length != Dimensions)
                    throw new ArgumentException($"Example embedding dimension {ex.Embedding.Length} does not match {Dimensions}.");

                int label = IndexOfOption(ex.Option);
                if (label < 0)
                    throw new ArgumentException($"Unknown option '{ex.Option}'.", nameof(examples));

                var x = ReverseGradTensor<float>.FromMatrix(ex.Embedding.ToArray(), 1, Dimensions, requiresGrad: false);
                var target = new float[Options.Count];
                target[label] = 1f;
                var y = ReverseGradTensor<float>.FromMatrix(target, 1, Options.Count, requiresGrad: false);

                using (GradientUtils.Grad())
                {
                    var logits = linear.Forward(x);
                    var loss = lossFn.Forward(logits, y);
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();
                    epochLoss += loss[0];
                }
            }
            lastLoss = epochLoss / examples.Count;
        }

        return new TrainingSummary(epochs, examples.Count, lastLoss);
    }

    int IndexOfOption(string option)
    {
        for (int i = 0; i < Options.Count; i++)
            if (string.Equals(Options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }

    static double[] Softmax(float[] logits, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            double scaled = logits[i] / temperature;
            if (scaled > max) max = scaled;
        }

        var exps = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            exps[i] = Math.Exp(logits[i] / temperature - max);
            sum += exps[i];
        }

        var probs = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            probs[i] = exps[i] / sum;
        return probs;
    }

    static double NegativeLogLikelihood(float[][] logits, int[] labels, double temperature)
    {
        double total = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            var row = logits[i];
            double max = double.NegativeInfinity;
            for (int k = 0; k < row.Length; k++)
            {
                double scaled = row[k] / temperature;
                if (scaled > max) max = scaled;
            }

            double sumExp = 0.0;
            for (int k = 0; k < row.Length; k++)
                sumExp += Math.Exp(row[k] / temperature - max);

            total += Math.Log(sumExp) + max - row[labels[i]] / temperature;
        }
        return total / logits.Length;
    }

    static double RefineLogTemperature(float[][] logits, int[] labels, double lo, double hi)
    {
        const double phi = 0.6180339887498949;
        double a = lo;
        double b = hi;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = NegativeLogLikelihood(logits, labels, Math.Exp(c));
        double fd = NegativeLogLikelihood(logits, labels, Math.Exp(d));
        for (int iteration = 0; iteration < FitRefineIterations && b - a > 1e-9; iteration++)
        {
            if (fc < fd)
            {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = NegativeLogLikelihood(logits, labels, Math.Exp(c));
            }
            else
            {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = NegativeLogLikelihood(logits, labels, Math.Exp(d));
            }
        }
        return 0.5 * (a + b);
    }

    static int ArgMax(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    static void ValidateTemperature(double value, string paramName)
    {
        if (!double.IsFinite(value) || value <= 0d)
            throw new ArgumentOutOfRangeException(paramName, value, "Temperature must be finite and positive.");
    }

    static void ValidateAbstentionThreshold(double value, string paramName)
    {
        if (!double.IsFinite(value) || value < 0d || value > 1d)
            throw new ArgumentOutOfRangeException(paramName, value, "Abstention threshold must be finite and in [0, 1].");
    }

    /// <inheritdoc />
    public void Dispose()
    {
        optimizer.Dispose();
        linear.Dispose();
    }
}

/// <summary>A labeled embedding example for training a VDM choice head.</summary>
public sealed record LabeledExample(ReadOnlyMemory<float> Embedding, string Option);

/// <summary>A choice decision produced by a VDM choice head.</summary>
/// <param name="Choice">
/// The selected option. Equals the argmax option, except that a confidence below the head's abstention
/// threshold resolves to an explicit none/no_match option when the head has one.
/// </param>
/// <param name="Confidence">The top softmax probability over all options; never rewritten to the none mass.</param>
/// <param name="Probabilities">Softmax probability per option.</param>
/// <param name="NoneProbability">Probability mass of an explicit none/no_match option, or <c>0</c> when the head has none.</param>
/// <param name="Abstained">Whether the argmax option is none/no_match or the confidence is strictly below the abstention threshold.</param>
/// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied; not an ECE/bootstrap/report-backed certification.</param>
public sealed record VdmChoiceDecision(
    string Choice,
    double Confidence,
    IReadOnlyDictionary<string, double> Probabilities,
    double NoneProbability,
    bool Abstained,
    bool Calibrated);

/// <summary>Summary of a VDM head training run.</summary>
public sealed record TrainingSummary(int Epochs, int ExampleCount, float FinalLoss);

/// <summary>Result of fitting a post-hoc temperature calibration transform for a VDM linear choice head.</summary>
/// <param name="Temperature">Fitted softmax temperature, within <c>[exp(-5), exp(5)]</c>.</param>
/// <param name="ExampleCount">Number of labeled examples the fit used.</param>
/// <param name="NegativeLogLikelihood">Mean negative log-likelihood at the fitted temperature.</param>
/// <param name="BaselineNegativeLogLikelihood">Mean negative log-likelihood at the unscaled temperature <c>1.0</c>.</param>
/// <param name="Applied">Whether the fitted temperature was applied to the head (which marks it calibrated).</param>
public sealed record VdmTemperatureCalibration(
    double Temperature,
    int ExampleCount,
    double NegativeLogLikelihood,
    double BaselineNegativeLogLikelihood,
    bool Applied);
