using System.Numerics.Tensors;

namespace Nivara.AI;

/// <summary>
/// Generic VDM choice head that scores pre-embedded state/question/options using centered-cosine
/// logits with a temperature and an abstention (<c>none</c>) outcome. Unlike
/// <see cref="VdmLinearChoiceHead"/>, this head is question/option-aware and works in a no-training
/// heuristic mode; weighted loading can be added later without breaking the heuristic path.
/// </summary>
public sealed class VdmCosineAbstentionChoiceHead : IVdmChoiceHead
{
    const string NoneLabel = "none";
    const double DefaultBaselineTemperature = 0.067d;
    const double DefaultBaselineNoneLogit = 0.075d;
    const double DefaultChoiceTemperature = 1.050d;
    const double FitLogTemperatureMin = -5.0;
    const double FitLogTemperatureMax = 5.0;
    const int FitGridSteps = 200;
    const int FitRefineIterations = 80;

    readonly int dimensions;
    readonly double headTemperature;
    double choiceTemperature;
    readonly double noneIntercept;
    readonly bool hasNoneMlp;
    bool isCalibrated;

    VdmCosineAbstentionChoiceHead(int dimensions, double baselineTemperature, double baselineNoneLogit, double choiceTemperature)
    {
        if (dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), "Dimensions must be positive.");
        ValidatePositiveFinite(baselineTemperature, nameof(baselineTemperature));
        ValidateFinite(baselineNoneLogit, nameof(baselineNoneLogit));
        ValidatePositiveFinite(choiceTemperature, nameof(choiceTemperature));

        var intercept = baselineNoneLogit / baselineTemperature;
        if (!double.IsFinite(intercept))
            throw new ArgumentOutOfRangeException(nameof(baselineNoneLogit), "None intercept (baselineNoneLogit / baselineTemperature) must be finite.");

        this.dimensions = dimensions;
        headTemperature = baselineTemperature;
        this.choiceTemperature = choiceTemperature;
        noneIntercept = intercept;
        hasNoneMlp = false;
    }

    /// <summary>Gets the embedding dimension expected for state, question, and option vectors.</summary>
    public int Dimensions => dimensions;

    /// <summary>Gets the head temperature used for option cosine logits.</summary>
    public double HeadTemperature => headTemperature;

    /// <summary>Gets the default calibration/choice temperature used for softmax.</summary>
    public double ChoiceTemperature => choiceTemperature;

    /// <summary>Gets a value indicating whether this instance uses a learned none MLP.</summary>
    public bool HasNoneMlp => hasNoneMlp;

    /// <summary>Gets a value indicating whether this instance is a heuristic (untrained/uncalibrated) head.</summary>
    public bool IsHeuristic => !hasNoneMlp;

    /// <summary>
    /// Gets a value indicating whether a temperature calibration transform has been fitted and applied to this head.
    /// This means calibrated temperature scaling is applied; it does not claim ECE/bootstrap/report-backed certification.
    /// </summary>
    public bool IsCalibrated => isCalibrated;

    /// <summary>
    /// Creates a heuristic cosine-abstention head with no learned weights. The none logit is constant.
    /// </summary>
    public static VdmCosineAbstentionChoiceHead Heuristic(
        int dimensions,
        double baselineTemperature = DefaultBaselineTemperature,
        double baselineNoneLogit = DefaultBaselineNoneLogit,
        double choiceTemperature = DefaultChoiceTemperature)
        => new(dimensions, baselineTemperature, baselineNoneLogit, choiceTemperature);

    async ValueTask<VdmChoiceDecision?> IVdmChoiceHead.DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();

        string? questionText = VdmDecisionMapping.ContentsToText(context.Question.Instructions);
        if (string.IsNullOrWhiteSpace(questionText) || context.Options.Count == 0)
            return null;

        var optionLabels = new string[context.Options.Count];
        var optionEmbeddings = new ReadOnlyMemory<float>[context.Options.Count];
        for (int i = 0; i < context.Options.Count; i++)
        {
            var option = context.Options[i];
            if (IsNone(option.Id))
                return null;

            optionLabels[i] = option.Id;
            string optionText = string.IsNullOrWhiteSpace(option.Description) ? option.Id : option.Description!;
            optionEmbeddings[i] = await context.EmbedTextAsync(optionText, cancellationToken).ConfigureAwait(false);
        }

        ReadOnlyMemory<float> questionEmbedding = await context.EmbedTextAsync(questionText, cancellationToken).ConfigureAwait(false);
        return Score(context.StateEmbedding, questionEmbedding, optionEmbeddings, optionLabels);
    }

    /// <summary>
    /// Scores option embeddings for a state/question pair and returns a VDM choice decision.
    /// </summary>
    /// <param name="state">The state embedding.</param>
    /// <param name="question">The question embedding.</param>
    /// <param name="optionEmbeddings">Embeddings for each candidate option.</param>
    /// <param name="optionLabels">Labels for each candidate option.</param>
    /// <param name="calibrationTemperature">Optional softmax temperature override. Defaults to <see cref="ChoiceTemperature"/>.</param>
    /// <param name="abstentionThreshold">Optional confidence threshold in [0,1]; below it the decision abstains to <c>none</c>.</param>
    /// <returns>
    /// A choice decision including per-option probabilities and an implicit <c>none</c> probability.
    /// <c>Confidence</c> is the top overall probability (winner mass) and is not rewritten when abstention triggers;
    /// <c>Choice</c> becomes <c>none</c> when none wins or the threshold triggers; <c>Abstained</c> reports either case.
    /// </returns>
    /// <remarks>
    /// This head is heuristic by default. When <see cref="CalibrateTemperature"/> has been applied, <see cref="VdmChoiceDecision.Calibrated"/>
    /// reports <c>true</c> to indicate a fitted temperature-scaling transform is active; this is not ECE/bootstrap/report-backed certification.
    /// <paramref name="calibrationTemperature"/> is a per-call softmax temperature override, not a fitted calibration.
    /// </remarks>
    public VdmChoiceDecision Score(
        ReadOnlyMemory<float> state,
        ReadOnlyMemory<float> question,
        IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings,
        IReadOnlyList<string> optionLabels,
        double? calibrationTemperature = null,
        double? abstentionThreshold = null)
        => Score(state.Span, question.Span, optionEmbeddings, optionLabels, calibrationTemperature, abstentionThreshold);

    /// <summary>
    /// Scores option embeddings for a state/question pair and returns a VDM choice decision.
    /// </summary>
    public VdmChoiceDecision Score(
        ReadOnlySpan<float> state,
        ReadOnlySpan<float> question,
        IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings,
        IReadOnlyList<string> optionLabels,
        double? calibrationTemperature = null,
        double? abstentionThreshold = null)
    {
        ArgumentNullException.ThrowIfNull(optionEmbeddings);
        ArgumentNullException.ThrowIfNull(optionLabels);
        if (optionEmbeddings.Count != optionLabels.Count)
            throw new ArgumentException("Option embeddings and labels must have the same count.", nameof(optionLabels));
        if (optionLabels.Count < 1)
            throw new ArgumentException("At least one option is required.", nameof(optionLabels));
        if (state.Length != dimensions)
            throw new ArgumentException($"State dimension {state.Length} does not match head dimension {dimensions}.", nameof(state));
        if (question.Length != dimensions)
            throw new ArgumentException($"Question dimension {question.Length} does not match head dimension {dimensions}.", nameof(question));

        var labels = new string[optionLabels.Count];
        for (int i = 0; i < optionLabels.Count; i++)
        {
            var label = optionLabels[i] ?? throw new ArgumentException("Option labels must not contain null.", nameof(optionLabels));
            if (IsNone(label))
                throw new ArgumentException("Option labels must not include 'none'/'no_match'; the head adds a none outcome implicitly.", nameof(optionLabels));
            labels[i] = label;
        }

        var effectiveCalibrationTemperature = calibrationTemperature ?? choiceTemperature;
        ValidatePositiveFinite(effectiveCalibrationTemperature, nameof(calibrationTemperature));
        if (abstentionThreshold.HasValue)
        {
            var threshold = abstentionThreshold.Value;
            if (!double.IsFinite(threshold) || threshold < 0d || threshold > 1d)
                throw new ArgumentOutOfRangeException(nameof(abstentionThreshold), "Abstention threshold must be finite and in [0, 1].");
        }

        var optionSpans = new ReadOnlyMemory<float>[optionEmbeddings.Count];
        for (int i = 0; i < optionEmbeddings.Count; i++)
        {
            optionSpans[i] = optionEmbeddings[i];
            if (optionSpans[i].Length != dimensions)
                throw new ArgumentException($"Option embedding dimension {optionSpans[i].Length} at index {i} does not match head dimension {dimensions}.", nameof(optionEmbeddings));
        }

        var logits = ComputeLogitsCore(state, question, optionSpans);
        var probs = Softmax(logits, effectiveCalibrationTemperature);

        int bestOptionIndex = ArgMax(probs, labels.Length);
        string bestOption = labels[bestOptionIndex];
        double bestOptionProbability = probs[bestOptionIndex];
        double noneProbability = probs[labels.Length];

        var probabilities = new Dictionary<string, double>(labels.Length + 1, StringComparer.Ordinal);
        for (int i = 0; i < labels.Length; i++)
            probabilities[labels[i]] = probs[i];
        probabilities[NoneLabel] = noneProbability;

        bool noneWins = noneProbability > bestOptionProbability;
        bool belowThreshold = abstentionThreshold.HasValue && bestOptionProbability < abstentionThreshold.Value;
        bool abstained = noneWins || belowThreshold;
        string choice = abstained ? NoneLabel : bestOption;
        // Confidence is the top overall probability (winner mass) and is never rewritten on abstention.
        // This matches linear/reference semantics: threshold abstention changes the answer, not confidence.
        double confidence = Math.Max(bestOptionProbability, noneProbability);

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: abstained,
            Calibrated: isCalibrated);
    }

    double[] ComputeLogitsCore(ReadOnlySpan<float> state, ReadOnlySpan<float> question, IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings)
    {
        Span<float> centroid = dimensions <= 256 ? stackalloc float[dimensions] : new float[dimensions];
        ComputeCentroid(optionEmbeddings, centroid);

        Span<float> centeredQuestion = dimensions <= 256 ? stackalloc float[dimensions] : new float[dimensions];
        Subtract(question, centroid, centeredQuestion);
        NormalizeInPlace(centeredQuestion, nameof(question));

        Span<float> centeredOption = dimensions <= 256 ? stackalloc float[dimensions] : new float[dimensions];
        Span<float> stateHat = dimensions <= 256 ? stackalloc float[dimensions] : new float[dimensions];
        state.CopyTo(stateHat);
        NormalizeInPlace(stateHat, nameof(state));

        var logits = new double[optionEmbeddings.Count + 1];
        for (int i = 0; i < optionEmbeddings.Count; i++)
        {
            Subtract(optionEmbeddings[i].Span, centroid, centeredOption);
            NormalizeInPlace(centeredOption, nameof(optionEmbeddings));
            var cosine = TensorPrimitives.Dot(stateHat, centeredOption);
            logits[i] = cosine / headTemperature;
        }

        logits[optionEmbeddings.Count] = ComputeNoneLogit(stateHat, centeredQuestion);
        return logits;
    }

    /// <summary>
    /// Fits a post-hoc temperature scaling transform on labeled examples by minimizing mean negative
    /// log-likelihood over <c>log(temperature)</c> in <c>[-5, 5]</c>. Pass held-out examples (not the
    /// examples used to choose model options) for an honest fit. Temperature is inference-only.
    /// </summary>
    /// <param name="examples">Labeled cosine-scoring examples; each correct option must be present in the example labels.</param>
    /// <param name="apply">When <c>true</c>, sets <see cref="ChoiceTemperature"/> and marks the head calibrated; when <c>false</c>, the head is not modified.</param>
    /// <returns>The fitted temperature, example count, fitted and baseline negative log-likelihood, and whether it was applied.</returns>
    public VdmTemperatureCalibration CalibrateTemperature(IReadOnlyList<VdmCosineCalibrationExample> examples, bool apply = true)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two examples.", nameof(examples));

        var logits = new double[examples.Count][];
        var labels = new int[examples.Count];
        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.OptionEmbeddings is null) throw new ArgumentException("Example option embeddings must not be null.", nameof(examples));
            if (example.OptionLabels is null) throw new ArgumentException("Example option labels must not be null.", nameof(examples));
            if (example.OptionEmbeddings.Count != example.OptionLabels.Count)
                throw new ArgumentException("Option embeddings and labels must have the same count.", nameof(examples));
            if (example.OptionLabels.Count < 1)
                throw new ArgumentException("At least one option is required.", nameof(examples));
            if (example.State.Length != dimensions)
                throw new ArgumentException($"State dimension {example.State.Length} does not match head dimension {dimensions}.", nameof(examples));
            if (example.Question.Length != dimensions)
                throw new ArgumentException($"Question dimension {example.Question.Length} does not match head dimension {dimensions}.", nameof(examples));
            if (example.CorrectOption is null)
                throw new ArgumentException("Correct option must not be null.", nameof(examples));

            var optionSpans = new ReadOnlyMemory<float>[example.OptionEmbeddings.Count];
            for (int j = 0; j < example.OptionEmbeddings.Count; j++)
            {
                optionSpans[j] = example.OptionEmbeddings[j];
                if (optionSpans[j].Length != dimensions)
                    throw new ArgumentException($"Option embedding dimension {optionSpans[j].Length} at index {j} does not match head dimension {dimensions}.", nameof(examples));
                if (example.OptionLabels[j] is null)
                    throw new ArgumentException("Option labels must not contain null.", nameof(examples));
                if (IsNone(example.OptionLabels[j]))
                    throw new ArgumentException("Option labels must not include 'none'/'no_match'; the head adds a none outcome implicitly.", nameof(examples));
            }

            int label = IndexOfOption(example.OptionLabels, example.CorrectOption);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.CorrectOption}'.", nameof(examples));

            logits[i] = ComputeLogitsCore(example.State.Span, example.Question.Span, optionSpans);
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
            choiceTemperature = fittedTemperature;
            isCalibrated = true;
        }

        return new VdmTemperatureCalibration(
            Temperature: fittedTemperature,
            ExampleCount: examples.Count,
            NegativeLogLikelihood: fittedNll,
            BaselineNegativeLogLikelihood: baselineNll,
            Applied: apply);
    }

    double ComputeNoneLogit(ReadOnlySpan<float> stateHat, ReadOnlySpan<float> centeredQuestionHat)
    {
        // Heuristic mode: zero MLP => constant intercept. Weighted MLP seam reserved for future loadable weights.
        if (!hasNoneMlp)
            return noneIntercept;

        // Defensive future path (unreachable in heuristic mode): explicit to keep seam honest.
        _ = stateHat;
        _ = centeredQuestionHat;
        return noneIntercept;
    }

    static void ComputeCentroid(IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings, Span<float> centroid)
    {
        centroid.Clear();
        for (int i = 0; i < optionEmbeddings.Count; i++)
        {
            var option = optionEmbeddings[i].Span;
            for (int d = 0; d < centroid.Length; d++)
                centroid[d] += option[d];
        }

        var scale = 1f / optionEmbeddings.Count;
        for (int d = 0; d < centroid.Length; d++)
            centroid[d] *= scale;
    }

    static void Subtract(ReadOnlySpan<float> value, ReadOnlySpan<float> centroid, Span<float> destination)
    {
        if (destination.Length != value.Length || centroid.Length != value.Length)
            throw new ArgumentException("Vector lengths must match.");
        TensorPrimitives.Subtract(value, centroid, destination);
    }

    static void NormalizeInPlace(Span<float> vector, string paramName)
    {
        double sumSq = TensorPrimitives.SumOfSquares(vector);
        if (!double.IsFinite(sumSq) || sumSq <= 0d)
            throw new ArgumentException("Vector norm must be finite and non-zero.", paramName);

        var invNorm = (float)(1d / Math.Sqrt(sumSq));
        TensorPrimitives.Multiply(vector, invNorm, vector);
    }

    static double[] Softmax(double[] logits, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            var scaled = logits[i] / temperature;
            if (scaled > max) max = scaled;
        }

        var probs = new double[logits.Length];
        double sum = 0d;
        for (int i = 0; i < logits.Length; i++)
        {
            var value = Math.Exp((logits[i] / temperature) - max);
            probs[i] = value;
            sum += value;
        }

        if (sum <= 0d || !double.IsFinite(sum))
            throw new InvalidOperationException("Softmax produced a non-finite probability mass.");

        for (int i = 0; i < probs.Length; i++)
            probs[i] /= sum;
        return probs;
    }

    static int ArgMax(double[] values, int length)
    {
        int best = 0;
        for (int i = 1; i < length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    static int IndexOfOption(IReadOnlyList<string> options, string option)
    {
        for (int i = 0; i < options.Count; i++)
            if (string.Equals(options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }

    static double NegativeLogLikelihood(double[][] logits, int[] labels, double temperature)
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

    static double RefineLogTemperature(double[][] logits, int[] labels, double lo, double hi)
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

    static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    static void ValidatePositiveFinite(double value, string paramName)
    {
        if (!double.IsFinite(value) || value <= 0d)
            throw new ArgumentOutOfRangeException(paramName, "Value must be finite and positive.");
    }

    static void ValidateFinite(double value, string paramName)
    {
        if (!double.IsFinite(value))
            throw new ArgumentOutOfRangeException(paramName, "Value must be finite.");
    }
}
