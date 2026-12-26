using System.Numerics.Tensors;
using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// Silk/OpenCL cosine-abstention choice head. Centered vectors are L2-normalized on the device
/// and option logits are a device GEMM. The caller owns <see cref="SilkRuntime"/>. There is no
/// CPU fallback and no learned none MLP. F32 only.
/// </summary>
/// <remarks>
/// The option centroid and the zero-norm check stay on the host. State is normalized as given;
/// only question and options are centered, matching <see cref="VdmCosineAbstentionChoiceHead"/>.
/// Temperature and abstention stay on the host over downloaded logits.
/// </remarks>
public sealed class SilkVdmCosineAbstentionChoiceHead : IVdmChoiceHead
{
    const string NoneLabel = "none";
    const double DefaultBaselineTemperature = 0.067d;
    const double DefaultBaselineNoneLogit = 0.075d;
    const double DefaultChoiceTemperature = 1.050d;

    readonly SilkRuntime runtime;
    readonly int dimensions;
    readonly double headTemperature;
    readonly double noneIntercept;
    double choiceTemperature;
    bool isCalibrated;

    /// <summary>
    /// Creates a heuristic cosine-abstention head. The none logit is the constant intercept.
    /// </summary>
    public SilkVdmCosineAbstentionChoiceHead(
        SilkRuntime runtime,
        int dimensions,
        double baselineTemperature = DefaultBaselineTemperature,
        double baselineNoneLogit = DefaultBaselineNoneLogit,
        double choiceTemperature = DefaultChoiceTemperature)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), "Dimensions must be positive.");
        VdmChoicePolicy.ValidatePositiveFinite(baselineTemperature, nameof(baselineTemperature));
        VdmChoicePolicy.ValidateFinite(baselineNoneLogit, nameof(baselineNoneLogit));
        VdmChoicePolicy.ValidatePositiveFinite(choiceTemperature, nameof(choiceTemperature));

        var intercept = baselineNoneLogit / baselineTemperature;
        if (!double.IsFinite(intercept))
            throw new ArgumentOutOfRangeException(nameof(baselineNoneLogit), "None intercept (baselineNoneLogit / baselineTemperature) must be finite.");

        this.runtime = runtime;
        this.dimensions = dimensions;
        headTemperature = baselineTemperature;
        this.choiceTemperature = choiceTemperature;
        noneIntercept = intercept;
    }

    /// <summary>Gets the embedding dimension.</summary>
    public int Dimensions => dimensions;

    /// <summary>Gets the head temperature used for option cosine logits.</summary>
    public double HeadTemperature => headTemperature;

    /// <summary>Gets the default calibration/choice temperature used for softmax.</summary>
    public double ChoiceTemperature => choiceTemperature;

    /// <summary>Gets a value indicating whether this instance uses a learned none MLP. Always false.</summary>
    public bool HasNoneMlp => false;

    /// <summary>Gets a value indicating whether this instance is a heuristic head. Always true.</summary>
    public bool IsHeuristic => true;

    /// <summary>
    /// Gets a value indicating whether a temperature calibration transform has been fitted and applied.
    /// This is not ECE certification.
    /// </summary>
    public bool IsCalibrated => isCalibrated;

    /// <inheritdoc />
    public async ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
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
            if (VdmChoicePolicy.IsNone(option.Id))
                return null;

            optionLabels[i] = option.Id;
            string optionText = string.IsNullOrWhiteSpace(option.Description) ? option.Id : option.Description!;
            optionEmbeddings[i] = await context.EmbedTextAsync(optionText, cancellationToken).ConfigureAwait(false);
        }

        ReadOnlyMemory<float> questionEmbedding = await context.EmbedTextAsync(questionText, cancellationToken).ConfigureAwait(false);
        return Score(context.StateEmbedding, questionEmbedding, optionEmbeddings, optionLabels);
    }

    /// <summary>Scores option embeddings for a state/question pair.</summary>
    public VdmChoiceDecision Score(
        ReadOnlyMemory<float> state,
        ReadOnlyMemory<float> question,
        IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings,
        IReadOnlyList<string> optionLabels,
        double? calibrationTemperature = null,
        double? abstentionThreshold = null)
        => Score(state.Span, question.Span, optionEmbeddings, optionLabels, calibrationTemperature, abstentionThreshold);

    /// <summary>Scores option embeddings for a state/question pair.</summary>
    public VdmChoiceDecision Score(
        ReadOnlySpan<float> state,
        ReadOnlySpan<float> question,
        IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings,
        IReadOnlyList<string> optionLabels,
        double? calibrationTemperature = null,
        double? abstentionThreshold = null)
    {
        var labels = Validate(state, question, optionEmbeddings, optionLabels, calibrationTemperature, abstentionThreshold);
        var effectiveCalibrationTemperature = calibrationTemperature ?? choiceTemperature;
        var logits = ComputeLogits(state, question, optionEmbeddings);
        var probs = VdmChoicePolicy.Softmax(logits, effectiveCalibrationTemperature);

        int bestOptionIndex = VdmChoicePolicy.ArgMax(probs, labels.Length);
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
        double confidence = Math.Max(bestOptionProbability, noneProbability);

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: abstained,
            Calibrated: isCalibrated,
            AbstentionThreshold: abstentionThreshold);
    }

    /// <summary>
    /// Fits a post-hoc temperature on labeled examples. The solve is the shared host bisection.
    /// </summary>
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

            for (int j = 0; j < example.OptionEmbeddings.Count; j++)
            {
                if (example.OptionEmbeddings[j].Length != dimensions)
                    throw new ArgumentException($"Option embedding dimension {example.OptionEmbeddings[j].Length} at index {j} does not match head dimension {dimensions}.", nameof(examples));
                if (example.OptionLabels[j] is null)
                    throw new ArgumentException("Option labels must not contain null.", nameof(examples));
                if (VdmChoicePolicy.IsNone(example.OptionLabels[j]))
                    throw new ArgumentException("Option labels must not include 'none'/'no_match'; the head adds a none outcome implicitly.", nameof(examples));
            }

            int label = IndexOfOption(example.OptionLabels, example.CorrectOption);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.CorrectOption}'.", nameof(examples));

            logits[i] = ComputeLogits(example.State.Span, example.Question.Span, example.OptionEmbeddings);
            labels[i] = label;
            distinctLabels.Add(label);
        }
        if (distinctLabels.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two distinct target labels.", nameof(examples));

        var fit = VdmTemperatureFit.Solve(logits, labels);
        if (apply)
        {
            choiceTemperature = fit.Temperature;
            isCalibrated = true;
        }

        return new VdmTemperatureCalibration(
            Temperature: fit.Temperature,
            ExampleCount: examples.Count,
            NegativeLogLikelihood: fit.NegativeLogLikelihood,
            BaselineNegativeLogLikelihood: fit.BaselineNegativeLogLikelihood,
            Applied: apply);
    }

    string[] Validate(
        ReadOnlySpan<float> state,
        ReadOnlySpan<float> question,
        IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings,
        IReadOnlyList<string> optionLabels,
        double? calibrationTemperature,
        double? abstentionThreshold)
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
            if (VdmChoicePolicy.IsNone(label))
                throw new ArgumentException("Option labels must not include 'none'/'no_match'; the head adds a none outcome implicitly.", nameof(optionLabels));
            labels[i] = label;
            if (optionEmbeddings[i].Length != dimensions)
                throw new ArgumentException($"Option embedding dimension {optionEmbeddings[i].Length} at index {i} does not match head dimension {dimensions}.", nameof(optionEmbeddings));
        }

        var effectiveCalibrationTemperature = calibrationTemperature ?? choiceTemperature;
        VdmChoicePolicy.ValidatePositiveFinite(effectiveCalibrationTemperature, nameof(calibrationTemperature));
        if (abstentionThreshold.HasValue)
        {
            var threshold = abstentionThreshold.Value;
            if (!double.IsFinite(threshold) || threshold < 0d || threshold > 1d)
                throw new ArgumentOutOfRangeException(nameof(abstentionThreshold), "Abstention threshold must be finite and in [0, 1].");
        }

        return labels;
    }

    double[] ComputeLogits(ReadOnlySpan<float> state, ReadOnlySpan<float> question, IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings)
    {
        int count = optionEmbeddings.Count;
        Span<float> centroid = dimensions <= 256 ? stackalloc float[dimensions] : new float[dimensions];
        centroid.Clear();
        for (int i = 0; i < count; i++)
        {
            var option = optionEmbeddings[i].Span;
            for (int d = 0; d < dimensions; d++)
                centroid[d] += option[d];
        }
        float scale = 1f / count;
        for (int d = 0; d < dimensions; d++)
            centroid[d] *= scale;

        var stateHat = new float[dimensions];
        var centeredOptions = new float[count * dimensions];
        var centeredQuestion = new float[dimensions];
        SubtractChecked(question, centroid, centeredQuestion, nameof(question));
        state.CopyTo(stateHat);
        RequireNorm(stateHat, nameof(state));
        for (int i = 0; i < count; i++)
            SubtractChecked(optionEmbeddings[i].Span, centroid, centeredOptions.AsSpan(i * dimensions, dimensions), nameof(optionEmbeddings));

        nint stateBuf = runtime.Allocate(dimensions);
        nint optionBuf = runtime.Allocate(count * dimensions);
        nint dots = runtime.Allocate(count);
        try
        {
            runtime.Upload(stateBuf, stateHat);
            runtime.Upload(optionBuf, centeredOptions);
            SilkLauncher.L2Normalize(runtime, stateBuf, stateBuf, 1, dimensions);
            SilkLauncher.L2Normalize(runtime, optionBuf, optionBuf, count, dimensions);
            SilkLauncher.GemmNt(runtime, stateBuf, optionBuf, dots, 1, dimensions, count);
            runtime.Finish();
            var dotValues = runtime.Download(dots, count);
            var logits = new double[count + 1];
            for (int i = 0; i < count; i++)
                logits[i] = dotValues[i] / headTemperature;
            logits[count] = noneIntercept;
            return logits;
        }
        finally
        {
            runtime.Release(stateBuf);
            runtime.Release(optionBuf);
            runtime.Release(dots);
        }
    }

    static void SubtractChecked(ReadOnlySpan<float> value, ReadOnlySpan<float> centroid, Span<float> destination, string paramName)
    {
        TensorPrimitives.Subtract(value, centroid, destination);
        RequireNorm(destination, paramName);
    }

    static void RequireNorm(ReadOnlySpan<float> vector, string paramName)
    {
        double sumSq = TensorPrimitives.SumOfSquares(vector);
        if (!double.IsFinite(sumSq) || sumSq <= 0d)
            throw new ArgumentException("Vector norm must be finite and non-zero.", paramName);
    }

    static int IndexOfOption(IReadOnlyList<string> options, string option)
    {
        for (int i = 0; i < options.Count; i++)
            if (string.Equals(options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }
}
