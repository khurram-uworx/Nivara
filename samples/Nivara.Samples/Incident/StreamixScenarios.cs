using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Expressions;
using Nivara.Extensions.Blas;
using Nivara.Streamix;
using Streamix;

namespace Nivara.Samples.Incident;

/// <summary>
/// Streamix integration scenarios for the Nivara Incident Lab.
/// Demonstrates fault-tolerant streaming, event-time windowed analytics,
/// and online AutoDiff learning using the Nivara × Streamix bridge.
/// </summary>
public static class StreamixScenarios
{
    /// <summary>
    /// Scenario 1: Fault-tolerant streaming with retries and checkpointing.
    /// Streams incident data through a Flux pipeline with retry and checkpoint operators.
    /// </summary>
    public static async Task<StreamingSummary> RunFaultTolerantStreaming(
        string datasetPath,
        IncidentScenario scenario,
        int chunkSize = 10000,
        CancellationToken ct = default)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        int rowCount = 0;
        int chunkCount = 0;

        using var query = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"))
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd));

        await query.ToFlux(chunkSize: chunkSize)
            .Retry(3, (attempt, ex) =>
            {
                Console.WriteLine($"  [retry] attempt {attempt}: {ex.Message}");
                return TimeSpan.FromMilliseconds(100 * attempt);
            })
            .Checkpoint("incident-stream")
            .ForEachAsync(chunk =>
            {
                Interlocked.Add(ref rowCount, chunk.RowCount);
                Interlocked.Increment(ref chunkCount);
            }, ct);

        return new StreamingSummary(rowCount, chunkCount);
    }

    /// <summary>
    /// Scenario 2: Event-time windowed analytics using ToFluxWithTimestamp + WindowByTime.
    /// Demonstrates timestamped streaming with event-time windowing, Nivara columnar analytics
    /// (RollingMean) inside each window, and per-window aggregation.
    /// </summary>
    public static async Task<WindowedAnalyticsSummary> RunWindowedAnalytics(
        string datasetPath,
        IncidentScenario scenario,
        int chunkSize = 10000,
        CancellationToken ct = default)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        var windowResults = new List<WindowResult>();
        int totalRows = 0;

        using var query = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"))
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd));

        await query
            .ToFluxWithTimestamp(
                row => new DateTimeOffset(row.GetValue<long>("Timestamp"), TimeSpan.Zero),
                chunkSize: chunkSize)
            .WindowByTime(TimeSpan.FromMinutes(5), TimeSpan.FromMinutes(1))
            .FlatMap(async window =>
            {
                var frame = await window.ToNivaraFrameAsync(ct);
                if (frame.RowCount == 0)
                    return WindowResult.Empty;

                using var result = frame.AsQueryFrame()
                    .RollingMean("DurationMs", "RollingAvgDuration", windowSize: 10, minPeriods: 1)
                    .Collect();

                var durations = result.GetColumn<double>("DurationMs");
                var rollingAvg = result.GetColumn<double>("RollingAvgDuration");
                var statusCodes = result.GetColumn<int>("StatusCode");
                var timestamps = result.GetColumn<long>("Timestamp");

                double avgDuration = durations.Average();
                double lastRollingAvg = rollingAvg[rollingAvg.Length - 1];
                int errorCount = 0;
                for (int i = 0; i < statusCodes.Length; i++)
                    if (statusCodes[i] >= 500) errorCount++;
                double errorRate = (double)errorCount / statusCodes.Length;

                // The generator draws each row's offset within its minute at random, so rows inside
                // a window are not in timestamp order. Taking the first and last position yielded
                // an inverted WindowStart/WindowEnd whenever the extremes were not at the edges.
                var windowStart = new DateTimeOffset(timestamps.Min(), TimeSpan.Zero);
                var windowEnd = new DateTimeOffset(timestamps.Max(), TimeSpan.Zero);

                Interlocked.Add(ref totalRows, result.RowCount);
                return new WindowResult(windowStart, windowEnd, result.RowCount, avgDuration, lastRollingAvg, errorRate);
            })
            .ForEachAsync(result =>
            {
                lock (windowResults)
                {
                    windowResults.Add(result);
                }
            }, ct);

        return new WindowedAnalyticsSummary(totalRows, windowResults);
    }

    /// <summary>Width of the online GEMM stress. Not a claimed speedup shape.</summary>
    public const int OnlineFeatures = 64;

    /// <summary>
    /// Scenario 3: Online AutoDiff learning over streaming mini-batches.
    /// The model is <c>Linear&lt;float&gt;(64, 64)</c> with bias off, so the multiply is a
    /// real GEMM. <paramref name="device" /> selects the explicit CLBlast step. When it is
    /// null, <c>Linear.Forward</c> runs on the host and a registered OpenBLAS provider can
    /// see it. The two paths are not bit-identical.
    /// </summary>
    public static async Task<AutoDiffSummary> RunOnlineAutoDiffLearning(
        string datasetPath,
        IncidentScenario scenario,
        int batchSize = 128,
        int epochs = 3,
        CancellationToken ct = default,
        ClBlastDeviceBlas? device = null)
    {
        var incidentStart = scenario.IncidentStart.Ticks;
        var incidentEnd = scenario.IncidentEnd.Ticks;

        var model = new Linear<float>(OnlineFeatures, OnlineFeatures, bias: false);
        var optimizer = new Adam<float>((float)1e-3);
        optimizer.AddParameterGroup(model.GetParameters().Values);
        var lossFn = new MSELoss<float>(Reduction.Mean);
        model.Weight!.Tensor.Data.TryGetSpan(out var initialWeights);
        using ClBlastLinearStep? step = device is null
            ? null
            : ClBlastLinearStep.Create(device, OnlineFeatures, OnlineFeatures, batchSize, initialWeights);

        int totalBatches = 0;
        float lastLoss = 0f;

        using var query = Ingestion.LoadParquet(Path.Combine(datasetPath, "requests.parquet"))
            .Where(ColumnExpressions.Col("Timestamp") >= ColumnExpressions.Lit(incidentStart))
            .Where(ColumnExpressions.Col("Timestamp") <= ColumnExpressions.Lit(incidentEnd));

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            if (ct.IsCancellationRequested) break;

            await query
                .ToFluxRows(chunkSize: 10000)
                .BufferFrames(batchSize)
                .Map(frame =>
                {
                    var durations = frame.GetColumn<double>("DurationMs").ToArray();
                    var statusCodes = frame.GetColumn<int>("StatusCode").ToArray();
                    int rows = durations.Length;
                    var inputs = new float[rows * OnlineFeatures];
                    var targets = new float[rows * OnlineFeatures];
                    FillOnlineBatch(durations, statusCodes, inputs, targets);

                    float lossValue;
                    if (step is null)
                    {
                        using (GradientUtils.Grad())
                        {
                            var inputTensor = ReverseGradTensor<float>.FromMatrix(inputs, rows, OnlineFeatures);
                            var pred = model.Forward(inputTensor);
                            var targetTensor = ReverseGradTensor<float>.FromMatrix(targets, rows, OnlineFeatures);
                            var loss = lossFn.Forward(pred, targetTensor);
                            loss.Backward();
                            optimizer.Step();
                            optimizer.ZeroGrad();
                            lossValue = loss[0];
                        }
                    }
                    else
                    {
                        lossValue = TrainDeviceBatch(step, inputs, targets, rows);
                    }

                    Interlocked.Increment(ref totalBatches);
                    return lossValue;
                })
                .ForEachAsync(lossValue =>
                {
                    lastLoss = lossValue;
                }, ct);
        }

        if (step is not null)
        {
            model.Weight!.Tensor.Data.TryGetSpan(out var hostWeights);
            var downloaded = new float[hostWeights.Length];
            Require(step.DownloadWeights(downloaded));
            downloaded.CopyTo(model.Weight.Tensor.Data.AsWritableSpan());
        }

        return new AutoDiffSummary(totalBatches, lastLoss, model, step?.SubmitCount ?? 0);
    }

    /// <summary>
    /// Dense 64-wide features from duration and status. Feature <c>f</c> is
    /// <c>durationSeconds * (1 + 0.01f) + error * ((f % 3) + 1) * 0.1</c>.
    /// The target repeats the error flag so the loss has a matching width.
    /// </summary>
    internal static void FillOnlineBatch(double[] durations, int[] statusCodes, float[] inputs, float[] targets)
    {
        for (int row = 0; row < durations.Length; row++)
        {
            float durationSeconds = (float)(durations[row] / 1000.0);
            float error = statusCodes[row] >= 500 ? 1f : 0f;
            int offset = row * OnlineFeatures;
            for (int f = 0; f < OnlineFeatures; f++)
            {
                inputs[offset + f] = durationSeconds * (1f + 0.01f * f) + error * ((f % 3) + 1) * 0.1f;
                targets[offset + f] = error;
            }
        }
    }

    static float TrainDeviceBatch(
        ClBlastLinearStep step,
        float[] inputs,
        float[] targets,
        int rows)
    {
        var predictions = new float[rows * OnlineFeatures];
        Require(step.Forward(inputs, rows, predictions));
        float loss = 0f;
        var dOutput = new float[predictions.Length];
        float scale = 2f / predictions.Length;
        for (int i = 0; i < predictions.Length; i++)
        {
            float diff = predictions[i] - targets[i];
            loss += diff * diff;
            dOutput[i] = diff * scale;
        }
        loss /= predictions.Length;

        var dWeight = new float[OnlineFeatures * OnlineFeatures];
        var dInput = new float[predictions.Length];
        Require(step.Backward(inputs, dOutput, rows, dWeight, dInput));
        Require(step.AdamStep(learningRate: 1e-3f));
        return loss;
    }

    static void Require(DeviceBlasStatus status)
    {
        if (!status.IsSuccess)
            throw new InvalidOperationException($"{status.Operation} failed: {status.Detail}");
    }

    public sealed record StreamingSummary(int TotalRows, int ChunksProcessed);

    public sealed record WindowResult(
        DateTimeOffset WindowStart,
        DateTimeOffset WindowEnd,
        int RowCount,
        double AverageDurationMs,
        double RollingAvgDurationMs,
        double ErrorRate)
    {
        public static readonly WindowResult Empty = new(default, default, 0, 0, 0, 0);
    }

    public sealed record WindowedAnalyticsSummary(int TotalRows, IReadOnlyList<WindowResult> Windows);

    public sealed record AutoDiffSummary(int TrainingBatches, float FinalLoss, Linear<float> Model, int DeviceSubmits = 0);
}
