using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Utilities;
using Nivara.Execution;
using System.Diagnostics;
using System.Numerics;
using System.Numerics.Tensors;

namespace Nivara.AutoDiff.Training;

/// <summary>
/// Data-parallel training loop: splits each epoch's rows into chunks, computes forward passes
/// and losses for all chunks in parallel inside <see cref="GradientUtils.Grad"/> scopes,
/// backpropagates each chunk, sums the gradients, applies a single optimizer step, and reports
/// per-epoch metrics including the summed-gradient norm.
/// </summary>
public class DataParallelTrainer<T> : IDisposable where T : struct, IFloatingPointIeee754<T>
{
    readonly Module<T> model;
    readonly DataLoader<T>? loader;
    readonly Func<int, IEnumerable<NivaraFrame>>? frameBatchesForEpoch;
    readonly string[]? frameFeatureColumns;
    readonly string[]? frameLabelColumns;
    readonly Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn;
    readonly Optimizer.Optimizer<T> optimizer;
    readonly int epochs;
    readonly int? maxDegreeOfParallelism;
    bool disposed;

    /// <summary>
    /// Creates a data-parallel trainer.
    /// </summary>
    /// <param name="model">The model to train</param>
    /// <param name="loader">The data loader supplying the dataset</param>
    /// <param name="lossFn">Loss function of (output, labels)</param>
    /// <param name="optimizer">The optimizer used to update parameters</param>
    /// <param name="epochs">Number of epochs to run</param>
    /// <param name="maxDegreeOfParallelism">Optional cap on parallel workers; defaults to the processor count</param>
    /// <exception cref="ArgumentNullException">Thrown when any required argument is null</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="epochs"/> is not positive</exception>
    public DataParallelTrainer(
        Module<T> model,
        DataLoader<T> loader,
        Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn,
        Optimizer.Optimizer<T> optimizer,
        int epochs,
        int? maxDegreeOfParallelism = null)
    {
        this.model = model ?? throw new ArgumentNullException(nameof(model));
        this.loader = loader ?? throw new ArgumentNullException(nameof(loader));
        this.lossFn = lossFn ?? throw new ArgumentNullException(nameof(lossFn));
        this.optimizer = optimizer ?? throw new ArgumentNullException(nameof(optimizer));

        if (epochs <= 0)
            throw new ArgumentException("Epochs must be positive.", nameof(epochs));

        this.epochs = epochs;
        this.maxDegreeOfParallelism = maxDegreeOfParallelism;
    }

    /// <summary>
    /// Creates a data-parallel trainer over a frame and frame-level batching parameters,
    /// constructing the <see cref="TensorDataset{T}"/> and <see cref="DataLoader{T}"/> internally.
    /// </summary>
    /// <param name="model">The model to train</param>
    /// <param name="frame">The source frame</param>
    /// <param name="featureColumns">The feature column names</param>
    /// <param name="labelColumns">The label column names</param>
    /// <param name="batchSize">The number of rows per batch (must be positive)</param>
    /// <param name="shuffle">Whether to shuffle rows per epoch</param>
    /// <param name="seed">Optional RNG seed for deterministic shuffling</param>
    /// <param name="lossFn">Loss function of (output, labels)</param>
    /// <param name="optimizer">The optimizer used to update parameters</param>
    /// <param name="epochs">Number of epochs to run</param>
    /// <param name="maxDegreeOfParallelism">Optional cap on parallel workers; defaults to the processor count</param>
    public DataParallelTrainer(
        Module<T> model,
        NivaraFrame frame,
        string[] featureColumns,
        string[] labelColumns,
        int batchSize,
        bool shuffle,
        int? seed,
        Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn,
        Optimizer.Optimizer<T> optimizer,
        int epochs,
        int? maxDegreeOfParallelism = null)
        : this(model, CreateLoader(frame, featureColumns, labelColumns, batchSize, shuffle, seed),
            lossFn, optimizer, epochs, maxDegreeOfParallelism)
    {
    }

    /// <summary>
    /// Creates a data-parallel trainer over a frame and frame-level batching parameters,
    /// constructing the <see cref="TensorDataset{T}"/> and <see cref="DataLoader{T}"/> internally.
    /// </summary>
    /// <param name="model">The model to train</param>
    /// <param name="frame">The source frame</param>
    /// <param name="featureColumns">The feature column names</param>
    /// <param name="labelColumn">The single label column name</param>
    /// <param name="batchSize">The number of rows per batch (must be positive)</param>
    /// <param name="shuffle">Whether to shuffle rows per epoch</param>
    /// <param name="seed">Optional RNG seed for deterministic shuffling</param>
    /// <param name="lossFn">Loss function of (output, labels)</param>
    /// <param name="optimizer">The optimizer used to update parameters</param>
    /// <param name="epochs">Number of epochs to run</param>
    /// <param name="maxDegreeOfParallelism">Optional cap on parallel workers; defaults to the processor count</param>
    public DataParallelTrainer(
        Module<T> model,
        NivaraFrame frame,
        string[] featureColumns,
        string labelColumn,
        int batchSize,
        bool shuffle,
        int? seed,
        Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn,
        Optimizer.Optimizer<T> optimizer,
        int epochs,
        int? maxDegreeOfParallelism = null)
        : this(model, frame, featureColumns, [labelColumn], batchSize, shuffle, seed,
            lossFn, optimizer, epochs, maxDegreeOfParallelism)
    {
    }

    /// <summary>
    /// Creates a data-parallel trainer over frame-level batches produced by a per-epoch provider,
    /// such as <c>epoch =&gt; frame.Shuffle(seed + epoch).Batch(batchSize)</c>. The provider owns
    /// shuffling and batch sizing; each epoch's batches are processed in parallel and their
    /// gradients are summed before a single optimizer step.
    /// </summary>
    /// <param name="model">The model to train</param>
    /// <param name="batchesForEpoch">Produces the frame batches for each 1-based epoch</param>
    /// <param name="featureColumns">The feature column names (at least one)</param>
    /// <param name="labelColumns">The label column names (at least one)</param>
    /// <param name="lossFn">Loss function of (output, labels)</param>
    /// <param name="optimizer">The optimizer used to update parameters</param>
    /// <param name="epochs">Number of epochs to run</param>
    /// <param name="maxDegreeOfParallelism">Optional cap on parallel workers; defaults to the processor count</param>
    public DataParallelTrainer(
        Module<T> model,
        Func<int, IEnumerable<NivaraFrame>> batchesForEpoch,
        string[] featureColumns,
        string[] labelColumns,
        Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn,
        Optimizer.Optimizer<T> optimizer,
        int epochs,
        int? maxDegreeOfParallelism = null)
    {
        this.model = model ?? throw new ArgumentNullException(nameof(model));
        ArgumentNullException.ThrowIfNull(batchesForEpoch);
        this.lossFn = lossFn ?? throw new ArgumentNullException(nameof(lossFn));
        this.optimizer = optimizer ?? throw new ArgumentNullException(nameof(optimizer));
        ValidateColumns(featureColumns, labelColumns);

        if (epochs <= 0)
            throw new ArgumentException("Epochs must be positive.", nameof(epochs));

        frameBatchesForEpoch = batchesForEpoch;
        frameFeatureColumns = featureColumns;
        frameLabelColumns = labelColumns;
        this.epochs = epochs;
        this.maxDegreeOfParallelism = maxDegreeOfParallelism;
    }

    /// <summary>
    /// Creates a data-parallel trainer over frame-level batches produced by a per-epoch provider,
    /// using a single label column.
    /// </summary>
    /// <param name="model">The model to train</param>
    /// <param name="batchesForEpoch">Produces the frame batches for each 1-based epoch</param>
    /// <param name="featureColumns">The feature column names (at least one)</param>
    /// <param name="labelColumn">The single label column name</param>
    /// <param name="lossFn">Loss function of (output, labels)</param>
    /// <param name="optimizer">The optimizer used to update parameters</param>
    /// <param name="epochs">Number of epochs to run</param>
    /// <param name="maxDegreeOfParallelism">Optional cap on parallel workers; defaults to the processor count</param>
    public DataParallelTrainer(
        Module<T> model,
        Func<int, IEnumerable<NivaraFrame>> batchesForEpoch,
        string[] featureColumns,
        string labelColumn,
        Func<ReverseGradTensor<T>, ReverseGradTensor<T>, ReverseGradTensor<T>> lossFn,
        Optimizer.Optimizer<T> optimizer,
        int epochs,
        int? maxDegreeOfParallelism = null)
        : this(model, batchesForEpoch, featureColumns, [labelColumn], lossFn, optimizer, epochs, maxDegreeOfParallelism)
    {
    }

    static DataLoader<T> CreateLoader(
        NivaraFrame frame,
        string[] featureColumns,
        string[] labelColumns,
        int batchSize,
        bool shuffle,
        int? seed)
    {
        var dataset = new TensorDataset<T>(frame, featureColumns, labelColumns);
        return new DataLoader<T>(dataset, batchSize, shuffle, seed);
    }

    static void ValidateColumns(string[] featureColumns, string[] labelColumns)
    {
        ArgumentNullException.ThrowIfNull(featureColumns);
        ArgumentNullException.ThrowIfNull(labelColumns);
        if (featureColumns.Length == 0)
            throw new ArgumentException("At least one feature column is required.", nameof(featureColumns));
        if (labelColumns.Length == 0)
            throw new ArgumentException("At least one label column is required.", nameof(labelColumns));
    }

    /// <summary>
    /// Runs the data-parallel training loop for all configured epochs.
    /// </summary>
    /// <returns>A summary of the training run</returns>
    public DataParallelTrainingResult<T> Run()
    {
        var epochResults = new List<DataParallelEpochResult<T>>(epochs);
        var totalSw = Stopwatch.StartNew();
        var maxDop = GetMaxDegreeOfParallelism();

        var dataLoader = loader;
        TensorDataset<T>? dataset = dataLoader?.Dataset;
        int[]? sharedIndices = null;
        List<(int Start, int Length)>? ranges = null;

        if (dataset is not null)
        {
            sharedIndices = new int[dataset.Count];
            for (int i = 0; i < sharedIndices.Length; i++)
                sharedIndices[i] = i;
            ranges = ParallelExecutionHelper.CreateChunkRanges(dataset.Count, dataLoader!.BatchSize);
        }

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            OnEpochStart(epoch);

            DataParallelEpochResult<T> epochResult;
            if (dataset is not null && sharedIndices is not null && ranges is not null)
            {
                for (int i = 0; i < sharedIndices.Length; i++)
                    sharedIndices[i] = i;
                CreateShuffledIndices(sharedIndices, dataset.Count, epoch, dataLoader!.Shuffle, dataLoader.Seed);
                epochResult = RunEpoch(epoch, ranges.Count, maxDop,
                    i => dataset.GetBatch(sharedIndices.AsSpan(ranges[i].Start, ranges[i].Length)));
            }
            else
            {
                var frames = frameBatchesForEpoch!(epoch);
                var frameList = frames as IReadOnlyList<NivaraFrame> ?? frames.ToArray();
                epochResult = RunEpoch(epoch, frameList.Count, maxDop,
                    i => TensorDataset<T>.CreateBatch(frameList[i], frameFeatureColumns!, frameLabelColumns!));
            }

            epochResults.Add(epochResult);
            OnEpochEnd(epoch, epochResult);
        }

        totalSw.Stop();
        return new DataParallelTrainingResult<T>(epochResults, totalSw.Elapsed);
    }

    int GetMaxDegreeOfParallelism()
    {
        var hasTrainableMixedParameters = model.GetTrainableMixedParameters().Count > 0;
        return hasTrainableMixedParameters
            ? 1
            : ParallelExecutionHelper.GetRecommendedParallelism(
                maxDegreeOfParallelism ?? Environment.ProcessorCount);
    }

    DataParallelEpochResult<T> RunEpoch(
        int epoch,
        int chunkCount,
        int maxDop,
        Func<int, Batch<T>> getBatch)
    {
        var epochSw = Stopwatch.StartNew();

        var allGradients = new List<Dictionary<string, T[]>>(chunkCount);
        var totalLoss = T.Zero;
        int batchCount = 0;

        var forwardResults = new (ReverseGradTensor<T> output, ReverseGradTensor<T> loss)?[chunkCount];

        if (maxDop <= 1 || chunkCount <= 1)
        {
            for (int i = 0; i < chunkCount; i++)
            {
                var batch = getBatch(i);

                using var gradScope = GradientUtils.Grad();
                var output = model.Forward(batch.Features);
                var loss = lossFn(output, batch.Labels);

                forwardResults[i] = (output, loss);
            }
        }
        else
        {
            Parallel.For(0, chunkCount, new ParallelOptions { MaxDegreeOfParallelism = maxDop }, i =>
            {
                var batch = getBatch(i);

                using var gradScope = GradientUtils.Grad();
                var output = model.Forward(batch.Features);
                var loss = lossFn(output, batch.Labels);

                forwardResults[i] = (output, loss);
            });
        }

        for (int i = 0; i < chunkCount; i++)
        {
            var result = forwardResults[i];
            if (result is not { } r) continue;

            try
            {
                using var gradScope = GradientUtils.Grad();
                r.loss.Backward();
                batchCount++;

                T lossVal = r.loss[0];
                totalLoss += lossVal;

                var snapshot = CloneGradients();
                allGradients.Add(snapshot);
            }
            finally
            {
                r.loss.Dispose();
                r.output.Dispose();
            }
        }

        T avgLoss = T.Zero;
        double gradNorm = 0;
        if (allGradients.Count > 0)
        {
            SumAndApplyGradients(allGradients);
            gradNorm = ComputeGradientNorm();
            optimizer.Step();
            optimizer.ZeroGrad();

            avgLoss = batchCount > 0
                ? totalLoss / T.CreateChecked(batchCount)
                : T.Zero;
        }

        epochSw.Stop();

        return new DataParallelEpochResult<T>
        {
            Epoch = epoch,
            Loss = avgLoss,
            Elapsed = epochSw.Elapsed,
            Workers = maxDop,
            Chunks = chunkCount,
            GradientNorm = gradNorm
        };
    }

    static int[] CreateShuffledIndices(int[] indices, int totalRows, int epoch, bool shuffle, int? seed)
    {
        if (shuffle)
        {
            var rng = new Random(seed ?? (epoch * 397));
            for (int i = totalRows - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }

        return indices;
    }

    Dictionary<string, T[]> CloneGradients()
    {
        var snapshot = new Dictionary<string, T[]>();
        var parameters = model.Parameters();

        foreach (var (name, tensor) in parameters)
        {
            if (tensor.Grad != null)
            {
                var length = tensor.Grad.Length;
                var gradData = new T[length];
                tensor.Grad.CopyTo(gradData.AsSpan(), T.Zero);
                snapshot[name] = gradData;
            }
        }

        return snapshot;
    }

    void SumAndApplyGradients(List<Dictionary<string, T[]>> allGradients)
    {
        if (allGradients.Count == 0) return;

        var parameters = model.Parameters();
        int chunkCount = allGradients.Count;

        foreach (var (name, tensor) in parameters)
        {
            if (!allGradients[0].ContainsKey(name)) continue;

            int length = allGradients[0][name].Length;
            var summed = new T[length];

            for (int c = 0; c < chunkCount; c++)
            {
                if (!allGradients[c].TryGetValue(name, out var chunkGrad)) continue;

                TensorPrimitives.Add(summed, chunkGrad, summed);
            }

            tensor.Grad = NivaraColumn.Create(summed);
        }
    }

    double ComputeGradientNorm()
    {
        double sumSq = 0;
        var parameters = model.Parameters();

        foreach (var (_, tensor) in parameters)
        {
            if (tensor.Grad == null) continue;

            var grad = tensor.Grad;
            for (int i = 0; i < grad.Length; i++)
            {
                double val = double.CreateChecked(grad[i]);
                sumSq += val * val;
            }
        }

        return Math.Sqrt(sumSq);
    }

    /// <summary>
    /// Disposes the model and optimizer.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    void Dispose(bool disposing)
    {
        if (disposed) return;
        if (disposing)
        {
            model.Dispose();
            optimizer.Dispose();
        }
        disposed = true;
    }

    /// <summary>Called at the start of each epoch. Override to hook epoch boundaries.</summary>
    /// <param name="epoch">The epoch number about to start</param>
    protected virtual void OnEpochStart(int epoch) { }

    /// <summary>Called at the end of each epoch. Override to hook epoch completion.</summary>
    /// <param name="epoch">The epoch number that finished</param>
    /// <param name="result">The epoch result</param>
    protected virtual void OnEpochEnd(int epoch, DataParallelEpochResult<T> result) { }
}
