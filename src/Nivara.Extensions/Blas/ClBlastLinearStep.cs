using System.Buffers;

namespace Nivara.Extensions.Blas;

/// <summary>
/// One float linear multiply on a <see cref="ClBlastDeviceBlas" /> session.
/// </summary>
/// <remarks>
/// Weights stay on the device for the life of this object. Each mini-batch is an
/// explicit upload. Forward is <c>predictions = input · weightᵀ</c>, matching
/// <c>Linear&lt;float&gt;</c> with bias disabled: weight is stored <c>[out, in]</c>.
/// Backward runs the two GEMMs that layer runs: input gradient is
/// <c>dOutput · weight</c>, and weight gradient is <c>dOutputᵀ · input</c>.
/// The transpose of <c>dOutput</c> is done on the host, as <c>Linear&lt;float&gt;</c> does,
/// then uploaded. Gradients are downloaded for a host optimizer. The caller uploads
/// the updated weights again. This is not a hidden <c>IGemmProvider</c> and it does
/// not keep activations resident across the optimizer. Bias is not applied.
/// The session is not owned. Disposing this releases only the buffers it allocated.
/// </remarks>
public sealed class ClBlastLinearStep : IDisposable
{
    readonly ClBlastDeviceBlas session;
    readonly IDeviceBuffer weight;
    readonly IDeviceBuffer input;
    readonly IDeviceBuffer output;
    readonly IDeviceBuffer dOutput;
    readonly IDeviceBuffer dInput;
    readonly IDeviceBuffer gradT;
    readonly IDeviceBuffer dWeight;
    int disposed;

    ClBlastLinearStep(
        ClBlastDeviceBlas session,
        int inFeatures,
        int outFeatures,
        int maxBatch,
        IDeviceBuffer weight,
        IDeviceBuffer input,
        IDeviceBuffer output,
        IDeviceBuffer dOutput,
        IDeviceBuffer dInput,
        IDeviceBuffer gradT,
        IDeviceBuffer dWeight)
    {
        this.session = session;
        InFeatures = inFeatures;
        OutFeatures = outFeatures;
        MaxBatch = maxBatch;
        this.weight = weight;
        this.input = input;
        this.output = output;
        this.dOutput = dOutput;
        this.dInput = dInput;
        this.gradT = gradT;
        this.dWeight = dWeight;
        LastStatus = DeviceBlasStatus.Success("ClBlastLinearStep");
    }

    /// <summary>Input features. Weight is stored <c>[out, in]</c>.</summary>
    public int InFeatures { get; }

    /// <summary>Output features.</summary>
    public int OutFeatures { get; }

    /// <summary>Largest batch <see cref="Forward" /> and <see cref="Backward" /> accept.</summary>
    public int MaxBatch { get; }

    /// <summary>GEMM submits issued by this step. Copies and finishes are not counted.</summary>
    public int SubmitCount { get; private set; }

    /// <summary>Status of the most recent operation, including a failed copy or finish.</summary>
    public DeviceBlasStatus LastStatus { get; private set; }

    /// <summary>
    /// Allocates resident buffers and uploads <paramref name="weights" />.
    /// <paramref name="weights" /> is row-major <c>[outFeatures, inFeatures]</c>.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="session" /> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A dimension is not positive.</exception>
    /// <exception cref="ArgumentException"><paramref name="weights" /> is not <c>out × in</c>.</exception>
    /// <exception cref="InvalidOperationException">The initial upload failed.</exception>
    public static ClBlastLinearStep Create(
        ClBlastDeviceBlas session,
        int inFeatures,
        int outFeatures,
        int maxBatch,
        ReadOnlySpan<float> weights)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inFeatures);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outFeatures);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxBatch);
        int weightCount = checked(outFeatures * inFeatures);
        if (weights.Length != weightCount)
            throw new ArgumentException($"weights length ({weights.Length}) must be {weightCount}.", nameof(weights));

        IDeviceBuffer weight = session.CreateBuffer(DeviceBlasPrecision.Single, weightCount);
        IDeviceBuffer input = session.CreateBuffer(DeviceBlasPrecision.Single, checked(maxBatch * inFeatures));
        IDeviceBuffer output = session.CreateBuffer(DeviceBlasPrecision.Single, checked(maxBatch * outFeatures));
        IDeviceBuffer dOutput = session.CreateBuffer(DeviceBlasPrecision.Single, checked(maxBatch * outFeatures));
        IDeviceBuffer dInput = session.CreateBuffer(DeviceBlasPrecision.Single, checked(maxBatch * inFeatures));
        IDeviceBuffer gradT = session.CreateBuffer(DeviceBlasPrecision.Single, checked(outFeatures * maxBatch));
        IDeviceBuffer dWeight = session.CreateBuffer(DeviceBlasPrecision.Single, weightCount);
        var step = new ClBlastLinearStep(session, inFeatures, outFeatures, maxBatch, weight, input, output, dOutput, dInput, gradT, dWeight);
        DeviceBlasStatus uploaded = step.UploadWeights(weights);
        if (!uploaded.IsSuccess)
        {
            step.Dispose();
            throw new InvalidOperationException(uploaded.Detail ?? uploaded.Operation);
        }
        return step;
    }

    /// <summary>
    /// Replaces the resident weight. Call this after the host optimizer steps.
    /// The span must be <c>[out, in]</c>.
    /// </summary>
    public DeviceBlasStatus UploadWeights(ReadOnlySpan<float> weights)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        if (weights.Length != OutFeatures * InFeatures)
            return Fail(Invalid("UploadWeights", $"weights length ({weights.Length}) must be {OutFeatures * InFeatures}."));
        return Fail(session.CopyToDevice(weights, weight, 0));
    }

    /// <summary>
    /// Uploads <paramref name="input" /> and downloads <c>input · weightᵀ</c>.
    /// <paramref name="input" /> is <c>[batch, in]</c>. <paramref name="predictions" /> is <c>[batch, out]</c>.
    /// </summary>
    public DeviceBlasStatus Forward(ReadOnlySpan<float> input, int batch, Span<float> predictions)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        if (!TryBatch(batch, input.Length, InFeatures, predictions.Length, OutFeatures, "Forward", out DeviceBlasStatus bad))
            return bad;
        if (!Ok(session.CopyToDevice(input, this.input, 0)))
            return LastStatus;
        // Weight is stored [out, in] = [n, k]. That is the transposed-B layout.
        if (!Ok(Submit(session.Gemm(this.input, weight, output, batch, OutFeatures, InFeatures, bTransposed: true))))
            return LastStatus;
        if (!Ok(session.Queue.Finish()))
            return LastStatus;
        return Fail(session.CopyToHost(output, predictions, 0));
    }

    /// <summary>
    /// Uploads the batch and <paramref name="outputGradient" />, runs both backward GEMMs,
    /// and downloads the gradients. Does not accumulate into a previous weight gradient.
    /// </summary>
    /// <param name="input"><c>[batch, in]</c>, the same values passed to <see cref="Forward" />.</param>
    /// <param name="outputGradient"><c>[batch, out]</c>.</param>
    /// <param name="batch">Row count. Must be in <c>1..MaxBatch</c>.</param>
    /// <param name="weightGradient"><c>[out, in]</c>. Overwritten, not accumulated.</param>
    /// <param name="inputGradient"><c>[batch, in]</c>.</param>
    public DeviceBlasStatus Backward(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> outputGradient,
        int batch,
        Span<float> weightGradient,
        Span<float> inputGradient)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        if (!TryBatch(batch, input.Length, InFeatures, outputGradient.Length, OutFeatures, "Backward", out DeviceBlasStatus bad))
            return bad;
        if (weightGradient.Length != OutFeatures * InFeatures)
            return Fail(Invalid("Backward", $"weightGradient length ({weightGradient.Length}) must be {OutFeatures * InFeatures}."));
        if (inputGradient.Length != batch * InFeatures)
            return Fail(Invalid("Backward", $"inputGradient length ({inputGradient.Length}) must be {batch * InFeatures}."));

        if (!Ok(session.CopyToDevice(input, this.input, 0)))
            return LastStatus;
        if (!Ok(session.CopyToDevice(outputGradient, dOutput, 0)))
            return LastStatus;
        // dInput = dOutput · weight. Weight is stored [out, in] = [k, n], not transposed.
        if (!Ok(Submit(session.Gemm(dOutput, weight, dInput, batch, InFeatures, OutFeatures, bTransposed: false))))
            return LastStatus;

        int gradTCount = OutFeatures * batch;
        float[] rented = ArrayPool<float>.Shared.Rent(gradTCount);
        try
        {
            Span<float> transposed = rented.AsSpan(0, gradTCount);
            for (int row = 0; row < batch; row++)
            {
                for (int col = 0; col < OutFeatures; col++)
                    transposed[col * batch + row] = outputGradient[row * OutFeatures + col];
            }
            if (!Ok(session.CopyToDevice(transposed, gradT, 0)))
                return LastStatus;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }

        // dWeight = dOutputᵀ · input. Input is stored [batch, in] = [k, n].
        if (!Ok(Submit(session.Gemm(gradT, this.input, dWeight, OutFeatures, InFeatures, batch, bTransposed: false))))
            return LastStatus;
        if (!Ok(session.Queue.Finish()))
            return LastStatus;
        if (!Ok(session.CopyToHost(dWeight, weightGradient, 0)))
            return LastStatus;
        return Fail(session.CopyToHost(dInput, inputGradient, 0));
    }

    /// <summary>Releases the buffers this step allocated. Does not dispose the session.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
            return;
        dWeight.Dispose();
        gradT.Dispose();
        dInput.Dispose();
        dOutput.Dispose();
        output.Dispose();
        input.Dispose();
        weight.Dispose();
    }

    bool TryBatch(int batch, int inputLength, int inputWidth, int outputLength, int outputWidth, string operation, out DeviceBlasStatus bad)
    {
        if (batch <= 0 || batch > MaxBatch)
        {
            bad = Fail(Invalid(operation, $"batch ({batch}) must be in 1..{MaxBatch}."));
            return false;
        }
        int expectedInput = batch * inputWidth;
        if (inputLength != expectedInput)
        {
            bad = Fail(Invalid(operation, $"input length ({inputLength}) must be {expectedInput}."));
            return false;
        }
        int expectedOutput = batch * outputWidth;
        if (outputLength != expectedOutput)
        {
            bad = Fail(Invalid(operation, $"output length ({outputLength}) must be {expectedOutput}."));
            return false;
        }
        bad = default;
        return true;
    }

    DeviceBlasStatus Submit(DeviceBlasStatus status)
    {
        SubmitCount++;
        return Fail(status);
    }

    bool Ok(DeviceBlasStatus status) => Fail(status).IsSuccess;

    static DeviceBlasStatus Invalid(string operation, string detail)
        => new(DeviceBlasStatusCode.InvalidArgument, 0, operation, detail);

    DeviceBlasStatus Fail(DeviceBlasStatus status)
    {
        LastStatus = status;
        return status;
    }
}
