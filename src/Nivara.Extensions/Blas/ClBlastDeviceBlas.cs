namespace Nivara.Extensions.Blas;

/// <summary>
/// An owned CLBlast session: one OpenCL context, one queue, and the buffers it allocated.
/// Opening one does not register <c>IGemmProvider</c> or <c>IGemvProvider</c> and does not
/// upload on GEMM or GEMV. Dispose releases the device resources. The returned object is
/// the scope.
/// </summary>
public sealed class ClBlastDeviceBlas : IDeviceBlasContext
{
    readonly object gate = new();
    readonly List<ClBlastBuffer> buffers = [];
    nint context;
    nint queue;
    nint device;
    int disposed;
    ClBlastAdamKernel? adam;

    ClBlastDeviceBlas(nint context, nint queue, nint device, string deviceName, bool supportsDouble)
    {
        this.context = context;
        this.queue = queue;
        this.device = device;
        DeviceName = deviceName;
        SupportsDouble = supportsDouble;
        Queue = new ClBlastQueue(this);
    }

    /// <inheritdoc />
    public IDeviceQueue Queue { get; }

    /// <inheritdoc />
    public bool SupportsDouble { get; }

    /// <inheritdoc />
    public string DeviceName { get; }

    internal static ClBlastDeviceBlas? Open(string? dllPath, bool throwOnFailure)
    {
        if (!ClBlastInterop.TryPrepare(dllPath, out string detail))
        {
            NivaraBlas.Note("CLBlast", detail);
            if (throwOnFailure)
                throw new InvalidOperationException(NivaraBlas.LastDiagnostic);
            return null;
        }

        if (!ClBlastInterop.TryOpenDevice(out nint context, out nint queue, out nint device, out string name, out bool fp64, out string error))
        {
            NivaraBlas.Note("CLBlast", error);
            if (throwOnFailure)
                throw new InvalidOperationException(NivaraBlas.LastDiagnostic);
            return null;
        }

        NivaraBlas.Note("CLBlast", string.IsNullOrEmpty(detail) ? name : $"{detail}; device {name}");
        return new ClBlastDeviceBlas(context, queue, device, name, fp64);
    }

    /// <summary>
    /// Opt-in pre-initialization of every CLBlast kernel for this device.
    /// <see cref="NivaraBlas.UseClBlast(string?)" /> does not call this. There is no cache directory.
    /// </summary>
    public DeviceBlasStatus FillCache()
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        int status = ClBlastInterop.CLBlastFillCache(device);
        return FromBlast(status, "CLBlastFillCache");
    }

    /// <inheritdoc />
    public IDeviceBuffer CreateBuffer(DeviceBlasPrecision precision, int elementCount)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        if (elementCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount));
        int bytes = precision == DeviceBlasPrecision.Double ? sizeof(double) : sizeof(float);
        nint handle = ClBlastInterop.CreateBuffer(context, elementCount, bytes);
        var buffer = new ClBlastBuffer(this, handle, precision, elementCount);
        lock (gate)
            buffers.Add(buffer);
        return buffer;
    }

    /// <inheritdoc />
    public DeviceBlasStatus CopyToDevice(ReadOnlySpan<float> source, IDeviceBuffer destination, long elementOffset)
        => CopyToDevice(source, destination, elementOffset, DeviceBlasPrecision.Single);

    /// <inheritdoc />
    public DeviceBlasStatus CopyToDevice(ReadOnlySpan<double> source, IDeviceBuffer destination, long elementOffset)
        => CopyToDevice(source, destination, elementOffset, DeviceBlasPrecision.Double);

    /// <inheritdoc />
    public DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<float> destination, long elementOffset)
        => CopyToHost(source, destination, elementOffset, DeviceBlasPrecision.Single);

    /// <inheritdoc />
    public DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<double> destination, long elementOffset)
        => CopyToHost(source, destination, elementOffset, DeviceBlasPrecision.Double);

    /// <summary>
    /// Submits row-major GEMM at offset 0. <paramref name="bTransposed" /> is required so the
    /// layout is not inferred. When it is <see langword="true" />, B is stored <c>[n, k]</c>
    /// and its leading dimension is <paramref name="k" />. Does not upload or finish.
    /// </summary>
    public DeviceBlasStatus Gemm(IDeviceBuffer a, IDeviceBuffer b, IDeviceBuffer c, int m, int n, int k, bool bTransposed)
    {
        var request = new DeviceGemmRequest(
            m, n, k,
            DeviceBlasTranspose.None,
            bTransposed ? DeviceBlasTranspose.Transpose : DeviceBlasTranspose.None,
            k, bTransposed ? k : n, n,
            0, 0, 0);
        return Gemm(a, b, c, request);
    }

    /// <inheritdoc />
    public DeviceBlasStatus Gemm(IDeviceBuffer a, IDeviceBuffer b, IDeviceBuffer c, in DeviceGemmRequest request)
    {
        if (!TryBuffers(a, b, c, out ClBlastBuffer? aa, out ClBlastBuffer? bb, out ClBlastBuffer? cc, out DeviceBlasStatus bad))
            return bad;
        if (aa!.Precision != bb!.Precision || aa.Precision != cc!.Precision)
            return Invalid("Gemm", "buffer precisions differ");
        if (aa.Precision == DeviceBlasPrecision.Double && !SupportsDouble)
            return NoDouble("Gemm");
        if (request.M <= 0 || request.N <= 0 || request.K <= 0)
            return Invalid("Gemm", "dimensions must be positive");
        if (request.LeadingDimensionA <= 0 || request.LeadingDimensionB <= 0 || request.LeadingDimensionC <= 0)
            return Invalid("Gemm", "leading dimensions must be positive");

        int transA = Transpose(request.ATranspose);
        int transB = Transpose(request.BTranspose);
        nint q = queue;
        int status = aa.Precision == DeviceBlasPrecision.Single
            ? ClBlastInterop.CLBlastSgemm(ClBlastInterop.LayoutRowMajor, transA, transB,
                (nuint)request.M, (nuint)request.N, (nuint)request.K, 1f,
                aa.Handle, (nuint)request.OffsetA, (nuint)request.LeadingDimensionA,
                bb.Handle, (nuint)request.OffsetB, (nuint)request.LeadingDimensionB,
                0f, cc.Handle, (nuint)request.OffsetC, (nuint)request.LeadingDimensionC,
                ref q, 0)
            : ClBlastInterop.CLBlastDgemm(ClBlastInterop.LayoutRowMajor, transA, transB,
                (nuint)request.M, (nuint)request.N, (nuint)request.K, 1d,
                aa.Handle, (nuint)request.OffsetA, (nuint)request.LeadingDimensionA,
                bb.Handle, (nuint)request.OffsetB, (nuint)request.LeadingDimensionB,
                0d, cc.Handle, (nuint)request.OffsetC, (nuint)request.LeadingDimensionC,
                ref q, 0);
        AdoptQueue(q);
        return FromBlast(status, aa.Precision == DeviceBlasPrecision.Single ? "CLBlastSgemm" : "CLBlastDgemm");
    }

    /// <summary>
    /// Submits <c>y[outputs] = A[outputs, inputs] * x[inputs]</c> at offset 0.
    /// A is row-major with leading dimension <paramref name="inputs" />. Does not upload or finish.
    /// </summary>
    public DeviceBlasStatus Gemv(IDeviceBuffer a, IDeviceBuffer x, IDeviceBuffer y, int outputs, int inputs)
    {
        var request = new DeviceGemvRequest(outputs, inputs, DeviceBlasTranspose.None, inputs, 0, 0, 0, 1, 1);
        return Gemv(a, x, y, request);
    }

    /// <inheritdoc />
    public DeviceBlasStatus Gemv(IDeviceBuffer a, IDeviceBuffer x, IDeviceBuffer y, in DeviceGemvRequest request)
    {
        if (!TryBuffers(a, x, y, out ClBlastBuffer? aa, out ClBlastBuffer? xx, out ClBlastBuffer? yy, out DeviceBlasStatus bad))
            return bad;
        if (aa!.Precision != xx!.Precision || aa.Precision != yy!.Precision)
            return Invalid("Gemv", "buffer precisions differ");
        if (aa.Precision == DeviceBlasPrecision.Double && !SupportsDouble)
            return NoDouble("Gemv");
        if (request.Outputs <= 0 || request.Inputs <= 0 || request.IncrementX <= 0 || request.IncrementY <= 0)
            return Invalid("Gemv", "outputs, inputs, and increments must be positive");
        if (request.LeadingDimensionA <= 0)
            return Invalid("Gemv", "leading dimension must be positive");

        int transA = Transpose(request.ATranspose);
        nint q = queue;
        int status = aa.Precision == DeviceBlasPrecision.Single
            ? ClBlastInterop.CLBlastSgemv(ClBlastInterop.LayoutRowMajor, transA,
                (nuint)request.Outputs, (nuint)request.Inputs, 1f,
                aa.Handle, (nuint)request.OffsetA, (nuint)request.LeadingDimensionA,
                xx.Handle, (nuint)request.OffsetX, (nuint)request.IncrementX,
                0f, yy.Handle, (nuint)request.OffsetY, (nuint)request.IncrementY,
                ref q, 0)
            : ClBlastInterop.CLBlastDgemv(ClBlastInterop.LayoutRowMajor, transA,
                (nuint)request.Outputs, (nuint)request.Inputs, 1d,
                aa.Handle, (nuint)request.OffsetA, (nuint)request.LeadingDimensionA,
                xx.Handle, (nuint)request.OffsetX, (nuint)request.IncrementX,
                0d, yy.Handle, (nuint)request.OffsetY, (nuint)request.IncrementY,
                ref q, 0);
        AdoptQueue(q);
        return FromBlast(status, aa.Precision == DeviceBlasPrecision.Single ? "CLBlastSgemv" : "CLBlastDgemv");
    }

    /// <summary>
    /// Submits one float Adam update on buffers owned by this session. Does not upload,
    /// download, or finish. <paramref name="n" /> is the element count of every buffer.
    /// </summary>
    internal DeviceBlasStatus AdamUpdate(
        IDeviceBuffer weight,
        IDeviceBuffer grad,
        IDeviceBuffer moment,
        IDeviceBuffer momentSq,
        int n,
        float learningRate,
        float beta1,
        float beta2,
        float oneMinusBeta1,
        float oneMinusBeta2,
        float biasCorr1,
        float biasCorr2,
        float eps,
        float weightDecay)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        if (!TryOne(weight, out ClBlastBuffer? w, out DeviceBlasStatus bad)
            || !TryOne(grad, out ClBlastBuffer? g, out bad)
            || !TryOne(moment, out ClBlastBuffer? m, out bad)
            || !TryOne(momentSq, out ClBlastBuffer? v, out bad))
            return bad;
        if (adam is null)
        {
            adam = ClBlastAdamKernel.TryCreate(context, device, out string error);
            if (adam is null)
                return new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, 0, "AdamStep", error);
        }
        return adam.Enqueue(
            queue, w!.Handle, g!.Handle, m!.Handle, v!.Handle, n,
            learningRate, beta1, beta2, oneMinusBeta1, oneMinusBeta2,
            biasCorr1, biasCorr2, eps, weightDecay);
    }

    /// <summary>Releases buffers, the queue, and the context. Idempotent.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
            return;
        adam?.Dispose();
        ClBlastBuffer[] owned;
        lock (gate)
        {
            owned = [.. buffers];
            buffers.Clear();
        }
        foreach (ClBlastBuffer buffer in owned)
            buffer.Release();
        if (queue != 0)
            ClBlastInterop.clReleaseCommandQueue(queue);
        if (context != 0)
            ClBlastInterop.clReleaseContext(context);
        queue = 0;
        context = 0;
        device = 0;
    }

    internal DeviceBlasStatus Finish()
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        int status = ClBlastInterop.clFinish(queue);
        return status == 0
            ? DeviceBlasStatus.Success("clFinish")
            : new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, "clFinish", ClBlastInterop.StatusName(status));
    }

    internal DeviceBlasStatus Flush()
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        int status = ClBlastInterop.clFlush(queue);
        return status == 0
            ? DeviceBlasStatus.Success("clFlush")
            : new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, "clFlush", ClBlastInterop.StatusName(status));
    }

    DeviceBlasStatus CopyToDevice<T>(ReadOnlySpan<T> source, IDeviceBuffer destination, long elementOffset, DeviceBlasPrecision precision)
        where T : unmanaged
    {
        if (!TryOne(destination, out ClBlastBuffer? buffer, out DeviceBlasStatus bad))
            return bad;
        if (buffer!.Precision != precision)
            return Invalid("CopyToDevice", "buffer precision does not match the host span");
        if (elementOffset < 0 || source.Length > buffer!.ElementCount - elementOffset)
            return Invalid("CopyToDevice", "offset or length is outside the buffer");
        unsafe
        {
            fixed (T* p = source)
            {
                int status = ClBlastInterop.WriteBytes(queue, buffer.Handle, elementOffset, sizeof(T), source.Length, (nint)p);
                return status == 0
                    ? DeviceBlasStatus.Success("CopyToDevice")
                    : new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, "CopyToDevice", $"clEnqueueWriteBuffer {status}");
            }
        }
    }

    DeviceBlasStatus CopyToHost<T>(IDeviceBuffer source, Span<T> destination, long elementOffset, DeviceBlasPrecision precision)
        where T : unmanaged
    {
        if (!TryOne(source, out ClBlastBuffer? buffer, out DeviceBlasStatus bad))
            return bad;
        if (buffer!.Precision != precision)
            return Invalid("CopyToHost", "buffer precision does not match the host span");
        if (elementOffset < 0 || destination.Length > buffer!.ElementCount - elementOffset)
            return Invalid("CopyToHost", "offset or length is outside the buffer");
        unsafe
        {
            fixed (T* p = destination)
            {
                int status = ClBlastInterop.ReadBytes(queue, buffer.Handle, elementOffset, sizeof(T), destination.Length, (nint)p);
                return status == 0
                    ? DeviceBlasStatus.Success("CopyToHost")
                    : new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, "CopyToHost", $"clEnqueueReadBuffer {status}");
            }
        }
    }

    bool TryBuffers(
        IDeviceBuffer a, IDeviceBuffer b, IDeviceBuffer c,
        out ClBlastBuffer? aa, out ClBlastBuffer? bb, out ClBlastBuffer? cc,
        out DeviceBlasStatus status)
    {
        aa = bb = cc = null;
        if (!TryOne(a, out aa, out status) || !TryOne(b, out bb, out status) || !TryOne(c, out cc, out status))
            return false;
        status = DeviceBlasStatus.Success("buffers");
        return true;
    }

    bool TryOne(IDeviceBuffer buffer, out ClBlastBuffer? typed, out DeviceBlasStatus status)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        typed = buffer as ClBlastBuffer;
        if (typed is null || typed.Owner != this)
        {
            status = Invalid("buffer", "buffer is null or belongs to another context");
            return false;
        }
        if (typed.Disposed)
        {
            status = Invalid("buffer", "buffer is disposed");
            return false;
        }
        status = DeviceBlasStatus.Success("buffer");
        return true;
    }

    void AdoptQueue(nint replacement)
    {
        if (replacement == 0 || replacement == queue)
            return;
        nint previous = queue;
        queue = replacement;
        if (previous != 0)
            ClBlastInterop.clReleaseCommandQueue(previous);
    }

    static int Transpose(DeviceBlasTranspose transpose)
        => transpose == DeviceBlasTranspose.Transpose ? ClBlastInterop.TransposeYes : ClBlastInterop.TransposeNo;

    static DeviceBlasStatus NoDouble(string operation)
        => new(DeviceBlasStatusCode.UnsupportedCapability, ClBlastInterop.NoDoublePrecision, operation, "CLBlastNoDoublePrecision");

    static DeviceBlasStatus Invalid(string operation, string detail)
        => new(DeviceBlasStatusCode.InvalidArgument, 0, operation, detail);

    static DeviceBlasStatus FromBlast(int status, string operation)
    {
        if (status == 0)
            return DeviceBlasStatus.Success(operation);
        if (status == ClBlastInterop.NoDoublePrecision)
            return new DeviceBlasStatus(DeviceBlasStatusCode.UnsupportedCapability, status, operation, "CLBlastNoDoublePrecision");
        return new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, operation, ClBlastInterop.StatusName(status));
    }

    sealed class ClBlastQueue(ClBlastDeviceBlas owner) : IDeviceQueue
    {
        public DeviceBlasStatus Finish() => owner.Finish();

        public DeviceBlasStatus Flush() => owner.Flush();
    }

    sealed class ClBlastBuffer(ClBlastDeviceBlas owner, nint handle, DeviceBlasPrecision precision, int elementCount) : IDeviceBuffer
    {
        int released;

        internal ClBlastDeviceBlas Owner { get; } = owner;

        internal nint Handle { get; } = handle;

        internal bool Disposed => released != 0;

        public DeviceBlasPrecision Precision { get; } = precision;

        public int ElementCount { get; } = elementCount;

        public void Dispose() => Release();

        internal void Release()
        {
            if (Interlocked.Exchange(ref released, 1) != 0)
                return;
            if (Handle != 0)
                ClBlastInterop.clReleaseMemObject(Handle);
        }
    }
}
