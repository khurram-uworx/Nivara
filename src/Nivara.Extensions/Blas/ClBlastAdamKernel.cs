namespace Nivara.Extensions.Blas;

/// <summary>
/// Float Adam update on buffers that already live in one <see cref="ClBlastDeviceBlas" /> session.
/// This is not a GEMM and not an <c>IGemmProvider</c>. It does not upload or download.
/// </summary>
sealed class ClBlastAdamKernel : IDisposable
{
    const string Source = """
        __kernel void adam_f32(
            __global float* w,
            __global const float* g,
            __global float* m,
            __global float* v,
            int n,
            float lr,
            float beta1,
            float beta2,
            float oneMinusBeta1,
            float oneMinusBeta2,
            float biasCorr1,
            float biasCorr2,
            float eps,
            float wd)
        {
            int i = get_global_id(0);
            if (i >= n) return;
            float grad = g[i];
            float vi = beta2 * v[i] + oneMinusBeta2 * grad * grad;
            v[i] = vi;
            float mi = beta1 * m[i] + oneMinusBeta1 * grad;
            m[i] = mi;
            float update = (mi / biasCorr1) / (sqrt(vi / biasCorr2) + eps);
            update *= lr;
            if (wd != 0.0f)
                update += w[i] * (lr * wd);
            w[i] = w[i] - update;
        }
        """;

    readonly nint program;
    readonly nint kernel;
    int disposed;

    ClBlastAdamKernel(nint program, nint kernel)
    {
        this.program = program;
        this.kernel = kernel;
    }

    internal static ClBlastAdamKernel? TryCreate(nint context, nint device, out string error)
    {
        error = "";
        nint program = ClBlastInterop.clCreateProgramWithSource(context, 1, [Source], null, out int err);
        if (err != 0 || program == 0)
        {
            error = $"clCreateProgramWithSource failed: {err}";
            return null;
        }

        err = ClBlastInterop.clBuildProgram(program, 1, [device], null, 0, 0);
        if (err != 0)
        {
            error = "clBuildProgram failed: " + ReadBuildLog(program, device);
            ClBlastInterop.clReleaseProgram(program);
            return null;
        }

        nint kernel = ClBlastInterop.clCreateKernel(program, "adam_f32", out err);
        if (err != 0 || kernel == 0)
        {
            error = $"clCreateKernel failed: {err}";
            ClBlastInterop.clReleaseProgram(program);
            return null;
        }

        return new ClBlastAdamKernel(program, kernel);
    }

    internal DeviceBlasStatus Enqueue(
        nint queue,
        nint weight,
        nint grad,
        nint moment,
        nint momentSq,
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
        if (!SetMem(0, weight) || !SetMem(1, grad) || !SetMem(2, moment) || !SetMem(3, momentSq))
            return new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, 0, "AdamStep", "clSetKernelArg failed");
        if (ClBlastInterop.clSetKernelArg(kernel, 4, sizeof(int), ref n) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 5, sizeof(float), ref learningRate) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 6, sizeof(float), ref beta1) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 7, sizeof(float), ref beta2) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 8, sizeof(float), ref oneMinusBeta1) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 9, sizeof(float), ref oneMinusBeta2) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 10, sizeof(float), ref biasCorr1) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 11, sizeof(float), ref biasCorr2) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 12, sizeof(float), ref eps) != 0
            || ClBlastInterop.clSetKernelArg(kernel, 13, sizeof(float), ref weightDecay) != 0)
            return new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, 0, "AdamStep", "clSetKernelArg failed");

        nuint[] global = [(nuint)n];
        int status = ClBlastInterop.clEnqueueNDRangeKernel(queue, kernel, 1, null, global, null, 0, 0, 0);
        return status == 0
            ? DeviceBlasStatus.Success("AdamStep")
            : new DeviceBlasStatus(DeviceBlasStatusCode.BackendError, status, "AdamStep", $"clEnqueueNDRangeKernel {status}");
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
            return;
        if (kernel != 0)
            ClBlastInterop.clReleaseKernel(kernel);
        if (program != 0)
            ClBlastInterop.clReleaseProgram(program);
    }

    bool SetMem(uint index, nint handle)
        => ClBlastInterop.clSetKernelArg(kernel, index, (nuint)IntPtr.Size, ref handle) == 0;

    static string ReadBuildLog(nint program, nint device)
    {
        ClBlastInterop.clGetProgramBuildInfo(program, device, ClBlastInterop.CL_PROGRAM_BUILD_LOG, 0, 0, out nuint size);
        if (size == 0)
            return "no build log";
        byte[] buf = new byte[(int)size];
        unsafe
        {
            fixed (byte* p = buf)
            {
                int err = ClBlastInterop.clGetProgramBuildInfo(program, device, ClBlastInterop.CL_PROGRAM_BUILD_LOG, size, (nint)p, out _);
                if (err != 0)
                    return $"build log unreadable: {err}";
            }
        }
        return System.Text.Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\n', '\r');
    }
}
