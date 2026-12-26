using System.Runtime.InteropServices;
using System.Text;

namespace Nivara.Extensions.Blas;

/// <summary>
/// CLBlast and OpenCL ICD bindings for the device-buffer seam. The Extensions assembly
/// already has its one <see cref="NativeLibrary.SetDllImportResolver" /> (OpenBLAS), so this
/// type preloads <c>clblast.dll</c> with <see cref="NativeLibrary.Load(string)" /> and then
/// P/Invokes the already-loaded module. It does not register a second resolver and it does
/// not call <c>CLBlastFillCache</c>.
/// </summary>
static class ClBlastInterop
{
    const string ClBlastDll = "clblast";
    const string OpenClDll = "OpenCL";

    const int CL_SUCCESS = 0;
    const ulong CL_DEVICE_TYPE_GPU = 1 << 2;
    const ulong CL_MEM_READ_WRITE = 1 << 0;
    const uint CL_DEVICE_NAME = 0x102B;
    const uint CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032;

    internal const int LayoutRowMajor = 101;
    internal const int TransposeNo = 111;
    internal const int TransposeYes = 112;
    internal const int NoDoublePrecision = -2044;

    internal static string? LoadedPath { get; private set; }

    internal static bool TryPrepare(string? explicitPath, out string detail)
    {
        if (!string.IsNullOrEmpty(explicitPath))
        {
            string full = Path.GetFullPath(explicitPath);
            if (!File.Exists(full))
            {
                detail = $"UNAVAILABLE: clblast.dll not found at {full} (explicit path).";
                return false;
            }

            if (LoadedPath is { } loaded && !string.Equals(Path.GetFullPath(loaded), full, StringComparison.OrdinalIgnoreCase))
            {
                detail = $"UNAVAILABLE: CLBlast is already loaded from {loaded}; the explicit path {full} is ignored for this process.";
                return false;
            }

            return TryLoad(full, out detail);
        }

        if (LoadedPath is { } already)
        {
            detail = $"loaded {already}";
            return true;
        }

        foreach (string candidate in CandidatePaths())
        {
            if (File.Exists(candidate))
                return TryLoad(candidate, out detail);
        }

        detail = "UNAVAILABLE: clblast.dll not found. Looked at: " + string.Join(" | ", CandidatePaths());
        return false;
    }

    internal static IEnumerable<string> CandidatePaths()
    {
        yield return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "lib", "clblast.dll"));
        yield return Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(), "lib", "clblast.dll"));
        yield return Path.Combine(AppContext.BaseDirectory, "clblast.dll");
        yield return Path.Combine(AppContext.BaseDirectory, "CLBlast.dll");
    }

    static bool TryLoad(string full, out string detail)
    {
        if (LoadedPath is not null && string.Equals(Path.GetFullPath(LoadedPath), full, StringComparison.OrdinalIgnoreCase))
        {
            detail = $"loaded {LoadedPath}";
            return true;
        }

        try
        {
            nint handle = NativeLibrary.Load(full);
            NativeLibrary.GetExport(handle, "CLBlastSgemm");
            LoadedPath = full;
            detail = $"loaded {full}";
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or FileNotFoundException or EntryPointNotFoundException)
        {
            detail = $"UNAVAILABLE: {ex.GetType().Name}: {ex.Message} (looked at {full})";
            return false;
        }
    }

    internal static bool TryOpenDevice(out nint context, out nint queue, out nint device, out string deviceName, out bool supportsDouble, out string error)
    {
        context = 0;
        queue = 0;
        device = 0;
        deviceName = "";
        supportsDouble = false;

        try
        {
            int err = clGetPlatformIDs(0, null, out uint platformCount);
            if (err != CL_SUCCESS || platformCount == 0)
            {
                error = $"UNAVAILABLE: no OpenCL platform (clGetPlatformIDs {err}, count {platformCount}).";
                return false;
            }

            var platforms = new nint[platformCount];
            err = clGetPlatformIDs(platformCount, platforms, out _);
            if (err != CL_SUCCESS)
            {
                error = $"UNAVAILABLE: clGetPlatformIDs failed: {err}.";
                return false;
            }

            foreach (nint platform in platforms)
            {
                err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, null, out uint deviceCount);
                if (err != CL_SUCCESS || deviceCount == 0)
                    continue;

                var devices = new nint[deviceCount];
                err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, deviceCount, devices, out _);
                if (err != CL_SUCCESS || devices.Length == 0)
                    continue;

                device = devices[0];
                deviceName = ReadInfo(device, CL_DEVICE_NAME, isDevice: true);
                supportsDouble = ReadFp64(device);
                context = clCreateContext(0, 1, [device], 0, 0, out err);
                if (err != CL_SUCCESS || context == 0)
                {
                    error = $"UNAVAILABLE: clCreateContext failed: {err}.";
                    context = 0;
                    return false;
                }

                queue = clCreateCommandQueue(context, device, 0, out err);
                if (err != CL_SUCCESS || queue == 0)
                {
                    clReleaseContext(context);
                    context = 0;
                    queue = 0;
                    error = $"UNAVAILABLE: clCreateCommandQueue failed: {err}.";
                    return false;
                }

                error = "";
                return true;
            }

            error = "UNAVAILABLE: no OpenCL GPU device found.";
            return false;
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException)
        {
            error = $"UNAVAILABLE: {ex.GetType().Name}: {ex.Message}";
            return false;
        }
    }

    internal static nint CreateBuffer(nint context, int elementCount, int elementBytes)
    {
        nuint bytes = (nuint)elementCount * (nuint)elementBytes;
        nint buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, 0, out int err);
        if (err != CL_SUCCESS || buffer == 0)
            throw new InvalidOperationException($"clCreateBuffer failed: {err}");
        return buffer;
    }

    internal static int WriteBytes(nint queue, nint buffer, long elementOffset, int elementBytes, int count, nint host)
    {
        nuint offset = checked((nuint)elementOffset * (nuint)elementBytes);
        nuint bytes = (nuint)count * (nuint)elementBytes;
        return clEnqueueWriteBuffer(queue, buffer, 1, offset, bytes, host, 0, 0, 0);
    }

    internal static int ReadBytes(nint queue, nint buffer, long elementOffset, int elementBytes, int count, nint host)
    {
        nuint offset = checked((nuint)elementOffset * (nuint)elementBytes);
        nuint bytes = (nuint)count * (nuint)elementBytes;
        return clEnqueueReadBuffer(queue, buffer, 1, offset, bytes, host, 0, 0, 0);
    }

    internal static string StatusName(int status) => status switch
    {
        0 => "CLBlastSuccess",
        -2044 => "CLBlastNoDoublePrecision",
        -2045 => "CLBlastNoHalfPrecision",
        -1024 => "CLBlastNotImplemented",
        -1005 => "CLBlastInvalidDimension",
        -1012 => "CLBlastInvalidLeadDimA",
        -1011 => "CLBlastInvalidLeadDimB",
        -1010 => "CLBlastInvalidLeadDimC",
        _ => $"status_{status}"
    };

    static bool ReadFp64(nint device)
    {
        int err = clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, 0, 0, out nuint size);
        if (err != CL_SUCCESS || size < 4)
            return false;
        byte[] buf = new byte[(int)size];
        unsafe
        {
            fixed (byte* p = buf)
                err = clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, size, (nint)p, out _);
        }
        if (err != CL_SUCCESS)
            return false;
        ulong bits = size >= 8 ? BitConverter.ToUInt64(buf, 0) : BitConverter.ToUInt32(buf, 0);
        return bits != 0;
    }

    static string ReadInfo(nint handle, uint param, bool isDevice)
    {
        int err = isDevice
            ? clGetDeviceInfo(handle, param, 0, 0, out nuint size)
            : clGetPlatformInfo(handle, param, 0, 0, out size);
        if (err != CL_SUCCESS || size == 0)
            return "";
        byte[] buf = new byte[(int)size];
        unsafe
        {
            fixed (byte* p = buf)
            {
                err = isDevice
                    ? clGetDeviceInfo(handle, param, size, (nint)p, out _)
                    : clGetPlatformInfo(handle, param, size, (nint)p, out _);
            }
        }
        if (err != CL_SUCCESS)
            return "";
        return Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\n', '\r');
    }

    [DllImport(OpenClDll)]
    static extern int clGetPlatformIDs(uint numEntries, [Out] nint[]? platforms, out uint numPlatforms);

    [DllImport(OpenClDll)]
    static extern int clGetDeviceIDs(nint platform, ulong deviceType, uint numEntries, [Out] nint[]? devices, out uint numDevices);

    [DllImport(OpenClDll)]
    static extern nint clCreateContext(nint properties, uint numDevices, nint[] devices, nint pfnNotify, nint userData, out int errcodeRet);

    [DllImport(OpenClDll)]
    static extern nint clCreateCommandQueue(nint context, nint device, ulong properties, out int errcodeRet);

    [DllImport(OpenClDll)]
    internal static extern nint clCreateBuffer(nint context, ulong flags, nuint size, nint hostPtr, out int errcodeRet);

    [DllImport(OpenClDll)]
    internal static extern int clEnqueueWriteBuffer(nint queue, nint buffer, uint blocking, nuint offset, nuint size, nint ptr, uint numEvents, nint waitList, nint evt);

    [DllImport(OpenClDll)]
    internal static extern int clEnqueueReadBuffer(nint queue, nint buffer, uint blocking, nuint offset, nuint size, nint ptr, uint numEvents, nint waitList, nint evt);

    [DllImport(OpenClDll)]
    internal static extern int clFinish(nint queue);

    [DllImport(OpenClDll)]
    internal static extern int clFlush(nint queue);

    [DllImport(OpenClDll)]
    internal static extern int clReleaseMemObject(nint mem);

    [DllImport(OpenClDll)]
    internal static extern int clReleaseCommandQueue(nint queue);

    [DllImport(OpenClDll)]
    internal static extern int clReleaseContext(nint context);

    [DllImport(OpenClDll)]
    internal static extern nint clCreateProgramWithSource(nint context, uint count, string[] strings, nuint[]? lengths, out int errcodeRet);

    [DllImport(OpenClDll)]
    internal static extern int clBuildProgram(nint program, uint numDevices, nint[]? deviceList, string? options, nint pfnNotify, nint userData);

    [DllImport(OpenClDll)]
    internal static extern int clGetProgramBuildInfo(nint program, nint device, uint param, nuint size, nint value, out nuint sizeRet);

    [DllImport(OpenClDll)]
    internal static extern nint clCreateKernel(nint program, string kernelName, out int errcodeRet);

    [DllImport(OpenClDll)]
    internal static extern int clSetKernelArg(nint kernel, uint argIndex, nuint argSize, ref nint argValue);

    [DllImport(OpenClDll)]
    internal static extern int clSetKernelArg(nint kernel, uint argIndex, nuint argSize, ref int argValue);

    [DllImport(OpenClDll)]
    internal static extern int clSetKernelArg(nint kernel, uint argIndex, nuint argSize, ref float argValue);

    [DllImport(OpenClDll)]
    internal static extern int clEnqueueNDRangeKernel(nint queue, nint kernel, uint workDim, nuint[]? globalWorkOffset, nuint[] globalWorkSize, nuint[]? localWorkSize, uint numEvents, nint waitList, nint evt);

    [DllImport(OpenClDll)]
    internal static extern int clReleaseKernel(nint kernel);

    [DllImport(OpenClDll)]
    internal static extern int clReleaseProgram(nint program);

    internal const uint CL_PROGRAM_BUILD_LOG = 0x1183;

    [DllImport(OpenClDll)]
    static extern int clGetPlatformInfo(nint platform, uint param, nuint size, nint value, out nuint sizeRet);

    [DllImport(OpenClDll)]
    static extern int clGetDeviceInfo(nint device, uint param, nuint size, nint value, out nuint sizeRet);

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastClearCache();

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastFillCache(nint device);

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastSgemm(int layout, int aTranspose, int bTranspose,
        nuint m, nuint n, nuint k, float alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint bBuffer, nuint bOffset, nuint bLd,
        float beta, nint cBuffer, nuint cOffset, nuint cLd,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastDgemm(int layout, int aTranspose, int bTranspose,
        nuint m, nuint n, nuint k, double alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint bBuffer, nuint bOffset, nuint bLd,
        double beta, nint cBuffer, nuint cOffset, nuint cLd,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastSgemv(int layout, int aTranspose,
        nuint m, nuint n, float alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint xBuffer, nuint xOffset, nuint xInc,
        float beta, nint yBuffer, nuint yOffset, nuint yInc,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    internal static extern int CLBlastDgemv(int layout, int aTranspose,
        nuint m, nuint n, double alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint xBuffer, nuint xOffset, nuint xInc,
        double beta, nint yBuffer, nuint yOffset, nuint yInc,
        ref nint queue, nint eventPtr);
}
