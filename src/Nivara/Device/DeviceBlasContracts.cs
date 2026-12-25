namespace Nivara;

/// <summary>
/// Element type of a device buffer. Only IEEE binary32 and binary64 are in this seam.
/// </summary>
public enum DeviceBlasPrecision
{
    /// <summary>IEEE binary32.</summary>
    Single,

    /// <summary>IEEE binary64.</summary>
    Double,
}

/// <summary>
/// Whether a device GEMM or GEMV operand is stored transposed. Layout is never inferred
/// from buffer length.
/// </summary>
public enum DeviceBlasTranspose
{
    /// <summary>The buffer is stored in the operation's logical order.</summary>
    None,

    /// <summary>The buffer is stored transposed.</summary>
    Transpose,
}

/// <summary>
/// Why a device BLAS call succeeded or stopped. A capability or unavailable result is not
/// a numeric miss and is not a silent host fallback.
/// </summary>
public enum DeviceBlasStatusCode
{
    /// <summary>The submission or copy completed as requested.</summary>
    Success = 0,

    /// <summary>The native library, device, or image is not usable.</summary>
    Unavailable = 1,

    /// <summary>The device cannot run this precision or operation.</summary>
    UnsupportedCapability = 2,

    /// <summary>The backend returned a failure that is not a capability skip.</summary>
    BackendError = 3,

    /// <summary>The request or buffer arguments are not valid for this context.</summary>
    InvalidArgument = 4,
}

/// <summary>
/// Result of one device BLAS submission, copy, or fence. <see cref="BackendStatus" /> is the
/// vendor code when the backend produced one, and 0 when it did not.
/// </summary>
/// <param name="Code">The Nivara classification of the result.</param>
/// <param name="BackendStatus">Vendor status, or 0 when the backend was not called.</param>
/// <param name="Operation">The operation that produced this result.</param>
/// <param name="Detail">A short diagnostic. Empty on success.</param>
public readonly record struct DeviceBlasStatus(
    DeviceBlasStatusCode Code,
    int BackendStatus,
    string Operation,
    string Detail)
{
    /// <summary>True when <see cref="Code" /> is <see cref="DeviceBlasStatusCode.Success" />.</summary>
    public bool IsSuccess => Code == DeviceBlasStatusCode.Success;

    /// <summary>A success result for <paramref name="operation" />.</summary>
    public static DeviceBlasStatus Success(string operation)
        => new(DeviceBlasStatusCode.Success, 0, operation, "");
}

/// <summary>
/// Row-major GEMM request. Dimensions and leading dimensions are explicit.
/// Transposed-B storage is <see cref="BTranspose" /> = <see cref="DeviceBlasTranspose.Transpose" />
/// with <see cref="LeadingDimensionB" /> equal to <see cref="K" /> when B is stored <c>[N, K]</c>.
/// Alpha is 1 and beta is 0. The call submits only; it does not finish the queue.
/// </summary>
/// <param name="M">Rows of A and C.</param>
/// <param name="N">Columns of C, and rows of B when B is stored transposed.</param>
/// <param name="K">Columns of A in logical order, and the shared dimension.</param>
/// <param name="ATranspose">How A is stored.</param>
/// <param name="BTranspose">How B is stored.</param>
/// <param name="LeadingDimensionA">Leading dimension of A, in elements.</param>
/// <param name="LeadingDimensionB">Leading dimension of B, in elements.</param>
/// <param name="LeadingDimensionC">Leading dimension of C, in elements.</param>
/// <param name="OffsetA">Element offset into A.</param>
/// <param name="OffsetB">Element offset into B.</param>
/// <param name="OffsetC">Element offset into C.</param>
public readonly record struct DeviceGemmRequest(
    int M,
    int N,
    int K,
    DeviceBlasTranspose ATranspose,
    DeviceBlasTranspose BTranspose,
    int LeadingDimensionA,
    int LeadingDimensionB,
    int LeadingDimensionC,
    long OffsetA,
    long OffsetB,
    long OffsetC);

/// <summary>
/// Row-major GEMV request. <see cref="Outputs" /> is <c>n</c> and <see cref="Inputs" /> is <c>k</c>:
/// <c>y[n] = A[n, k] * x[k]</c> when <see cref="ATranspose" /> is <see cref="DeviceBlasTranspose.None" />
/// and <see cref="LeadingDimensionA" /> is <see cref="Inputs" />. Alpha is 1 and beta is 0.
/// The call submits only; it does not finish the queue.
/// </summary>
/// <param name="Outputs">Length of <c>y</c>. This is <c>n</c>, not the BLAS <c>m</c> of a transposed view.</param>
/// <param name="Inputs">Length of <c>x</c>. This is <c>k</c>.</param>
/// <param name="ATranspose">How A is stored.</param>
/// <param name="LeadingDimensionA">Leading dimension of A, in elements.</param>
/// <param name="OffsetA">Element offset into A.</param>
/// <param name="OffsetX">Element offset into <c>x</c>.</param>
/// <param name="OffsetY">Element offset into <c>y</c>.</param>
/// <param name="IncrementX">Element increment of <c>x</c>.</param>
/// <param name="IncrementY">Element increment of <c>y</c>.</param>
public readonly record struct DeviceGemvRequest(
    int Outputs,
    int Inputs,
    DeviceBlasTranspose ATranspose,
    int LeadingDimensionA,
    long OffsetA,
    long OffsetX,
    long OffsetY,
    int IncrementX,
    int IncrementY);

/// <summary>
/// A buffer owned by one <see cref="IDeviceBlasContext" />. GEMM and GEMV do not take ownership
/// and do not copy it to the host.
/// </summary>
public interface IDeviceBuffer : IDisposable
{
    /// <summary>Element type stored in this buffer.</summary>
    DeviceBlasPrecision Precision { get; }

    /// <summary>Number of elements the buffer can hold.</summary>
    int ElementCount { get; }
}

/// <summary>
/// The command queue a device context submits to. <see cref="Finish" /> is the explicit host fence.
/// Submissions do not call it.
/// </summary>
public interface IDeviceQueue
{
    /// <summary>Blocks until previously submitted commands on this queue have completed.</summary>
    DeviceBlasStatus Finish();

    /// <summary>Starts previously submitted commands without waiting for them.</summary>
    DeviceBlasStatus Flush();
}

/// <summary>
/// A backend-owned device context. Core does not know which vendor implements it.
/// Host-span <c>IGemmProvider</c> and <c>IGemvProvider</c> are a different seam and are not
/// selected by opening one of these.
/// </summary>
public interface IDeviceBlasContext : IDisposable
{
    /// <summary>The queue submissions use.</summary>
    IDeviceQueue Queue { get; }

    /// <summary>True when this device can run binary64 GEMM and GEMV.</summary>
    bool SupportsDouble { get; }

    /// <summary>Device name reported at open. Empty when the backend has none.</summary>
    string DeviceName { get; }

    /// <summary>Allocates a buffer in this context. The context tracks it until disposed.</summary>
    /// <param name="precision">Element type.</param>
    /// <param name="elementCount">Number of elements. Must be positive.</param>
    IDeviceBuffer CreateBuffer(DeviceBlasPrecision precision, int elementCount);

    /// <summary>Copies host binary32 values into a device buffer. This is an explicit upload.</summary>
    DeviceBlasStatus CopyToDevice(ReadOnlySpan<float> source, IDeviceBuffer destination, long elementOffset);

    /// <summary>Copies host binary64 values into a device buffer. This is an explicit upload.</summary>
    DeviceBlasStatus CopyToDevice(ReadOnlySpan<double> source, IDeviceBuffer destination, long elementOffset);

    /// <summary>
    /// Copies device binary32 values to the host. This is the host-read completion point:
    /// it waits until the read, and the commands ahead of it, have finished.
    /// </summary>
    DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<float> destination, long elementOffset);

    /// <summary>Copies device binary64 values to the host. See the binary32 overload.</summary>
    DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<double> destination, long elementOffset);

    /// <summary>
    /// Submits row-major GEMM. Does not upload, download, or finish the queue.
    /// </summary>
    DeviceBlasStatus Gemm(IDeviceBuffer a, IDeviceBuffer b, IDeviceBuffer c, in DeviceGemmRequest request);

    /// <summary>
    /// Submits row-major GEMV. <see cref="DeviceGemvRequest.Outputs" /> is <c>n</c> and
    /// <see cref="DeviceGemvRequest.Inputs" /> is <c>k</c>. Does not upload, download, or finish.
    /// </summary>
    DeviceBlasStatus Gemv(IDeviceBuffer a, IDeviceBuffer x, IDeviceBuffer y, in DeviceGemvRequest request);
}
