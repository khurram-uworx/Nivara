using Silk.NET.OpenCL;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Nivara.Silk;

/// <summary>
/// Host-side OpenCL plumbing for <see cref="SilkKernels"/>: an Intel/AMD GPU is selected (and
/// re-asserted as a GPU — there is no CPU fallback), the OpenCL C source is compiled in-process
/// by the driver with its build log decoded on failure, and buffers/dispatches are wrapped in
/// helpers that check every status where it is produced.
///
/// <para>
/// The API usage mirrors the verified Silk.NET 2.23.0 calls in
/// <c>tests/Nivara.GpuProbe/OpenCl/SilkLeg.cs</c> (docs/SILK.md §4). The one deliberate
/// difference is status handling: the probe ORs the <c>clSetKernelArg</c> results into one slot,
/// which loses <em>which</em> argument failed; here each call is checked individually and the
/// failure names the kernel and argument index. That failure mode is worth the extra lines — a
/// mismatched argument count makes the kernel read uninitialized scalars and answers fast and
/// wrong rather than erroring.
/// </para>
///
/// <para>
/// Public because <see cref="SilkBertEncoderRunner"/> takes one, the same way
/// <c>BertEncoderGpuRunner</c> takes an <c>IlgpuRuntime</c>: the caller owns the
/// device lifetime and the runner only borrows it.
/// </para>
/// </summary>
public sealed unsafe class SilkRuntime : IDisposable
{
    readonly CL cl;
    nint device;
    nint context;
    nint queue;
    nint program;
    readonly Dictionary<string, nint> kernels = new();
    bool disposed;
    int kernelDispatchCount;
    int queueCopyCount;
    readonly bool queueProfilingEnabled;
    nint lastKernelEvent;
    Dictionary<string, int>? kernelDispatchCounts;

    /// <summary>Gets device name.</summary>
    public string DeviceName { get; }
    /// <summary>Gets vendor.</summary>
    public string Vendor { get; }
    /// <summary>Gets driver version.</summary>
    public string DriverVersion { get; }
    /// <summary>Gets max work group size.</summary>
    public ulong MaxWorkGroupSize { get; }
    /// <summary>Gets local memory size.</summary>
    public ulong LocalMemorySize { get; }

    /// <summary>
    /// Compact device description for benchmark captures and diagnostics: device name,
    /// OpenCL driver version, and vendor. Use <see cref="Describe"/> for the full runtime
    /// capability line.
    /// </summary>
    public string DeviceDescription
    {
        get
        {
            string driver = string.IsNullOrWhiteSpace(DriverVersion) ? "unavailable" : DriverVersion;
            string vendor = string.IsNullOrWhiteSpace(Vendor) ? "unknown vendor" : Vendor;
            string name = string.IsNullOrWhiteSpace(DeviceName) ? "unknown device" : DeviceName;
            return $"{name} | OpenCL driver {driver} | {vendor}";
        }
    }

    /// <summary>Whether the selected device advertises an OpenCL subgroup extension
    /// (<c>cl_khr_subgroups</c> / <c>cl_intel_subgroups</c> / ...). Gates the subgroup-reduction
    /// kernel variants in <see cref="SilkKernels"/>; when false the scalar/vector base kernels
    /// are used instead.</summary>
    public bool SupportsSubgroups { get; }

    /// <summary>Whether <c>cl_intel_subgroups</c> is advertised.</summary>
    public bool SubgroupIntel { get; }

    /// <summary>Whether <c>cl_khr_subgroups</c> is advertised.</summary>
    public bool SubgroupKhr { get; }

    /// <summary>Number of kernel dispatches enqueued through <see cref="Run"/> since construction
    /// or the last <see cref="ResetProfilingCounters()"/>. Counts kernel enqueues only; buffer
    /// copies/uploads/downloads are not included.</summary>
    public int KernelDispatchCount => kernelDispatchCount;

    /// <summary>Number of device-to-device buffer copies enqueued through
    /// <see cref="CopyBuffer"/> since construction or the last
    /// <see cref="ResetProfilingCounters()"/>.</summary>
    public int QueueCopyCount => queueCopyCount;

    /// <summary>Whether the command queue was created with <c>CL_QUEUE_PROFILING_ENABLE</c>
    /// (diagnostic mode). When true, <see cref="Run"/> captures the dispatch event so callers
    /// can read device-side timing via <see cref="TryGetEventDurationMs"/> after
    /// <see cref="Finish"/>. Diagnostic only: adds overhead, never enabled in steady-state decode.
    /// </summary>
    public bool QueueProfilingEnabled => queueProfilingEnabled;

    /// <summary>Event handle captured by the most recent <see cref="Run"/> when
    /// <see cref="QueueProfilingEnabled"/> is true; 0 otherwise.</summary>
    public nint LastKernelEvent => lastKernelEvent;

    /// <summary>Resets <see cref="KernelDispatchCount"/> and <see cref="QueueCopyCount"/> to zero
    /// for a profiling window.</summary>
    public void ResetProfilingCounters()
    {
        kernelDispatchCount = 0;
        queueCopyCount = 0;
        kernelDispatchCounts?.Clear();
    }

    internal void BeginKernelDispatchCountCapture() => kernelDispatchCounts = new Dictionary<string, int>(StringComparer.Ordinal);

    internal Dictionary<string, int> SnapshotKernelDispatchCounts()
        => kernelDispatchCounts is null ? [] : new Dictionary<string, int>(kernelDispatchCounts, StringComparer.Ordinal);

    internal void EndKernelDispatchCountCapture() => kernelDispatchCounts = null;

    /// <summary>
    /// Builds the context, the in-process program and every kernel in
    /// <see cref="SilkKernels.KernelNames"/>. Throws (rather than falling back to the CPU) when
    /// no OpenCL GPU is reachable, so a run on a machine without a driver fails
    /// with the reason instead of quietly measuring the host.
    /// </summary>
    /// <param name="enableSubgroups">When false, subgroup support is reported as unavailable even
    /// on devices that advertise it, forcing the scalar/vector fallback paths. Used for testing
    /// and benchmarking both capability paths on one device. Also overridable via the
    /// <c>NIVARA_SILK_SUBGROUPS=0</c> environment variable.</param>
    /// <param name="enableQueueProfiling">When true, enables OpenCL queue profiling.</param>
    public SilkRuntime(bool enableSubgroups = true, bool enableQueueProfiling = false)
    {
        if (enableSubgroups)
        {
            string? env = Environment.GetEnvironmentVariable("NIVARA_SILK_SUBGROUPS");
            if (env is not null && (env == "0" || env.Equals("false", StringComparison.OrdinalIgnoreCase)))
                enableSubgroups = false;
        }
        queueProfilingEnabled = enableQueueProfiling;
        cl = CL.GetApi();
        try
        {
            nint dev = SelectGpu(cl, out string name, out string vendor, out ulong maxWorkGroupSize, out ulong localMemorySize);
            if (dev == 0)
                throw new InvalidOperationException(
                    "Silk requires an OpenCL GPU device (the in-box OpenCL.dll + Intel/AMD driver exposing an iGPU); none was found.");

            // The enumeration asked for GPUs; a driver that answers with something else must fail
            // loudly rather than silently turn this into a CPU measurement.
            if (!IsGpu(cl, dev))
                throw new InvalidOperationException(
                    $"Silk found {name}, which reports a non-GPU device type — refusing to run (no CPU fallback).");

            device = dev;
            DeviceName = name;
            Vendor = vendor;
            DriverVersion = DeviceInfoString(cl, dev, DeviceInfo.DriverVersion);
            MaxWorkGroupSize = maxWorkGroupSize;
            LocalMemorySize = localMemorySize;

            // Capability detection: subgroup support is advertised through the device extension
            // string as cl_khr_subgroups / cl_intel_subgroups. Used to gate the subgroup-reduction
            // kernel variants below.
            string extensions = DeviceInfoString(cl, dev, DeviceInfo.Extensions);
            bool intelSubgroups = extensions.Contains("cl_intel_subgroups", StringComparison.OrdinalIgnoreCase);
            bool khrSubgroups = extensions.Contains("cl_khr_subgroups", StringComparison.OrdinalIgnoreCase);
            SupportsSubgroups = enableSubgroups && (intelSubgroups || khrSubgroups);
            SubgroupIntel = intelSubgroups;
            SubgroupKhr = khrSubgroups;

            int err = 0;
            context = cl.CreateContext(null, 1, &dev, null, null, out err);
            if (err != 0 || context == 0)
                throw new InvalidOperationException($"Silk clCreateContext failed ({err}).");

            var queueProps = enableQueueProfiling
                ? CommandQueueProperties.ProfilingEnable
                : CommandQueueProperties.None;
            queue = cl.CreateCommandQueue(context, device, queueProps, out err);
            if (err != 0 || queue == 0)
                throw new InvalidOperationException($"Silk clCreateCommandQueue failed ({err}).");

            string? buildOptions = null;
            if (SupportsSubgroups)
            {
                buildOptions = "-D SILK_SUBGROUPS=1";
                if (SubgroupIntel) buildOptions += " -D SILK_SUBGROUP_INTEL=1";
                if (SubgroupKhr) buildOptions += " -D SILK_SUBGROUP_KHR=1";
            }
            program = BuildProgram(buildOptions);
            foreach (string kernelName in SilkKernels.KernelNames)
            {
                nint kernel = cl.CreateKernel(program, kernelName, out err);
                if (err != 0 || kernel == 0)
                    throw new InvalidOperationException($"Silk clCreateKernel('{kernelName}') failed ({err}).");
                kernels[kernelName] = kernel;
            }
            if (SupportsSubgroups)
            {
                foreach (string kernelName in SilkKernels.SubgroupKernelNames)
                {
                    nint kernel = cl.CreateKernel(program, kernelName, out err);
                    if (err != 0 || kernel == 0)
                        throw new InvalidOperationException($"Silk clCreateKernel('{kernelName}') failed ({err}).");
                    kernels[kernelName] = kernel;
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Executes describe.
    /// </summary>
    /// <returns>The result.</returns>
    public string Describe()
        => $"{DeviceName} ({Vendor}) | driver {DriverVersion} | max WG {MaxWorkGroupSize} | local {LocalMemorySize} B | subgroups {(SupportsSubgroups ? "yes" : "no")}";

    /// <summary>Whether <paramref name="kernelName"/> was compiled and registered (subgroup variants
    /// are only present when <see cref="SupportsSubgroups"/> is true).</summary>
    public bool HasKernel(string kernelName) => kernels.ContainsKey(kernelName);

    /// <summary>
    /// Rejects a head dimension the fused attention tile cannot hold (it mirrors
    /// <c>GpuBuffers.ValidateAttentionLocalMemory</c> on the ILGPU path): the kernel's
    /// accumulator tile is a compile-time constant, so a larger <c>headDim</c> would read past it.
    /// </summary>
    public void EnsureAttentionLocalMemory(int headDim)
    {
        if (headDim > SilkKernels.MaxHeadDim)
            throw new InvalidOperationException(
                $"Silk attention supports headDim up to {SilkKernels.MaxHeadDim}; got {headDim}.");

        ulong needed = (ulong)SilkKernels.MaxHeadDim * SilkKernels.AttentionGroupSize * sizeof(float);
        if (LocalMemorySize < needed)
            throw new InvalidOperationException(
                $"Silk attention needs {needed} B of local memory per work-group; {DeviceName} reports {LocalMemorySize} B.");
    }

    /// <summary>
    /// Returns true when the device can run the fused decode attention + O-projection kernel:
    /// enough work-items per group for all heads and enough local memory for the context tile.
    /// </summary>
    public bool CanFuseDecodeOproj(int numHeads, int headDim)
    {
        if (numHeads <= 0 || headDim <= 0) return false;
        if (MaxWorkGroupSize < (ulong)numHeads * (ulong)SilkKernels.AttentionGroupSize) return false;
        try
        {
            EnsureFusedDecodeOprojLocalMemory(numHeads, headDim);
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Rejects a configuration the fused O-projection tile cannot hold (mirrors
    /// <see cref="EnsureAttentionLocalMemory"/>): local memory must hold the per-head
    /// context plus one head's online-softmax partials.
    /// </summary>
    public void EnsureFusedDecodeOprojLocalMemory(int numHeads, int headDim)
    {
        if (headDim > SilkKernels.MaxHeadDim)
            throw new InvalidOperationException(
                $"Silk fused O-proj supports headDim up to {SilkKernels.MaxHeadDim}; got {headDim}.");

        if (numHeads > 64)
            throw new InvalidOperationException(
                $"Silk fused O-proj supports up to 64 heads; got {numHeads}.");

        int ctxElements = checked(numHeads * headDim);
        if (ctxElements > SilkKernels.MaxFusedCtxElements)
            throw new InvalidOperationException(
                $"Silk fused O-proj supports up to {SilkKernels.MaxFusedCtxElements} context elements (numHeads*headDim); got {ctxElements} ({numHeads}*{headDim}).");

        ulong needed = ((ulong)SilkKernels.MaxFusedCtxElements
                      + (ulong)SilkKernels.AttentionGroupSize
                      + (ulong)SilkKernels.AttentionGroupSize
                      + (ulong)SilkKernels.AttentionGroupSize * (ulong)SilkKernels.MaxHeadDim)
                     * sizeof(float);
        if (LocalMemorySize < needed)
            throw new InvalidOperationException(
                $"Silk fused O-proj needs {needed} B of local memory per work-group; {DeviceName} reports {LocalMemorySize} B.");
    }

    /// <summary>
    /// Grows <paramref name="buffer"/> when it is smaller than <paramref name="floatCount"/>,
    /// allocating it on first use. Never shrinks. The same shape as
    /// <c>GpuBuffers.Ensure</c>:
    /// a runner declares workspace as <see cref="SilkBuffer.Empty"/> and the first forward sizes it.
    /// </summary>
    public SilkBuffer Ensure(SilkBuffer buffer, int floatCount)
    {
        if (floatCount < 0)
            throw new ArgumentOutOfRangeException(nameof(floatCount), floatCount, "floatCount cannot be negative.");
        if (buffer.Handle != 0 && buffer.Capacity >= floatCount)
            return buffer;
        Release(buffer.Handle);
        return floatCount == 0 ? SilkBuffer.Empty : new SilkBuffer(Allocate(floatCount), floatCount);
    }

    /// <summary>
    /// Executes ensure ushort.
    /// </summary>
    /// <param name="buffer">The buffer.</param>
    /// <param name="ushortCount">The ushort count.</param>
    /// <returns>The result.</returns>
    public SilkBuffer EnsureUshort(SilkBuffer buffer, int ushortCount)
    {
        if (ushortCount < 0)
            throw new ArgumentOutOfRangeException(nameof(ushortCount), ushortCount, "ushortCount cannot be negative.");
        if (buffer.Handle != 0 && buffer.Capacity >= ushortCount)
            return buffer;
        Release(buffer.Handle);
        return ushortCount == 0 ? SilkBuffer.Empty : new SilkBuffer(AllocateUshort(ushortCount), ushortCount);
    }

    /// <summary>BFloat16 storage is bit-identical to ushort; this aliases <see cref="EnsureUshort"/>.</summary>
    public SilkBuffer EnsureBFloat16(SilkBuffer buffer, int count) => EnsureUshort(buffer, count);

    /// <summary>
    /// Executes allocate ushort.
    /// </summary>
    /// <param name="ushortCount">The ushort count.</param>
    /// <returns>The result.</returns>
    public nint AllocateUshort(int ushortCount) => AllocateBytes((ulong)ushortCount * sizeof(ushort));

    /// <summary>BFloat16 storage is bit-identical to ushort; this aliases <see cref="AllocateUshort"/>.</summary>
    public nint AllocateBFloat16(int count) => AllocateUshort(count);

    /// <summary>Widen a BFloat16 bit-pattern (stored as ushort) to float. Exact conversion:
    /// BFloat16 is the upper 16 bits of a float, so this is a bit-preserving widen.</summary>
    public static float WidenBf16(ushort u) => (float)BitConverter.UInt16BitsToBFloat16(u);

    /// <summary>Widen an FP16 bit-pattern (stored as ushort) to float.</summary>
    public static float WidenFp16(ushort u) => (float)BitConverter.Int16BitsToHalf((short)u);

    /// <summary>
    /// Executes allocate.
    /// </summary>
    /// <param name="floatCount">The float count.</param>
    /// <returns>The result.</returns>
    public nint Allocate(int floatCount) => AllocateBytes((ulong)floatCount * sizeof(float));

    /// <summary>
    /// Executes allocate bytes.
    /// </summary>
    /// <param name="bytes">The bytes.</param>
    /// <returns>The result.</returns>
    public nint AllocateBytes(ulong bytes)
    {
        nint buffer = cl.CreateBuffer(context, MemFlags.ReadWrite, (nuint)bytes, null, out int err);
        if (err != 0 || buffer == 0)
            throw new InvalidOperationException($"Silk clCreateBuffer({bytes} B) failed ({err}).");
        return buffer;
    }

    /// <summary>
    /// Creates a read-only sub-buffer view of <paramref name="elementCount"/> floats starting at
    /// <paramref name="elementOffset"/> into <paramref name="parent"/> — the OpenCL spelling of the
    /// ILGPU <c>SubView</c> the reference runner hands to the fused attention kernel, whose q/k/v
    /// are the three contiguous blocks of the packed qkv result. The view shares the parent's
    /// storage, so the parent must outlive it; the caller releases it via <see cref="Release"/>.
    /// </summary>
    public nint CreateSubview(nint parent, int elementOffset, int elementCount) =>
        CreateSubview(parent, elementOffset, elementCount, readOnly: true);

    /// <summary>
    /// Same view with kernel-write access. The text-CNN conv branches write disjoint branch
    /// blocks straight into a shared flat `convOut` buffer the FC GEMM reads without a concat
    /// copy; only a sub-buffer that is writable can carry that output.
    /// </summary>
    public nint CreateSubview(nint parent, int elementOffset, int elementCount, bool readOnly)
    {
        var region = new BufferRegion
        {
            Origin = (nuint)((ulong)elementOffset * sizeof(float)),
            Size = (nuint)((ulong)elementCount * sizeof(float))
        };

        int err = 0;
        nint view = cl.CreateSubBuffer(parent, readOnly ? MemFlags.ReadOnly : MemFlags.ReadWrite,
            BufferCreateType.Region, ref region, out err);
        if (err != 0 || view == 0)
            throw new InvalidOperationException(
                $"Silk clCreateSubBuffer(offset {elementOffset}, {elementCount} floats) failed ({err}).");
        return view;
    }

    /// <summary>
    /// Creates subview ushort.
    /// </summary>
    /// <param name="parent">The parent.</param>
    /// <param name="elementOffset">The element offset.</param>
    /// <param name="elementCount">The element count.</param>
    /// <returns>The result.</returns>
    public nint CreateSubviewUshort(nint parent, int elementOffset, int elementCount)
        => CreateSubviewUshort(parent, elementOffset, elementCount, readOnly: true);

    /// <summary>
    /// Creates subview ushort.
    /// </summary>
    /// <param name="parent">The parent.</param>
    /// <param name="elementOffset">The element offset.</param>
    /// <param name="elementCount">The element count.</param>
    /// <param name="readOnly">The read only.</param>
    /// <returns>The result.</returns>
    public nint CreateSubviewUshort(nint parent, int elementOffset, int elementCount, bool readOnly)
    {
        var region = new BufferRegion
        {
            Origin = (nuint)((ulong)elementOffset * sizeof(ushort)),
            Size = (nuint)((ulong)elementCount * sizeof(ushort))
        };

        int err = 0;
        nint view = cl.CreateSubBuffer(parent, readOnly ? MemFlags.ReadOnly : MemFlags.ReadWrite,
            BufferCreateType.Region, ref region, out err);
        if (err != 0 || view == 0)
            throw new InvalidOperationException(
                $"Silk clCreateSubBuffer(offset {elementOffset}, {elementCount} ushorts) failed ({err}).");
        return view;
    }

    /// <summary>Blocking write of exactly <paramref name="data"/>.Length elements.</summary>
    public void Upload(nint buffer, ReadOnlySpan<float> data)
    {
        fixed (float* p = data)
            WriteRaw(buffer, p, (ulong)data.Length * sizeof(float));
    }

    /// <summary>Blocking write of exactly <paramref name="data"/>.Length elements.</summary>
    public void Upload(nint buffer, ReadOnlySpan<ushort> data)
    {
        fixed (ushort* p = data)
            WriteRaw(buffer, p, (ulong)data.Length * sizeof(ushort));
    }

    /// <summary>Blocking write of exactly <paramref name="data"/>.Length BFloat16 elements (bit-identical to ushort storage).</summary>
    public void Upload(nint buffer, ReadOnlySpan<BFloat16> data)
    {
        Upload(buffer, MemoryMarshal.Cast<BFloat16, ushort>(data));
    }

    /// <summary>Blocking write of exactly <paramref name="data"/>.Length elements.</summary>
    public void Upload(nint buffer, ReadOnlySpan<int> data)
    {
        fixed (int* p = data)
            WriteRaw(buffer, p, (ulong)data.Length * sizeof(int));
    }

    /// <summary>Blocking write of exactly <paramref name="data"/>.Length INT8 (sbyte) elements.</summary>
    public void Upload(nint buffer, ReadOnlySpan<sbyte> data)
    {
        fixed (sbyte* p = data)
            WriteRaw(buffer, p, (ulong)data.Length * sizeof(sbyte));
    }

    /// <summary>Blocking read of <paramref name="count"/> floats.</summary>
    public float[] Download(nint buffer, int count)
    {
        var values = new float[count];
        fixed (float* p = values)
        {
            int err = cl.EnqueueReadBuffer(queue, buffer, true, 0, (nuint)(count * sizeof(float)), p, 0, null, null);
            if (err != 0)
                throw new InvalidOperationException($"Silk readback of {count} floats failed ({err}).");
        }
        return values;
    }

    /// <summary>Blocking read of <paramref name="count"/> ushorts (narrow bf16/fp16 weights).</summary>
    public ushort[] DownloadUshort(nint buffer, int count)
    {
        var values = new ushort[count];
        unsafe
        {
            fixed (ushort* p = values)
            {
                int err = cl.EnqueueReadBuffer(queue, buffer, true, 0, (nuint)(count * sizeof(ushort)), p, 0, null, null);
                if (err != 0)
                    throw new InvalidOperationException($"Silk readback of {count} ushorts failed ({err}).");
            }
        }
        return values;
    }

    /// <summary>Blocking read of <paramref name="count"/> BFloat16 values (narrow bf16 weights).</summary>
    public BFloat16[] DownloadBFloat16(nint buffer, int count)
    {
        var ushorts = DownloadUshort(buffer, count);
        return MemoryMarshal.Cast<ushort, BFloat16>(ushorts).ToArray();
    }

    /// <summary>Blocking read of <paramref name="count"/> ints.</summary>
    public int[] DownloadInt(nint buffer, int count)
    {
        var values = new int[count];
        fixed (int* p = values)
        {
            int err = cl.EnqueueReadBuffer(queue, buffer, true, 0, (nuint)(count * sizeof(int)), p, 0, null, null);
            if (err != 0)
                throw new InvalidOperationException($"Silk readback of {count} ints failed ({err}).");
        }
        return values;
    }

    /// <summary>Blocking read of <paramref name="count"/> signed bytes.</summary>
    internal sbyte[] DownloadSByte(nint buffer, int count)
    {
        var values = new sbyte[count];
        fixed (sbyte* p = values)
        {
            int err = cl.EnqueueReadBuffer(queue, buffer, true, 0, (nuint)(count * sizeof(sbyte)), p, 0, null, null);
            if (err != 0)
                throw new InvalidOperationException($"Silk readback of {count} sbytes failed ({err}).");
        }
        return values;
    }

    /// <summary>Blocking read of <paramref name="count"/> bytes.</summary>
    internal byte[] DownloadByte(nint buffer, int count)
    {
        var values = new byte[count];
        fixed (byte* p = values)
        {
            int err = cl.EnqueueReadBuffer(queue, buffer, true, 0, (nuint)(count * sizeof(byte)), p, 0, null, null);
            if (err != 0)
                throw new InvalidOperationException($"Silk readback of {count} bytes failed ({err}).");
        }
        return values;
    }

    void WriteRaw(nint buffer, void* p, ulong bytes)
    {
        int err = cl.EnqueueWriteBuffer(queue, buffer, true, 0, (nuint)bytes, p, 0, null, null);
        if (err != 0)
            throw new InvalidOperationException($"Silk upload of {bytes} B failed ({err}).");
    }

    /// <summary>Blocking device-to-device copy of <paramref name="count"/> floats from
    /// <paramref name="src"/> at <paramref name="srcOffset"/> to <paramref name="dst"/> at
    /// <paramref name="dstOffset"/>.</summary>
    public void CopyBuffer(nint src, nint dst, int srcOffset, int dstOffset, int count)
    {
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (count == 0) return;
        int err = cl.EnqueueCopyBuffer(
            queue, src, dst,
            (nuint)((ulong)srcOffset * sizeof(float)),
            (nuint)((ulong)dstOffset * sizeof(float)),
            (nuint)((ulong)count * sizeof(float)),
            0, null, null);
        if (err != 0)
            throw new InvalidOperationException($"Silk clEnqueueCopyBuffer({count} floats) failed ({err}).");
        queueCopyCount++;
    }

    /// <summary>
    /// Sets buffer.
    /// </summary>
    /// <param name="kernelName">The kernel name.</param>
    /// <param name="index">The index.</param>
    /// <param name="buffer">The buffer.</param>
    public void SetBuffer(string kernelName, uint index, nint buffer)
    {
        nint local = buffer;
        int err = cl.SetKernelArg(Kernel(kernelName), index, (nuint)sizeof(nint), &local);
        FailArg(kernelName, index, err);
    }

    /// <summary>
    /// Sets u int32.
    /// </summary>
    /// <param name="kernelName">The kernel name.</param>
    /// <param name="index">The index.</param>
    /// <param name="value">The value.</param>
    public void SetUInt32(string kernelName, uint index, uint value)
    {
        int err = cl.SetKernelArg(Kernel(kernelName), index, sizeof(uint), &value);
        FailArg(kernelName, index, err);
    }

    /// <summary>
    /// Sets int32.
    /// </summary>
    /// <param name="kernelName">The kernel name.</param>
    /// <param name="index">The index.</param>
    /// <param name="value">The value.</param>
    public void SetInt32(string kernelName, uint index, int value)
    {
        int err = cl.SetKernelArg(Kernel(kernelName), index, sizeof(int), &value);
        FailArg(kernelName, index, err);
    }

    /// <summary>
    /// Sets float32.
    /// </summary>
    /// <param name="kernelName">The kernel name.</param>
    /// <param name="index">The index.</param>
    /// <param name="value">The value.</param>
    public void SetFloat32(string kernelName, uint index, float value)
    {
        int err = cl.SetKernelArg(Kernel(kernelName), index, sizeof(float), &value);
        FailArg(kernelName, index, err);
    }

    void FailArg(string kernelName, uint index, int err)
    {
        if (err != 0)
            throw new InvalidOperationException($"Silk clSetKernelArg('{kernelName}', arg {index}) failed ({err}).");
    }

    /// <summary>
    /// Enqueues <paramref name="kernelName"/> over the given global/local work sizes (non-blocking).
    /// The global size must already be a whole multiple of the local size —
    /// the <see cref="SilkKernels"/> geometry helpers guarantee that — because OpenCL rejects a
    /// non-multiple and the guard would otherwise be dead in the kernel.
    /// </summary>
    public void Run(string kernelName, ReadOnlySpan<nuint> global, ReadOnlySpan<nuint> local)
    {
        if (global.Length != local.Length)
            throw new ArgumentException("global and local work sizes must have the same rank.", nameof(local));

        nuint offset = 0;
        nint evt = 0;
        fixed (nuint* g = global)
        fixed (nuint* l = local)
        {
            int err = cl.EnqueueNdrangeKernel(
                queue, Kernel(kernelName), (uint)global.Length, &offset, g, l, 0, null,
                queueProfilingEnabled ? &evt : null);
            if (err != 0)
                throw new InvalidOperationException($"Silk dispatch of '{kernelName}' failed ({err}).");
        }
        if (queueProfilingEnabled)
        {
            if (lastKernelEvent != 0) cl.ReleaseEvent(lastKernelEvent);
            lastKernelEvent = evt;
        }
        kernelDispatchCount++;
        if (kernelDispatchCounts is not null)
        {
            kernelDispatchCounts.TryGetValue(kernelName, out int c);
            kernelDispatchCounts[kernelName] = c + 1;
        }
    }

    /// <summary>Blocks until every queued command (kernels, copies) on the device queue has
    /// completed, and checks its completion status. Launches and copies are now non-blocking, so
    /// callers needing strict synchronization (timing, host reads of non-downloaded data) must
    /// call this (or use a blocking <see cref="Download"/> / upload).</summary>
    public void Finish()
    {
        int status = cl.Finish(queue);
        if (status != 0)
            throw new InvalidOperationException($"Silk clFinish failed ({status}).");
    }

    /// <summary>
    /// Returns the device-side duration (in milliseconds) of the kernel recorded by
    /// <paramref name="eventHandle"/> using <c>CL_PROFILING_COMMAND_START/END</c>. Returns
    /// false when profiling info is unavailable (e.g. queue not profiling-enabled or the event
    /// has not completed). Diagnostic only.
    /// </summary>
    public bool TryGetEventDurationMs(nint eventHandle, out double durationMs)
    {
        durationMs = 0;
        if (eventHandle == 0) return false;
        try
        {
            ulong start = 0;
            ulong end = 0;
            nuint ret = 0;
            int e1 = cl.GetEventProfilingInfo(eventHandle, ProfilingInfo.Start,
                (nuint)sizeof(ulong), &start, out ret);
            int e2 = cl.GetEventProfilingInfo(eventHandle, ProfilingInfo.End,
                (nuint)sizeof(ulong), &end, out ret);
            if (e1 != 0 || e2 != 0) return false;
            durationMs = (end - start) / 1_000_000.0;
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>A device buffer plus the float capacity it was allocated for. <see cref="Handle"/> 0 is empty.</summary>
    public readonly record struct SilkBuffer(nint Handle, int Capacity)
    {
        /// <summary>Gets empty.</summary>
        public static SilkBuffer Empty => default;
    }

    /// <summary>
    /// Executes release.
    /// </summary>
    /// <param name="buffer">The buffer.</param>
    public void Release(nint buffer)
    {
        if (disposed || buffer == 0)
            return;
        cl.ReleaseMemObject(buffer);
    }

    nint Kernel(string name)
        => kernels.TryGetValue(name, out nint kernel)
            ? kernel
            : throw new InvalidOperationException($"Silk has no kernel named '{name}'.");

    /// <summary>Compiles <see cref="SilkKernels.Source"/> in-process; on failure the driver's
    /// build log is decoded (the single most useful diagnostics for Intel/AMD drivers).
    /// <paramref name="options"/> is passed to <c>clBuildProgram</c> (e.g. <c>-D SILK_SUBGROUPS=1</c>).</summary>
    nint BuildProgram(string? options = null)
    {
        int err = 0;
        nint built = cl.CreateProgramWithSource(context, 1, [SilkKernels.Source], null, out err);
        if (err != 0 || built == 0)
            throw new InvalidOperationException($"Silk clCreateProgramWithSource failed ({err}).");

        // num_devices = 0 means "every device in the context" — the one device asked for.
        if (cl.BuildProgram(built, 0, null, options, null, null) == 0)
            return built;

        string log = BuildLog(built);
        cl.ReleaseProgram(built);
        throw new InvalidOperationException("Silk clBuildProgram failed:" + Environment.NewLine + log);
    }

    string BuildLog(nint built)
    {
        nuint size = 0;
        if (cl.GetProgramBuildInfo(built, device, ProgramBuildInfo.BuildLog, 0, null, &size) != 0 || size == 0)
            return "    (no build log available)";
        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
            cl.GetProgramBuildInfo(built, device, ProgramBuildInfo.BuildLog, (nuint)buffer.Length, p, null);
        int end = Array.IndexOf(buffer, (byte)0);
        return "    " + Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end).Trim();
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;

        foreach (nint kernel in kernels.Values)
            if (kernel != 0)
                cl.ReleaseKernel(kernel);
        kernels.Clear();
        if (program != 0)
        {
            cl.ReleaseProgram(program);
            program = 0;
        }
        if (lastKernelEvent != 0)
        {
            cl.ReleaseEvent(lastKernelEvent);
            lastKernelEvent = 0;
        }
        if (queue != 0)
        {
            // Best-effort drain before release: some OpenCL drivers (e.g. Intel Arc 140T, issue 1150)
            // access-violate on clReleaseCommandQueue for a queue that was never flushed. clFinish is
            // the standard pre-release drain. On Intel Iris Xe 31.0.101.5333 (issue 2024) Finish,
            // Flush, and ReleaseCommandQueue without an explicit drain all trigger a native AV, so no
            // drain choice is safe there (driver limitation). Native AVs are not catchable by managed
            // try/catch, so the known-bad combination is skipped by policy (not by catching).
            // Override with NIVARA_SILK_DISPOSE_DRAIN=none|finish|flush (default: auto).
            string drain = ResolveDisposeDrainMode(Environment.GetEnvironmentVariable("NIVARA_SILK_DISPOSE_DRAIN"));
            try
            {
                if (string.Equals(drain, "finish", StringComparison.OrdinalIgnoreCase))
                    cl.Finish(queue);
                else if (string.Equals(drain, "flush", StringComparison.OrdinalIgnoreCase))
                    cl.Flush(queue);
                // "none"/unknown: skip explicit drain.
            }
            catch
            {
                // Best-effort: continue releasing the queue/context even if drain fails.
            }
            cl.ReleaseCommandQueue(queue);
            queue = 0;
        }
        if (context != 0)
        {
            cl.ReleaseContext(context);
            context = 0;
        }
        device = 0;
    }

    internal static string ResolveDisposeDrainMode(string? envValue)
    {
        if (!string.IsNullOrWhiteSpace(envValue))
        {
            string value = envValue.Trim();
            if (string.Equals(value, "none", StringComparison.OrdinalIgnoreCase)
                || string.Equals(value, "skip", StringComparison.OrdinalIgnoreCase)
                || string.Equals(value, "off", StringComparison.OrdinalIgnoreCase)
                || value == "0")
                return "none";
            if (string.Equals(value, "flush", StringComparison.OrdinalIgnoreCase))
                return "flush";
            if (string.Equals(value, "finish", StringComparison.OrdinalIgnoreCase)
                || string.Equals(value, "on", StringComparison.OrdinalIgnoreCase)
                || value == "1")
                return "finish";
            // Unknown value: fall through to default.
        }

        // Default preserves issue 1150 (Arc 140T never-flushed queue release AV without drain).
        // Issue 2024 (Iris Xe 31.0.101.5333) AVs natively on Finish/Flush/ReleaseCommandQueue with
        // no safe managed choice; no driver sniff is applied because it cannot make that case safe.
        return "finish";
    }

    static unsafe nint SelectGpu(CL cl, out string name, out string vendor, out ulong maxWorkGroupSize, out ulong localMemorySize)
    {
        name = vendor = "";
        maxWorkGroupSize = 0;
        localMemorySize = 0;

        uint platformCount = 0;
        if (cl.GetPlatformIDs(0, null, &platformCount) != 0 || platformCount == 0)
            return 0;

        var platforms = new nint[platformCount];
        fixed (nint* pp = platforms)
            if (cl.GetPlatformIDs(platformCount, pp, null) != 0)
                return 0;

        nint fallback = 0;
        foreach (nint platform in platforms)
        {
            uint deviceCount = 0;
            if (cl.GetDeviceIDs(platform, DeviceType.Gpu, 0, null, &deviceCount) != 0 || deviceCount == 0)
                continue;

            var devices = new nint[deviceCount];
            fixed (nint* dp = devices)
                if (cl.GetDeviceIDs(platform, DeviceType.Gpu, deviceCount, dp, null) != 0)
                    continue;

            foreach (nint candidate in devices)
            {
                string candidateVendor = DeviceInfoString(cl, candidate, DeviceInfo.Vendor);
                bool preferred = candidateVendor.Contains("Intel", StringComparison.OrdinalIgnoreCase)
                              || candidateVendor.Contains("AMD", StringComparison.OrdinalIgnoreCase);
                if (preferred || fallback == 0)
                {
                    fallback = candidate;
                    name = DeviceInfoString(cl, candidate, DeviceInfo.Name);
                    vendor = candidateVendor;
                    ulong wg = 0;
                    cl.GetDeviceInfo(candidate, DeviceInfo.MaxWorkGroupSize, sizeof(ulong), &wg, null);
                    maxWorkGroupSize = wg;
                    ulong lm = 0;
                    cl.GetDeviceInfo(candidate, DeviceInfo.LocalMemSize, sizeof(ulong), &lm, null);
                    localMemorySize = lm;
                }
                if (preferred)
                    break;
            }

            if (fallback != 0)
                return fallback;
        }
        return fallback;
    }

    static unsafe bool IsGpu(CL cl, nint device)
    {
        DeviceType type = DeviceType.None;
        cl.GetDeviceInfo(device, DeviceInfo.Type, sizeof(DeviceType), &type, null);
        return (type & DeviceType.Gpu) != 0;
    }

    /// <summary>Two-call OpenCL info pattern; trims at the first NUL rather than assuming
    /// <c>size - 1</c>, since some drivers omit the terminator (docs/SILK.md §4).</summary>
    static unsafe string DeviceInfoString(CL cl, nint device, DeviceInfo info)
    {
        nuint size = 0;
        if (cl.GetDeviceInfo(device, info, 0, null, &size) != 0 || size == 0)
            return "";
        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
            cl.GetDeviceInfo(device, info, (nuint)buffer.Length, p, null);
        int end = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end);
    }
}
