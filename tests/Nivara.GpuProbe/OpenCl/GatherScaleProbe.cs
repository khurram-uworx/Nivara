using Silk.NET.OpenCL;
using System.Diagnostics;
using System.Text;

namespace Nivara.GpuProbe.OpenCl;

/// <summary>
/// Issue #2006 probe: compares unfused (gather_rows + scale, two dispatches) vs fused
/// (gather_rows_scale, one dispatch) for the EmbeddingGemma2 DeviceResident shape on a
/// real OpenCL iGPU. Self-contained (no src/ product changes): kernels are compiled
/// in-process from the same OpenCL C bodies as the product kernels.
///
/// Shape: vocab=262144, hidden=768 (table ~768 MB f32), scale=sqrt(hidden), seqLen swept.
/// Correctness: fused output must be bit-identical to unfused before timing.
/// Timing: 1 warmup + 25 synchronized dispatches per variant per seqLen, median [min-max] us.
/// </summary>
internal static class GatherScaleProbe
{
    const int TimingPasses = 25;
    const int Vocab = 262144;
    const int Hidden = 768;
    static readonly int[] SeqLens = [1, 4, 8, 16, 32, 64, 128, 256, 512];

    public static int Run()
    {
        Console.WriteLine("--- #2006 gather+scale fusion probe (EmbeddingGemma2 shape) ---");
        Console.WriteLine($"shape: vocab={Vocab} hidden={Hidden} table={Vocab * (long)Hidden * 4 / 1024 / 1024} MiB f32 scale=sqrt({Hidden}) seqLens=[{string.Join(",", SeqLens)}]");

        CL cl = CL.GetApi();
        nint device = SelectGpu(cl, out string deviceName, out string vendor, out ulong maxWg);
        if (device == 0)
        {
            Console.WriteLine("  no OpenCL GPU device reachable");
            return 1;
        }
        Console.WriteLine($"  device: {deviceName} ({vendor}) | max WG {maxWg}");

        int local = (int)Math.Clamp(256L, 1, (long)Math.Max(1, maxWg));
        float scale = MathF.Sqrt(Hidden);

        unsafe
        {
            int err;
            nint context = cl.CreateContext(null, 1, &device, null, null, out err);
            if (err != 0 || context == 0) { Console.WriteLine($"  [FAIL] clCreateContext: {err}"); return 1; }
            nint queue = cl.CreateCommandQueue(context, device, CommandQueueProperties.None, out err);
            if (err != 0 || queue == 0) { Console.WriteLine($"  [FAIL] clCreateCommandQueue: {err}"); cl.ReleaseContext(context); return 1; }

            nint program = 0;
            nint tableBuf = 0, idsBuf = 0, yBuf = 0;
            nint gatherKernel = 0, scaleKernel = 0, fusedKernel = 0;
            try
            {
                program = BuildProgram(cl, context, device, KernelSource());
                if (program == 0) { Console.WriteLine("  [FAIL] program build (see build log above)"); return 1; }
                Console.WriteLine("  program: built");

                gatherKernel = cl.CreateKernel(program, "gather_rows", out err);
                if (err != 0 || gatherKernel == 0) { Console.WriteLine($"  [FAIL] clCreateKernel(gather_rows): {err}"); return 1; }
                scaleKernel = cl.CreateKernel(program, "scale", out err);
                if (err != 0 || scaleKernel == 0) { Console.WriteLine($"  [FAIL] clCreateKernel(scale): {err}"); return 1; }
                fusedKernel = cl.CreateKernel(program, "gather_rows_scale", out err);
                if (err != 0 || fusedKernel == 0) { Console.WriteLine($"  [FAIL] clCreateKernel(gather_rows_scale): {err}"); return 1; }

                Console.WriteLine("  allocating table (~768 MB) ...");
                long tableFloats = (long)Vocab * Hidden;
                tableBuf = cl.CreateBuffer(context, MemFlags.ReadOnly, (nuint)(tableFloats * sizeof(float)), null, out err);
                if (err != 0 || tableBuf == 0) { Console.WriteLine($"  [FAIL] table buffer: {err}"); return 1; }

                // Fill table with deterministic values in chunks to avoid a second 768MB host buffer.
                FillTable(cl, queue, tableBuf, tableFloats);

                int maxSeq = SeqLens.Max();
                idsBuf = cl.CreateBuffer(context, MemFlags.ReadOnly, (nuint)(maxSeq * sizeof(int)), null, out err);
                if (err != 0 || idsBuf == 0) { Console.WriteLine($"  [FAIL] ids buffer: {err}"); return 1; }
                yBuf = cl.CreateBuffer(context, MemFlags.ReadWrite, (nuint)(maxSeq * Hidden * sizeof(float)), null, out err);
                if (err != 0 || yBuf == 0) { Console.WriteLine($"  [FAIL] y buffer: {err}"); return 1; }

                // Correctness check at seqLen=8.
                if (!Verify(cl, queue, gatherKernel, scaleKernel, fusedKernel, tableBuf, idsBuf, yBuf, local, scale, seqLen: 8))
                    return 1;
                Console.WriteLine("  correctness: PASS (fused == unfused, bit-identical)");

                Console.WriteLine();
                Console.WriteLine($"  {"seqLen",6} {"elems",10} {"unfused us",14} {"fused us",14} {"ratio",8}  note");
                Console.WriteLine($"  {new string('-', 72)}");

                foreach (int seqLen in SeqLens)
                {
                    int n = seqLen * Hidden;
                    var ids = MakeIds(seqLen);
                    fixed (int* pIds = ids)
                        err = cl.EnqueueWriteBuffer(queue, idsBuf, true, 0, (nuint)(ids.Length * sizeof(int)), pIds, 0, null, null);
                    if (err != 0) { Console.WriteLine($"  [FAIL] ids upload seqLen={seqLen}: {err}"); return 1; }

                    var unfusedSamples = CollectSamples(cl, queue, () => DispatchUnfused(cl, queue, gatherKernel, scaleKernel, tableBuf, idsBuf, yBuf, n, Hidden, scale, local));
                    var fusedSamples = CollectSamples(cl, queue, () => DispatchFused(cl, queue, fusedKernel, tableBuf, idsBuf, yBuf, n, Hidden, scale, local));
                    if (unfusedSamples is null || fusedSamples is null) { Console.WriteLine($"  [FAIL] dispatch error at seqLen={seqLen}"); return 1; }

                    (double unfused, double uMin, double uMax) = Summarize(unfusedSamples);
                    (double fused, double fMin, double fMax) = Summarize(fusedSamples);

                    double ratio = unfused / fused;
                    string note = ratio >= 1.05 ? "fused faster" : ratio <= 0.95 ? "unfused faster" : "within noise";
                    Console.WriteLine($"  {seqLen,6} {n,10} {unfused,8:F1} [{uMin:F1}-{uMax:F1}] {fused,8:F1} [{fMin:F1}-{fMax:F1}] {ratio,7:F3}x  {note}");
                }

                return 0;
            }
            finally
            {
                if (gatherKernel != 0) cl.ReleaseKernel(gatherKernel);
                if (scaleKernel != 0) cl.ReleaseKernel(scaleKernel);
                if (fusedKernel != 0) cl.ReleaseKernel(fusedKernel);
                if (tableBuf != 0) cl.ReleaseMemObject(tableBuf);
                if (idsBuf != 0) cl.ReleaseMemObject(idsBuf);
                if (yBuf != 0) cl.ReleaseMemObject(yBuf);
                if (program != 0) cl.ReleaseProgram(program);
                cl.ReleaseCommandQueue(queue);
                cl.ReleaseContext(context);
            }
        }
    }

    static string KernelSource() => """
__kernel void gather_rows(
    __global const float* table,
    __global const int* ids,
    __global float* y,
    const uint n,
    const uint hidden)
{
    uint idx = get_global_id(0);
    if (idx >= n) return;
    uint row = idx / hidden;
    uint col = idx - row * hidden;
    y[idx] = table[(uint)ids[row] * hidden + col];
}

__kernel void scale(
    __global const float* x,
    __global float* y,
    const float s,
    const uint n)
{
    uint idx = get_global_id(0);
    if (idx >= n) return;
    y[idx] = x[idx] * s;
}

__kernel void gather_rows_scale(
    __global const float* table,
    __global const int* ids,
    __global float* y,
    const float s,
    const uint n,
    const uint hidden)
{
    uint idx = get_global_id(0);
    if (idx >= n) return;
    uint row = idx / hidden;
    uint col = idx - row * hidden;
    y[idx] = table[(uint)ids[row] * hidden + col] * s;
}
""";

    static unsafe int DispatchUnfused(CL cl, nint queue, nint gatherKernel, nint scaleKernel,
        nint table, nint ids, nint y, int n, int hidden, float scale, int local)
    {
        int err;
        err = cl.SetKernelArg(gatherKernel, 0, (nuint)sizeof(nint), &table);
        if (err != 0) return err;
        err = cl.SetKernelArg(gatherKernel, 1, (nuint)sizeof(nint), &ids);
        if (err != 0) return err;
        err = cl.SetKernelArg(gatherKernel, 2, (nuint)sizeof(nint), &y);
        if (err != 0) return err;
        uint un = (uint)n, uh = (uint)hidden;
        err = cl.SetKernelArg(gatherKernel, 3, sizeof(uint), &un);
        if (err != 0) return err;
        err = cl.SetKernelArg(gatherKernel, 4, sizeof(uint), &uh);
        if (err != 0) return err;
        nuint g = (nuint)RoundUp(n, local);
        nuint l = (nuint)local;
        err = cl.EnqueueNdrangeKernel(queue, gatherKernel, 1, null, &g, &l, 0, null, null);
        if (err != 0) return err;

        err = cl.SetKernelArg(scaleKernel, 0, (nuint)sizeof(nint), &y);
        if (err != 0) return err;
        err = cl.SetKernelArg(scaleKernel, 1, (nuint)sizeof(nint), &y);
        if (err != 0) return err;
        err = cl.SetKernelArg(scaleKernel, 2, sizeof(float), &scale);
        if (err != 0) return err;
        err = cl.SetKernelArg(scaleKernel, 3, sizeof(uint), &un);
        if (err != 0) return err;
        err = cl.EnqueueNdrangeKernel(queue, scaleKernel, 1, null, &g, &l, 0, null, null);
        if (err != 0) return err;
        return cl.Finish(queue);
    }

    static unsafe int DispatchFused(CL cl, nint queue, nint fusedKernel,
        nint table, nint ids, nint y, int n, int hidden, float scale, int local)
    {
        int err;
        err = cl.SetKernelArg(fusedKernel, 0, (nuint)sizeof(nint), &table);
        if (err != 0) return err;
        err = cl.SetKernelArg(fusedKernel, 1, (nuint)sizeof(nint), &ids);
        if (err != 0) return err;
        err = cl.SetKernelArg(fusedKernel, 2, (nuint)sizeof(nint), &y);
        if (err != 0) return err;
        err = cl.SetKernelArg(fusedKernel, 3, sizeof(float), &scale);
        if (err != 0) return err;
        uint un = (uint)n, uh = (uint)hidden;
        err = cl.SetKernelArg(fusedKernel, 4, sizeof(uint), &un);
        if (err != 0) return err;
        err = cl.SetKernelArg(fusedKernel, 5, sizeof(uint), &uh);
        if (err != 0) return err;
        nuint g = (nuint)RoundUp(n, local);
        nuint l = (nuint)local;
        err = cl.EnqueueNdrangeKernel(queue, fusedKernel, 1, null, &g, &l, 0, null, null);
        if (err != 0) return err;
        return cl.Finish(queue);
    }

    static unsafe bool Verify(CL cl, nint queue, nint gatherKernel, nint scaleKernel, nint fusedKernel,
        nint table, nint idsBuf, nint yBuf, int local, float scale, int seqLen)
    {
        int n = seqLen * Hidden;
        var ids = MakeIds(seqLen);
        int err;
        fixed (int* pIds = ids)
            err = cl.EnqueueWriteBuffer(queue, idsBuf, true, 0, (nuint)(ids.Length * sizeof(int)), pIds, 0, null, null);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify ids upload: {err}"); return false; }

        err = DispatchUnfused(cl, queue, gatherKernel, scaleKernel, table, idsBuf, yBuf, n, Hidden, scale, local);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify unfused dispatch: {err}"); return false; }
        var unfused = new float[n];
        fixed (float* p = unfused)
            err = cl.EnqueueReadBuffer(queue, yBuf, true, 0, (nuint)(n * sizeof(float)), p, 0, null, null);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify unfused readback: {err}"); return false; }

        // clear output to ensure fused actually writes
        Array.Clear(unfused, 0, unfused.Length); // reuse buffer not needed; clear y on device by writing zeros
        var zeros = new float[n];
        fixed (float* pz = zeros)
            err = cl.EnqueueWriteBuffer(queue, yBuf, true, 0, (nuint)(n * sizeof(float)), pz, 0, null, null);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify zero y: {err}"); return false; }

        err = DispatchFused(cl, queue, fusedKernel, table, idsBuf, yBuf, n, Hidden, scale, local);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify fused dispatch: {err}"); return false; }
        var fused = new float[n];
        fixed (float* p = fused)
            err = cl.EnqueueReadBuffer(queue, yBuf, true, 0, (nuint)(n * sizeof(float)), p, 0, null, null);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify fused readback: {err}"); return false; }

        // recompute unfused for comparison (we overwrote unfused array with zeros above by accident logic)
        err = DispatchUnfused(cl, queue, gatherKernel, scaleKernel, table, idsBuf, yBuf, n, Hidden, scale, local);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify unfused dispatch(2): {err}"); return false; }
        var unfused2 = new float[n];
        fixed (float* p = unfused2)
            err = cl.EnqueueReadBuffer(queue, yBuf, true, 0, (nuint)(n * sizeof(float)), p, 0, null, null);
        if (err != 0) { Console.WriteLine($"  [FAIL] verify unfused readback(2): {err}"); return false; }

        for (int i = 0; i < n; i++)
        {
            if (BitConverter.SingleToInt32Bits(unfused2[i]) != BitConverter.SingleToInt32Bits(fused[i]))
            {
                Console.WriteLine($"  [FAIL] mismatch at {i}: unfused={unfused2[i]:G9} fused={fused[i]:G9}");
                return false;
            }
        }
        return true;
    }

    static unsafe void FillTable(CL cl, nint queue, nint tableBuf, long totalFloats)
    {
        const int chunkFloats = 4 * 1024 * 1024; // 16 MB chunks
        var chunk = new float[chunkFloats];
        long written = 0;
        int seed = 12345;
        while (written < totalFloats)
        {
            int count = (int)Math.Min(chunkFloats, totalFloats - written);
            // deterministic small values; stable across runs
            for (int i = 0; i < count; i++)
            {
                seed = unchecked(seed * 1103515245 + 12345);
                chunk[i] = ((seed >> 16) & 0x7fff) / 32768f - 0.5f;
            }
            fixed (float* p = chunk)
            {
                int err = cl.EnqueueWriteBuffer(queue, tableBuf, true, (nuint)(written * sizeof(float)), (nuint)(count * sizeof(float)), p, 0, null, null);
                if (err != 0) throw new InvalidOperationException($"table upload failed at {written}: {err}");
            }
            written += count;
        }
        cl.Finish(queue);
    }

    static int[] MakeIds(int seqLen)
    {
        var ids = new int[seqLen];
        // deterministic token ids spread across vocab
        for (int i = 0; i < seqLen; i++)
            ids[i] = (i * 9973 + 17) % Vocab;
        return ids;
    }

    static (double Median, double Min, double Max) Summarize(double[] samples)
    {
        Array.Sort(samples);
        return (samples[samples.Length / 2], samples[0], samples[^1]);
    }

    static double[]? CollectSamples(CL cl, nint queue, Func<int> dispatch)
    {
        // warmup
        int err = dispatch();
        if (err != 0) { Console.WriteLine($"    dispatch error: {err}"); return null; }
        var sw = Stopwatch.StartNew();
        var samples = new double[TimingPasses];
        for (int i = 0; i < TimingPasses; i++)
        {
            sw.Restart();
            err = dispatch();
            sw.Stop();
            if (err != 0) { Console.WriteLine($"    dispatch error pass {i}: {err}"); return null; }
            samples[i] = sw.Elapsed.TotalMicroseconds;
        }
        return samples;
    }

    static int RoundUp(int n, int multiple) => ((n + multiple - 1) / multiple) * multiple;

    static unsafe nint BuildProgram(CL cl, nint context, nint device, string source)
    {
        int err;
        var sources = new[] { source };
        nint program = cl.CreateProgramWithSource(context, 1, sources, null, out err);
        if (err != 0 || program == 0)
        {
            Console.WriteLine($"  [FAIL] clCreateProgramWithSource: {err}");
            return 0;
        }
        err = cl.BuildProgram(program, 0, null, (string?)null, null, null);
        if (err != 0)
        {
            Console.WriteLine($"  [FAIL] clBuildProgram: {err}");
            Console.WriteLine(BuildLog(cl, program, device));
            cl.ReleaseProgram(program);
            return 0;
        }
        return program;
    }

    static unsafe string BuildLog(CL cl, nint program, nint device)
    {
        nuint size = 0;
        cl.GetProgramBuildInfo(program, device, ProgramBuildInfo.BuildLog, 0, null, &size);
        if (size <= 1) return "    (empty build log)";
        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
            cl.GetProgramBuildInfo(program, device, ProgramBuildInfo.BuildLog, (nuint)buffer.Length, p, null);
        int end = Array.IndexOf(buffer, (byte)0);
        return "    " + Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end).Trim();
    }

    static unsafe nint SelectGpu(CL cl, out string name, out string vendor, out ulong maxWorkGroupSize)
    {
        name = vendor = "";
        maxWorkGroupSize = 0;
        uint platformCount = 0;
        if (cl.GetPlatformIDs(0, null, &platformCount) != 0 || platformCount == 0)
            return 0;

        var platforms = new nint[platformCount];
        fixed (nint* pp = platforms)
            if (cl.GetPlatformIDs(platformCount, pp, null) != 0)
                return 0;

        nint fallback = 0;
        string? owner = null;
        foreach (nint platform in platforms)
        {
            string platformName = PlatformInfoString(cl, platform, PlatformInfo.Name);
            uint deviceCount = 0;
            if (cl.GetDeviceIDs(platform, DeviceType.Gpu, 0, null, &deviceCount) != 0 || deviceCount == 0)
            {
                Console.WriteLine($"  platform: {platformName} | no GPU devices");
                continue;
            }

            var devices = new nint[deviceCount];
            fixed (nint* dp = devices)
                if (cl.GetDeviceIDs(platform, DeviceType.Gpu, deviceCount, dp, null) != 0)
                    continue;

            bool platformPreferred = false;
            foreach (nint device in devices)
            {
                string deviceVendor = DeviceInfoString(cl, device, DeviceInfo.Vendor);
                bool preferred = deviceVendor.Contains("Intel", StringComparison.OrdinalIgnoreCase)
                              || deviceVendor.Contains("AMD", StringComparison.OrdinalIgnoreCase);
                if (preferred || fallback == 0)
                {
                    fallback = device;
                    owner = platformName;
                    name = DeviceInfoString(cl, device, DeviceInfo.Name);
                    vendor = deviceVendor;
                    ulong wg = 0;
                    cl.GetDeviceInfo(device, DeviceInfo.MaxWorkGroupSize, sizeof(ulong), &wg, null);
                    maxWorkGroupSize = wg;
                }
                platformPreferred |= preferred;
                if (preferred)
                    break;
            }

            string label = platformPreferred || owner == platformName ? $"* {name}" : "(not selected)";
            Console.WriteLine($"  platform: {platformName} | GPU devices {deviceCount} | best: {label}");
            if (platformPreferred)
                return fallback;
        }
        return fallback;
    }

    static unsafe string DeviceInfoString(CL cl, nint device, DeviceInfo info)
    {
        nuint size = 0;
        int err = cl.GetDeviceInfo(device, info, 0, null, &size);
        if (err != 0 || size == 0) return "";
        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
            cl.GetDeviceInfo(device, info, (nuint)buffer.Length, p, null);
        int end = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end).Trim();
    }

    static unsafe string PlatformInfoString(CL cl, nint platform, PlatformInfo info)
    {
        nuint size = 0;
        int err = cl.GetPlatformInfo(platform, info, 0, null, &size);
        if (err != 0 || size == 0) return "";
        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
            cl.GetPlatformInfo(platform, info, (nuint)buffer.Length, p, null);
        int end = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end).Trim();
    }
}
