namespace Nivara.Extensions.Blas;

/// <summary>
/// Choice entry point for BLAS. Opt-in: nothing is registered by default and the
/// managed path remains the fallback.
/// <see cref="UseOpenBlas(int, int)" /> and <see cref="UseClBlast(string?)" /> are the
/// two choices. Each returns a scope, or <see langword="null" /> when that choice is
/// unavailable. <see cref="LastDiagnostic" /> names which choice failed.
/// The OpenBLAS scope is <see cref="OpenBlasHostBlas" />. Its multiply calls use the
/// provider that scope registered, not whichever host registration is current.
/// Disposing it restores the previous host-span registration.
/// Holding it without disposing leaves that registration active.
/// <see cref="UseManaged" /> clears the host-span registration only. It does not
/// dispose a device session the caller still holds.
/// </summary>
public static class NivaraBlas
{
    static readonly object Gate = new();
    static int? previousOpenBlasThreads;
    static string? lastDiagnostic;

    /// <summary>
    /// The diagnostic from the most recent <see cref="UseOpenBlas(int, int)" /> or
    /// <see cref="UseClBlast(string?)" /> attempt. The text names which choice failed
    /// or which device or OpenBLAS build was opened.
    /// </summary>
    public static string? LastDiagnostic => lastDiagnostic;

    internal static void Note(string choice, string detail)
        => lastDiagnostic = string.IsNullOrEmpty(detail) ? choice : $"{choice}: {detail}";

    /// <summary>
    /// Registers OpenBLAS for host-span GEMM and GEMV. Returns
    /// <see cref="OpenBlasHostBlas" />, whose dispose restores the previous registration.
    /// Returns <see langword="null" /> when the DLL is unavailable;
    /// <see cref="LastDiagnostic" /> explains why. Holding the scope without disposing
    /// leaves the registration active.
    /// </summary>
    /// <param name="threadCount">Nivara row-block count. Not the OpenBLAS pool size.</param>
    /// <param name="openBlasThreads"><c>openblas_set_num_threads</c>. Applied once, at
    /// registration. Defaults to 1.</param>
    public static OpenBlasHostBlas? UseOpenBlas(int threadCount = 1, int openBlasThreads = 1)
        => UseOpenBlas(path: null, threadCount: threadCount, openBlasThreads: openBlasThreads);

    /// <summary>
    /// Registers OpenBLAS from <paramref name="path" />. See <see cref="UseOpenBlas(int, int)" />.
    /// The path is honoured on the process's first OpenBLAS load; a later different file is rejected.
    /// </summary>
    public static OpenBlasHostBlas? UseOpenBlas(string? path, int threadCount = 1, int openBlasThreads = 1)
        => UseOpenBlas(path, threadCount, openBlasThreads, throwOnFailure: false);

    /// <summary>
    /// Registers OpenBLAS from <paramref name="path" />. When <paramref name="throwOnFailure" />
    /// is <see langword="true" />, failure throws <see cref="InvalidOperationException" />
    /// instead of returning <see langword="null" />.
    /// </summary>
    public static OpenBlasHostBlas? UseOpenBlas(string? path, int threadCount, int openBlasThreads, bool throwOnFailure)
    {
        if (!TryRegister(path, threadCount, openBlasThreads, throwOnFailure, out OpenBlasHostBlas? scope))
            return null;
        return scope;
    }

    /// <summary>
    /// Registers OpenBLAS from <paramref name="configure" />. See <see cref="UseOpenBlas(int, int)" />.
    /// </summary>
    public static OpenBlasHostBlas? UseOpenBlas(Action<OpenBlasOptions> configure)
    {
        var options = new OpenBlasOptions();
        configure(options);
        return UseOpenBlas(options.DllPath, options.ThreadCount, options.OpenBlasThreads, options.ThrowOnFailure);
    }

    /// <summary>
    /// Opens a CLBlast device session. Returns <see langword="null" /> when the DLL, image,
    /// or GPU is unavailable; <see cref="LastDiagnostic" /> names the failure.
    /// Does not register a host-span provider and does not call <c>CLBlastFillCache</c>.
    /// Dispose the result to release the device context.
    /// </summary>
    /// <param name="dllPath">Explicit <c>clblast.dll</c> path, or <see langword="null" /> to discover <c>lib/clblast.dll</c>.</param>
    public static ClBlastDeviceBlas? UseClBlast(string? dllPath = null)
        => ClBlastDeviceBlas.Open(dllPath, throwOnFailure: false);

    /// <summary>
    /// Opens a CLBlast device session from <paramref name="configure" />.
    /// See <see cref="UseClBlast(string?)" />. Does not change host-span registration.
    /// </summary>
    public static ClBlastDeviceBlas? UseClBlast(Action<ClBlastOptions> configure)
    {
        var options = new ClBlastOptions();
        configure(options);
        return ClBlastDeviceBlas.Open(options.DllPath, options.ThrowOnFailure);
    }

    /// <summary>
    /// Unregisters any host-span provider, reverting to the managed path, and restores the
    /// OpenBLAS thread count that was in effect before registration. Also resets
    /// <see cref="BlasDispatch" /> so the next pass does not inherit this registration's
    /// counts. Does not dispose a <see cref="ClBlastDeviceBlas" /> the caller still holds.
    /// Read <see cref="BlasDispatch.Snapshot" /> before calling this if the counts are needed.
    /// </summary>
    public static void UseManaged()
    {
        lock (Gate)
        {
            ProviderRegistry.Current = null;
            BlasDispatch.Reset();
            if (previousOpenBlasThreads is int threads)
            {
                try { OpenBlasInterop.SetNumThreads(threads); }
                catch (DllNotFoundException) { /* library was never loaded */ }
                previousOpenBlasThreads = null;
            }
        }
    }

    internal static void RestoreRegistration(ref int disposed, ProviderRegistration? previousRegistration, int previousThreads)
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
            return;
        lock (Gate)
        {
            ProviderRegistry.Current = previousRegistration;
            try { OpenBlasInterop.SetNumThreads(previousThreads); }
            catch (DllNotFoundException) { /* library was never loaded */ }
        }
    }

    static bool TryRegister(string? path, int threadCount, int openBlasThreads, bool throwOnFailure, out OpenBlasHostBlas? scope)
    {
        scope = null;
        string? failure = null;
        lock (Gate)
        {
            try
            {
                // Must be set before any P/Invoke into OpenBlasInterop.
                OpenBlasInterop.ExplicitPath = path;

                if (!OpenBlasInterop.TryInitialize(out string detail))
                {
                    Note("OpenBLAS", detail);
                    ProviderRegistry.Current = null;
                    failure = LastDiagnostic;
                }
                else
                {
                    // Capture the pool size before the providers overwrite it, so unregister
                    // can restore it.
                    int previousThreads = OpenBlasInterop.GetNumThreads();

                    var gemm = new OpenBlasGemmProvider(threadCount, openBlasThreads);
                    var gemv = new OpenBlasGemvProvider(openBlasThreads);

                    var previousRegistration = ProviderRegistry.Current;
                    ProviderRegistry.Current = new ProviderRegistration(gemm, gemv);
                    previousOpenBlasThreads = previousThreads;
                    Note("OpenBLAS", OpenBlasInterop.Config);

                    scope = new OpenBlasHostBlas(gemm, gemv, previousRegistration, previousThreads);
                }
            }
            catch (InvalidOperationException ex)
            {
                Note("OpenBLAS", ex.Message);
                ProviderRegistry.Current = null;
                failure = LastDiagnostic;
            }
        }

        if (failure is null)
            return true;
        if (throwOnFailure)
            throw new InvalidOperationException(failure);
        return false;
    }
}

/// <summary>
/// Options for <see cref="NivaraBlas.UseOpenBlas(Action{OpenBlasOptions})" />.
/// </summary>
public sealed class OpenBlasOptions
{
    /// <summary>Explicit path to libopenblas.dll. Null = auto-discover. Honoured on the
    /// process's first OpenBLAS load; a later different path is rejected.</summary>
    public string? DllPath { get; set; }

    /// <summary>Nivara row-block count for GEMM. Defaults to 1. Not the OpenBLAS pool size.</summary>
    public int ThreadCount { get; set; } = 1;

    /// <summary><c>openblas_set_num_threads</c>. Defaults to 1. Process-wide: applied once,
    /// at registration, and restored by <see cref="NivaraBlas.UseManaged" /> or by disposing
    /// the scope returned from <see cref="NivaraBlas.UseOpenBlas(string?, int, int)" />.</summary>
    public int OpenBlasThreads { get; set; } = 1;

    /// <summary>
    /// When <see langword="true" />, registration throws <see cref="InvalidOperationException" />
    /// with <see cref="NivaraBlas.LastDiagnostic" /> if OpenBLAS cannot be loaded or configured.
    /// Defaults to <see langword="false" /> (failure is reported by the return value and
    /// <see cref="NivaraBlas.LastDiagnostic" />).
    /// </summary>
    public bool ThrowOnFailure { get; set; }
}

/// <summary>
/// Options for <see cref="NivaraBlas.UseClBlast(Action{ClBlastOptions})" />.
/// This does not register a host-span provider.
/// </summary>
public sealed class ClBlastOptions
{
    /// <summary>Explicit path to clblast.dll. Null discovers <c>lib/clblast.dll</c>.</summary>
    public string? DllPath { get; set; }

    /// <summary>
    /// When <see langword="true" />, <see cref="NivaraBlas.UseClBlast(Action{ClBlastOptions})" />
    /// throws <see cref="InvalidOperationException" /> containing <c>UNAVAILABLE</c> instead of
    /// returning <see langword="null" />. The diagnostic is
    /// <see cref="NivaraBlas.LastDiagnostic" />.
    /// </summary>
    public bool ThrowOnFailure { get; set; }
}
