namespace Nivara.Extensions.Blas;

/// <summary>
/// Choice entry point for BLAS. Opt-in: nothing is registered by default and the
/// managed path remains the fallback.
/// <see cref="UseOpenBlas(int, int)" /> registers the host-span OpenBLAS providers.
/// That registration is process-wide because <c>MultiplyCore&lt;T&gt;</c> has no
/// execution context. <see cref="EnterOpenBlas(string?, int, int)" /> restores the
/// previous host-span registration on dispose. <see cref="UseClBlast(string?)" />
/// opens a device-buffer session and does not change the host-span providers.
/// <see cref="UseManaged" /> clears the host-span registration only.
/// </summary>
public static class NivaraBlas
{
    static readonly object Gate = new();
    static int? previousOpenBlasThreads;
    static string? lastDiagnostic;

    /// <summary>
    /// The diagnostic produced by the most recent registration attempt: the
    /// <c>TryInitialize</c> detail on failure (including the offending path) or
    /// the resolved OpenBLAS configuration on success.
    /// </summary>
    public static string? LastDiagnostic => lastDiagnostic;

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" />, auto-discovering the DLL from
    /// <c>lib/libopenblas.dll</c> at the repository root, the executable directory, or next
    /// to the executable.
    /// </summary>
    /// <param name="threadCount">Nivara row-block count. Not the OpenBLAS pool size.</param>
    /// <param name="openBlasThreads"><c>openblas_set_num_threads</c>. Applied once, at
    /// registration; process-wide. Defaults to 1.</param>
    public static bool UseOpenBlas(int threadCount = 1, int openBlasThreads = 1)
        => UseOpenBlas(path: null, threadCount: threadCount, openBlasThreads: openBlasThreads);

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> bound to <paramref name="path" />.
    /// The path is honoured on the process's first OpenBLAS load; a later registration
    /// that names a different file is rejected (the runtime caches the first resolution).
    /// </summary>
    /// <param name="path">Optional path to the OpenBLAS library to load.</param>
    /// <param name="threadCount">Nivara row-block count. Not the OpenBLAS pool size.</param>
    /// <param name="openBlasThreads"><c>openblas_set_num_threads</c>. Applied once, at
    /// registration; process-wide. Defaults to 1.</param>
    public static bool UseOpenBlas(string? path, int threadCount = 1, int openBlasThreads = 1)
        => TryRegister(path, threadCount, openBlasThreads, throwOnFailure: false, out _);

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> bound to <paramref name="path" />.
    /// The path is honoured on the process's first OpenBLAS load; a later registration
    /// that names a different file is rejected (the runtime caches the first resolution).
    /// </summary>
    /// <param name="path">Optional path to the OpenBLAS library to load.</param>
    /// <param name="threadCount">Nivara row-block count. Not the OpenBLAS pool size.</param>
    /// <param name="openBlasThreads"><c>openblas_set_num_threads</c>. Applied once, at
    /// registration; process-wide. Defaults to 1.</param>
    /// <param name="throwOnFailure">When <see langword="true" />, throws <see cref="InvalidOperationException" />
    /// with <see cref="LastDiagnostic" /> when registration fails instead of returning <see langword="false" />.</param>
    public static bool UseOpenBlas(string? path, int threadCount, int openBlasThreads, bool throwOnFailure)
        => TryRegister(path, threadCount, openBlasThreads, throwOnFailure, out _);

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> configured via <paramref name="configure" />.
    /// </summary>
    public static bool UseOpenBlas(Action<OpenBlasOptions> configure)
    {
        var options = new OpenBlasOptions();
        configure(options);
        return TryRegister(options.DllPath, options.ThreadCount, options.OpenBlasThreads, options.ThrowOnFailure, out _);
    }

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> scoped to the returned
    /// <see cref="IDisposable" />: disposing restores the registration (and the OpenBLAS
    /// thread count) that was in effect before. Returns <c>null</c> when registration
    /// fails; <see cref="LastDiagnostic" /> explains why.
    /// </summary>
    public static IDisposable? EnterOpenBlas(string? path = null, int threadCount = 1, int openBlasThreads = 1)
        => EnterOpenBlas(path, threadCount, openBlasThreads, throwOnFailure: false);

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> scoped to the returned
    /// <see cref="IDisposable" />: disposing restores the registration (and the OpenBLAS
    /// thread count) that was in effect before. Returns <c>null</c> when registration
    /// fails; <see cref="LastDiagnostic" /> explains why.
    /// </summary>
    /// <param name="path">Optional path to the OpenBLAS library to load.</param>
    /// <param name="threadCount">Nivara row-block count. Not the OpenBLAS pool size.</param>
    /// <param name="openBlasThreads"><c>openblas_set_num_threads</c>. Applied once, at
    /// registration; process-wide. Defaults to 1.</param>
    /// <param name="throwOnFailure">When <see langword="true" />, throws <see cref="InvalidOperationException" />
    /// with <see cref="LastDiagnostic" /> when registration fails instead of returning <see langword="null" />.</param>
    public static IDisposable? EnterOpenBlas(string? path, int threadCount, int openBlasThreads, bool throwOnFailure)
    {
        if (!TryRegister(path, threadCount, openBlasThreads, throwOnFailure, out var scope))
            return null;
        return scope;
    }

    /// <summary>
    /// Registers an <see cref="OpenBlasGemmProvider" /> configured via <paramref name="configure" />,
    /// scoped to the returned <see cref="IDisposable" />.
    /// </summary>
    public static IDisposable? EnterOpenBlas(Action<OpenBlasOptions> configure)
    {
        var options = new OpenBlasOptions();
        configure(options);
        if (!TryRegister(options.DllPath, options.ThreadCount, options.OpenBlasThreads, options.ThrowOnFailure, out var scope))
            return null;
        return scope;
    }

    /// <summary>
    /// Opens a CLBlast device session. Returns <see langword="null" /> when the DLL, image,
    /// or GPU is unavailable; <see cref="ClBlastDeviceBlas.LastDiagnostic" /> explains why.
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
    /// OpenBLAS thread count that was in effect before registration. Does not dispose a
    /// <see cref="ClBlastDeviceBlas" /> the caller still holds.
    /// </summary>
    public static void UseManaged()
    {
        lock (Gate)
        {
            ProviderRegistry.Current = null;
            if (previousOpenBlasThreads is int threads)
            {
                try { OpenBlasInterop.SetNumThreads(threads); }
                catch (DllNotFoundException) { /* library was never loaded */ }
                previousOpenBlasThreads = null;
            }
        }
    }

    static bool TryRegister(string? path, int threadCount, int openBlasThreads, bool throwOnFailure, out IDisposable? scope)
    {
        scope = null;
        lock (Gate)
        {
            try
            {
                // Must be set before any P/Invoke into OpenBlasInterop.
                OpenBlasInterop.ExplicitPath = path;

                if (!OpenBlasInterop.TryInitialize(out string detail))
                {
                    lastDiagnostic = detail;
                    ProviderRegistry.Current = null;
                    if (throwOnFailure)
                        throw new InvalidOperationException(detail);
                    return false;
                }

                // Capture the pool size before the providers overwrite it, so unregister
                // can restore it.
                int previousThreads = OpenBlasInterop.GetNumThreads();

                var gemm = new OpenBlasGemmProvider(threadCount, openBlasThreads);
                var gemv = new OpenBlasGemvProvider(openBlasThreads);

                var previousRegistration = ProviderRegistry.Current;
                ProviderRegistry.Current = new ProviderRegistration(gemm, gemv);
                previousOpenBlasThreads = previousThreads;
                lastDiagnostic = OpenBlasInterop.Config;

                var capturedPrevious = previousRegistration;
                var capturedPreviousThreads = previousThreads;
                scope = new RegistrationScope(capturedPrevious, capturedPreviousThreads);
                return true;
            }
            catch (InvalidOperationException ex)
            {
                lastDiagnostic = ex.Message;
                ProviderRegistry.Current = null;
                if (throwOnFailure)
                    throw;
                return false;
            }
        }
    }

    sealed class RegistrationScope(ProviderRegistration? previousRegistration, int previousThreads) : IDisposable
    {
        int disposed;

        public void Dispose()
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
    /// the scope returned from <see cref="NivaraBlas.EnterOpenBlas(string?, int, int)" />.</summary>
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
    /// returning <see langword="null" />. The diagnostic is also
    /// <see cref="ClBlastDeviceBlas.LastDiagnostic" />.
    /// </summary>
    public bool ThrowOnFailure { get; set; }
}
