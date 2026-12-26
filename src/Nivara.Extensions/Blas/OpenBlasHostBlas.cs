using Nivara;

namespace Nivara.Extensions.Blas;

/// <summary>
/// Host-span OpenBLAS session returned by <see cref="NivaraBlas.UseOpenBlas(int, int)" />.
/// Dispose restores the previous host-span registration and the OpenBLAS thread count
/// saved at registration. <see cref="Gemm(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float}, int, int, int, bool)" />
/// and <see cref="Gemv(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float}, int, int)" />
/// call the provider this session registered. They do not read the process-wide slot,
/// so a nested <c>UseOpenBlas</c> cannot redirect them. They do not upload.
/// This is not a CLBlast adapter.
/// </summary>
public sealed class OpenBlasHostBlas : IDisposable
{
    readonly OpenBlasGemmProvider gemm;
    readonly OpenBlasGemvProvider gemv;
    readonly ProviderRegistration? previousRegistration;
    readonly int previousThreads;
    int disposed;

    internal OpenBlasHostBlas(
        OpenBlasGemmProvider gemm,
        OpenBlasGemvProvider gemv,
        ProviderRegistration? previousRegistration,
        int previousThreads)
    {
        this.gemm = gemm;
        this.gemv = gemv;
        this.previousRegistration = previousRegistration;
        this.previousThreads = previousThreads;
    }

    /// <summary>
    /// Row-major <c>C = A * B</c> or <c>C = A * Bᵀ</c> for <see cref="float" />.
    /// <paramref name="m" /> is rows of A and C, <paramref name="n" /> is columns of C,
    /// and <paramref name="k" /> is the shared dimension. When <paramref name="bTransposed" />
    /// is <see langword="true" />, B is stored <c>[n, k]</c>. Alpha is 1 and beta is 0.
    /// No offsets: slice the spans first.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The session has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="m" />, <paramref name="n" />, or <paramref name="k" /> is not positive.</exception>
    /// <exception cref="ArgumentException">A span is shorter than the dimensions require.</exception>
    public void Gemm(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int n, int k, bool bTransposed)
    {
        ThrowIfDisposed();
        RequirePositive(m, n, k);
        RequireLength(a.Length, (long)m * k, nameof(a));
        RequireLength(b.Length, (long)k * n, nameof(b));
        RequireLength(c.Length, (long)m * n, nameof(c));
        // Provider order is (m, k, n). This surface matches the CLBlast short call (m, n, k).
        gemm.MatMul(a, b, c, m, k, n, bTransposed);
        BlasDispatch.NoteGemm(m, n, k);
    }

    /// <summary>
    /// Row-major <c>C = A * B</c> or <c>C = A * Bᵀ</c> for <see cref="double" />.
    /// See <see cref="Gemm(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float}, int, int, int, bool)" />.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The session has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="m" />, <paramref name="n" />, or <paramref name="k" /> is not positive.</exception>
    /// <exception cref="ArgumentException">A span is shorter than the dimensions require.</exception>
    public void Gemm(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> c, int m, int n, int k, bool bTransposed)
    {
        ThrowIfDisposed();
        RequirePositive(m, n, k);
        RequireLength(a.Length, (long)m * k, nameof(a));
        RequireLength(b.Length, (long)k * n, nameof(b));
        RequireLength(c.Length, (long)m * n, nameof(c));
        gemm.MatMul(a, b, c, m, k, n, bTransposed);
        BlasDispatch.NoteGemm(m, n, k);
    }

    /// <summary>
    /// <c>y[outputs] = A[outputs, inputs] * x[inputs]</c> for <see cref="float" />.
    /// A is row-major with leading dimension <paramref name="inputs" />. Alpha is 1 and beta is 0.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The session has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputs" /> or <paramref name="inputs" /> is not positive.</exception>
    /// <exception cref="ArgumentException">A span is shorter than the dimensions require.</exception>
    public void Gemv(ReadOnlySpan<float> a, ReadOnlySpan<float> x, Span<float> y, int outputs, int inputs)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputs);
        RequireLength(a.Length, (long)outputs * inputs, nameof(a));
        RequireLength(x.Length, inputs, nameof(x));
        RequireLength(y.Length, outputs, nameof(y));
        // Provider order is (x, a, y). This surface matches the CLBlast short call (a, x, y).
        gemv.Gemv(x, a, y, outputs, inputs);
        BlasDispatch.NoteGemv(outputs, inputs);
    }

    /// <summary>
    /// <c>y[outputs] = A[outputs, inputs] * x[inputs]</c> for <see cref="double" />.
    /// See <see cref="Gemv(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float}, int, int)" />.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The session has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="outputs" /> or <paramref name="inputs" /> is not positive.</exception>
    /// <exception cref="ArgumentException">A span is shorter than the dimensions require.</exception>
    public void Gemv(ReadOnlySpan<double> a, ReadOnlySpan<double> x, Span<double> y, int outputs, int inputs)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputs);
        RequireLength(a.Length, (long)outputs * inputs, nameof(a));
        RequireLength(x.Length, inputs, nameof(x));
        RequireLength(y.Length, outputs, nameof(y));
        gemv.Gemv(x, a, y, outputs, inputs);
        BlasDispatch.NoteGemv(outputs, inputs);
    }

    /// <summary>
    /// Restores the previous host-span registration and OpenBLAS thread count. Idempotent.
    /// Does not dispose a <see cref="ClBlastDeviceBlas" /> the caller still holds.
    /// </summary>
    public void Dispose() => NivaraBlas.RestoreRegistration(ref disposed, previousRegistration, previousThreads);

    void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(disposed != 0, this);

    static void RequirePositive(int m, int n, int k)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(m);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
    }

    // The product can exceed Int32. A span cannot, so compare in 64 bits.
    static void RequireLength(int length, long needed, string name)
    {
        if (needed > length)
            throw new ArgumentException($"Span length ({length}) must be at least {needed}.", name);
    }
}
