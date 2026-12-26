namespace Nivara;

/// <summary>
/// A point-in-time count of host-span GEMM and GEMV dispatches.
/// </summary>
/// <remarks>
/// <see cref="GemmCalls" /> and <see cref="GemvCalls" /> are read independently of
/// <see cref="LastM" />, <see cref="LastN" />, and <see cref="LastK" />. A call that
/// lands between those reads can pair a new count with the previous shape. The last
/// shape itself is one consistent triple. For a GEMV dispatch, <see cref="LastM" /> is
/// the output length, <see cref="LastN" /> is 1, and <see cref="LastK" /> is the inner
/// dimension. A zero count means that path did not run.
/// </remarks>
public readonly struct BlasDispatchStats
{
    /// <summary>
    /// Creates a snapshot. A GEMM records <paramref name="lastM" /> rows of C,
    /// <paramref name="lastN" /> columns of C, and <paramref name="lastK" /> as the
    /// shared dimension. A GEMV records outputs, 1, and inputs.
    /// </summary>
    public BlasDispatchStats(long gemmCalls, long gemvCalls, int lastM, int lastN, int lastK)
    {
        GemmCalls = gemmCalls;
        GemvCalls = gemvCalls;
        LastM = lastM;
        LastN = lastN;
        LastK = lastK;
    }

    /// <summary>Host-span GEMM dispatches since the last <see cref="BlasDispatch.Reset" />.</summary>
    public long GemmCalls { get; }

    /// <summary>Host-span GEMV dispatches since the last <see cref="BlasDispatch.Reset" />.</summary>
    public long GemvCalls { get; }

    /// <summary>Rows of C for the last GEMM, or the output length of the last GEMV.</summary>
    public int LastM { get; }

    /// <summary>Columns of C for the last GEMM, or 1 for the last GEMV.</summary>
    public int LastN { get; }

    /// <summary>Shared dimension of the last GEMM, or the inner dimension of the last GEMV.</summary>
    public int LastK { get; }
}

/// <summary>
/// Process-wide count of host-span GEMM and GEMV dispatches.
/// </summary>
/// <remarks>
/// Incremented only when a registered provider is actually called: the
/// <c>TensorsHelper.MultiplyCore</c> provider branches, and
/// <c>OpenBlasHostBlas.Gemm</c> / <c>Gemv</c>, which do not go through
/// <c>MultiplyCore</c>. The managed path does not increment. CLBlast does not
/// increment this record; a device submit is counted on the device session.
/// <c>NivaraBlas.UseManaged</c> also resets the record so a later pass cannot
/// inherit the previous registration's counts.
/// </remarks>
public static class BlasDispatch
{
    static long gemmCalls;
    static long gemvCalls;
    static ShapeNote last = ShapeNote.Empty;

    /// <summary>Returns the current counts and the last dispatched shape.</summary>
    public static BlasDispatchStats Snapshot()
    {
        ShapeNote shape = Volatile.Read(ref last);
        return new BlasDispatchStats(
            Interlocked.Read(ref gemmCalls),
            Interlocked.Read(ref gemvCalls),
            shape.M,
            shape.N,
            shape.K);
    }

    /// <summary>Sets every count and the last shape back to zero.</summary>
    public static void Reset()
    {
        Interlocked.Exchange(ref gemmCalls, 0);
        Interlocked.Exchange(ref gemvCalls, 0);
        Volatile.Write(ref last, ShapeNote.Empty);
    }

    internal static void NoteGemm(int m, int n, int k)
    {
        Interlocked.Increment(ref gemmCalls);
        Volatile.Write(ref last, new ShapeNote(m, n, k));
    }

    internal static void NoteGemv(int outputs, int inputs)
    {
        Interlocked.Increment(ref gemvCalls);
        Volatile.Write(ref last, new ShapeNote(outputs, 1, inputs));
    }

    sealed class ShapeNote
    {
        internal static readonly ShapeNote Empty = new(0, 0, 0);

        internal ShapeNote(int m, int n, int k)
        {
            M = m;
            N = n;
            K = k;
        }

        internal int M { get; }

        internal int N { get; }

        internal int K { get; }
    }
}
