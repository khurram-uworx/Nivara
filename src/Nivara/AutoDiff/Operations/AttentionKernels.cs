using System.Buffers;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Nivara.AutoDiff.Operations;

/// <summary>
/// Span-level kernels for fused multi-head scaled dot-product attention.
///
/// Q/K/V are row-major [rows, D]; each head owns contiguous columns
/// [h*headDim, (h+1)*headDim). Head matrices are packed once into a
/// [numHeads, rows, headDim] contiguous layout so every matmul below feeds
/// the SIMD <c>TensorsHelper.MultiplyCore&lt;T&gt;</c> path with zero
/// per-head transposes (QK^T uses the transposed-B layout directly).
/// </summary>
internal static class AttentionKernels<T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Gathers one head's contiguous columns from a [rows, D] matrix into a
    /// contiguous [rows, headDim] span.
    /// </summary>
    public static void GatherHead(ReadOnlySpan<T> src, Span<T> dst, int rows, int D, int head, int headDim)
    {
        int hs = head * headDim;
        for (int r = 0; r < rows; r++)
            src.Slice(r * D + hs, headDim).CopyTo(dst.Slice(r * headDim, headDim));
    }

    /// <summary>
    /// Scatters a contiguous [rows, headDim] span back into one head's columns
    /// of a [rows, D] matrix.
    /// </summary>
    public static void ScatterHead(ReadOnlySpan<T> src, Span<T> dst, int rows, int D, int head, int headDim)
    {
        int hs = head * headDim;
        for (int r = 0; r < rows; r++)
            src.Slice(r * headDim, headDim).CopyTo(dst.Slice(r * D + hs, headDim));
    }

    /// <summary>
    /// Packs a [rows, D] matrix into [numHeads, rows, headDim] head-major layout.
    /// </summary>
    public static void PackHeads(ReadOnlySpan<T> src, Span<T> dst, int rows, int numHeads, int headDim)
    {
        for (int h = 0; h < numHeads; h++)
            GatherHead(src, dst.Slice(h * rows * headDim, rows * headDim), rows, numHeads * headDim, h, headDim);
    }

    /// <summary>
    /// In-place row-wise softmax (max subtraction, exp, normalize). Delegates to
    /// <see cref="GradKernels.SoftmaxRowsInPlace{T}"/> so attention and the
    /// Softmax op share one kernel.
    /// </summary>
    public static void SoftmaxRows(Span<T> x, int rows, int cols)
        => GradKernels.SoftmaxRowsInPlace(x, rows, cols);

    /// <summary>
    /// In-place softmax backward: dS[i,j] = P[i,j] * (dP[i,j] - dot(P_i, dP_i)).
    /// Delegates to <see cref="GradKernels.SoftmaxGradient{T}(System.ReadOnlySpan{T}, System.ReadOnlySpan{T}, System.Span{T}, int, System.ReadOnlySpan{bool})"/> with the
    /// gradient span aliasing the output span (the per-row dot is computed
    /// before any write), so attention and the Softmax op share one kernel.
    /// </summary>
    /// <param name="weights">Row-major softmax weights <c>P</c>.</param>
    /// <param name="dS">Destination span receiving the score gradient <c>dS</c>.</param>
    /// <param name="rows">Number of rows.</param>
    /// <param name="cols">Number of columns per row.</param>
    /// <param name="scoreIndependentRows">
    /// Per-row flag where <c>true</c> means the row's pre-softmax score no longer depends on any
    /// input — the mask fill annihilated it — so its gradient is exactly zero. Recorded by
    /// <see cref="ApplyMask(System.Span{T}, System.ReadOnlySpan{T}, System.Span{bool}, int, int)"/> and required
    /// to have length <paramref name="rows"/>. Pass <c>default</c> to ignore.
    /// </param>
    /// <remarks>
    /// A flagged row is cleared, not scaled: on a fully-masked row under a saturating fill the
    /// softmax is the uniform <c>1/cols</c> and the row's output is <c>mean(V)</c>, a function with
    /// zero derivative, so the VJP term is not merely small — it is structurally absent. A row
    /// flagged under <c>-inf</c> already has <c>P = 0</c> and clears to the same value, which is
    /// what keeps that path bit-for-bit unchanged.
    /// </remarks>
    public static void SoftmaxBackwardRows(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols,
                                           ReadOnlySpan<bool> scoreIndependentRows = default)
    {
        bool tracking = !scoreIndependentRows.IsEmpty;
        bool cellMode = tracking && scoreIndependentRows.Length == (long)rows * cols;
        bool rowMode = tracking && !cellMode;

        if (rowMode && scoreIndependentRows.Length != rows)
            throw new ArgumentException(
                $"Row flags length {scoreIndependentRows.Length} does not match rows {rows}.", nameof(scoreIndependentRows));
        if (cellMode && scoreIndependentRows.Length != (long)rows * cols)
            throw new ArgumentException(
                $"Cell flags length {scoreIndependentRows.Length} does not match rows*cols ({(long)rows * cols}).", nameof(scoreIndependentRows));

        if (cellMode)
        {
            // Compute full gradient, then zero dead cells.
            GradKernels.SoftmaxGradient(weights, dS, dS, cols, ReadOnlySpan<bool>.Empty);
            for (int i = 0; i < scoreIndependentRows.Length && i < dS.Length; i++)
                if (scoreIndependentRows[i]) dS[i] = default;
            return;
        }

        GradKernels.SoftmaxGradient(weights, dS, dS, cols, scoreIndependentRows);
    }

    // Bitmask (per-row, kvLen <= 64) overloads: each row's word has bit (1<<c) set
    // for every annihilated cell in that row.

    public static void SoftmaxBackwardRows(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols,
                                           ReadOnlySpan<int> deadCellMask)
        => SoftmaxBackwardRowsBitmask(weights, dS, rows, cols, deadCellMask);

    public static void SoftmaxBackwardRows(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols,
                                           ReadOnlySpan<uint> deadCellMask)
        => SoftmaxBackwardRowsBitmask(weights, dS, rows, cols, deadCellMask);

    public static void SoftmaxBackwardRows(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols,
                                           ReadOnlySpan<long> deadCellMask)
        => SoftmaxBackwardRowsBitmask(weights, dS, rows, cols, deadCellMask);

    public static void SoftmaxBackwardRows(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols,
                                           ReadOnlySpan<ulong> deadCellMask)
        => SoftmaxBackwardRowsBitmask(weights, dS, rows, cols, deadCellMask);

    static void SoftmaxBackwardRowsBitmask<TMask>(ReadOnlySpan<T> weights, Span<T> dS, int rows, int cols, ReadOnlySpan<TMask> deadCellMask)
        where TMask : struct
    {
        if (deadCellMask.IsEmpty) { GradKernels.SoftmaxGradient(weights, dS, dS, cols); return; }
        if (deadCellMask.Length != rows) throw new ArgumentException($"Dead-cell mask length {deadCellMask.Length} does not match rows {rows}.", nameof(deadCellMask));
        if (cols > 64) throw new ArgumentOutOfRangeException(nameof(cols), "Bitmask form supports kvLen <= 64.");
        GradKernels.SoftmaxGradient(weights, dS, dS, cols);
        for (int r = 0; r < rows; r++)
        {
            ulong bits = Convert.ToUInt64(deadCellMask[r]);
            for (int c = 0; c < cols; c++)
                if (((bits >> c) & 1UL) != 0) dS[r * cols + c] = default;
        }
    }

    /// <summary>
    /// In-place additive attention mask over a flat [qLen, kvLen] score buffer.
    /// A cell whose mask entry is exactly <c>-inf</c> is suppressed.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The suppressed cell is <em>assigned</em> <c>-inf</c>, not summed into. Summing cannot
    /// suppress a non-finite score: <c>NaN + (-inf) = NaN</c> and <c>(+inf) + (-inf) = NaN</c>, so
    /// a score that already diverged (a NaN from q/k/v, or a <c>+inf</c> from an overflow in a
    /// badly-scaled layer) escapes the mask and poisons every query row in the frame on the next
    /// layer. Assigning discards the bad value instead of combining with it, so suppression is
    /// unconditional.
    /// </para>
    /// <para>
    /// Only the <c>-inf</c> cell counts as suppression. Every other entry stays additive, which is
    /// what keeps the two fill conventions in the tree behaving as they do:
    /// <list type="bullet">
    /// <item>A <c>NaN</c> or <c>+inf</c> mask cell still propagates to <c>NaN</c>. <c>NaN == -inf</c>
    /// is false (IEEE 754 unordered comparison), so such a cell takes the additive branch and the
    /// row poisons exactly as PyTorch's <c>score + mask</c> does — see
    /// <c>BandedAttention_NonFiniteMaskCells_PropagateAsNaNRows_MatchingPyTorch</c>, which is a
    /// parity fixture and must keep passing.</item>
    /// <item>A finite fill keeps its magnitude and still saturates. HuggingFace's
    /// <c>masking_utils</c> fills with <c>torch.finfo(dtype).min</c> rather than <c>-inf</c>, and
    /// that magnitude is load-bearing: at float32 the ULP at 3.4e38 is ~2e31, so
    /// <c>score + finfo.min</c> collapses a fully-masked row to one constant and the row softmax
    /// reduces to a uniform average of V. Discarding the magnitude would turn that into a raw
    /// softmax over undamped scores — see
    /// <c>BandedAttention_FinfoMinFill_Forward_MatchesPyTorch</c>.</item>
    /// </list>
    /// An unsuppressed cell therefore keeps today's behaviour bit for bit, including
    /// <c>NaN + 0 = NaN</c>: a diverged score at a position the mask does not suppress must still
    /// announce itself rather than be quietly swallowed.
    /// </para>
    /// <para>
    /// A compare-and-select loop rather than a <c>TensorPrimitives</c> call, because BCL has no
    /// select/blend primitive and this mask cannot be expressed as arithmetic.
    /// </para>
    /// <para>
    /// Measured, not assumed (<c>--mask</c> in <c>tests/Nivara.PerformanceTests</c>, #480). On
    /// <c>float</c> at prefill widths this loop is 1.8-3.3x slower than the
    /// <c>TensorPrimitives.Add</c> it replaced, losing 0-1 of 30 interleaved rounds in every
    /// wide-prefill cell across repeated runs, and costing an absolute 96-133 ms per 28-layer
    /// forward (heads times (maskMs - addMs) times 28 on the correctly-sized scores buffer). That
    /// absolute delta stands. Any share of an attention total is retracted: the total it was
    /// divided by included a bloated matmul span (#492), and no same-run denominator for this
    /// mask delta exists yet, so quote the milliseconds, not a percentage).
    /// It is not slower everywhere: at S=512 with an all-zero mask and no
    /// flag tracking it wins, and on <c>Half</c>/<c>BFloat16</c> it is usually <em>faster</em> than
    /// the BCL add, because the BCL has no vectorized <c>Add</c> for those types and this loop
    /// avoids its conversion overhead. So the loop is the only mask path for
    /// <c>Half</c>/<c>BFloat16</c> and is currently winning there; the measurement is recorded as
    /// the baseline a <c>float</c>/<c>double</c> fast path would have to beat without regressing
    /// the narrow types.
    /// </para>
    /// <para>
    /// Decision (<c>#491</c>, 2026-10-19): no fast path is taken. The loop stays the single
    /// <c>ApplyMask</c> path for every <c>T</c>, including <c>float</c>/<c>double</c>. The float
    /// wide-prefill regression is real but its end-to-end share is not established (the
    /// <c>QK^T</c> premise that would have made it the lever was retracted by <c>#492</c>), and
    /// <c>Half</c>/<c>BFloat16</c> cannot use <c>Vector256.ConditionalSelect</c> and already win
    /// with this loop, so a type-dispatched path would have to beat the baseline here without
    /// regressing them. Revisit if a corrected forward establishes a material share, if a
    /// portable <c>Vector&lt;T&gt;</c> select beats this loop on float, or if a GB/s probe shows
    /// the JIT is not already auto-vectorizing it.
    /// </para>
    /// <para>
    /// The lengths must match exactly. <c>TensorPrimitives.Add</c>, which this replaces, enforced
    /// that; the loop on its own would only fault on a short mask and silently truncate a long
    /// one, so a mis-shaped mask would become a wrong answer instead of an exception.
    /// </para>
    /// </remarks>
    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask)
    {
        ApplyMask(scores, mask, Span<bool>.Empty, 0, 0);
    }

    /// <summary>
    /// In-place additive attention mask over a flat [qLen, kvLen] score buffer, recording
    /// which query rows became score-independent due to saturation by the mask fill.
    /// </summary>
    /// <param name="scores">Flat score buffer [rows * cols].</param>
    /// <param name="mask">Additive mask buffer [rows * cols].</param>
    /// <param name="scoreIndependentRows">
    /// Per-row flag where <c>true</c> means every cell in the row was annihilated
    /// by the mask (the row's pre-softmax score no longer depends on any input after
    /// masking). Pass <see cref="Span{Boolean}.Empty"/> to ignore.
    /// </param>
    /// <param name="rows">Query rows. If <paramref name="scoreIndependentRows"/> is not empty,
    /// this must equal its length.</param>
    /// <param name="cols">Keys per row.</param>
    /// <remarks>
    /// A cell is <em>dead</em> (score annihilated) if <c>mask[i] != T.Zero</c> and
    /// <c>(scores[i] + mask[i]) == mask[i]</c>. This is the definitive test: adding the fill
    /// does not change the stored value, so the final pre-softmax value carries no
    /// dependence on the original score. The <c>-inf</c> branch is subsumed by this test
    /// (adding <c>-inf</c> to a finite-or-infinite score produces <c>-inf</c> only in the
    /// suppressed case; the equality test detects annihilation consistently). A row is
    /// flagged when every cell in it is dead.
    /// </remarks>
    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask,
                                 Span<bool> scoreIndependentRows, int rows, int cols)
    {
        if (mask.Length != scores.Length)
            throw new ArgumentException(
                $"Mask length {mask.Length} does not match score length {scores.Length}.", nameof(mask));

        bool tracking = !scoreIndependentRows.IsEmpty;
        bool cellMode = tracking && scoreIndependentRows.Length == (long)rows * cols;
        bool rowMode = tracking && !cellMode;

        if (tracking)
        {
            if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows));
            if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols));
            if (rowMode && scoreIndependentRows.Length != rows)
                throw new ArgumentException(
                    $"Row flags length {scoreIndependentRows.Length} does not match rows {rows}.", nameof(scoreIndependentRows));
            if (cellMode && scoreIndependentRows.Length != (long)rows * cols)
                throw new ArgumentException(
                    $"Cell flags length {scoreIndependentRows.Length} does not match rows*cols ({(long)rows * cols}).", nameof(scoreIndependentRows));
            if ((long)rows * cols != scores.Length)
                throw new ArgumentException(
                    $"rows*cols ({rows * cols}) must equal score length ({scores.Length}).");
        }

        if (!tracking)
        {
            for (int i = 0; i < scores.Length; i++)
                scores[i] = MaskedCell(scores[i], mask[i], out _);

            return;
        }

        scoreIndependentRows.Clear();
        int idx = 0;
        for (int r = 0; r < rows; r++)
        {
            bool rowIndependent = true;
            for (int c = 0; c < cols; c++, idx++)
            {
                scores[idx] = MaskedCell(scores[idx], mask[idx], out bool dead);
                if (cellMode) scoreIndependentRows[idx] = dead;
                if (!dead)
                    rowIndependent = false;
            }
            if (rowMode) scoreIndependentRows[r] = rowIndependent;
        }
    }

    // Bitmask (per-row, kvLen <= 64) overloads.

    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask,
                                 Span<int> deadCellMask, int rows, int cols)
        => ApplyMaskBitmask(scores, mask, deadCellMask, rows, cols);

    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask,
                                 Span<uint> deadCellMask, int rows, int cols)
        => ApplyMaskBitmask(scores, mask, deadCellMask, rows, cols);

    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask,
                                 Span<long> deadCellMask, int rows, int cols)
        => ApplyMaskBitmask(scores, mask, deadCellMask, rows, cols);

    public static void ApplyMask(Span<T> scores, ReadOnlySpan<T> mask,
                                 Span<ulong> deadCellMask, int rows, int cols)
        => ApplyMaskBitmask(scores, mask, deadCellMask, rows, cols);

    static void ApplyMaskBitmask<TMask>(Span<T> scores, ReadOnlySpan<T> mask, Span<TMask> deadCellMask, int rows, int cols)
        where TMask : struct
    {
        if (mask.Length != scores.Length)
            throw new ArgumentException($"Mask length {mask.Length} does not match score length {scores.Length}.", nameof(mask));
        if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols));
        if (cols > 64) throw new ArgumentOutOfRangeException(nameof(cols), "Bitmask form supports kvLen <= 64.");
        if (!deadCellMask.IsEmpty)
        {
            if (deadCellMask.Length != rows)
                throw new ArgumentException($"Dead-cell mask length {deadCellMask.Length} does not match rows {rows}.", nameof(deadCellMask));
            if ((long)rows * cols != scores.Length)
                throw new ArgumentException($"rows*cols ({rows * cols}) must equal score length ({scores.Length}).");
        }

        if (deadCellMask.IsEmpty)
        {
            for (int i = 0; i < scores.Length; i++)
                scores[i] = MaskedCell(scores[i], mask[i], out _);
            return;
        }

        deadCellMask.Clear();
        int idx = 0;
        for (int r = 0; r < rows; r++)
        {
            ulong bits = 0;
            for (int c = 0; c < cols; c++, idx++)
            {
                scores[idx] = MaskedCell(scores[idx], mask[idx], out bool dead);
                if (dead) bits |= (1UL << c);
            }
            deadCellMask[r] = (TMask)Convert.ChangeType(bits, typeof(TMask));
        }
    }

    /// <summary>
    /// Applies the sliding-window band and the padding boundary as computed bounds rather than a
    /// materialised [rows, cols] mask: out-of-range cells become -inf and are marked dead. With
    /// <paramref name="band"/> &lt; 0 and <paramref name="validLength"/> == <paramref name="cols"/>
    /// this is a no-op. <paramref name="deadCells"/> may be empty (no tracking).
    /// </summary>
    /// <param name="scores">Row-major score matrix to mask in place.</param>
    /// <param name="deadCells">
    /// Optional per-cell flags set to <c>true</c> when a mask annihilated the score, i.e. the stored
    /// value no longer depends on it. May be empty to disable tracking.
    /// </param>
    /// <param name="rows">Number of rows.</param>
    /// <param name="cols">Number of columns.</param>
    /// <param name="band">Sliding-window band width, or a negative value to disable the band.</param>
    /// <param name="validLength">Number of valid columns; values outside the range are masked.</param>
    public static void ApplyBounds(Span<T> scores, Span<bool> deadCells, int rows, int cols, int band, int validLength)
    {
        int vl = validLength < 0 ? cols : validLength;
        if (band < 0 && vl >= cols) return;
        if (vl <= 0 || vl > cols)
            throw new ArgumentOutOfRangeException(nameof(validLength), validLength, $"validLength must be within [1, {cols}].");
        bool tracking = deadCells.Length == (long)rows * cols;

        for (int i = 0; i < rows; i++)
        {
            int first = band < 0 ? 0 : Math.Max(0, i - band);
            int last = band < 0 ? vl - 1 : Math.Min(vl - 1, i + band);
            int rowBase = i * cols;

            if (first > last)
            {
                for (int j = 0; j < cols; j++)
                {
                    scores[rowBase + j] = T.NegativeInfinity;
                    if (tracking) deadCells[rowBase + j] = true;
                }
                continue;
            }

            for (int j = 0; j < first; j++)
            {
                scores[rowBase + j] = T.NegativeInfinity;
                if (tracking) deadCells[rowBase + j] = true;
            }
            for (int j = last + 1; j < cols; j++)
            {
                scores[rowBase + j] = T.NegativeInfinity;
                if (tracking) deadCells[rowBase + j] = true;
            }
        }
    }

    /// <summary>
    /// The one authoritative implementation of the mask rule, shared by the tracking and
    /// non-tracking loops so the two cannot drift apart: a <c>-inf</c> cell is assigned
    /// <c>-inf</c> rather than summed, every other cell is added.
    /// </summary>
    /// <param name="score">The unmasked score value.</param>
    /// <param name="mask">The additive mask value.</param>
    /// <param name="dead">
    /// <c>true</c> when the mask annihilated the score, i.e. the stored value no longer depends
    /// on it. Only meaningful when a score-independent row is being tracked; the rule is
    /// <c>mask != 0 &amp;&amp; (score + mask) == mask</c>, which subsumes <c>-inf</c> without a
    /// special case and rejects <c>NaN</c> (whose <c>==</c> is always false) so a poisoned row is
    /// never silently reported as score-independent.
    /// </param>
    /// <returns>The masked score.</returns>
    static T MaskedCell(T score, T mask, out bool dead)
    {
        if (mask == T.NegativeInfinity)
        {
            dead = true;
            return T.NegativeInfinity;
        }

        T masked = score + mask;
        dead = mask != T.Zero && masked == mask;
        return masked;
    }

    /// <summary>
    /// Single-query GQA decode attention over a cached KV prefix, with no materialization.
    ///
    /// Query is one row <c>[numHeads * headDim]</c>; the key/value caches are row-major
    /// <c>[kvLen, numKvHeads * headDim]</c> (RoPE'd keys, head-interleaved per row). Each query
    /// head <c>qh</c> attends against its shared KV head <c>kv = qh / repeat</c>
    /// (<c>repeat = numHeads / numKvHeads</c>) — a <em>virtual</em> GQA mapping that reads the
    /// cache strided, so no GqaRepeatKV expansion, no head repack, and no BlockCopy of the
    /// cached prefix occur. Scores are computed per query head (each query head has its own Q),
    /// folded with the scale, softmaxed over the single row, then used to weight the strided V
    /// rows straight into the output span.
    ///
    /// This is the inference-only attention path for <c>LlamaCausalAttention.ForwardCached</c>;
    /// it builds no graph nodes and allocates only a rented score buffer (ArrayPool-reused).
    /// </summary>
    /// <param name="q">Single query row, <c>[numHeads * headDim]</c></param>
    /// <param name="kCache">RoPE'd key cache, <c>[kvLen * numKvHeads * headDim]</c></param>
    /// <param name="vCache">Value cache, <c>[kvLen * numKvHeads * headDim]</c></param>
    /// <param name="output">Attention output, <c>[numHeads * headDim]</c></param>
    /// <param name="kvLen">Number of cached positions (inclusive of the new token)</param>
    /// <param name="numHeads">Query head count (must be divisible by <paramref name="numKvHeads"/>)</param>
    /// <param name="numKvHeads">Key/value head count</param>
    /// <param name="headDim">Per-head dimension</param>
    /// <param name="scale">Attention scale (usually <c>1/sqrt(headDim)</c>)</param>
    public static void DecodeAttention(
        ReadOnlySpan<T> q,
        ReadOnlySpan<T> kCache,
        ReadOnlySpan<T> vCache,
        Span<T> output,
        int kvLen,
        int numHeads,
        int numKvHeads,
        int headDim,
        T scale)
    {
        if (kvLen <= 0) throw new ArgumentOutOfRangeException(nameof(kvLen));
        if (numHeads <= 0 || numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be a positive multiple of numKvHeads ({numKvHeads}).");
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        int repeat = numHeads / numKvHeads;
        int kvWidth = numKvHeads * headDim;
        if (q.Length < numHeads * headDim) throw new ArgumentOutOfRangeException(nameof(q));
        if (kCache.Length < kvLen * kvWidth || vCache.Length < kvLen * kvWidth)
            throw new ArgumentOutOfRangeException(nameof(kCache));
        if (output.Length < numHeads * headDim) throw new ArgumentOutOfRangeException(nameof(output));

        bool floatVectors = typeof(T) == typeof(float)
            && (Vector512.IsHardwareAccelerated || Vector.IsHardwareAccelerated);
        output.Clear();

        if (floatVectors)
        {
            var qF = MemoryMarshal.Cast<T, float>(q);
            var kF = MemoryMarshal.Cast<T, float>(kCache);
            var vF = MemoryMarshal.Cast<T, float>(vCache);
            var outF = MemoryMarshal.Cast<T, float>(output);
            float scaleF = float.CreateChecked(scale);

            for (int qh = 0; qh < numHeads; qh++)
            {
                int kvHead = qh / repeat;
                int kvBase = kvHead * headDim;
                var qHeadF = qF.Slice(qh * headDim, headDim);
                var outHeadF = outF.Slice(qh * headDim, headDim);
                outHeadF.Clear();

                float m = float.NegativeInfinity;
                float sum = 0f;

                for (int j = 0; j < kvLen; j++)
                {
                    float s = scaleF * TensorPrimitives.Dot(qHeadF, kF.Slice(j * kvWidth + kvBase, headDim));

                    if (s > m)
                    {
                        if (m != float.NegativeInfinity)
                        {
                            float corr = MathF.Exp(m - s);
                            sum *= corr;
                            int d = 0;
                            if (Vector512.IsHardwareAccelerated)
                            {
                                for (; d + Vector512<float>.Count <= headDim; d += Vector512<float>.Count)
                                {
                                    var acc = Vector512.LoadUnsafe(ref MemoryMarshal.GetReference(outHeadF), (nuint)d);
                                    acc *= corr;
                                    Vector512.StoreUnsafe(acc, ref MemoryMarshal.GetReference(outHeadF), (nuint)d);
                                }
                            }
                            else
                            {
                                for (; d + Vector<float>.Count <= headDim; d += Vector<float>.Count)
                                {
                                    var acc = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(outHeadF), (nuint)d);
                                    acc *= corr;
                                    Vector.StoreUnsafe(acc, ref MemoryMarshal.GetReference(outHeadF), (nuint)d);
                                }
                            }
                            for (; d < headDim; d++)
                                outHeadF[d] *= corr;
                        }
                        m = s;
                    }

                    float w = MathF.Exp(s - m);
                    sum += w;

                    int vOffset = j * kvWidth + kvBase;
                    int d2 = 0;
                    if (Vector512.IsHardwareAccelerated)
                    {
                        for (; d2 + Vector512<float>.Count <= headDim; d2 += Vector512<float>.Count)
                        {
                            var acc = Vector512.LoadUnsafe(ref MemoryMarshal.GetReference(outHeadF), (nuint)d2);
                            var vw = Vector512.Create(w);
                            var vv = Vector512.LoadUnsafe(ref MemoryMarshal.GetReference(vF), (nuint)(vOffset + d2));
                            acc = Vector512.FusedMultiplyAdd(vw, vv, acc);
                            Vector512.StoreUnsafe(acc, ref MemoryMarshal.GetReference(outHeadF), (nuint)d2);
                        }
                    }
                    else
                    {
                        for (; d2 + Vector<float>.Count <= headDim; d2 += Vector<float>.Count)
                        {
                            var acc = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(outHeadF), (nuint)d2);
                            var vw = new Vector<float>(w);
                            var vv = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(vF), (nuint)(vOffset + d2));
                            acc = Vector.FusedMultiplyAdd(vw, vv, acc);
                            Vector.StoreUnsafe(acc, ref MemoryMarshal.GetReference(outHeadF), (nuint)d2);
                        }
                    }
                    for (; d2 < headDim; d2++)
                        outHeadF[d2] += w * vF[vOffset + d2];
                }

                if (m == float.NegativeInfinity)
                {
                    outHeadF.Clear();
                }
                else
                {
                    for (int d = 0; d < headDim; d++)
                        outHeadF[d] /= sum;
                }
            }
        }
        else
        {
            for (int qh = 0; qh < numHeads; qh++)
            {
                int kvHead = qh / repeat;
                var qHead = q.Slice(qh * headDim, headDim);
                var outHead = output.Slice(qh * headDim, headDim);
                outHead.Clear();

                T m = T.NegativeInfinity;
                T sum = T.Zero;

                for (int j = 0; j < kvLen; j++)
                {
                    var kRow = kCache.Slice(j * kvWidth + kvHead * headDim, headDim);
                    T s = scale * TensorPrimitives.Dot(qHead, kRow);

                    if (s > m)
                    {
                        if (m != T.NegativeInfinity)
                        {
                            T corr = T.Exp(m - s);
                            sum *= corr;
                            for (int d = 0; d < headDim; d++)
                                outHead[d] *= corr;
                        }
                        m = s;
                    }

                    T w = T.Exp(s - m);
                    sum += w;

                    var vRow = vCache.Slice(j * kvWidth + kvHead * headDim, headDim);
                    for (int d = 0; d < headDim; d++)
                        outHead[d] += w * vRow[d];
                }

                if (m == T.NegativeInfinity)
                {
                    outHead.Clear();
                }
                else
                {
                    for (int d = 0; d < headDim; d++)
                        outHead[d] /= sum;
                }
            }
        }
    }

    /// <summary>
    /// Batched (multi-row) GQA prefill attention over a chunk of <c>qLen</c> rows with a
    /// causal mask, mirroring <see cref="DecodeAttention"/>'s no-materialization contract.
    ///
    /// Query is <c>[qLen, numHeads * headDim]</c> (post-RoPE, contiguous rows). The key/value
    /// caches are row-major <c>[kvLen, numKvHeads * headDim]</c> holding this chunk's rows
    /// (post-RoPE, pre-repeat, per-KV-head layout exactly as captured by
    /// <c>LlamaCausalAttention.ForwardPrefill</c>). Per query head <c>qh</c> the shared KV head
    /// <c>kv = qh / repeat</c> (<c>repeat = numHeads / numKvHeads</c>) is attended with a
    /// <em>virtual</em> GQA mapping — the cache is read strided, so no GqaRepeatKV expansion
    /// occurs and only <c>numKvHeads</c> packs of K/V are gathered (not <c>numHeads</c>).
    ///
    /// Per head the work mirrors <see cref="ReverseGradOperations.MultiHeadAttention{T}(ReverseGradTensor{T}, ReverseGradTensor{T}, ReverseGradTensor{T}, int, T, int, int)"/>
    /// exactly: packed heads → <c>GradKernels.MatMulTransposedB</c> QK^T → scale → masked
    /// positions set to −∞ (the causal additive-mask values, folded in place) → full-row
    /// softmax → <c>GradKernels.MatMul</c> with V → scatter. The rows, scores, mask, and
    /// per-head output buffers are ArrayPool-rented and reused across heads and layers, so the
    /// only heap allocation is the output tensor itself. The absolute position offset is
    /// irrelevant because only this chunk's rows are visible to each other, exactly as the
    /// current <c>[qLen, qLen]</c> mask semantics.
    ///
    /// This is the inference-only prefill attention path for
    /// <c>LlamaCausalAttention.ForwardCore</c>; it builds no graph nodes.
    /// </summary>
    /// <param name="q">Query rows, <c>[qLen * numHeads * headDim]</c></param>
    /// <param name="kCache">RoPE'd key cache (this chunk's rows), <c>[qLen * numKvHeads * headDim]</c></param>
    /// <param name="vCache">Value cache (this chunk's rows), <c>[qLen * numKvHeads * headDim]</c></param>
    /// <param name="output">Attention output, <c>[qLen * numHeads * headDim]</c></param>
    /// <param name="qLen">Number of query rows in this chunk (must be ≥ 1)</param>
    /// <param name="numHeads">Query head count (must be divisible by <paramref name="numKvHeads"/>)</param>
    /// <param name="numKvHeads">Key/value head count</param>
    /// <param name="headDim">Per-head dimension</param>
    /// <param name="scale">Attention scale (usually <c>1/sqrt(headDim)</c>)</param>
    public static void BatchedAttention(
        ReadOnlySpan<T> q,
        ReadOnlySpan<T> kCache,
        ReadOnlySpan<T> vCache,
        Span<T> output,
        int qLen,
        int numHeads,
        int numKvHeads,
        int headDim,
        T scale)
    {
        if (qLen <= 0) throw new ArgumentOutOfRangeException(nameof(qLen));
        if (numHeads <= 0 || numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be a positive multiple of numKvHeads ({numKvHeads}).");
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        int repeat = numHeads / numKvHeads;
        int kvWidth = numKvHeads * headDim;
        int D = numHeads * headDim;
        if (q.Length < qLen * D) throw new ArgumentOutOfRangeException(nameof(q));
        if (kCache.Length < qLen * kvWidth || vCache.Length < qLen * kvWidth)
            throw new ArgumentOutOfRangeException(nameof(kCache));
        if (output.Length < qLen * D) throw new ArgumentOutOfRangeException(nameof(output));

        int qHeadsLen = numHeads * qLen * headDim;
        int kvHeadsLen = numKvHeads * qLen * headDim;
        int scoreLen = qLen * qLen;

        var qHeads = ArrayPool<T>.Shared.Rent(Math.Max(qHeadsLen, 1));
        var kHeads = ArrayPool<T>.Shared.Rent(Math.Max(kvHeadsLen, 1));
        var vHeads = ArrayPool<T>.Shared.Rent(Math.Max(kvHeadsLen, 1));
        var scores = ArrayPool<T>.Shared.Rent(Math.Max(scoreLen, 1));
        var outHead = ArrayPool<T>.Shared.Rent(Math.Max(qLen * headDim, 1));
        try
        {
            var qHeadsSpan = qHeads.AsSpan(0, qHeadsLen);
            var kHeadsSpan = kHeads.AsSpan(0, kvHeadsLen);
            var vHeadsSpan = vHeads.AsSpan(0, kvHeadsLen);
            var scoresSpan = scores.AsSpan(0, scoreLen);

            PackHeads(q, qHeadsSpan, qLen, numHeads, headDim);
            for (int h = 0; h < numKvHeads; h++)
            {
                GatherHead(kCache, kHeads.AsSpan(h * qLen * headDim, qLen * headDim), qLen, kvWidth, h, headDim);
                GatherHead(vCache, vHeads.AsSpan(h * qLen * headDim, qLen * headDim), qLen, kvWidth, h, headDim);
            }

            output.Clear();
            for (int qh = 0; qh < numHeads; qh++)
            {
                int kvHead = qh / repeat;
                var qhBuf = qHeadsSpan.Slice(qh * qLen * headDim, qLen * headDim);
                var khBuf = kHeadsSpan.Slice(kvHead * qLen * headDim, qLen * headDim);
                var vhBuf = vHeadsSpan.Slice(kvHead * qLen * headDim, qLen * headDim);

                // QK^T via the same bulk kernel MultiHeadAttention uses, then scale and fold the
                // causal mask (−∞ beyond the diagonal) directly into the score buffer so the
                // full-row softmax sees identical values to the additive-mask path.
                GradKernels.MatMulTransposedB(qhBuf, khBuf, scores, qLen, headDim, qLen);
                TensorPrimitives.Multiply(scoresSpan, scale, scoresSpan);
                for (int i = 0; i < qLen; i++)
                {
                    int rowStart = i * qLen;
                    for (int j = i + 1; j < qLen; j++)
                        scores[rowStart + j] = T.NegativeInfinity;
                }
                SoftmaxRows(scoresSpan, qLen, qLen);

                GradKernels.MatMul(scores, vhBuf, outHead, qLen, qLen, headDim);
                ScatterHead(outHead.AsSpan(0, qLen * headDim), output, qLen, D, qh, headDim);
            }
        }
        finally
        {
            ArrayPool<T>.Shared.Return(qHeads);
            ArrayPool<T>.Shared.Return(kHeads);
            ArrayPool<T>.Shared.Return(vHeads);
            ArrayPool<T>.Shared.Return(scores);
            ArrayPool<T>.Shared.Return(outHead);
        }
    }
}
