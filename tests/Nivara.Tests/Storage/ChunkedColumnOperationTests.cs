using Nivara.Storage;
using NUnit.Framework;

namespace Nivara.Tests.Storage;

/// <summary>
/// Exercises the public <see cref="NivaraColumn{T}"/> surface over a chunked backing, which is
/// the evidence that the retired "Unsupported storage type" guards were blocking only interface
/// members. Arithmetic and comparison on a chunked operand do not materialise it.
/// Indexers and tensor views still materialise.
/// </summary>
[TestFixture]
public class ChunkedColumnOperationTests
{
    static NivaraColumn<int> ChunkedColumn(params int[][] chunkValues)
    {
        var chunks = chunkValues
            .Select(values => new ColumnStorage<int>(values))
            .ToArray();
        return new NivaraColumn<int>(new ChunkedColumn<int>(chunks));
    }

    static NivaraColumn<int> MaskedChunkedColumn(int[] first, int[] second, bool[] secondMask)
    {
        var chunks = new[]
        {
            new ColumnStorage<int>(first),
            new ColumnStorage<int>(new ReadOnlyMemory<int>(second), new ReadOnlyMemory<bool>(secondMask)),
        };
        return new NivaraColumn<int>(new ChunkedColumn<int>(chunks));
    }

    [Test]
    public void ScalarAddition_OverChunkedColumn_ReturnsValues()
    {
        var column = ChunkedColumn([1, 2], [3, 4]);

        var result = column + 10;

        Assert.That(result.ToArray(), Is.EqualTo(new[] { 11, 12, 13, 14 }));
    }

    [Test]
    public void ColumnAddition_WithChunkedOperand_ReturnsValues()
    {
        var left = ChunkedColumn([1, 2], [3, 4]);
        var right = NivaraColumn.Create(new[] { 10, 20, 30, 40 });

        var result = left + right;

        Assert.That(result.ToArray(), Is.EqualTo(new[] { 11, 22, 33, 44 }));
    }

    [Test]
    public void ScalarAddition_OverChunkedColumn_PropagatesNullMask()
    {
        var column = MaskedChunkedColumn([1, 2], [3, 4], [true, false]);

        var result = column + 1;

        Assert.That(result.HasNulls, Is.True);
        Assert.That(result.IsNull(2), Is.True);
        Assert.That(result.IsNull(3), Is.False);
        Assert.That(result[3], Is.EqualTo(5));
    }

    [Test]
    public void ScalarEquality_OverChunkedColumn_ReturnsValues()
    {
        var column = ChunkedColumn([1, 2], [3, 4]);

        var result = column.EqualTo(3);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { false, false, true, false }));
    }

    [Test]
    public void ColumnEquality_WithChunkedOperand_ReturnsValues()
    {
        var left = ChunkedColumn([1, 2], [3, 4]);
        var right = NivaraColumn.Create(new[] { 1, 0, 3, 0 });

        var result = left.EqualTo(right);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { true, false, true, false }));
    }

    [Test]
    public void ScalarGreaterThan_OverChunkedColumn_ReturnsValues()
    {
        var column = ChunkedColumn([1, 2], [3, 4]);

        var result = column.GreaterThan(2);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { false, false, true, true }));
    }

    [Test]
    public void ColumnGreaterThan_WithChunkedOperand_ReturnsValues()
    {
        var left = ChunkedColumn([1, 2], [3, 4]);
        var right = NivaraColumn.Create(new[] { 2, 2, 2, 2 });

        var result = left.GreaterThan(right);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { false, false, true, true }));
    }

    [Test]
    public void ScalarLessThan_OverChunkedColumn_ReturnsValues()
    {
        var column = ChunkedColumn([1, 2], [3, 4]);

        var result = column.LessThan(3);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { true, true, false, false }));
    }

    [Test]
    public void ColumnLessThan_WithChunkedOperand_ReturnsValues()
    {
        var left = ChunkedColumn([1, 2], [3, 4]);
        var right = NivaraColumn.Create(new[] { 2, 2, 2, 2 });

        var result = left.LessThan(right);

        Assert.That(result.ToArray(), Is.EqualTo(new[] { true, false, false, false }));
    }

    [Test]
    public void Slice_OverChunkedColumn_PreservesValues()
    {
        var column = ChunkedColumn([1, 2, 3], [4, 5, 6]);

        var slice = column.Slice(2, 3);

        Assert.That(slice.ToArray(), Is.EqualTo(new[] { 3, 4, 5 }));
    }

    [Test]
    public void AsTensorView_OverChunkedColumn_ThrowsNotSupported()
    {
        var column = ChunkedColumn([1, 2], [3, 4]);

        var exception = Assert.Throws<NotSupportedException>(() => column.AsTensorView());

        Assert.That(exception!.Message, Does.Contain(".Data"));
    }

    [Test]
    public void ChunkedColumn_Add_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], null));

        var first = chunked + 1;
        var second = chunked + 1;

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat + 1);
        AssertMatches(second, flat + 1);

        var (nullChunked, nullStorage, nullFlat) = Pair(([1, 2], null), ([3, 4], [true, false]));
        var nullResult = nullChunked + 1;
        var nullAgain = nullChunked + 1;

        Assert.That(nullStorage.IsMaterialized, Is.False);
        AssertMatches(nullResult, nullFlat + 1);
        AssertMatches(nullAgain, nullFlat + 1);
        Assert.That(nullResult.IsNull(2), Is.True);
        Assert.That(nullResult[2], Is.EqualTo(4));

        Assert.That(storage.Data.ToArray(), Is.EqualTo(new[] { 1, 2, 3, 4 }));
        Assert.That(storage.IsMaterialized, Is.True);
    }

    [Test]
    public void ChunkedColumn_ColumnAdd_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([10, 20, 30, 40], null), ([50], null));

        var first = left.Chunked + right.Chunked;
        var second = left.Chunked + right.Chunked;

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat + right.Flat);
        AssertMatches(second, left.Flat + right.Flat);

        var nullRight = Pair(([10, 20, 30, 40], [false, false, true, false]), ([50], [false]));
        var nullResult = left.Chunked + nullRight.Chunked;

        Assert.That(nullRight.Storage.IsMaterialized, Is.False);
        AssertMatches(nullResult, left.Flat + nullRight.Flat);
        Assert.That(nullResult.IsNull(2), Is.True);
        Assert.That(nullResult[2], Is.EqualTo(33));

        AssertMatches(left.Chunked + right.Flat, left.Flat + right.Flat);
        AssertMatches(left.Flat + right.Chunked, left.Flat + right.Flat);
        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
    }

    [Test]
    public void ChunkedColumn_EqualTo_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.EqualTo(3);
        var second = chunked.EqualTo(3);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.EqualTo(3));
        AssertMatches(second, flat.EqualTo(3));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnEqualTo_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([1, 0, 3, 0], [false, false, true, false]), ([9], [false]));

        var first = left.Chunked.EqualTo(right.Chunked);
        var second = left.Chunked.EqualTo(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.EqualTo(right.Flat));
        AssertMatches(second, left.Flat.EqualTo(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);

        AssertMatches(left.Chunked.EqualTo(right.Flat), left.Flat.EqualTo(right.Flat));
        AssertMatches(left.Flat.EqualTo(right.Chunked), left.Flat.EqualTo(right.Flat));
        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
    }

    [Test]
    public void ChunkedColumn_GreaterThan_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.GreaterThan(2);
        var second = chunked.GreaterThan(2);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.GreaterThan(2));
        AssertMatches(second, flat.GreaterThan(2));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnGreaterThan_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([2, 2, 2, 2], [false, false, true, false]), ([2], [false]));

        var first = left.Chunked.GreaterThan(right.Chunked);
        var second = left.Chunked.GreaterThan(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.GreaterThan(right.Flat));
        AssertMatches(second, left.Flat.GreaterThan(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_LessThan_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.LessThan(3);
        var second = chunked.LessThan(3);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.LessThan(3));
        AssertMatches(second, flat.LessThan(3));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnLessThan_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([2, 2, 2, 2], [false, true, false, false]), ([0], [false]));

        var first = left.Chunked.LessThan(right.Chunked);
        var second = left.Chunked.LessThan(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.LessThan(right.Flat));
        AssertMatches(second, left.Flat.LessThan(right.Flat));
        Assert.That(first.IsNull(1), Is.True);
        Assert.That(first[1], Is.False);
    }

    [Test]
    public void ChunkedColumn_Multiply_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.Multiply(2);
        var second = chunked.Multiply(2);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.Multiply(2));
        AssertMatches(second, flat.Multiply(2));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(6));
    }

    [Test]
    public void ChunkedColumn_ColumnMultiply_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([2, 2, 2, 2], [false, false, true, false]), ([2], [false]));

        var first = left.Chunked.Multiply(right.Chunked);
        var second = left.Chunked.Multiply(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.Multiply(right.Flat));
        AssertMatches(second, left.Flat.Multiply(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(6));
        AssertMatches(left.Chunked.Multiply(right.Flat), left.Flat.Multiply(right.Flat));
        AssertMatches(left.Flat.Multiply(right.Chunked), left.Flat.Multiply(right.Flat));
    }

    [Test]
    public void ChunkedColumn_Subtract_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.Subtract(1);
        var second = chunked.Subtract(1);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.Subtract(1));
        AssertMatches(second, flat.Subtract(1));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(2));
    }

    [Test]
    public void ChunkedColumn_ColumnSubtract_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([1, 0, 1, 0], [false, false, true, false]), ([1], [false]));

        var first = left.Chunked.Subtract(right.Chunked);
        var second = left.Chunked.Subtract(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.Subtract(right.Flat));
        AssertMatches(second, left.Flat.Subtract(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(2));
    }

    [Test]
    public void ChunkedColumn_SubtractFrom_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.SubtractFrom(10);
        var second = chunked.SubtractFrom(10);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.SubtractFrom(10));
        AssertMatches(second, flat.SubtractFrom(10));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(7));
    }

    [Test]
    public void ChunkedColumn_Divide_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([2, 4], null), ([6, 8], [true, false]));

        var first = chunked.Divide(2);
        var second = chunked.Divide(2);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.Divide(2));
        AssertMatches(second, flat.Divide(2));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(3));
    }

    [Test]
    public void ChunkedColumn_ColumnDivide_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([2, 4], null), ([6, 8, 10], null));
        var right = Pair(([2, 2, 2, 2], [false, false, true, false]), ([2], [false]));

        var first = left.Chunked.Divide(right.Chunked);
        var second = left.Chunked.Divide(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.Divide(right.Flat));
        AssertMatches(second, left.Flat.Divide(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(3));
    }

    [Test]
    public void ChunkedColumn_DivideBy_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.DivideBy(12);
        var second = chunked.DivideBy(12);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.DivideBy(12));
        AssertMatches(second, flat.DivideBy(12));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.EqualTo(4));
    }

    [Test]
    public void ChunkedColumn_NotEqualTo_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.NotEqualTo(1);
        var second = chunked.NotEqualTo(1);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.NotEqualTo(1));
        AssertMatches(second, flat.NotEqualTo(1));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnNotEqualTo_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([1, 0, 3, 0], [false, false, true, false]), ([9], [false]));

        var first = left.Chunked.NotEqualTo(right.Chunked);
        var second = left.Chunked.NotEqualTo(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.NotEqualTo(right.Flat));
        AssertMatches(second, left.Flat.NotEqualTo(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_GreaterThanOrEqual_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.GreaterThanOrEqual(3);
        var second = chunked.GreaterThanOrEqual(3);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.GreaterThanOrEqual(3));
        AssertMatches(second, flat.GreaterThanOrEqual(3));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnGreaterThanOrEqual_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([2, 2, 2, 2], [false, false, true, false]), ([2], [false]));

        var first = left.Chunked.GreaterThanOrEqual(right.Chunked);
        var second = left.Chunked.GreaterThanOrEqual(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.GreaterThanOrEqual(right.Flat));
        AssertMatches(second, left.Flat.GreaterThanOrEqual(right.Flat));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_LessThanOrEqual_DoesNotMaterialize_MatchesFlat()
    {
        var (chunked, storage, flat) = Pair(([1, 2], null), ([3, 4], [true, false]));

        var first = chunked.LessThanOrEqual(3);
        var second = chunked.LessThanOrEqual(3);

        Assert.That(storage.IsMaterialized, Is.False);
        AssertMatches(first, flat.LessThanOrEqual(3));
        AssertMatches(second, flat.LessThanOrEqual(3));
        Assert.That(first.IsNull(2), Is.True);
        Assert.That(first[2], Is.False);
    }

    [Test]
    public void ChunkedColumn_ColumnLessThanOrEqual_DoesNotMaterialize_MatchesFlat()
    {
        var left = Pair(([1, 2], null), ([3, 4, 5], null));
        var right = Pair(([2, 2, 2, 2], [false, true, false, false]), ([0], [false]));

        var first = left.Chunked.LessThanOrEqual(right.Chunked);
        var second = left.Chunked.LessThanOrEqual(right.Chunked);

        Assert.That(left.Storage.IsMaterialized, Is.False);
        Assert.That(right.Storage.IsMaterialized, Is.False);
        AssertMatches(first, left.Flat.LessThanOrEqual(right.Flat));
        AssertMatches(second, left.Flat.LessThanOrEqual(right.Flat));
        Assert.That(first.IsNull(1), Is.True);
        Assert.That(first[1], Is.False);
    }

    static (NivaraColumn<int> Chunked, ChunkedColumn<int> Storage, NivaraColumn<int> Flat) Pair(
        params (int[] Values, bool[]? Mask)[] pieces)
    {
        var storages = new ColumnStorage<int>[pieces.Length];
        int length = 0;
        bool anyNull = false;
        for (int i = 0; i < pieces.Length; i++)
        {
            length += pieces[i].Values.Length;
            anyNull |= pieces[i].Mask is not null;
        }

        var values = new int[length];
        var mask = anyNull ? new bool[length] : null;
        int offset = 0;
        for (int i = 0; i < pieces.Length; i++)
        {
            var (chunkValues, chunkMask) = pieces[i];
            storages[i] = chunkMask is null
                ? new ColumnStorage<int>(chunkValues)
                : new ColumnStorage<int>(new ReadOnlyMemory<int>(chunkValues), new ReadOnlyMemory<bool>(chunkMask));
            chunkValues.CopyTo(values, offset);
            chunkMask?.CopyTo(mask!, offset);
            offset += chunkValues.Length;
        }

        var chunkedStorage = new ChunkedColumn<int>(storages);
        var chunked = new NivaraColumn<int>(chunkedStorage);
        var flat = mask is null
            ? NivaraColumn.Create(values)
            : NivaraColumn<int>.CreateFromSpans(values, mask);
        return (chunked, chunkedStorage, flat);
    }

    static void AssertMatches<T>(NivaraColumn<T> actual, NivaraColumn<T> expected)
    {
        Assert.That(actual.Storage, Is.InstanceOf<ColumnStorage<T>>());
        var actualStorage = (ColumnStorage<T>)actual.Storage;
        var expectedStorage = (ColumnStorage<T>)expected.Storage;
        Assert.That(actualStorage.Data.ToArray(), Is.EqualTo(expectedStorage.Data.ToArray()));
        Assert.That(actual.HasNulls, Is.EqualTo(expected.HasNulls));
        if (expected.HasNulls || actual.HasNulls)
            Assert.That(actualStorage.NullMask.ToArray(), Is.EqualTo(expectedStorage.NullMask.ToArray()));
    }
}
