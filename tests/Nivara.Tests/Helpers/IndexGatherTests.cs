using Nivara.Helpers;
using Nivara.Storage;
using NUnit.Framework;

namespace Nivara.Tests.Helpers;

[TestFixture]
public class IndexGatherTests
{
    [Test]
    public void Gather_StringColumn_CopiesSelectedReferences_DoesNotReflect()
    {
        var column = NivaraColumn.Create(new[] { "a", "b", "c", "d" });
        ColumnFilterHelper.ResetReflectionInvokeCount();

        var gathered = IndexGather.Gather(column, [2, 0, 3]);

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(gathered.Length, Is.EqualTo(3));
        Assert.That(gathered.GetValue(0), Is.EqualTo("c"));
        Assert.That(gathered.GetValue(1), Is.EqualTo("a"));
        Assert.That(gathered.GetValue(2), Is.EqualTo("d"));
        Assert.That(gathered.ElementType, Is.EqualTo(typeof(string)));
    }

    [Test]
    public void Gather_IntColumn_MatchesSourceOrder()
    {
        var column = NivaraColumn.Create(new[] { 10, 20, 30, 40 });
        ColumnFilterHelper.ResetReflectionInvokeCount();

        var gathered = IndexGather.Gather(column, [3, 1]);

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(gathered.GetValue(0), Is.EqualTo(40));
        Assert.That(gathered.GetValue(1), Is.EqualTo(20));
        Assert.That(gathered.HasNulls, Is.False);
    }

    [Test]
    public void Gather_NullableInt_PreservesNullMask()
    {
        var column = NivaraColumn.Create(new int?[] { 10, null, 30, 40 });
        ColumnFilterHelper.ResetReflectionInvokeCount();

        var gathered = IndexGather.Gather(column, [3, 1, 0]);

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(gathered.ElementType, Is.EqualTo(typeof(int)));
        Assert.That(gathered.HasNulls, Is.True);
        Assert.That(gathered.IsNull(1), Is.True);
        Assert.That(gathered.GetValue(0), Is.EqualTo(40));
        Assert.That(gathered.GetValue(1), Is.Null);
        Assert.That(gathered.GetValue(2), Is.EqualTo(10));
    }

    [Test]
    public void Gather_StringNull_PreservesNull()
    {
        var column = NivaraColumn.Create(new string?[] { "a", null, "c" });

        var gathered = IndexGather.Gather(column, [2, 1]);

        Assert.That(gathered.IsNull(1), Is.True);
        Assert.That(gathered.GetValue(0), Is.EqualTo("c"));
        Assert.That(gathered.GetValue(1), Is.Null);
    }

    [Test]
    public void Gather_EmptyIndices_ReturnsEmptyColumn()
    {
        var column = NivaraColumn.Create(new[] { 1, 2, 3 });

        var gathered = IndexGather.Gather(column, []);

        Assert.That(gathered.Length, Is.EqualTo(0));
        Assert.That(gathered.ElementType, Is.EqualTo(typeof(int)));
    }

    [Test]
    public void Gather_OutOfRange_Throws()
    {
        var column = NivaraColumn.Create(new[] { 1, 2 });

        Assert.Throws<IndexOutOfRangeException>(() => IndexGather.Gather(column, [0, 4]));
    }

    [Test]
    public void Gather_ChunkedColumn_ReadsAcrossChunks()
    {
        var storage = ChunkedColumn.Create<int>([
            new ColumnStorage<int>([1, 2]),
            new ColumnStorage<int>([3, 4])
        ]);
        var column = new NivaraColumn<int>(storage);
        ColumnFilterHelper.ResetReflectionInvokeCount();

        var gathered = IndexGather.Gather(column, [3, 0, 2]);

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(gathered.GetValue(0), Is.EqualTo(4));
        Assert.That(gathered.GetValue(1), Is.EqualTo(1));
        Assert.That(gathered.GetValue(2), Is.EqualTo(3));
    }

    [Test]
    public void CreateFilteredColumn_IncrementsReflectionInvokeCount()
    {
        var column = NivaraColumn.Create(new[] { 1, 2, 3 });
        ColumnFilterHelper.ResetReflectionInvokeCount();

        _ = ColumnFilterHelper.CreateFilteredColumn(column, [0]);
        _ = ColumnFilterHelper.ReorderColumn(column, [2, 1, 0]);

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(2));
    }
}
