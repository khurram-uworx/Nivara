namespace Nivara.Helpers;

/// <summary>
/// Gathers rows by index without a per-column reflection dispatch.
/// Implemented by <see cref="NivaraColumn{T}"/>. Callers that do not implement it
/// stay on <see cref="ColumnFilterHelper.CreateFilteredColumn"/>.
/// </summary>
interface IIndexGather
{
    IColumn Gather(int[] indices);
}

static class IndexGather
{
    internal static IColumn Gather(IColumn column, int[] indices)
    {
        ArgumentNullException.ThrowIfNull(column);
        ArgumentNullException.ThrowIfNull(indices);
        if (column is IIndexGather gather)
            return gather.Gather(indices);
        return ColumnFilterHelper.CreateFilteredColumn(column, new List<int>(indices));
    }
}
