namespace Nivara;

/// <summary>
/// Order for a column element. String uses ordinal comparison so sort, rank,
/// ordered filters, and string min/max agree with equality and hash codes.
/// Other types keep <see cref="Comparer{T}.Default"/>.
/// </summary>
static class ElementOrder
{
    public static IComparer<T> For<T>()
        => typeof(T) == typeof(string)
            ? (IComparer<T>)(object)StringComparer.Ordinal
            : Comparer<T>.Default;

    public static int Compare<T>(T? left, T? right)
    {
        if (typeof(T) == typeof(string))
            return string.CompareOrdinal((string?)(object?)left, (string?)(object?)right);
        return Comparer<T>.Default.Compare(left, right);
    }

    public static int CompareObjects(object? left, object? right)
    {
        if (left is string leftText && right is string rightText)
            return string.CompareOrdinal(leftText, rightText);
        if (left is null && right is null)
            return 0;
        if (left is null)
            return -1;
        if (right is null)
            return 1;
        if (left is IComparable comparable)
            return comparable.CompareTo(right);
        return string.CompareOrdinal(left.ToString(), right.ToString());
    }
}
