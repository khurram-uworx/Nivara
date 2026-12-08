namespace Nivara;

/// <summary>
/// Non-generic factory entry points for <see cref="NivaraSeries{T}"/>.
/// Provides idiomatic, type-inferable creation (the <c>Task</c>/<c>Task&lt;T&gt;</c> pattern).
/// </summary>
public static class NivaraSeries
{
    /// <summary>
    /// Creates a new series from the specified values with optional index labels
    /// </summary>
    /// <typeparam name="T">The type of values in the series</typeparam>
    /// <param name="values">The values for the series</param>
    /// <param name="index">Optional index labels. If null, integer positions will be used</param>
    /// <returns>A new NivaraSeries instance</returns>
    /// <exception cref="ArgumentNullException">Thrown when values is null</exception>
    /// <exception cref="ArgumentException">Thrown when index length doesn't match values length</exception>
    public static NivaraSeries<T> Create<T>(T[] values, object[]? index = null)
    {
        ArgumentNullException.ThrowIfNull(values);
        return Create(values.AsSpan(), index);
    }

    /// <summary>
    /// Creates a new series from the specified values with default integer index labels.
    /// </summary>
    /// <typeparam name="T">The type of values in the series</typeparam>
    /// <param name="values">The values for the series</param>
    /// <returns>A new NivaraSeries instance</returns>
    public static NivaraSeries<T> Create<T>(ReadOnlySpan<T> values)
        => NivaraSeries<T>.CreateFromSpan(values, index: null);

    /// <summary>
    /// Creates a new series from the specified values with optional index labels
    /// </summary>
    /// <typeparam name="T">The type of values in the series</typeparam>
    /// <param name="values">The values for the series</param>
    /// <param name="index">Optional index labels. If null, integer positions will be used</param>
    /// <returns>A new NivaraSeries instance</returns>
    /// <exception cref="ArgumentException">Thrown when index length doesn't match values length</exception>
    public static NivaraSeries<T> Create<T>(ReadOnlySpan<T> values, object[]? index)
        => NivaraSeries<T>.CreateFromSpan(values, index);

    /// <summary>
    /// Creates a new series from the specified values with string index labels
    /// </summary>
    /// <typeparam name="T">The type of values in the series</typeparam>
    /// <param name="values">The values for the series</param>
    /// <param name="index">String index labels</param>
    /// <returns>A new NivaraSeries instance</returns>
    /// <exception cref="ArgumentNullException">Thrown when values or index is null</exception>
    /// <exception cref="ArgumentException">Thrown when index length doesn't match values length</exception>
    public static NivaraSeries<T> Create<T>(T[] values, string[] index)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(index);

        var objectIndex = index.Cast<object>().ToArray();
        return Create(values, objectIndex);
    }
}
