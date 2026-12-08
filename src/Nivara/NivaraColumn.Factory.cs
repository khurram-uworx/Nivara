using Nivara.Storage;

namespace Nivara;

/// <summary>
/// Non-generic factory entry points for <see cref="NivaraColumn{T}"/>.
/// Provides idiomatic, type-inferable creation (the <c>Task</c>/<c>Task&lt;T&gt;</c> pattern).
/// </summary>
public static class NivaraColumn
{
    /// <summary>
    /// Creates a new column from the specified array of values.
    /// Automatically selects appropriate storage based on type characteristics.
    /// </summary>
    /// <typeparam name="T">The type of elements in the column</typeparam>
    /// <param name="values">The values to store in the column</param>
    /// <returns>A new NivaraColumn instance</returns>
    /// <exception cref="ArgumentNullException">Thrown when values is null</exception>
    public static NivaraColumn<T> Create<T>(T[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        return Create(values.AsSpan());
    }

    /// <summary>
    /// Creates a new column from the specified span of values.
    /// Automatically selects appropriate storage based on type characteristics.
    /// </summary>
    /// <typeparam name="T">The type of elements in the column</typeparam>
    /// <param name="values">The values to store in the column</param>
    /// <returns>A new NivaraColumn instance</returns>
    public static NivaraColumn<T> Create<T>(ReadOnlySpan<T> values)
        => NivaraColumn<T>.CreateFromSpan(values);

    /// <summary>
    /// Creates a new column from a nullable value-type array without boxing each element.
    /// </summary>
    /// <typeparam name="T">The underlying value type</typeparam>
    /// <param name="values">The nullable value type values to store in the column</param>
    /// <returns>A new NivaraColumn instance</returns>
    /// <exception cref="ArgumentNullException">Thrown when values array is null</exception>
    public static NivaraColumn<T> CreateFromNullable<T>(T?[] values)
        where T : struct
    {
        ArgumentNullException.ThrowIfNull(values);

        if (values.Length == 0)
        {
            return new NivaraColumn<T>(new ColumnStorage<T>(ReadOnlySpan<T>.Empty));
        }

        var dataArray = new T[values.Length];
        var nullMaskArray = new bool[values.Length];
        bool hasNulls = false;

        for (int i = 0; i < values.Length; i++)
        {
            var value = values[i];
            if (value.HasValue)
            {
                dataArray[i] = value.Value;
            }
            else
            {
                dataArray[i] = default;
                nullMaskArray[i] = true;
                hasNulls = true;
            }
        }

        var data = new ReadOnlyMemory<T>(dataArray);
        var nullMask = hasNulls ? new ReadOnlyMemory<bool>(nullMaskArray) : null;
        return new NivaraColumn<T>(new ColumnStorage<T>(data, nullMask));
    }
}
