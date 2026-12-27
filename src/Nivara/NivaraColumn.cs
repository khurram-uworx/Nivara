using Nivara.Diagnostics;
using Nivara.Extensions;
using Nivara.Helpers;
using Nivara.Storage;
using System.Buffers;
using System.Collections;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace Nivara;

/// <summary>
/// Strongly-typed, immutable column with automatic storage selection and vectorized operations.
/// Provides the main public API for columnar data processing in Nivara.
/// </summary>
/// <typeparam name="T">The type of elements in the column</typeparam>
[CollectionBuilder(typeof(NivaraColumn), nameof(NivaraColumn.Create))]
public sealed class NivaraColumn<T> : IColumn<T>, IEnumerable<T>, IDisposable, IEquatable<NivaraColumn<T>>, IIndexGather
{
    /// <summary>
    /// Performs vectorized element-wise multiplication with a scalar
    /// </summary>
    static void multiplyTensorPrimitive(ReadOnlySpan<T> x, T y, Span<T> destination)
        => NumericKernelDispatcher.Multiply(x, y, destination);

    /// <summary>
    /// Performs vectorized element-wise multiplication between two spans
    /// </summary>
    static void multiplyTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> destination)
        => NumericKernelDispatcher.Multiply(x, y, destination);

    /// <summary>
    /// Performs vectorized element-wise addition with a scalar
    /// </summary>
    static void addTensorPrimitive(ReadOnlySpan<T> x, T y, Span<T> destination)
        => NumericKernelDispatcher.Add(x, y, destination);

    /// <summary>
    /// Performs vectorized element-wise addition between two spans
    /// </summary>
    static void addTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> destination)
        => NumericKernelDispatcher.Add(x, y, destination);

    /// <summary>
    /// Performs vectorized element-wise subtraction with a scalar
    /// </summary>
    static void subtractTensorPrimitive(ReadOnlySpan<T> x, T y, Span<T> destination)
        => NumericKernelDispatcher.Subtract(x, y, destination);

    /// <summary>
    /// Performs vectorized element-wise subtraction between two spans
    /// </summary>
    static void subtractTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> destination)
        => NumericKernelDispatcher.Subtract(x, y, destination);

    /// <summary>
    /// Performs vectorized scalar-minus-column subtraction
    /// </summary>
    static void subtractFromTensorPrimitive(T scalar, ReadOnlySpan<T> x, Span<T> destination)
        => NumericKernelDispatcher.SubtractFrom(scalar, x, destination);

    /// <summary>
    /// Performs vectorized element-wise division with a scalar
    /// </summary>
    static void divideTensorPrimitive(ReadOnlySpan<T> x, T y, Span<T> destination)
        => NumericKernelDispatcher.Divide(x, y, destination);

    /// <summary>
    /// Performs vectorized scalar-divided-by-column division
    /// </summary>
    static void divideByTensorPrimitive(T scalar, ReadOnlySpan<T> x, Span<T> destination)
        => NumericKernelDispatcher.DivideBy(scalar, x, destination);

    /// <summary>
    /// Performs vectorized element-wise division between two spans
    /// </summary>
    static void divideTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> destination)
        => NumericKernelDispatcher.Divide(x, y, destination);

    /// <summary>
    /// Helper method to perform vectorized equality comparison using optimized loops with runtime type dispatch
    /// </summary>
    static void equalsTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryEquals(x, y, destination))
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Equals(x[i], y);
            }
        }
    }

    /// <summary>
    /// Helper method to perform vectorized element-wise equality comparison using optimized loops with runtime type dispatch
    /// </summary>
    static void equalsTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryEquals(x, y, destination))
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Equals(x[i], y[i]);
            }
        }
    }

    /// <summary>
    /// Helper method to perform vectorized greater than comparison using optimized loops with runtime type dispatch
    /// </summary>
    static void greaterThanTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryGreaterThan(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y) > 0;
            }
        }
    }

    /// <summary>
    /// Helper method to perform vectorized element-wise greater than comparison using TensorPrimitives with runtime type dispatch
    /// </summary>
    static void greaterThanTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryGreaterThan(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y[i]) > 0;
            }
        }
    }

    /// <summary>
    /// Helper method to perform vectorized element-wise less than comparison using TensorPrimitives with runtime type dispatch
    /// </summary>
    static void lessThanTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryLessThan(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y) < 0;
            }
        }
    }

    /// <summary>
    /// Helper method to perform vectorized element-wise less than comparison using TensorPrimitives with runtime type dispatch
    /// </summary>
    static void lessThanTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryLessThan(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y[i]) < 0;
            }
        }
    }

    static void notEqualsTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryNotEquals(x, y, destination))
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = !comparer.Equals(x[i], y);
            }
        }
    }

    static void notEqualsTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryNotEquals(x, y, destination))
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = !comparer.Equals(x[i], y[i]);
            }
        }
    }

    static void greaterThanOrEqualTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryGreaterThanOrEqual(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y) >= 0;
            }
        }
    }

    static void greaterThanOrEqualTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryGreaterThanOrEqual(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y[i]) >= 0;
            }
        }
    }

    static void lessThanOrEqualTensorPrimitive(ReadOnlySpan<T> x, T y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryLessThanOrEqual(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y) <= 0;
            }
        }
    }

    static void lessThanOrEqualTensorPrimitive(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<bool> destination)
    {
        if (!NumericKernelDispatcher.TryLessThanOrEqual(x, y, destination))
        {
            var comparer = ElementOrder.For<T>();
            for (int i = 0; i < x.Length; i++)
            {
                destination[i] = comparer.Compare(x[i], y[i]) <= 0;
            }
        }
    }

    /// <summary>
    /// Validates that the type supports the specified operation
    /// </summary>
    /// <param name="operationType">The type of operation being validated</param>
    /// <exception cref="InvalidOperationException">Thrown when the type doesn't support the operation</exception>
    static void validateTypeSupportsOperation(string operationType)
    {
        switch (operationType.ToLowerInvariant())
        {
            case "arithmetic":
                if (!typeof(T).IsNumericType())
                    throw new InvalidOperationException($"Arithmetic operations are not supported for type {typeof(T).Name}. Only numeric types (int, float, double, long, etc.) support arithmetic operations.");
                break;
            case "comparison":
                if (!typeof(T).IsComparableType())
                    throw new InvalidOperationException($"Comparison operations are not supported for type {typeof(T).Name}. Only comparable types support comparison operations.");
                break;
            default:
                throw new ArgumentException($"Unknown operation type: {operationType}", nameof(operationType));
        }
    }


    /// <summary>
    /// Creates appropriate storage for the given values based on type characteristics
    /// </summary>
    /// <param name="values">The values to store</param>
    /// <returns>An appropriate storage implementation</returns>
    static IColumnStorage<T> createStorage(ReadOnlySpan<T> values)
    {
        // Use the factory to determine appropriate storage
        if (ColumnStorageFactory.IsVectorizable<T>() && typeof(T).IsValueType)
        {
            // For vectorizable value types, we'll use tensor storage when available
            // For now, the factory returns memory storage, but this will be optimized later
            return ColumnStorageFactory.Create(values);
        }
        else if (typeof(T).IsClass || Nullable.GetUnderlyingType(typeof(T)) != null)
        {
            // Reference types and nullable value types keep null positions in a mask rather
            // than inside the stored values, so a nullable input produces the same
            // representation as CreateFromNullable.
            return new ColumnStorage<T>(values, detectNulls: true);
        }
        else
        {
            // For non-vectorizable value types, use memory storage
            return ColumnStorageFactory.Create(values);
        }
    }

    /// <summary>
    /// Creates a column from an array owned by the caller without copying it.
    /// The caller must not mutate the array after this call. Used on hot paths
    /// (AutoDiff op results) to avoid the extra ToArray copy in <see cref="NivaraColumn.Create{T}(T[])"/>.
    /// </summary>
    internal static NivaraColumn<T> CreateFromOwnedArray(T[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        return new NivaraColumn<T>(ColumnStorageFactory.CreateFromOwnedArray<T>(values));
    }

    /// <summary>
    /// Creates a new column from the specified span of values.
    /// Automatically selects appropriate storage based on type characteristics.
    /// </summary>
    internal static NivaraColumn<T> CreateFromSpan(ReadOnlySpan<T> values)
    {
        var storage = createStorage(values);
        return new NivaraColumn<T>(storage);
    }

    /// <summary>
    /// Creates a new column from separate value and null-mask spans.
    /// Provided for interop and internal use, especially from AutoDiff and tensor-aware paths.
    /// When the null mask contains no true values, delegates to <see cref="CreateFromSpan(ReadOnlySpan{T})"/>.
    /// </summary>
    /// <param name="values">The data values (null positions must still contain a value; it will be ignored via the mask)</param>
    /// <param name="nullMask">Span of booleans where true = null at that position. Must have same length as values.</param>
    /// <returns>A new NivaraColumn instance</returns>
    /// <exception cref="ArgumentException">Thrown when spans have different lengths</exception>
    public static NivaraColumn<T> CreateFromSpans(ReadOnlySpan<T> values, ReadOnlySpan<bool> nullMask)
    {
        if (values.Length != nullMask.Length)
            throw new ArgumentException($"Value span length ({values.Length}) must match null mask span length ({nullMask.Length})");

        bool hasNulls = false;
        foreach (var b in nullMask)
        {
            if (b)
            {
                hasNulls = true;
                break;
            }
        }

        if (!hasNulls)
            return CreateFromSpan(values);

        var dataArray = values.ToArray();
        var maskArray = nullMask.ToArray();
        var storage = new ColumnStorage<T>(new ReadOnlyMemory<T>(dataArray), new ReadOnlyMemory<bool>(maskArray));
        return new NivaraColumn<T>(storage);
    }

    /// <summary>
    /// Creates a column from caller-owned arrays without copying.
    /// Use this in hot paths (window functions, kernels) where the caller already
    /// allocated the arrays and does not need them afterwards.
    /// </summary>
    internal static NivaraColumn<T> CreateFromOwnedArrays(T[] values, bool[] nullMask)
    {
        bool hasNulls = false;
        foreach (var b in nullMask)
        {
            if (b)
            {
                hasNulls = true;
                break;
            }
        }

        if (!hasNulls)
        {
            var storage = new ColumnStorage<T>(values);
            return new NivaraColumn<T>(storage);
        }

        var memStorage = new ColumnStorage<T>(values, new ReadOnlyMemory<bool>(nullMask));
        return new NivaraColumn<T>(memStorage);
    }

    readonly IColumnStorage<T> storage;
    bool disposed;

    /// <inheritdoc />
    public bool IsDisposed => disposed;

    /// <summary>
    /// Initializes a new instance of NivaraColumn with the specified storage
    /// </summary>
    /// <param name="storage">The storage implementation to use</param>
    internal NivaraColumn(IColumnStorage<T> storage)
    {
        this.storage = storage ?? throw new ArgumentNullException(nameof(storage));

        // Resource tracking is no longer performed: see #1168 (explicit Dispose is the release path).
    }

    /// <summary>
    /// Shared scalar-arithmetic helper: owns storage access, kernel invocation, and
    /// null-mask propagation for every column-vs-scalar operation. The <paramref name="fill"/>
    /// delegate writes the element-wise result (capturing the scalar and operation) into the
    /// destination span.
    /// </summary>
    NivaraColumn<T> applyScalarOp(string operationName, Action<ReadOnlySpan<T>, Span<T>> fill)
    {
        // Determine which kernel will actually be used
        var kernelType = determineKernelType();

        // Record diagnostic information
        var diagnostic = new OperationDiagnostics(
            operationName,
            kernelType,
            Length,
            typeof(T),
            HasNulls);
        DiagnosticsTracker.RecordOperation(diagnostic);

        var data = storage.Data.Span;
        var result = new T[data.Length];

        fill(data, result);

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        var resultStorage = new ColumnStorage<T>(result, resultNullMask);
        return new NivaraColumn<T>(resultStorage);
    }

    /// <summary>
    /// Performs vectorized scalar addition using TensorPrimitives
    /// </summary>
    NivaraColumn<T> addVectorized(T scalar)
        => applyScalarOp("ScalarAddition", (data, destination) => addTensorPrimitive(data, scalar, destination));

    /// <summary>
    /// Performs vectorized scalar multiplication using TensorPrimitives
    /// </summary>
    NivaraColumn<T> multiplyVectorized(T scalar)
        => applyScalarOp("ScalarMultiplication", (data, destination) => multiplyTensorPrimitive(data, scalar, destination));

    /// <summary>
    /// Performs vectorized scalar division using TensorPrimitives
    /// </summary>
    NivaraColumn<T> divideVectorized(T divisor)
        => applyScalarOp("ScalarDivision", (data, destination) => divideTensorPrimitive(data, divisor, destination));

    /// <summary>
    /// Performs vectorized column-minus-scalar subtraction using TensorPrimitives
    /// </summary>
    NivaraColumn<T> subtractVectorized(T scalar)
        => applyScalarOp("ScalarSubtraction", (data, destination) => subtractTensorPrimitive(data, scalar, destination));

    /// <summary>
    /// Performs vectorized scalar-minus-column subtraction using TensorPrimitives
    /// </summary>
    NivaraColumn<T> subtractFromVectorized(T scalar)
        => applyScalarOp("ScalarSubtractionFrom", (data, destination) => subtractFromTensorPrimitive(scalar, data, destination));

    /// <summary>
    /// Performs vectorized scalar-divided-by-column division using TensorPrimitives
    /// </summary>
    NivaraColumn<T> divideByVectorized(T divisor)
        => applyScalarOp("ScalarDivisionBy", (data, destination) => divideByTensorPrimitive(divisor, data, destination));

    /// <summary>
    /// Shared element-wise binary kernel for column-vs-column arithmetic (result type T).
    /// Handles Tensor, Memory, and mixed storage: the Memory+Memory combination uses
    /// zero-copy span access; any other combination materializes both sides into pooled
    /// buffers so the element-wise kernel operates on uniform contiguous data. Null masks
    /// are propagated into the result storage with OR semantics.
    /// </summary>
    NivaraColumn<T> applyElementwiseBinary(NivaraColumn<T> other, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<T>> kernel)
    {
        if (storage is ColumnStorage<T> leftMemory && other.storage is ColumnStorage<T> rightMemory)
        {
            var leftData = leftMemory.Data.Span;
            var rightData = rightMemory.Data.Span;
            var result = new T[leftData.Length];

            kernel(leftData, rightData, result);

            // Handle null propagation - null + anything = null
            ReadOnlyMemory<bool>? resultNullMask = null;
            var leftNulls = leftMemory.NullMaskMemory;
            var rightNulls = rightMemory.NullMaskMemory;

            if ((leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0))
            {
                var resultNullMaskArray = new bool[result.Length];

                for (int i = 0; i < result.Length; i++)
                {
                    bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
                    bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
                    resultNullMaskArray[i] = leftIsNull || rightIsNull;
                }

                resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
            }

            return new NivaraColumn<T>(new ColumnStorage<T>(result, resultNullMask));
        }

        // Tensor-backed or mixed storage: materialize both sides into pooled buffers.
        T[]? pooledLeftDataBuffer = null;
        T[]? pooledRightDataBuffer = null;
        try
        {
            var leftDataBuffer = Length >= 1024
                ? (pooledLeftDataBuffer = ArrayPool<T>.Shared.Rent(Length))
                : new T[Length];
            for (int i = 0; i < storage.Length; i++)
            {
                leftDataBuffer[i] = storage[i];
            }
            var rightDataBuffer = Length >= 1024
                ? (pooledRightDataBuffer = ArrayPool<T>.Shared.Rent(Length))
                : new T[Length];
            for (int i = 0; i < other.storage.Length; i++)
            {
                rightDataBuffer[i] = other.storage[i];
            }
            var result = new T[Length];

            kernel(leftDataBuffer.AsSpan(0, Length), rightDataBuffer.AsSpan(0, Length), result);

            // Handle null propagation
            ReadOnlyMemory<bool>? resultNullMask = null;
            var leftNullMask = storage.NullMask;
            var rightNullMask = other.storage.NullMask;

            if (leftNullMask.Length > 0 || rightNullMask.Length > 0)
            {
                var resultNullMaskArray = new bool[result.Length];

                for (int i = 0; i < result.Length; i++)
                {
                    bool leftIsNull = leftNullMask.Length > 0 && leftNullMask[i];
                    bool rightIsNull = rightNullMask.Length > 0 && rightNullMask[i];
                    resultNullMaskArray[i] = leftIsNull || rightIsNull;
                }

                resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
            }

            return new NivaraColumn<T>(ColumnStorageFactory.CreateFromOwnedArray(result, resultNullMask));
        }
        finally
        {
            if (pooledLeftDataBuffer != null)
                ArrayPool<T>.Shared.Return(pooledLeftDataBuffer);
            if (pooledRightDataBuffer != null)
                ArrayPool<T>.Shared.Return(pooledRightDataBuffer);
        }
    }

    /// <summary>
    /// Performs vectorized element-wise addition using TensorPrimitives
    /// </summary>
    NivaraColumn<T> addVectorized(NivaraColumn<T> other)
    {
        // Determine which kernel will actually be used
        var kernelType = determineKernelType();

        // Record diagnostic information
        var diagnostic = new OperationDiagnostics(
            "ElementwiseAddition",
            kernelType,
            Length,
            typeof(T),
            HasNulls || other.HasNulls);
        DiagnosticsTracker.RecordOperation(diagnostic);

        return applyElementwiseBinary(other, addTensorPrimitive);
    }

    /// <summary>
    /// Performs vectorized element-wise multiplication using TensorPrimitives
    /// </summary>
    NivaraColumn<T> multiplyVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseBinary(other, multiplyTensorPrimitive);
    }

    /// <summary>
    /// Performs vectorized scalar equality comparison
    /// </summary>
    NivaraColumn<bool> equalsVectorized(T scalar)
    {
        // Determine which kernel will actually be used
        var kernelType = determineKernelType();

        // Record diagnostic information
        var diagnostic = new OperationDiagnostics(
            "ScalarEquals",
            kernelType,
            Length,
            typeof(T),
            HasNulls);
        DiagnosticsTracker.RecordOperation(diagnostic);

        var data = storage.Data.Span;
        var result = new bool[data.Length];

        // Use our helper method for equality comparison
        equalsTensorPrimitive(data, scalar, result.AsSpan());

        // Handle null propagation - null compared to anything is null (false in boolean result)
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            // Set result to false where nulls exist (null comparisons yield null/false)
            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Shared element-wise comparison kernel for column-vs-column comparisons (result type bool).
    /// Handles Tensor, Memory, and mixed storage: the Memory+Memory combination uses
    /// zero-copy span access; any other combination materializes both sides into pooled
    /// buffers so the element-wise kernel operates on uniform contiguous data. Null masks
    /// are propagated into the result storage with OR semantics and the boolean output at
    /// null positions is set to false (SQL-like semantics).
    /// </summary>
    NivaraColumn<bool> applyElementwiseCompare(NivaraColumn<T> other, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<bool>> kernel)
    {
        if (storage is ColumnStorage<T> leftMemory && other.storage is ColumnStorage<T> rightMemory)
        {
            var leftData = leftMemory.Data.Span;
            var rightData = rightMemory.Data.Span;
            var result = new bool[leftData.Length];

            kernel(leftData, rightData, result);

            // Handle null propagation - null compared to anything is null (false in boolean result)
            ReadOnlyMemory<bool>? resultNullMask = null;
            var leftNulls = leftMemory.NullMaskMemory;
            var rightNulls = rightMemory.NullMaskMemory;

            if ((leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0))
            {
                var resultNullMaskArray = new bool[result.Length];

                for (int i = 0; i < result.Length; i++)
                {
                    bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
                    bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
                    bool hasNull = leftIsNull || rightIsNull;

                    resultNullMaskArray[i] = hasNull;

                    // Set result to false where nulls exist (null comparisons yield null/false)
                    if (hasNull)
                        result[i] = false;
                }

                resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
            }

            return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
        }

        // Tensor-backed or mixed storage: materialize both sides into pooled buffers.
        T[]? pooledLeftDataBuffer = null;
        T[]? pooledRightDataBuffer = null;
        try
        {
            var leftDataBuffer = Length >= 1024
                ? (pooledLeftDataBuffer = ArrayPool<T>.Shared.Rent(Length))
                : new T[Length];
            for (int i = 0; i < storage.Length; i++)
            {
                leftDataBuffer[i] = storage[i];
            }
            var rightDataBuffer = Length >= 1024
                ? (pooledRightDataBuffer = ArrayPool<T>.Shared.Rent(Length))
                : new T[Length];
            for (int i = 0; i < other.storage.Length; i++)
            {
                rightDataBuffer[i] = other.storage[i];
            }
            var result = new bool[Length];

            kernel(leftDataBuffer.AsSpan(0, Length), rightDataBuffer.AsSpan(0, Length), result);

            // Handle null propagation
            ReadOnlyMemory<bool>? resultNullMask = null;
            var leftNullMask = storage.NullMask;
            var rightNullMask = other.storage.NullMask;

            if (leftNullMask.Length > 0 || rightNullMask.Length > 0)
            {
                var resultNullMaskArray = new bool[result.Length];

                for (int i = 0; i < result.Length; i++)
                {
                    bool leftIsNull = leftNullMask.Length > 0 && leftNullMask[i];
                    bool rightIsNull = rightNullMask.Length > 0 && rightNullMask[i];
                    bool hasNull = leftIsNull || rightIsNull;

                    resultNullMaskArray[i] = hasNull;

                    // Set result to false where nulls exist (null comparisons yield null/false)
                    if (hasNull)
                        result[i] = false;
                }

                resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
            }

            return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
        }
        finally
        {
            if (pooledLeftDataBuffer != null)
                ArrayPool<T>.Shared.Return(pooledLeftDataBuffer);
            if (pooledRightDataBuffer != null)
                ArrayPool<T>.Shared.Return(pooledRightDataBuffer);
        }
    }

    bool canApplyChunked(NivaraColumn<T> other)
        => storage.IsVectorizable
            && other.storage.IsVectorizable
            && (storage is ChunkedColumn<T> || other.storage is ChunkedColumn<T>)
            && storage is ColumnStorage<T> or ChunkedColumn<T>
            && other.storage is ColumnStorage<T> or ChunkedColumn<T>;

    void recordKernel(string operationName, bool hadNulls)
    {
        DiagnosticsTracker.RecordOperation(new OperationDiagnostics(
            operationName,
            determineKernelType(),
            Length,
            typeof(T),
            hadNulls));
    }

    NivaraColumn<T> applyChunkedScalar(ChunkedColumn<T> chunked, Action<ReadOnlySpan<T>, Span<T>> fill)
    {
        var chunks = chunked.ChunkStorages;
        var result = new T[Length];
        bool[]? mask = chunked.HasNulls ? new bool[Length] : null;
        int offset = 0;
        for (int i = 0; i < chunks.Length; i++)
        {
            var source = chunks[i].Data.Span;
            int count = source.Length;
            fill(source, result.AsSpan(offset, count));
            if (mask is not null)
            {
                var chunkMask = chunks[i].NullMask;
                if (chunkMask.Length > 0)
                    chunkMask.CopyTo(mask.AsSpan(offset, chunkMask.Length));
            }

            offset += count;
        }

        return new NivaraColumn<T>(new ColumnStorage<T>(result, mask));
    }

    NivaraColumn<bool> applyChunkedScalarCompare(ChunkedColumn<T> chunked, Action<ReadOnlySpan<T>, Span<bool>> fill)
    {
        var chunks = chunked.ChunkStorages;
        var result = new bool[Length];
        bool[]? mask = chunked.HasNulls ? new bool[Length] : null;
        int offset = 0;
        for (int i = 0; i < chunks.Length; i++)
        {
            var source = chunks[i].Data.Span;
            int count = source.Length;
            fill(source, result.AsSpan(offset, count));
            if (mask is not null)
            {
                var chunkMask = chunks[i].NullMask;
                if (chunkMask.Length > 0)
                {
                    chunkMask.CopyTo(mask.AsSpan(offset, chunkMask.Length));
                    for (int j = 0; j < chunkMask.Length; j++)
                    {
                        if (chunkMask[j])
                            result[offset + j] = false;
                    }
                }
            }

            offset += count;
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, mask));
    }

    NivaraColumn<T> applyChunkedBinary(NivaraColumn<T> other, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<T>> kernel)
    {
        var result = new T[Length];
        bool[]? mask = storage.HasNulls || other.storage.HasNulls ? new bool[Length] : null;
        walkChunkedBinary(other, result, mask, kernel, clearNulls: null);
        return new NivaraColumn<T>(new ColumnStorage<T>(result, mask));
    }

    NivaraColumn<bool> applyChunkedCompare(NivaraColumn<T> other, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<bool>> kernel)
    {
        var result = new bool[Length];
        bool[]? mask = storage.HasNulls || other.storage.HasNulls ? new bool[Length] : null;
        walkChunkedBinary(other, result, mask, kernel, (start, count) =>
        {
            for (int i = 0; i < count; i++)
            {
                if (mask![start + i])
                    result[start + i] = false;
            }
        });
        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, mask));
    }

    void walkChunkedBinary<TResult>(
        NivaraColumn<T> other,
        TResult[] result,
        bool[]? mask,
        Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<TResult>> kernel,
        Action<int, int>? clearNulls)
    {
        var leftChunked = storage as ChunkedColumn<T>;
        var rightChunked = other.storage as ChunkedColumn<T>;
        var leftFlat = storage as ColumnStorage<T>;
        var rightFlat = other.storage as ColumnStorage<T>;
        int leftChunk = 0;
        int leftOffset = 0;
        int rightChunk = 0;
        int rightOffset = 0;
        int offset = 0;

        while (offset < Length)
        {
            var leftSpan = RemainingData(leftChunked, leftFlat, leftChunk, leftOffset, offset);
            var rightSpan = RemainingData(rightChunked, rightFlat, rightChunk, rightOffset, offset);
            int count = Math.Min(leftSpan.Length, rightSpan.Length);
            if (count == 0)
                throw new InvalidOperationException("Chunk-wise column walk made no progress.");

            kernel(leftSpan.Slice(0, count), rightSpan.Slice(0, count), result.AsSpan(offset, count));

            if (mask is not null)
            {
                var leftMask = RemainingMask(leftChunked, leftFlat, leftChunk, leftOffset, offset);
                var rightMask = RemainingMask(rightChunked, rightFlat, rightChunk, rightOffset, offset);
                if (leftMask.Length > 0 || rightMask.Length > 0)
                {
                    var destination = mask.AsSpan(offset, count);
                    for (int i = 0; i < count; i++)
                    {
                        bool leftNull = leftMask.Length > 0 && leftMask[i];
                        bool rightNull = rightMask.Length > 0 && rightMask[i];
                        destination[i] = leftNull || rightNull;
                    }

                    clearNulls?.Invoke(offset, count);
                }
            }

            AdvanceChunk(leftChunked, ref leftChunk, ref leftOffset, count);
            AdvanceChunk(rightChunked, ref rightChunk, ref rightOffset, count);
            offset += count;
        }
    }

    static ReadOnlySpan<T> RemainingData(
        ChunkedColumn<T>? chunked,
        ColumnStorage<T>? flat,
        int chunkIndex,
        int chunkOffset,
        int absoluteOffset)
    {
        if (chunked is not null)
            return chunked.ChunkStorages[chunkIndex].Data.Span.Slice(chunkOffset);

        return flat!.Data.Span.Slice(absoluteOffset);
    }

    static ReadOnlySpan<bool> RemainingMask(
        ChunkedColumn<T>? chunked,
        ColumnStorage<T>? flat,
        int chunkIndex,
        int chunkOffset,
        int absoluteOffset)
    {
        ReadOnlySpan<bool> mask = chunked is not null
            ? chunked.ChunkStorages[chunkIndex].NullMask
            : flat!.NullMask;
        if (mask.Length == 0)
            return mask;

        int local = chunked is not null ? chunkOffset : absoluteOffset;
        return mask.Slice(local);
    }

    static void AdvanceChunk(ChunkedColumn<T>? chunked, ref int chunkIndex, ref int chunkOffset, int count)
    {
        if (chunked is null)
            return;

        chunkOffset += count;
        if (chunkOffset == chunked.ChunkStorages[chunkIndex].Length)
        {
            chunkIndex++;
            chunkOffset = 0;
        }
    }

    /// <summary>
    /// Performs vectorized element-wise equality comparison
    /// </summary>
    NivaraColumn<bool> equalsVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, equalsTensorPrimitive);
    }

    /// <summary>
    /// Performs scalar equality comparison using standard equality
    /// </summary>
    NivaraColumn<bool> equalsScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = EqualityComparer<T>.Default;

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false; // null compared to anything is false
            }
            else
            {
                result[i] = comparer.Equals(data[i], scalar);
            }
        }

        // Copy null mask if it exists
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs element-wise equality comparison using standard equality
    /// </summary>
    NivaraColumn<bool> equalsScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = EqualityComparer<T>.Default;

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false; // null compared to anything is false
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = comparer.Equals(leftData[i], rightData[i]);
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs vectorized element-wise inequality comparison
    /// </summary>
    NivaraColumn<bool> notEqualsVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, notEqualsTensorPrimitive);
    }

    /// <summary>
    /// Performs vectorized scalar inequality comparison
    /// </summary>
    NivaraColumn<bool> notEqualsVectorized(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        notEqualsTensorPrimitive(data, scalar, result.AsSpan());

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs scalar inequality comparison using standard equality
    /// </summary>
    NivaraColumn<bool> notEqualsScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = EqualityComparer<T>.Default;

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false;
            }
            else
            {
                result[i] = !comparer.Equals(data[i], scalar);
            }
        }

        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs element-wise inequality comparison using standard equality
    /// </summary>
    NivaraColumn<bool> notEqualsScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = EqualityComparer<T>.Default;

        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = !comparer.Equals(leftData[i], rightData[i]);
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs vectorized scalar greater than or equal comparison
    /// </summary>
    NivaraColumn<bool> greaterThanOrEqualVectorized(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        greaterThanOrEqualTensorPrimitive(data, scalar, result.AsSpan());

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs vectorized element-wise greater than or equal comparison
    /// </summary>
    NivaraColumn<bool> greaterThanOrEqualVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, greaterThanOrEqualTensorPrimitive);
    }

    /// <summary>
    /// Performs scalar greater than or equal comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> greaterThanOrEqualScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = ElementOrder.For<T>();

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false;
            }
            else
            {
                result[i] = comparer.Compare(data[i], scalar) >= 0;
            }
        }

        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs element-wise greater than or equal comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> greaterThanOrEqualScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = ElementOrder.For<T>();

        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = comparer.Compare(leftData[i], rightData[i]) >= 0;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs vectorized scalar less than or equal comparison
    /// </summary>
    NivaraColumn<bool> lessThanOrEqualVectorized(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        lessThanOrEqualTensorPrimitive(data, scalar, result.AsSpan());

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs vectorized element-wise less than or equal comparison
    /// </summary>
    NivaraColumn<bool> lessThanOrEqualVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, lessThanOrEqualTensorPrimitive);
    }

    /// <summary>
    /// Performs scalar less than or equal comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> lessThanOrEqualScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = ElementOrder.For<T>();

        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false;
            }
            else
            {
                result[i] = comparer.Compare(data[i], scalar) <= 0;
            }
        }

        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs element-wise less than or equal comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> lessThanOrEqualScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = ElementOrder.For<T>();

        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = comparer.Compare(leftData[i], rightData[i]) <= 0;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        return new NivaraColumn<bool>(new ColumnStorage<bool>(result, resultNullMask));
    }

    /// <summary>
    /// Performs vectorized scalar greater than comparison
    /// </summary>
    NivaraColumn<bool> greaterThanVectorized(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];

        // Use our helper method for greater than comparison
        greaterThanTensorPrimitive(data, scalar, result.AsSpan());

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            // Set result to false where nulls exist
            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs vectorized element-wise greater than comparison
    /// </summary>
    NivaraColumn<bool> greaterThanVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, greaterThanTensorPrimitive);
    }

    /// <summary>
    /// Performs scalar greater than comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> greaterThanScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = ElementOrder.For<T>();

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false; // null compared to anything is false
            }
            else
            {
                result[i] = comparer.Compare(data[i], scalar) > 0;
            }
        }

        // Copy null mask if it exists
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs element-wise greater than comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> greaterThanScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = ElementOrder.For<T>();

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false; // null compared to anything is false
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = comparer.Compare(leftData[i], rightData[i]) > 0;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs vectorized scalar less than comparison
    /// </summary>
    NivaraColumn<bool> lessThanVectorized(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];

        // Use our helper method for less than comparison
        lessThanTensorPrimitive(data, scalar, result.AsSpan());

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);

            // Set result to false where nulls exist
            for (int i = 0; i < result.Length; i++)
            {
                if (nullMaskArray[i])
                    result[i] = false;
            }
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs vectorized element-wise less than comparison
    /// </summary>
    NivaraColumn<bool> lessThanVectorized(NivaraColumn<T> other)
    {
        return applyElementwiseCompare(other, lessThanTensorPrimitive);
    }

    /// <summary>
    /// Performs scalar less than comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> lessThanScalar(T scalar)
    {
        var data = storage.Data.Span;
        var result = new bool[data.Length];
        var comparer = ElementOrder.For<T>();

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var nullMask = storage.NullMaskMemory;

        for (int i = 0; i < data.Length; i++)
        {
            bool isNull = nullMask.HasValue && nullMask.Value.Length > 0 && nullMask.Value.Span[i];

            if (isNull)
            {
                result[i] = false; // null compared to anything is false
            }
            else
            {
                result[i] = comparer.Compare(data[i], scalar) < 0;
            }
        }

        // Copy null mask if it exists
        if (nullMask.HasValue && nullMask.Value.Length > 0)
        {
            var nullMaskArray = new bool[data.Length];
            nullMask.Value.Span.CopyTo(nullMaskArray);
            resultNullMask = new ReadOnlyMemory<bool>(nullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    /// <summary>
    /// Performs element-wise less than comparison using standard comparison
    /// </summary>
    NivaraColumn<bool> lessThanScalar(NivaraColumn<T> other)
    {
        var leftData = storage.Data.Span;
        var rightData = other.storage.Data.Span;
        var result = new bool[leftData.Length];
        var comparer = ElementOrder.For<T>();

        // Handle null propagation
        ReadOnlyMemory<bool>? resultNullMask = null;
        var leftNulls = storage.NullMaskMemory;
        var rightNulls = other.storage.NullMaskMemory;

        bool hasAnyNulls = (leftNulls.HasValue && leftNulls.Value.Length > 0) || (rightNulls.HasValue && rightNulls.Value.Length > 0);
        bool[]? resultNullMaskArray = null;

        if (hasAnyNulls)
        {
            resultNullMaskArray = new bool[result.Length];
        }

        for (int i = 0; i < result.Length; i++)
        {
            bool leftIsNull = leftNulls.HasValue && leftNulls.Value.Length > 0 && leftNulls.Value.Span[i];
            bool rightIsNull = rightNulls.HasValue && rightNulls.Value.Length > 0 && rightNulls.Value.Span[i];
            bool hasNull = leftIsNull || rightIsNull;

            if (hasNull)
            {
                result[i] = false; // null compared to anything is false
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = true;
            }
            else
            {
                result[i] = comparer.Compare(leftData[i], rightData[i]) < 0;
                if (resultNullMaskArray != null)
                    resultNullMaskArray[i] = false;
            }
        }

        if (resultNullMaskArray != null)
        {
            resultNullMask = new ReadOnlyMemory<bool>(resultNullMaskArray);
        }

        var resultStorage = new ColumnStorage<bool>(result, resultNullMask);
        return new NivaraColumn<bool>(resultStorage);
    }

    KernelType determineKernelType() => KernelSelector.DetermineKernelType(Length, storage.IsVectorizable);

    /// <summary>
    /// Validates that the column is not empty for operations that require data
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when the column is empty</exception>
    void validateNotEmpty()
    {
        if (Length == 0)
            throw new InvalidOperationException("Cannot perform operation on empty column. Column must contain at least one element.");
    }

    /// <summary>
    /// Validates that two columns have compatible lengths for binary operations
    /// </summary>
    /// <param name="other">The other column to validate against</param>
    /// <param name="operationName">The name of the operation being performed</param>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    void validateCompatibleLength(NivaraColumn<T> other, string operationName)
    {
        if (Length != other.Length)
            throw new ArgumentException($"Cannot perform {operationName} on columns of different lengths: {Length} vs {other.Length}. Both columns must have the same number of elements.");
    }


    /// <summary>
    /// Gets the underlying storage for advanced operations (internal use only)
    /// </summary>
    internal IColumnStorage<T> Storage
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return storage;
        }
    }

    /// <summary>
    /// Gets a read-only span view of the underlying data.
    /// Provides zero-copy access to the column data for high-performance operations.
    /// </summary>
    /// <returns>A read-only span over the column data</returns>
    /// <exception cref="InvalidOperationException">Thrown when the storage doesn't support span access</exception>
    internal ReadOnlySpan<T> AsSpan()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return storage.AsSpan();
    }

    /// <summary>
    /// Gets a zero-copy <see cref="Tensor{T}"/> view over the column data that shares
    /// the underlying array. No read path mutates the backing array, but the view is live:
    /// AutoDiff optimizer steps write in place through the internal writable span, so a view
    /// taken over a training parameter observes those updates. Mutating the returned tensor
    /// corrupts the column, so callers must treat it as read-only.
    /// </summary>
    /// <returns>A Tensor&lt;T&gt; view sharing the column's backing storage</returns>
    /// <exception cref="InvalidOperationException">Thrown when the column contains null values or the element type is not unmanaged</exception>
    /// <exception cref="NotSupportedException">Thrown when the backing storage is chunked rather than flat</exception>
    public Tensor<T> AsTensorView()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (HasNulls)
            throw new InvalidOperationException(
                "Cannot create a zero-copy tensor view from a column with null values. " +
                "Use ToTensor() or DropNulls().");

        if (storage is ColumnStorage<T> columnStorage)
            return columnStorage.AsTensor();

        throw new NotSupportedException(
            $"Cannot create a zero-copy tensor view over a non-flat backing for {typeof(T).Name}. " +
            "The chunked storage materialises through its contiguous .Data path; use ToTensor() instead.");
    }

    /// <summary>
    /// Attempts to get a zero-copy <see cref="ReadOnlyTensorSpan{T}"/> view over the column data.
    /// Returns <c>true</c> (with a view sharing the backing array) when the column is flat, contiguous,
    /// null-free and the element type is unmanaged; returns <c>false</c> otherwise, leaving
    /// <paramref name="span"/> as <c>default</c> so callers can fall back to <see cref="ToTensor()"/>.
    /// The view is read-only; callers must not mutate it.
    /// </summary>
    /// <param name="span">When this method returns, contains the read-only tensor span view if successful</param>
    /// <returns><c>true</c> if a view was obtained; <c>false</c> otherwise</returns>
    public bool TryGetReadOnlyTensorSpan(out ReadOnlyTensorSpan<T> span)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return storage.TryGetReadOnlyTensorSpan(out span);
    }

    /// <summary>
    /// Gets a writable span view of the underlying data.
    /// Provides zero-copy write-through access for scenarios requiring data mutation;
    /// mutations are immediately visible to all views of the column.
    /// </summary>
    /// <returns>A writable span over the column data</returns>
    /// <exception cref="InvalidOperationException">Thrown when the storage doesn't support writable span access</exception>
    internal Span<T> AsWritableSpan()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return storage.AsWritableSpan();
    }

    /// <inheritdoc />
    public int Length
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return storage.Length;
        }
    }

    /// <summary>
    /// Returns cached per-element hash codes when the column contains strings.
    /// </summary>
    internal bool TryGetStringHashCodes(out ReadOnlySpan<int> hashes)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return storage.TryGetHashCodes(out hashes);
    }

    /// <inheritdoc />
    public bool HasNulls
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return storage.HasNulls;
        }
    }

    /// <inheritdoc />
    public Type ElementType => Nullable.GetUnderlyingType(typeof(T)) ?? typeof(T);

    /// <inheritdoc />
    IColumn IColumn.CreateEmpty()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return CreateFromSpan(ReadOnlySpan<T>.Empty);
    }

    bool IColumn.ContentEquals(IColumn other)
    {
        if (other is NivaraColumn<T> typed)
            return ContentEquals(typed);
        return false;
    }

    int IColumn.ContentHashCode()
    {
        return ContentHashCode();
    }

    IColumn IIndexGather.Gather(int[] indices)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        ArgumentNullException.ThrowIfNull(indices);

        var values = new T[indices.Length];
        if (indices.Length == 0)
            return CreateFromOwnedArray(values);

        if (Nullable.GetUnderlyingType(typeof(T)) != null)
            return gatherNullable(indices, values);

        if (storage.TryGetSpan(out var span))
        {
            for (int i = 0; i < indices.Length; i++)
                values[i] = span[indices[i]];
            return CreateFromOwnedArray(values);
        }

        return gatherMasked(indices, values, storage.HasNulls);
    }

    IColumn IIndexGather.GatherAcross(IReadOnlyList<IColumn> columns, (int Group, int Local)[] refs, int[] order)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        ArgumentNullException.ThrowIfNull(columns);
        ArgumentNullException.ThrowIfNull(refs);
        ArgumentNullException.ThrowIfNull(order);

        var values = new T[order.Length];
        if (order.Length == 0)
            return CreateFromOwnedArray(values);

        var buckets = new List<(int Local, int Dest)>[columns.Count];
        for (int g = 0; g < columns.Count; g++)
            buckets[g] = new List<(int, int)>();
        for (int dest = 0; dest < order.Length; dest++)
        {
            var source = refs[order[dest]];
            buckets[source.Group].Add((source.Local, dest));
        }

        bool nullable = Nullable.GetUnderlyingType(typeof(T)) != null;
        bool[]? nullMask = null;
        bool anyNull = false;
        for (int g = 0; g < columns.Count; g++)
        {
            var batch = buckets[g];
            if (batch.Count == 0)
                continue;

            var source = (NivaraColumn<T>)columns[g];
            if (!nullable && source.TryGetSpan(out var span))
            {
                for (int i = 0; i < batch.Count; i++)
                    values[batch[i].Dest] = span[batch[i].Local];
                continue;
            }

            for (int i = 0; i < batch.Count; i++)
            {
                int local = batch[i].Local;
                int dest = batch[i].Dest;
                if (source.IsNull(local))
                {
                    nullMask ??= new bool[order.Length];
                    nullMask[dest] = true;
                    anyNull = true;
                }
                else
                {
                    values[dest] = source[local];
                }
            }
        }

        if (anyNull)
            return CreateFromOwnedArrays(values, nullMask!);
        return CreateFromOwnedArray(values);
    }

    NivaraColumn<T> gatherNullable(int[] indices, T[] values)
    {
        var nullMask = new bool[indices.Length];
        bool anyNull = false;
        for (int i = 0; i < indices.Length; i++)
        {
            int index = indices[i];
            if (IsNull(index))
            {
                nullMask[i] = true;
                anyNull = true;
            }
            else
            {
                values[i] = storage[index];
            }
        }

        if (anyNull)
            return CreateFromOwnedArrays(values, nullMask);
        return CreateFromOwnedArray(values);
    }

    NivaraColumn<T> gatherMasked(int[] indices, T[] values, bool hasNulls)
    {
        if (!hasNulls)
        {
            for (int i = 0; i < indices.Length; i++)
                values[i] = storage[indices[i]];
            return CreateFromOwnedArray(values);
        }

        var nullMask = new bool[indices.Length];
        bool anyNull = false;
        for (int i = 0; i < indices.Length; i++)
        {
            int index = indices[i];
            if (IsNull(index))
            {
                nullMask[i] = true;
                anyNull = true;
            }
            else
            {
                values[i] = storage[index];
            }
        }

        if (anyNull)
            return CreateFromOwnedArrays(values, nullMask);
        return CreateFromOwnedArray(values);
    }

    /// <summary>
    /// Determines whether this column is structurally equal to another column
    /// of the same element type (same length, null mask and values).
    /// </summary>
    public bool ContentEquals(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        ObjectDisposedException.ThrowIf(other.disposed, other);

        if (ReferenceEquals(this, other))
            return true;

        if (Length != other.Length || HasNulls != other.HasNulls)
            return false;

        var leftMask = storage.NullMaskMemory;
        var rightMask = other.storage.NullMaskMemory;

        if (leftMask.HasValue != rightMask.HasValue)
            return false;

        if (leftMask.HasValue)
        {
            if (leftMask.Value.Length != rightMask!.Value.Length)
                return false;
            if (!leftMask.Value.Span.SequenceEqual(rightMask.Value.Span))
                return false;
        }

        // Compare non-null values only; null positions hold default(T) and are masked.
        if (storage is ColumnStorage<T> ls && other.storage is ColumnStorage<T> rs)
        {
            var leftData = ls.Data.Span;
            var rightData = rs.Data.Span;
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < Length; i++)
            {
                bool isNull = leftMask.HasValue && leftMask.Value.Length > 0 && leftMask.Value.Span[i];
                if (isNull)
                    continue;
                if (!comparer.Equals(leftData[i], rightData[i]))
                    return false;
            }
        }
        else
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < Length; i++)
            {
                if (IsNull(i) || other.IsNull(i))
                    continue;
                if (!comparer.Equals(this[i], other[i]))
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Returns a hash code for the column's contents.
    /// </summary>
    public int ContentHashCode()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        var hash = new HashCode();
        hash.Add(Length);
        hash.Add(HasNulls);

        var mask = storage.NullMaskMemory;
        var comparer = EqualityComparer<T>.Default;

        if (storage is ColumnStorage<T> cs)
        {
            var data = cs.Data.Span;
            for (int i = 0; i < Length; i++)
            {
                bool isNull = mask.HasValue && mask.Value.Length > 0 && mask.Value.Span[i];
                if (isNull)
                    continue;
                hash.Add(comparer.GetHashCode(data[i]!));
            }
        }
        else
        {
            for (int i = 0; i < Length; i++)
            {
                if (IsNull(i))
                    continue;
                hash.Add(comparer.GetHashCode(this[i]!));
            }
        }

        return hash.ToHashCode();
    }
    /// <inheritdoc />
    public object? GetValue(int index)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (index < 0 || index >= Length)
            throw new IndexOutOfRangeException($"Index {index} is out of range for column of length {Length}. Valid range is 0 to {Length - 1}");

        if (IsNull(index))
            return null;

        return storage[index];
    }

    /// <inheritdoc />
    public T this[int index]
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);

            if (index < 0 || index >= Length)
                throw new IndexOutOfRangeException($"Index {index} is out of range for column of length {Length}. Valid range is 0 to {Length - 1}");

            return storage[index];
        }
    }

    /// <inheritdoc />
    public bool IsNull(int index)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (index < 0 || index >= Length)
            throw new IndexOutOfRangeException($"Index {index} is out of range for column of length {Length}");

        if (storage is ChunkedColumn<T> chunked)
            return chunked.IsNull(index);

        var nullMask = storage.NullMask;
        if (nullMask.Length > 0)
            return nullMask[index];

        return false;
    }

    /// <summary>
    /// Gets a value indicating whether this column uses vectorizable storage
    /// </summary>
    public bool IsVectorizable
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return storage.IsVectorizable;
        }
    }

    /// <summary>
    /// Gets diagnostic information about this column's storage and performance characteristics.
    /// Provides insights for performance analysis and optimization decisions.
    /// </summary>
    public ColumnDiagnostics Diagnostics
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);

            return new ColumnDiagnostics(
                storage.IsVectorizable,
                typeof(T),
                storage.Length,
                storage.HasNulls);
        }
    }

    /// <summary>
    /// Creates a slice of this column containing elements from the specified range
    /// </summary>
    /// <param name="start">The starting index of the slice</param>
    /// <param name="length">The number of elements in the slice</param>
    /// <returns>A new column representing the slice</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when start or length are invalid</exception>
    public NivaraColumn<T> Slice(int start, int length)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Enhanced validation with clear error messages
        if (start < 0)
            throw new ArgumentOutOfRangeException(nameof(start), start, $"Start index cannot be negative. Provided: {start}");

        if (length < 0)
            throw new ArgumentOutOfRangeException(nameof(length), length, $"Length cannot be negative. Provided: {length}");

        if (start > Length)
            throw new ArgumentOutOfRangeException(nameof(start), start, $"Start index {start} is out of range for column of length {Length}. Valid range is 0 to {Length}");

        if (start + length > Length)
            throw new ArgumentOutOfRangeException(nameof(length), length, $"Slice range [{start}, {start + length}) exceeds column bounds [0, {Length}). Maximum length from start {start} is {Length - start}");

        var slicedStorage = storage.Slice(start, length);
        return new NivaraColumn<T>(slicedStorage);
    }

    IColumn IColumn.Slice(int start, int length) => Slice(start, length);

    /// <summary>
    /// Enumerates stored column values in positional order.
    /// Null positions yield the stored value; use <see cref="IsNull"/> to inspect nullness.
    /// </summary>
    public IEnumerator<T> GetEnumerator()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        for (int i = 0; i < Length; i++)
            yield return this[i];
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // Tensor<T> Conversion

    /// <summary>
    /// Converts this column to a System.Numerics.Tensors.Tensor&lt;T&gt;.
    /// The returned tensor owns a copy so column immutability is preserved.
    /// </summary>
    /// <remarks>
    /// The column data is copied into the tensor; the column remains immutable and unmodified.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when the column contains null values</exception>
    public Tensor<T> ToTensor()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        return DiagnosticsTracker.MeasureOperation(
            "ColumnToTensor",
            determineKernelType(),
            Length,
            typeof(T),
            HasNulls,
            () =>
            {
                if (HasNulls)
                    throw new InvalidOperationException("Cannot convert column with null values to Tensor<T>. Use ToTensor(T defaultValue) to provide a null replacement.");

                var rawSpan = storage.AsSpan();
                var result = new T[rawSpan.Length];
                rawSpan.CopyTo(result);
                return Tensor.Create(result, new nint[] { result.Length });
            },
            "TensorConversion=Copy");
    }

    /// <summary>
    /// Converts this column to a Tensor&lt;T&gt;, replacing null values with the specified default.
    /// </summary>
    /// <param name="defaultValue">Value to use in place of nulls</param>
    public Tensor<T> ToTensor(T defaultValue)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        return DiagnosticsTracker.MeasureOperation(
            "ColumnToTensorWithNullReplacement",
            determineKernelType(),
            Length,
            typeof(T),
            HasNulls,
            () =>
            {
                var rawSpan = storage.AsSpan();
                var result = new T[rawSpan.Length];
                rawSpan.CopyTo(result);
                var nullMask = storage.NullMask;
                if (nullMask.Length > 0)
                {
                    for (int i = 0; i < result.Length; i++)
                    {
                        if (nullMask[i]) result[i] = defaultValue;
                    }
                }
                return Tensor.Create(result, new nint[] { result.Length });
            },
            "TensorConversion=NullReplacement");
    }

    /// <summary>
    /// Converts this column to tensor data plus an optional explicit null mask.
    /// The returned tensors own copies so column immutability is preserved.
    /// </summary>
    /// <returns>A nullable tensor representation of the column.</returns>
    public Tensors.NullableTensor<T> ToNullableTensor()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        var rawSpan = storage.AsSpan();
        var data = new T[rawSpan.Length];
        rawSpan.CopyTo(data);

        Tensor<bool>? nullMaskTensor = null;
        var nullMask = storage.NullMask;
        if (nullMask.Length > 0)
        {
            var mask = nullMask.ToArray();
            nullMaskTensor = Tensor.Create(mask, new nint[] { mask.Length });
        }

        return new Tensors.NullableTensor<T>(
            Tensor.Create(data, new nint[] { data.Length }),
            nullMaskTensor);
    }

    /// <summary>
    /// Attempts to get a read-only span over the column data.
    /// Returns true when the column has no null values; false otherwise.
    /// When false, use <see cref="CopyTo(System.Span{T}, T)"/> with a fill value instead.
    /// </summary>
    /// <remarks>
    /// The span is a genuine zero-copy view over the underlying storage array.
    /// Returns <see cref="ReadOnlySpan{T}"/> (not <see cref="Span{T}"/>) to preserve
    /// column immutability. This diverges from BCL's <c>Tensor&lt;T&gt;.TryGetSpan</c>
    /// which returns a mutable <see cref="Span{T}"/>.
    /// </remarks>
    /// <param name="span">When this method returns, contains the read-only span if successful</param>
    /// <returns>true if a span was obtained (no nulls); false if nulls are present</returns>
    public bool TryGetSpan(out ReadOnlySpan<T> span)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return storage.TryGetSpan(out span);
    }

    /// <summary>
    /// Copies column data into the destination span, replacing nulls with <paramref name="fillValue"/>.
    /// </summary>
    /// <param name="destination">The destination span. Must have length >= <see cref="Length"/>.</param>
    /// <param name="fillValue">The value to write in place of nulls.</param>
    /// <exception cref="ArgumentException">Thrown when destination is shorter than column length.</exception>
    public void CopyTo(Span<T> destination, T fillValue)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (destination.Length < Length)
            throw new ArgumentException($"Destination span length ({destination.Length}) must be at least column length ({Length})", nameof(destination));

        var rawSpan = storage.AsSpan();
        rawSpan.CopyTo(destination);

        var nullMask = storage.NullMask;
        if (nullMask.Length > 0)
        {
            for (int i = 0; i < nullMask.Length; i++)
            {
                if (nullMask[i])
                    destination[i] = fillValue;
            }
        }
    }

    /// <summary>
    /// Copies column data into the destination span, replacing nulls with <paramref name="fillValue"/>,
    /// and writes the null mask into <paramref name="maskDestination"/>.
    /// </summary>
    /// <param name="destination">The destination span. Must have length >= <see cref="Length"/>.</param>
    /// <param name="fillValue">The value to write in place of nulls.</param>
    /// <param name="maskDestination">Span to receive the null mask. True = null position.</param>
    /// <exception cref="ArgumentException">Thrown when destination or maskDestination is shorter than column length.</exception>
    public void CopyTo(Span<T> destination, T fillValue, Span<bool> maskDestination)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (destination.Length < Length)
            throw new ArgumentException($"Destination span length ({destination.Length}) must be at least column length ({Length})", nameof(destination));

        if (maskDestination.Length < Length)
            throw new ArgumentException($"Mask destination length ({maskDestination.Length}) must be at least column length ({Length})", nameof(maskDestination));

        var rawSpan = storage.AsSpan();
        rawSpan.CopyTo(destination);

        var nullMask = storage.NullMask;
        if (nullMask.Length > 0)
        {
            for (int i = 0; i < nullMask.Length; i++)
            {
                if (nullMask[i])
                    destination[i] = fillValue;
            }

            nullMask.CopyTo(maskDestination);
        }
        else
        {
            maskDestination.Clear();
        }
    }

    /// <summary>
    /// Attempts to get the null mask as a read-only span.
    /// </summary>
    /// <param name="mask">When this method returns, contains the null mask span if successful</param>
    /// <returns>true if a non-empty null mask is available; false if the column has no nulls</returns>
    public bool TryGetNullMask(out ReadOnlySpan<bool> mask)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        mask = storage.NullMask;
        return mask.Length > 0;
    }

    /// <summary>
    /// Returns a new column with the same data but no null mask.
    /// Null positions are filled with default(T) (zero for numerics).
    /// When the column is already null-free, returns the same instance (no copy).
    /// </summary>
    public NivaraColumn<T> WithoutNulls()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (!HasNulls)
            return this;

        var data = new T[Length];
        CopyTo(data.AsSpan(), default(T)!);
        return new NivaraColumn<T>(
            ColumnStorageFactory.CreateFromOwnedArray(data, nullMask: null));
    }

    // Arithmetic Operations

    /// <summary>
    /// Multiplies all elements in the column by a scalar value.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by</param>
    /// <returns>A new column with all elements multiplied by the scalar</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Multiply(T scalar)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarMultiplication", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => multiplyTensorPrimitive(span, scalar, destination));
        }

        return multiplyVectorized(scalar);
    }

    /// <summary>
    /// Divides all elements in the column by a scalar value.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="divisor">The scalar value to divide each element by</param>
    /// <returns>A new column with element-wise division results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Divide(T divisor)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarDivision", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => divideTensorPrimitive(span, divisor, destination));
        }

        return divideVectorized(divisor);
    }

    /// <summary>
    /// Adds corresponding elements of two columns together.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="other">The column to add to this column</param>
    /// <returns>A new column with element-wise addition results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Add(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "addition");
        validateTypeSupportsOperation("arithmetic");

        if (canApplyChunked(other))
        {
            recordKernel("ElementwiseAddition", HasNulls || other.HasNulls);
            return applyChunkedBinary(other, addTensorPrimitive);
        }

        return addVectorized(other);
    }

    /// <summary>
    /// Adds a scalar value to all elements in the column.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="scalar">The scalar value to add to each element</param>
    /// <returns>A new column with element-wise addition results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Add(T scalar)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarAddition", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => addTensorPrimitive(span, scalar, destination));
        }

        return addVectorized(scalar);
    }

    /// <summary>
    /// Multiplies corresponding elements of two columns together.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="other">The column to multiply with this column</param>
    /// <returns>A new column with element-wise multiplication results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Multiply(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "multiplication");
        validateTypeSupportsOperation("arithmetic");

        if (canApplyChunked(other))
            return applyChunkedBinary(other, multiplyTensorPrimitive);

        return multiplyVectorized(other);
    }

    /// <summary>
    /// Subtracts corresponding elements of another column from this column.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="other">The column to subtract from this column</param>
    /// <returns>A new column with element-wise subtraction results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Subtract(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "subtraction");
        validateTypeSupportsOperation("arithmetic");

        if (canApplyChunked(other))
            return applyChunkedBinary(other, subtractTensorPrimitive);

        return applyElementwiseBinary(other, subtractTensorPrimitive);
    }

    /// <summary>
    /// Subtracts a scalar value from all elements in the column.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="scalar">The scalar value to subtract from each element</param>
    /// <returns>A new column with element-wise subtraction results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Subtract(T scalar)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarSubtraction", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => subtractTensorPrimitive(span, scalar, destination));
        }

        return subtractVectorized(scalar);
    }

    /// <summary>
    /// Subtracts all elements in the column from a scalar value.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="scalar">The scalar value each element is subtracted from</param>
    /// <returns>A new column with element-wise subtraction results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> SubtractFrom(T scalar)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarSubtractionFrom", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => subtractFromTensorPrimitive(scalar, span, destination));
        }

        return subtractFromVectorized(scalar);
    }

    /// <summary>
    /// Divides corresponding elements of another column into this column.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="other">The column to divide this column by</param>
    /// <returns>A new column with element-wise division results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> Divide(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "division");
        validateTypeSupportsOperation("arithmetic");

        if (canApplyChunked(other))
            return applyChunkedBinary(other, divideTensorPrimitive);

        return applyElementwiseBinary(other, divideTensorPrimitive);
    }

    /// <summary>
    /// Divides all elements in the column by a scalar value.
    /// Only supported for numeric types that implement INumber&lt;T&gt;.
    /// </summary>
    /// <param name="divisor">The scalar value to divide each element by</param>
    /// <returns>A new column with element-wise division results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support arithmetic operations</exception>
    public NivaraColumn<T> DivideBy(T divisor)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("arithmetic");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarDivisionBy", HasNulls);
            return applyChunkedScalar(chunked, (span, destination) => divideByTensorPrimitive(divisor, span, destination));
        }

        return divideByVectorized(divisor);
    }

    /// <summary>
    /// Operator overload for element-wise addition
    /// </summary>
    public static NivaraColumn<T> operator +(NivaraColumn<T> left, NivaraColumn<T> right)
        => left.Add(right);

    /// <summary>
    /// Operator overload for scalar addition
    /// </summary>
    public static NivaraColumn<T> operator +(NivaraColumn<T> column, T scalar)
        => column.Add(scalar);

    /// <summary>
    /// Operator overload for scalar addition (commutative)
    /// </summary>
    public static NivaraColumn<T> operator +(T scalar, NivaraColumn<T> column)
        => column.Add(scalar);

    /// <summary>
    /// Operator overload for element-wise subtraction
    /// </summary>
    public static NivaraColumn<T> operator -(NivaraColumn<T> left, NivaraColumn<T> right)
        => left.Subtract(right);

    /// <summary>
    /// Operator overload for scalar subtraction
    /// </summary>
    public static NivaraColumn<T> operator -(NivaraColumn<T> column, T scalar)
        => column.Subtract(scalar);

    /// <summary>
    /// Operator overload for scalar subtraction (scalar minus column)
    /// </summary>
    public static NivaraColumn<T> operator -(T scalar, NivaraColumn<T> column)
        => column.SubtractFrom(scalar);

    /// <summary>
    /// Operator overload for scalar multiplication
    /// </summary>
    public static NivaraColumn<T> operator *(NivaraColumn<T> column, T scalar)
        => column.Multiply(scalar);

    /// <summary>
    /// Operator overload for scalar multiplication (commutative)
    /// </summary>
    public static NivaraColumn<T> operator *(T scalar, NivaraColumn<T> column)
        => column.Multiply(scalar);

    /// <summary>
    /// Operator overload for element-wise multiplication
    /// </summary>
    public static NivaraColumn<T> operator *(NivaraColumn<T> left, NivaraColumn<T> right)
        => left.Multiply(right);

    /// <summary>
    /// Operator overload for element-wise division
    /// </summary>
    public static NivaraColumn<T> operator /(NivaraColumn<T> left, NivaraColumn<T> right)
        => left.Divide(right);

    /// <summary>
    /// Operator overload for scalar division
    /// </summary>
    public static NivaraColumn<T> operator /(NivaraColumn<T> column, T scalar)
        => column.Divide(scalar);

    /// <summary>
    /// Operator overload for scalar division (scalar divided by column)
    /// </summary>
    public static NivaraColumn<T> operator /(T scalar, NivaraColumn<T> column)
        => column.DivideBy(scalar);

    // Comparison Operations

    /// <summary>
    /// Compares all elements in the column to a scalar value for equality.
    /// Returns a boolean column indicating comparison results.
    /// Element-wise comparison: not structural equality (see <see cref="Equals(object)"/>).
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    public NivaraColumn<bool> EqualTo(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        {
            recordKernel("ScalarEquals", HasNulls);
            return applyChunkedScalarCompare(chunked, (span, destination) => equalsTensorPrimitive(span, value, destination));
        }

        if (storage.IsVectorizable)
        {
            return equalsVectorized(value);
        }
        else
        {
            return equalsScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for equality.
    /// Returns a boolean column indicating comparison results.
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    public NivaraColumn<bool> EqualTo(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "equality comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, equalsTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return equalsVectorized(other);
        }
        else
        {
            return equalsScalar(other);
        }
    }

    /// <summary>
    /// Compares all elements in the column to a scalar value for inequality.
    /// Returns a boolean column indicating comparison results.
    /// Element-wise comparison: not structural equality (see <see cref="Equals(object)"/>).
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    public NivaraColumn<bool> NotEqualTo(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
            return applyChunkedScalarCompare(chunked, (span, destination) => notEqualsTensorPrimitive(span, value, destination));

        if (storage.IsVectorizable)
        {
            return notEqualsVectorized(value);
        }
        else
        {
            return notEqualsScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for inequality.
    /// Returns a boolean column indicating comparison results.
    /// Element-wise comparison: not structural equality (see <see cref="Equals(object)"/>).
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    public NivaraColumn<bool> NotEqualTo(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        validateCompatibleLength(other, "inequality comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, notEqualsTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return notEqualsVectorized(other);
        }
        else
        {
            return notEqualsScalar(other);
        }
    }

    /// <summary>
    /// Compares all elements in the column to a scalar value for greater than or equal.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> GreaterThanOrEqual(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        validateTypeSupportsOperation("comparison");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
            return applyChunkedScalarCompare(chunked, (span, destination) => greaterThanOrEqualTensorPrimitive(span, value, destination));

        if (storage.IsVectorizable)
        {
            return greaterThanOrEqualVectorized(value);
        }
        else
        {
            return greaterThanOrEqualScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for greater than or equal.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> GreaterThanOrEqual(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        validateCompatibleLength(other, "greater than or equal comparison");
        validateTypeSupportsOperation("comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, greaterThanOrEqualTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return greaterThanOrEqualVectorized(other);
        }
        else
        {
            return greaterThanOrEqualScalar(other);
        }
    }

    /// <summary>
    /// Compares all elements in the column to a scalar value for less than or equal.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> LessThanOrEqual(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        validateTypeSupportsOperation("comparison");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
            return applyChunkedScalarCompare(chunked, (span, destination) => lessThanOrEqualTensorPrimitive(span, value, destination));

        if (storage.IsVectorizable)
        {
            return lessThanOrEqualVectorized(value);
        }
        else
        {
            return lessThanOrEqualScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for less than or equal.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> LessThanOrEqual(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        validateCompatibleLength(other, "less than or equal comparison");
        validateTypeSupportsOperation("comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, lessThanOrEqualTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return lessThanOrEqualVectorized(other);
        }
        else
        {
            return lessThanOrEqualScalar(other);
        }
    }

    /// <summary>
    /// Compares all elements in the column to a scalar value for greater than.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> GreaterThan(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("comparison");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
            return applyChunkedScalarCompare(chunked, (span, destination) => greaterThanTensorPrimitive(span, value, destination));

        if (storage.IsVectorizable)
        {
            return greaterThanVectorized(value);
        }
        else
        {
            return greaterThanScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for greater than.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> GreaterThan(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "greater than comparison");
        validateTypeSupportsOperation("comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, greaterThanTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return greaterThanVectorized(other);
        }
        else
        {
            return greaterThanScalar(other);
        }
    }

    /// <summary>
    /// Compares all elements in the column to a scalar value for less than.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="value">The scalar value to compare against</param>
    /// <returns>A new boolean column with comparison results</returns>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> LessThan(T value)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Use centralized validation
        validateTypeSupportsOperation("comparison");

        if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
            return applyChunkedScalarCompare(chunked, (span, destination) => lessThanTensorPrimitive(span, value, destination));

        if (storage.IsVectorizable)
        {
            return lessThanVectorized(value);
        }
        else
        {
            return lessThanScalar(value);
        }
    }

    /// <summary>
    /// Compares corresponding elements of two columns for less than.
    /// Only supported for comparable types.
    /// </summary>
    /// <param name="other">The column to compare against</param>
    /// <returns>A new boolean column with element-wise comparison results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    /// <exception cref="InvalidOperationException">Thrown when T does not support comparison operations</exception>
    public NivaraColumn<bool> LessThan(NivaraColumn<T> other)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (other.disposed)
            throw new ObjectDisposedException(nameof(other));

        // Use centralized validation
        validateCompatibleLength(other, "less than comparison");
        validateTypeSupportsOperation("comparison");

        if (canApplyChunked(other))
            return applyChunkedCompare(other, lessThanTensorPrimitive);

        if (storage.IsVectorizable && other.storage.IsVectorizable)
        {
            return lessThanVectorized(other);
        }
        else
        {
            return lessThanScalar(other);
        }
    }

    // Null Handling Methods

    /// <summary>
    /// Gets the number of null values in the column
    /// </summary>
    /// <returns>The count of null values</returns>
    public int NullCount
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);

            if (!HasNulls)
                return 0;

            var nullMask = storage.NullMask;
            int count = 0;
            for (int i = 0; i < nullMask.Length; i++)
            {
                if (nullMask[i])
                    count++;
            }
            return count;
        }
    }

    /// <summary>
    /// Gets the indices of all null values in the column
    /// </summary>
    /// <returns>An array of indices where null values are located</returns>
    public int[] GetNullIndices()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (!HasNulls)
            return Array.Empty<int>();

        var nullMask = storage.NullMask;
        var indices = new List<int>();

        for (int i = 0; i < nullMask.Length; i++)
        {
            if (nullMask[i])
                indices.Add(i);
        }

        return indices.ToArray();
    }

    /// <summary>
    /// Creates a new column with all null values replaced by the specified value
    /// </summary>
    /// <param name="fillValue">The value to use for replacing nulls</param>
    /// <returns>A new column with nulls filled</returns>
    /// <exception cref="ArgumentNullException">Thrown when fillValue is null for reference types</exception>
    public NivaraColumn<T> FillNull(T fillValue)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Enhanced validation with clear error messages for reference types
        if (!typeof(T).IsValueType && fillValue == null)
            throw new ArgumentNullException(nameof(fillValue), $"Fill value cannot be null for reference type {typeof(T).Name}. Provide a non-null value to replace null entries.");

        // If no nulls, return a copy of the current column
        if (!HasNulls)
        {
            return Slice(0, Length);
        }

        // Create new data array with nulls filled
        var nullMask = storage.NullMask;
        var newData = new T[Length];

        for (int i = 0; i < Length; i++)
        {
            if (nullMask[i])
            {
                newData[i] = fillValue;
            }
            else
            {
                newData[i] = storage[i];
            }
        }

        // Create storage without null mask since all nulls are filled
        var newStorage = createStorage(newData.AsSpan());
        return new NivaraColumn<T>(newStorage);
    }

    // Transformation Operations

    /// <summary>
    /// Applies a transformation function to each element in the column.
    /// Creates a new column with the transformed values while preserving null semantics.
    /// </summary>
    /// <typeparam name="TResult">The type of the result column</typeparam>
    /// <param name="transform">The transformation function to apply to each element</param>
    /// <returns>A new column with transformed values</returns>
    /// <exception cref="ArgumentNullException">Thrown when transform is null</exception>
    /// <exception cref="InvalidOperationException">Thrown when transformation throws an exception</exception>
    public NivaraColumn<TResult> Transform<TResult>(Func<T, TResult> transform)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (transform == null)
            throw new ArgumentNullException(nameof(transform));

        var result = new TResult[Length];
        var resultNullMask = new bool[Length];
        bool hasResultNulls = false;

        // Apply transformation with proper null handling
        for (int i = 0; i < Length; i++)
        {
            if (IsNull(i))
            {
                // Null values remain null in the result
                result[i] = default(TResult)!;
                resultNullMask[i] = true;
                hasResultNulls = true;
            }
            else
            {
                try
                {
                    var transformedValue = transform(storage[i]);

                    // Check if the transformed value is null for reference types
                    if (!typeof(TResult).IsValueType && transformedValue == null)
                    {
                        result[i] = default(TResult)!;
                        resultNullMask[i] = true;
                        hasResultNulls = true;
                    }
                    else
                    {
                        result[i] = transformedValue;
                        resultNullMask[i] = false;
                    }
                }
                catch (Exception ex)
                {
                    throw new InvalidOperationException(
                        $"Transformation function threw an exception at index {i}. " +
                        $"Input value: {storage[i]}, Exception: {ex.Message}", ex);
                }
            }
        }

        // Create result column with appropriate null mask
        ReadOnlyMemory<bool>? finalNullMask = hasResultNulls ? new ReadOnlyMemory<bool>(resultNullMask) : null;

        if (typeof(TResult).IsValueType)
        {
            // For value types, use CreateFromSpans when there are nulls
            if (hasResultNulls)
            {
                return NivaraColumn<TResult>.CreateFromSpans(result, resultNullMask);
            }
            else
            {
                return NivaraColumn.Create(result);
            }
        }
        else
        {
            // For reference types, use Create
            return NivaraColumn.Create(result);
        }
    }

    /// <summary>
    /// Applies a transformation function to each non-null element in the column.
    /// Null values are preserved as null in the result without applying the transformation.
    /// </summary>
    /// <typeparam name="TResult">The type of the result column</typeparam>
    /// <param name="transform">The transformation function to apply to non-null elements</param>
    /// <returns>A new column with transformed values</returns>
    /// <exception cref="ArgumentNullException">Thrown when transform is null</exception>
    /// <exception cref="InvalidOperationException">Thrown when transformation throws an exception</exception>
    public NivaraColumn<TResult> TransformNonNull<TResult>(Func<T, TResult> transform)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (transform == null)
            throw new ArgumentNullException(nameof(transform));

        var result = new TResult[Length];
        var resultNullMask = new bool[Length];
        bool hasResultNulls = false;

        // Apply transformation only to non-null values
        for (int i = 0; i < Length; i++)
        {
            if (IsNull(i))
            {
                // Preserve null values without transformation
                result[i] = default(TResult)!;
                resultNullMask[i] = true;
                hasResultNulls = true;
            }
            else
            {
                try
                {
                    var transformedValue = transform(storage[i]);

                    // Check if the transformed value is null for reference types
                    if (!typeof(TResult).IsValueType && transformedValue == null)
                    {
                        result[i] = default(TResult)!;
                        resultNullMask[i] = true;
                        hasResultNulls = true;
                    }
                    else
                    {
                        result[i] = transformedValue;
                        resultNullMask[i] = false;
                    }
                }
                catch (Exception ex)
                {
                    throw new InvalidOperationException(
                        $"Transformation function threw an exception at index {i}. " +
                        $"Input value: {storage[i]}, Exception: {ex.Message}", ex);
                }
            }
        }

        // Create result column with appropriate null mask
        if (typeof(TResult).IsValueType)
        {
            // For value types, use CreateFromSpans when there are nulls
            if (hasResultNulls)
            {
                return NivaraColumn<TResult>.CreateFromSpans(result, resultNullMask);
            }
            else
            {
                return NivaraColumn.Create(result);
            }
        }
        else
        {
            // For reference types, use Create
            return NivaraColumn.Create(result);
        }
    }

    /// <summary>
    /// Projects each element of the column into a new form (LINQ-compatible alias for Transform).
    /// </summary>
    /// <typeparam name="TResult">The type of the result column</typeparam>
    /// <param name="selector">A transform function to apply to each element</param>
    /// <returns>A new column with transformed values</returns>
    /// <exception cref="ArgumentNullException">Thrown when selector is null</exception>
    public NivaraColumn<TResult> Select<TResult>(Func<T, TResult> selector)
    {
        return Transform(selector);
    }

    /// <summary>
    /// Applies a specified function to the corresponding elements of two columns,
    /// producing a new column of the results. Null in either column produces null in the result.
    /// </summary>
    /// <typeparam name="T2">The type of elements in the second column</typeparam>
    /// <typeparam name="TResult">The type of elements in the result column</typeparam>
    /// <param name="other">The second column to combine with this column</param>
    /// <param name="combine">The function to apply to corresponding element pairs</param>
    /// <returns>A new column with the combined results</returns>
    /// <exception cref="ArgumentNullException">Thrown when other or combine is null</exception>
    /// <exception cref="ArgumentException">Thrown when columns have different lengths</exception>
    public NivaraColumn<TResult> Zip<T2, TResult>(NivaraColumn<T2> other, Func<T, T2, TResult> combine)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        ArgumentNullException.ThrowIfNull(other);
        ArgumentNullException.ThrowIfNull(combine);

        if (other.Length != Length)
            throw new ArgumentException($"Columns must have the same length for Zip. Left: {Length}, Right: {other.Length}");

        TResult[]? pooledResultBuffer = null;
        bool[]? pooledNullMaskBuffer = null;
        try
        {
            var resultBuffer = Length >= 1024
                ? (pooledResultBuffer = ArrayPool<TResult>.Shared.Rent(Length))
                : new TResult[Length];
            var nullMaskBuffer = Length >= 1024
                ? (pooledNullMaskBuffer = ArrayPool<bool>.Shared.Rent(Length))
                : new bool[Length];
            bool hasResultNulls = false;

            for (int i = 0; i < Length; i++)
            {
                if (IsNull(i) || other.IsNull(i))
                {
                    nullMaskBuffer[i] = true;
                    hasResultNulls = true;
                    resultBuffer[i] = default!;
                }
                else
                {
                    nullMaskBuffer[i] = false;
                    resultBuffer[i] = combine(this[i], other[i]);
                }
            }

            if (hasResultNulls)
                return NivaraColumn<TResult>.CreateFromSpans(
                    resultBuffer.AsSpan(0, Length),
                    nullMaskBuffer.AsSpan(0, Length));

            var result = new TResult[Length];
            Array.Copy(resultBuffer, result, Length);
            return NivaraColumn.Create(result);
        }
        finally
        {
            if (pooledResultBuffer != null)
                ArrayPool<TResult>.Shared.Return(pooledResultBuffer, clearArray: true);
            if (pooledNullMaskBuffer != null)
                ArrayPool<bool>.Shared.Return(pooledNullMaskBuffer, clearArray: true);
        }
    }

    /// <summary>
    /// Creates a new column with null values filled using forward fill strategy.
    /// Each null value is replaced with the last non-null value that appeared before it.
    /// </summary>
    /// <returns>A new column with nulls forward-filled</returns>
    /// <exception cref="InvalidOperationException">Thrown when the first element is null (no value to forward fill)</exception>
    public NivaraColumn<T> FillNullForward()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Validate that the column is not empty
        validateNotEmpty();

        // If no nulls, return a copy of the current column
        if (!HasNulls)
        {
            return Slice(0, Length);
        }

        var nullMask = storage.NullMask;
        var newData = new T[Length];
        T? lastValidValue = default;
        bool hasValidValue = false;

        for (int i = 0; i < Length; i++)
        {
            if (nullMask[i])
            {
                if (!hasValidValue)
                    throw new InvalidOperationException($"Cannot forward fill: null value at index {i} has no preceding non-null value. Consider using FillNull() with a default value instead.");

                newData[i] = lastValidValue!;
            }
            else
            {
                var currentValue = storage[i];
                newData[i] = currentValue;
                lastValidValue = currentValue;
                hasValidValue = true;
            }
        }

        // Create storage without null mask since all nulls are filled
        var newStorage = createStorage(newData.AsSpan());
        return new NivaraColumn<T>(newStorage);
    }

    /// <summary>
    /// Creates a new column with null values filled using backward fill strategy.
    /// Each null value is replaced with the next non-null value that appears after it.
    /// </summary>
    /// <returns>A new column with nulls backward-filled</returns>
    /// <exception cref="InvalidOperationException">Thrown when the last element is null (no value to backward fill)</exception>
    public NivaraColumn<T> FillNullBackward()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // Validate that the column is not empty
        validateNotEmpty();

        // If no nulls, return a copy of the current column
        if (!HasNulls)
        {
            return Slice(0, Length);
        }

        var nullMask = storage.NullMask;
        var newData = new T[Length];
        T? nextValidValue = default;
        bool hasValidValue = false;

        // Process backwards to find next valid values
        for (int i = Length - 1; i >= 0; i--)
        {
            if (nullMask[i])
            {
                if (!hasValidValue)
                    throw new InvalidOperationException($"Cannot backward fill: null value at index {i} has no following non-null value. Consider using FillNull() with a default value instead.");

                newData[i] = nextValidValue!;
            }
            else
            {
                var currentValue = storage[i];
                newData[i] = currentValue;
                nextValidValue = currentValue;
                hasValidValue = true;
            }
        }

        // Create storage without null mask since all nulls are filled
        var newStorage = createStorage(newData.AsSpan());
        return new NivaraColumn<T>(newStorage);
    }

    /// <summary>
    /// Creates a new column containing only the non-null values from this column
    /// </summary>
    /// <returns>A new column with all null values removed</returns>
    public NivaraColumn<T> DropNulls()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        // If no nulls, return a copy of the current column
        if (!HasNulls)
        {
            return Slice(0, Length);
        }

        var nullMask = storage.NullMask;
        var nonNullValues = new List<T>();

        for (int i = 0; i < Length; i++)
        {
            if (!nullMask[i])
            {
                nonNullValues.Add(storage[i]);
            }
        }

        // Create storage without null mask since all nulls are removed
        var newStorage = createStorage(nonNullValues.ToArray().AsSpan());
        return new NivaraColumn<T>(newStorage);
    }

    /// <summary>
    /// Converts the column to an array
    /// </summary>
    /// <returns>An array containing all values from the column</returns>
    public T[] ToArray()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        var result = new T[Length];
        for (int i = 0; i < Length; i++)
        {
            result[i] = storage[i];
        }
        return result;
    }

    /// <summary>
    /// Determines whether this column is structurally equal to another column.
    /// </summary>
    public bool Equals(NivaraColumn<T>? other)
    {
        if (other is null)
            return false;

        ObjectDisposedException.ThrowIf(disposed, this);
        ObjectDisposedException.ThrowIf(other.disposed, other);

        return ContentEquals(other);
    }

    /// <summary>
    /// Determines whether this column is structurally equal to the specified object.
    /// </summary>
    public override bool Equals(object? obj)
    {
        if (obj is NivaraColumn<T> other)
            return Equals(other);

        return false;
    }

    /// <summary>
    /// Returns a hash code for this column's contents.
    /// </summary>
    public override int GetHashCode()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return ContentHashCode();
    }

    /// <summary>
    /// Structural equality operator for columns.
    /// </summary>
    public static bool operator ==(NivaraColumn<T>? left, NivaraColumn<T>? right)
    {
        if (ReferenceEquals(left, right))
            return true;

        if (left is null || right is null)
            return false;

        return left.Equals(right);
    }

    /// <summary>
    /// Structural inequality operator for columns.
    /// </summary>
    public static bool operator !=(NivaraColumn<T>? left, NivaraColumn<T>? right)
    {
        return !(left == right);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (!disposed)
        {
            storage?.Dispose();
            disposed = true;
        }
    }
}
