# Agent Code Examples

Code patterns for AI agents when generating tensor-aware code in Nivara.

## Zero-copy tensor kernel (safe path)

<!-- gate
locals: NivaraColumn<float> column = NivaraColumn.Create(new[] { 1f, 2f, 3f }); Span<float> otherSpan = new[] { 1f, 1f, 1f }; Span<float> destinationSpan = new float[3];
-->
```csharp
// Precondition: column.HasNulls == false - TryGetSpan returns false otherwise.
column.TryGetSpan(out ReadOnlySpan<float> span);   // zero-copy read-only view

// Hand the span straight to a kernel - no ColumnStorage round-trip.
TensorPrimitives.Add(span, otherSpan, destinationSpan);
```

## Safe tensor creation from nullable values

<!-- gate
mode: GenericLocal
locals: int len = 4; T?[] values = new T?[] { null, null, null, null }; bool hasNulls = true;
-->
```csharp
var data = new T[len];
var nullMask = new bool[len];
for (int i=0;i<len;i++) {
  if (values[i].HasValue) data[i] = values[i].Value; else { data[i] = default; nullMask[i] = true; }
}
var tensor = Tensor.Create(data, new nint[] { len });
var nullTensor = hasNulls ? Tensor.Create(nullMask, new nint[] { len }) : null;
```

## Null handling test pattern

<!-- gate
mode: MemberDecl
-->
```csharp
[Test]
public void NullMaskMaintenance_ArithmeticOperations_PreservesNullPositions()
{
    var testCases = new[] { new int?[] { 1, null, 3 } };
    foreach (var values in testCases)
    {
        var column = NivaraColumn.CreateFromNullable(values);
        var result = column.Multiply(5);
        for (int i = 0; i < values.Length; i++)
            Assert.That(result.IsNull(i), Is.EqualTo(values[i] == null));
    }
}
```



## Save and load .nvz frames

```text
NivaraFrame frame = NivaraFrame.Create(("A", NivaraColumn.Create(new[] { 1, 2, 3 })));
frame.SaveNivara("data.nvz");
NivaraFrame loaded = NivaraFrameNvzExtensions.LoadNivara("data.nvz");
QueryFrame scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame("data.nvz");
```

An eager `LoadNivara` of two or more row groups keeps groups longer than 10,000 rows as chunks. Groups that sum to 10,000 rows or fewer may come back as one column. That is the concat coalesce cap, not a failed read. `TryGetSpan` returns false on that chunked column until something materialises it. Indexers still return the values. A scan's first chunk is still only the first row group.

The same rule applies to an eager `NivaraParquetReader.ReadParquet` of a file written with `RowGroupSize` above 10,000. Parquet pages are still decoded. The assembly after that decode no longer copies every element into one array. `TryGetSpan` is false for the same reason. Writing that chunked column back to Parquet copies each chunk span and does not materialise the source.

## Save and load .npz frames (interop)

```text
NivaraFrame frame = NivaraFrame.Create(
    ("Id", NivaraColumn.Create(new[] { 1, 2, 3 })),
    ("Score", NivaraColumn.CreateFromNullable(new double?[] { 1.0, null, 3.0 })));

// Numeric frame/column round-trip (BCL ZipArchive + .npy; no third-party deps).
frame.SaveNpz("data.npz");
NivaraFrame loaded = NivaraFrameNpzExtensions.LoadNpz("data.npz");

// Null semantics round-trip via a null-mask sidecar entry (<col>.__nullmask__.npy)
// and __schema__.json (column names/order/type codes/nullability). Unsupported or
// lossy cases (non-numeric/string types, big-endian, Fortran order, non-1D shapes)
// throw clear errors.
```
