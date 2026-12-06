using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
public sealed class ParquetNullableValueTypeRoundTripTests
{
    [Test]
    public void RoundTrip_NullableIntColumn_PreservesNullMaskAndValues()
    {
        var values = new int?[] { 1, null, 3, null, 5, int.MinValue, int.MaxValue };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableDoubleColumn_PreservesNullMaskAndValues()
    {
        var values = new double?[] { 1.5, null, -3.25, null, double.Epsilon, double.MaxValue };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableDateTimeColumn_PreservesNullMaskAndValues()
    {
        var values = new DateTime?[]
        {
            new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc),
            null,
            new DateTime(2024, 6, 15, 12, 30, 45, DateTimeKind.Utc),
            null,
            new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc)
        };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableLongColumn_PreservesNullMaskAndValues()
    {
        var values = new long?[] { 10L, null, -20L, long.MinValue, null, long.MaxValue };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableFloatColumn_PreservesNullMaskAndValues()
    {
        var values = new float?[] { 1.0f, null, -2.5f, float.MinValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableBoolColumn_PreservesNullMaskAndValues()
    {
        var values = new bool?[] { true, null, false, null, true };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableDecimalColumn_PreservesNullMaskAndValues()
    {
        var values = new decimal?[] { 1.10m, null, -2.20m, 123456789.123456789m, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableByteColumn_PreservesNullMaskAndValues()
    {
        var values = new byte?[] { 0, null, 255, 42, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableShortColumn_PreservesNullMaskAndValues()
    {
        var values = new short?[] { short.MinValue, null, 0, short.MaxValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableUIntColumn_PreservesNullMaskAndValues()
    {
        var values = new uint?[] { 0u, null, 42u, uint.MaxValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableULongColumn_PreservesNullMaskAndValues()
    {
        var values = new ulong?[] { 0UL, null, 42UL, ulong.MaxValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableUShortColumn_PreservesNullMaskAndValues()
    {
        var values = new ushort?[] { 0, null, 42, ushort.MaxValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NullableSByteColumn_PreservesNullMaskAndValues()
    {
        var values = new sbyte?[] { sbyte.MinValue, null, 0, sbyte.MaxValue, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_AllNullNullableIntColumn_PreservesNullMask()
    {
        var values = new int?[] { null, null, null, null };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));

        using var result = WriteThenRead(frame);

        AssertNullableColumn(result, "Values", values);
    }

    [Test]
    public void RoundTrip_NonNullValueTypeColumn_StaysNonNull()
    {
        var frame = NivaraFrame.Create(("Values", NivaraColumn<int>.Create([1, 2, 3, 4])));
        var tempFile = Path.GetTempFileName();
        try
        {
            frame.ToParquet(tempFile);
            using var result = NivaraFrameIOExtensions.LoadParquet(tempFile);

            var column = result.GetColumn<int>("Values");
            Assert.That(column.Length, Is.EqualTo(4));
            Assert.That(column.HasNulls, Is.False);
            Assert.That(column[0], Is.EqualTo(1));
            Assert.That(column[1], Is.EqualTo(2));
            Assert.That(column[2], Is.EqualTo(3));
            Assert.That(column[3], Is.EqualTo(4));
        }
        finally
        {
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void RoundTrip_NullableStringColumn_PreservesNulls()
    {
        var values = new string[] { "a", null!, "c", null!, "e" };
        var frame = NivaraFrame.Create(("Values", NivaraColumn<string>.Create(values)));

        using var result = WriteThenRead(frame);

        var column = result.GetColumn<string>("Values");
        Assert.That(column.Length, Is.EqualTo(values.Length));
        Assert.That(column.HasNulls, Is.True);
        for (int i = 0; i < values.Length; i++)
        {
            Assert.That(column.IsNull(i), Is.EqualTo(values[i] is null), $"Null mismatch at index {i}");
            if (values[i] is not null)
                Assert.That(column[i], Is.EqualTo(values[i]), $"Value mismatch at index {i}");
        }
    }

    [Test]
    public void RoundTrip_NullableIntColumn_ScanPath_PreservesNullMaskAndValues()
    {
        var values = new int?[] { 10, null, 30, null, 50 };
        var frame = NivaraFrame.Create(("Values", NivaraColumnFactory.CreateFromNullable(values)));
        var tempFile = Path.GetTempFileName();

        try
        {
            frame.ToParquet(tempFile);

            var chunks = new List<NivaraFrame>();
            foreach (var chunk in NivaraParquetReader.ReadParquetStreaming(tempFile))
                chunks.Add(chunk);

            Assert.That(chunks.Count, Is.GreaterThan(0));

            var totalRows = chunks.Sum(c => c.RowCount);
            Assert.That(totalRows, Is.EqualTo(values.Length));

            var row = 0;
            foreach (var chunk in chunks)
            {
                using (chunk)
                {
                    var column = chunk.GetColumn<int>("Values");
                    for (int i = 0; i < chunk.RowCount; i++)
                    {
                        Assert.That(column.IsNull(i), Is.EqualTo(values[row] is null), $"Null mismatch at index {row}");
                        if (values[row] is not null)
                            Assert.That(column[i], Is.EqualTo(values[row]), $"Value mismatch at index {row}");
                        row++;
                    }
                }
            }
        }
        finally
        {
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    private static NivaraFrame WriteThenRead(NivaraFrame frame)
    {
        var tempFile = Path.GetTempFileName();
        try
        {
            frame.ToParquet(tempFile);
            return NivaraFrameIOExtensions.LoadParquet(tempFile);
        }
        finally
        {
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    private static void AssertNullableColumn<T>(NivaraFrame frame, string columnName, T?[] expected)
        where T : struct
    {
        var column = frame.GetColumn<T>(columnName);
        Assert.That(column.Length, Is.EqualTo(expected.Length), "Length mismatch");
        Assert.That(column.HasNulls, Is.EqualTo(expected.Any(v => v is null)), "HasNulls mismatch");

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.That(column.IsNull(i), Is.EqualTo(expected[i] is null), $"Null mismatch at index {i}");
            if (expected[i] is not null)
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value), $"Value mismatch at index {i}");
        }
    }
}
