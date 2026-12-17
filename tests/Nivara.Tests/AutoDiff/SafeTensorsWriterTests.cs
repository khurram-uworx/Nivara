using Nivara.AI;
using Nivara.IO;
using NUnit.Framework;
using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using System.Text.Json;

namespace Nivara.Tests.AutoDiff;

/// <summary>
/// Round-trip and validation coverage for <see cref="SafeTensorsWriter"/>.
/// </summary>
[TestFixture]
public class SafeTensorsWriterTests
{
    static string TempPath() => Path.Combine(Path.GetTempPath(), $"nivara-st-write-{Guid.NewGuid():N}.safetensors");

    static void WithTempFile(Action<string> action)
    {
        string path = TempPath();
        try
        {
            action(path);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    [Test]
    public void Write_F32_RoundTripsDataShapeAndDtype()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["w"] = ([1.5f, -2.0f, float.Epsilon, float.MaxValue], [2, 2]),
            };

            SafeTensorsWriter.Write(path, tensors);

            var read = SafeTensorsReader.Read(path);
            Assert.That(read["w"].Shape, Is.EqualTo(new[] { 2, 2 }));
            Assert.That(read["w"].Data, Is.EqualTo(new[] { 1.5f, -2.0f, float.Epsilon, float.MaxValue }));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["w"], Is.EqualTo("F32"));
        });
    }

    [Test]
    public void Write_I32_RoundTripsDataShapeAndDtype()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (int[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["ids"] = ([1, -2, 1024], [3]),
            };

            SafeTensorsWriter.Write(path, tensors);

            var read = SafeTensorsReader.Read<float>(path);
            Assert.That(read["ids"].Shape, Is.EqualTo(new[] { 3 }));
            Assert.That(read["ids"].Data, Is.EqualTo(new[] { 1f, -2f, 1024f }));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["ids"], Is.EqualTo("I32"));
        });
    }

    [Test]
    public void Write_I64_RoundTripsDataShapeAndDtype()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (long[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["ids"] = ([1L, -2L, 1_000_000_000L], [1, 3]),
            };

            SafeTensorsWriter.Write(path, tensors);

            var read = SafeTensorsReader.Read<float>(path);
            Assert.That(read["ids"].Shape, Is.EqualTo(new[] { 1, 3 }));
            Assert.That(read["ids"].Data, Is.EqualTo(new[] { 1f, -2f, 1_000_000_000f }));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["ids"], Is.EqualTo("I64"));
        });
    }

    [Test]
    public void Write_F16_RoundTripsDataShapeAndDtype()
    {
        WithTempFile(path =>
        {
            var values = new Half[] { (Half)1.5f, (Half)(-2.0f), Half.MaxValue };
            var tensors = new Dictionary<string, (Half[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["w"] = (values, [3]),
            };

            SafeTensorsWriter.Write(path, tensors);

            var read = SafeTensorsReader.Read<Half>(path);
            Assert.That(read["w"].Shape, Is.EqualTo(new[] { 3 }));
            Assert.That(read["w"].Data, Is.EqualTo(values));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["w"], Is.EqualTo("F16"));
        });
    }

    [Test]
    public void Write_BF16_RoundTripsDataShapeAndDtype()
    {
        WithTempFile(path =>
        {
            var values = new BFloat16[] { (BFloat16)1.5f, (BFloat16)(-2.0f), (BFloat16)0.125f };
            var tensors = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["w"] = (values, [3]),
            };

            SafeTensorsWriter.Write(path, tensors);

            var read = SafeTensorsReader.Read<BFloat16>(path);
            Assert.That(read["w"].Shape, Is.EqualTo(new[] { 3 }));
            Assert.That(read["w"].Data, Is.EqualTo(values));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["w"], Is.EqualTo("BF16"));
        });
    }

    [Test]
    public void Write_MixedInsertionOrder_ProducesDeterministicOrdinalLayout()
    {
        WithTempFile(pathA =>
        WithTempFile(pathB =>
        {
            var a = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["z_last"] = ([3f], [1]),
                ["a_first"] = ([1f], [1]),
                ["m_middle"] = ([2f], [1]),
            };
            var b = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["m_middle"] = ([2f], [1]),
                ["z_last"] = ([3f], [1]),
                ["a_first"] = ([1f], [1]),
            };

            SafeTensorsWriter.Write(pathA, a);
            SafeTensorsWriter.Write(pathB, b);

            Assert.That(File.ReadAllBytes(pathA), Is.EqualTo(File.ReadAllBytes(pathB)));

            var read = SafeTensorsReader.Read(pathA);
            Assert.That(read.Keys, Is.EqualTo(new[] { "a_first", "m_middle", "z_last" }));
            Assert.That(read["a_first"].Data, Is.EqualTo(new[] { 1f }));
            Assert.That(read["m_middle"].Data, Is.EqualTo(new[] { 2f }));
            Assert.That(read["z_last"].Data, Is.EqualTo(new[] { 3f }));
        }));
    }

    [Test]
    public void Write_EmptyTensorSet_WritesReadableEmptyBundle()
    {
        WithTempFile(path =>
        {
            SafeTensorsWriter.Write(path, new Dictionary<string, (float[] Data, int[] Shape)>());

            var read = SafeTensorsReader.Read(path);
            Assert.That(read, Is.Empty);
            Assert.That(SafeTensorsReader.ReadDtypes(path), Is.Empty);
        });
    }

    [Test]
    public void Write_DuplicateName_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new List<KeyValuePair<string, (float[] Data, int[] Shape)>>
            {
                new("dup", ([1f], [1])),
                new("dup", ([2f], [1])),
            };

            var ex = Assert.Throws<ArgumentException>(() =>
                SafeTensorsWriter.Write(path, new DuplicateKeyDictionary(tensors)));

            Assert.That(ex!.Message, Does.Contain("Duplicate tensor name"));
        });
    }

    [Test]
    public void Write_NullOrWhitespaceName_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                [" "] = ([1f], [1]),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));
            Assert.That(ex!.Message, Does.Contain("name"));
        });
    }

    [Test]
    public void Write_NullShape_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["t"] = ([1f], null!),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));
            Assert.That(ex!.Message, Does.Contain("null shape"));
        });
    }

    [Test]
    public void Write_NullData_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["t"] = (null!, [1]),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));
            Assert.That(ex!.Message, Does.Contain("null data"));
        });
    }

    [Test]
    public void Write_NegativeDimension_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["t"] = ([1f], [-1]),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));
            Assert.That(ex!.Message, Does.Contain("negative dimension"));
        });
    }

    [Test]
    public void Write_ShapeDataLengthMismatch_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["t"] = ([1f, 2f, 3f], [2, 2]),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));
            Assert.That(ex!.Message, Does.Contain("does not match data length"));
        });
    }

    [Test]
    public void Write_NullPath_ThrowsArgumentException()
    {
        var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
        Assert.Throws<ArgumentNullException>(() => SafeTensorsWriter.Write(null!, tensors));
    }

    [Test]
    public void Write_WhitespacePath_ThrowsArgumentException()
    {
        var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
        Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(" ", tensors));
    }

    [Test]
    public void Write_NullTensors_ThrowsArgumentNullException()
    {
        WithTempFile(path =>
        {
            Assert.Throws<ArgumentNullException>(() =>
                SafeTensorsWriter.Write(path, (IDictionary<string, (float[] Data, int[] Shape)>)null!));
        });
    }

    static void WriteRawFile(string path, string headerJson, byte[]? payload = null)
    {
        var headerBytes = Encoding.UTF8.GetBytes(headerJson);
        using var stream = File.Create(path);
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)headerBytes.Length);
        stream.Write(length);
        stream.Write(headerBytes);
        if (payload is not null)
            stream.Write(payload);
    }

    static byte[] ReadPayload(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int headerLength = (int)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8));
        return bytes[(8 + headerLength)..];
    }

    static string[] ReadHeaderPropertyNames(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int headerLength = (int)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8));
        using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(bytes, 8, headerLength));
        return doc.RootElement.EnumerateObject().Select(p => p.Name).ToArray();
    }

    static string[] ReadHeaderMetadataKeys(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int headerLength = (int)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8));
        using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(bytes, 8, headerLength));
        return doc.RootElement.GetProperty("__metadata__").EnumerateObject().Select(p => p.Name).ToArray();
    }

    [Test]
    public void Write_F32WithMetadata_RoundTripsMetadataTensorsAndPayloadBytes()
    {
        WithTempFile(pathWithMetadata =>
        WithTempFile(pathWithoutMetadata =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["w"] = ([1.5f, -2f], [2]),
            };
            var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["nivara.base_model_id"] = "test/base",
                ["nivara.adapter.targets"] = "[\"q\",\"v\"]",
            };

            SafeTensorsWriter.Write(pathWithoutMetadata, tensors);
            SafeTensorsWriter.Write(pathWithMetadata, tensors, metadata);

            Assert.That(SafeTensorsReader.ReadMetadata(pathWithMetadata), Is.EqualTo(metadata));
            Assert.That(SafeTensorsLoader.ReadMetadata(pathWithMetadata), Is.EqualTo(metadata));
            Assert.That(SafeTensorsReader.ReadMetadata(File.ReadAllBytes(pathWithMetadata)), Is.EqualTo(metadata));
            Assert.That(SafeTensorsLoader.ReadMetadata(File.ReadAllBytes(pathWithMetadata)), Is.EqualTo(metadata));
            Assert.That(SafeTensorsReader.Read(pathWithMetadata)["w"].Data, Is.EqualTo(new[] { 1.5f, -2f }));
            Assert.That(SafeTensorsReader.ReadDtypes(pathWithMetadata)["w"], Is.EqualTo("F32"));
            Assert.That(ReadPayload(pathWithMetadata), Is.EqualTo(ReadPayload(pathWithoutMetadata)));
        }));
    }

    [Test]
    public void Write_MetadataAndTensorOrdering_ProducesDeterministicOrdinalHeader()
    {
        WithTempFile(pathA =>
        WithTempFile(pathB =>
        {
            var tensorsA = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["z"] = ([2f], [1]),
                ["a"] = ([1f], [1]),
            };
            var tensorsB = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["a"] = ([1f], [1]),
                ["z"] = ([2f], [1]),
            };
            var metadataA = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["z-key"] = "2",
                ["a-key"] = "1",
            };
            var metadataB = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["a-key"] = "1",
                ["z-key"] = "2",
            };

            SafeTensorsWriter.Write(pathA, tensorsA, metadataA);
            SafeTensorsWriter.Write(pathB, tensorsB, metadataB);

            Assert.That(File.ReadAllBytes(pathA), Is.EqualTo(File.ReadAllBytes(pathB)));
            Assert.That(ReadHeaderPropertyNames(pathA), Is.EqualTo(new[] { "__metadata__", "a", "z" }));
            Assert.That(ReadHeaderMetadataKeys(pathA), Is.EqualTo(new[] { "a-key", "z-key" }));
        }));
    }

    [Test]
    public void Write_EmptyMetadata_OmitsMetadataAndMatchesNoMetadataOutput()
    {
        WithTempFile(pathWithEmptyMetadata =>
        WithTempFile(pathWithoutMetadata =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
            {
                ["w"] = ([1f], [1]),
            };

            SafeTensorsWriter.Write(pathWithoutMetadata, tensors);
            SafeTensorsWriter.Write(pathWithEmptyMetadata, tensors, new Dictionary<string, string>());

            Assert.That(File.ReadAllBytes(pathWithEmptyMetadata), Is.EqualTo(File.ReadAllBytes(pathWithoutMetadata)));
            Assert.That(SafeTensorsReader.ReadMetadata(pathWithEmptyMetadata), Is.Empty);
            Assert.That(ReadHeaderPropertyNames(pathWithEmptyMetadata), Is.EqualTo(new[] { "w" }));
        }));
    }

    [Test]
    public void Write_AllPublicOverloadsWithMetadata_WritesReadableMetadata()
    {
        string[] paths = Enumerable.Range(0, 5).Select(_ => TempPath()).ToArray();
        var metadata = new Dictionary<string, string> { ["nivara.test"] = "value" };
        try
        {
            SafeTensorsWriter.Write(paths[0],
                new Dictionary<string, (float[] Data, int[] Shape)> { ["t"] = ([1f], [1]) }, metadata);
            SafeTensorsWriter.Write(paths[1],
                new Dictionary<string, (int[] Data, int[] Shape)> { ["t"] = ([1], [1]) }, metadata);
            SafeTensorsWriter.Write(paths[2],
                new Dictionary<string, (long[] Data, int[] Shape)> { ["t"] = ([1L], [1]) }, metadata);
            SafeTensorsWriter.Write(paths[3],
                new Dictionary<string, (Half[] Data, int[] Shape)> { ["t"] = ([(Half)1f], [1]) }, metadata);
            SafeTensorsWriter.Write(paths[4],
                new Dictionary<string, (BFloat16[] Data, int[] Shape)> { ["t"] = ([(BFloat16)1f], [1]) }, metadata);

            foreach (string path in paths)
            {
                Assert.That(SafeTensorsReader.ReadMetadata(path), Is.EqualTo(metadata));
                Assert.That(SafeTensorsReader.ReadDtypes(path)["t"], Is.Not.Null.And.Not.Empty);
            }
        }
        finally
        {
            foreach (string path in paths)
                if (File.Exists(path))
                    File.Delete(path);
        }
    }

    [Test]
    public void Read_LegacyHeaderWithoutMetadata_LoadsTensorsAndEmptyMetadata()
    {
        WithTempFile(path =>
        {
            const string header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
            WriteRawFile(path, header, BitConverter.GetBytes(1.5f));

            Assert.That(SafeTensorsReader.ReadMetadata(path), Is.Empty);
            Assert.That(SafeTensorsReader.Read(path)["w"].Data, Is.EqualTo(new[] { 1.5f }));
            Assert.That(SafeTensorsReader.ReadDtypes(path)["w"], Is.EqualTo("F32"));
        });
    }

    [Test]
    public void Write_InvalidMetadata_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)> { ["w"] = ([1f], [1]) };

            Assert.Throws<ArgumentNullException>(() =>
                SafeTensorsWriter.Write(path, tensors, (IReadOnlyDictionary<string, string>)null!));
            var whitespaceKey = Assert.Throws<ArgumentException>(() =>
                SafeTensorsWriter.Write(path, tensors, new Dictionary<string, string> { [" "] = "v" }));
            Assert.That(whitespaceKey!.Message, Does.Contain("Metadata key"));
            var nullValue = Assert.Throws<ArgumentException>(() =>
                SafeTensorsWriter.Write(path, tensors, new Dictionary<string, string> { ["k"] = null! }));
            Assert.That(nullValue!.Message, Does.Contain("null value"));
            Assert.That(File.Exists(path), Is.False);
        });
    }

    [Test]
    public void Write_DuplicateMetadataKey_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)> { ["w"] = ([1f], [1]) };
            var metadata = new DuplicateMetadataDictionary([new("k", "a"), new("k", "b")]);

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors, metadata));

            Assert.That(ex!.Message, Does.Contain("duplicated"));
            Assert.That(File.Exists(path), Is.False);
        });
    }

    [Test]
    public void Write_TensorNamedMetadata_ThrowsArgumentException()
    {
        WithTempFile(path =>
        {
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["__metadata__"] = ([1f], [1]),
            };

            var ex = Assert.Throws<ArgumentException>(() => SafeTensorsWriter.Write(path, tensors));

            Assert.That(ex!.Message, Does.Contain("__metadata__"));
            Assert.That(ex.Message, Does.Contain("reserved"));
            Assert.That(File.Exists(path), Is.False);
        });
    }

    [Test]
    public void ReadMetadata_MalformedMetadata_ThrowsInvalidDataException()
    {
        string[] headers =
        [
            "{\"__metadata__\":[]}",
            "{\"__metadata__\":{\"k\":1}}",
            "{\"__metadata__\":{\"k\":\"a\",\"k\":\"b\"}}",
            "{\"__metadata__\":{},\"__metadata__\":{}}",
        ];

        foreach (string header in headers)
        {
            WithTempFile(path =>
            {
                WriteRawFile(path, header);
                var ex = Assert.Throws<InvalidDataException>(() => SafeTensorsReader.ReadMetadata(path));
                Assert.That(ex!.Message, Does.Contain("metadata").IgnoreCase.Or.Contain("__metadata__"));
            });
        }
    }

    sealed class DuplicateMetadataDictionary(IReadOnlyList<KeyValuePair<string, string>> entries)
        : IReadOnlyDictionary<string, string>
    {
        public string this[string key] => entries.First(e => e.Key == key).Value;

        public IEnumerable<string> Keys => entries.Select(e => e.Key);

        public IEnumerable<string> Values => entries.Select(e => e.Value);

        public int Count => entries.Count;

        public bool ContainsKey(string key) => entries.Any(e => e.Key == key);

        public IEnumerator<KeyValuePair<string, string>> GetEnumerator() => entries.GetEnumerator();

        public bool TryGetValue(string key, out string value)
        {
            foreach (var entry in entries)
            {
                if (entry.Key == key)
                {
                    value = entry.Value;
                    return true;
                }
            }

            value = null!;
            return false;
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    sealed class DuplicateKeyDictionary(List<KeyValuePair<string, (float[] Data, int[] Shape)>> entries)
        : IDictionary<string, (float[] Data, int[] Shape)>
    {
        public (float[] Data, int[] Shape) this[string key]
        {
            get => entries.First(e => e.Key == key).Value;
            set => throw new NotSupportedException();
        }

        public ICollection<string> Keys => entries.Select(e => e.Key).ToArray();
        public ICollection<(float[] Data, int[] Shape)> Values => entries.Select(e => e.Value).ToArray();
        public int Count => entries.Count;
        public bool IsReadOnly => true;
        public void Add(string key, (float[] Data, int[] Shape) value) => throw new NotSupportedException();
        public void Add(KeyValuePair<string, (float[] Data, int[] Shape)> item) => throw new NotSupportedException();
        public void Clear() => throw new NotSupportedException();
        public bool Contains(KeyValuePair<string, (float[] Data, int[] Shape)> item) => entries.Contains(item);
        public bool ContainsKey(string key) => entries.Any(e => e.Key == key);
        public void CopyTo(KeyValuePair<string, (float[] Data, int[] Shape)>[] array, int arrayIndex) =>
            ((ICollection<KeyValuePair<string, (float[] Data, int[] Shape)>>)entries).CopyTo(array, arrayIndex);
        public IEnumerator<KeyValuePair<string, (float[] Data, int[] Shape)>> GetEnumerator() => entries.GetEnumerator();
        public bool Remove(string key) => throw new NotSupportedException();
        public bool Remove(KeyValuePair<string, (float[] Data, int[] Shape)> item) => throw new NotSupportedException();
        public bool TryGetValue(string key, out (float[] Data, int[] Shape) value)
        {
            foreach (var e in entries)
            {
                if (e.Key == key)
                {
                    value = e.Value;
                    return true;
                }
            }

            value = default;
            return false;
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
