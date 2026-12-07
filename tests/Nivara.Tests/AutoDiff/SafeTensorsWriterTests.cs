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
