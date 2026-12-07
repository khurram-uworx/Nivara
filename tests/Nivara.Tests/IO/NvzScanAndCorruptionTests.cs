using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
[Category("Feature")]
public sealed class NvzScanAndCorruptionTests
{
    string tempDirectory = null!;

    [SetUp]
    public void SetUp()
    {
        tempDirectory = Path.Combine(Path.GetTempPath(), $"nivara_nvz_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
    }

    [TearDown]
    public void TearDown()
    {
        if (Directory.Exists(tempDirectory))
            Directory.Delete(tempDirectory, true);
    }

    [Test]
    public void ScanNivaraAsQueryFrame_ValidatesSchemaEarly_InvalidMagic_Throws()
    {
        var path = Path.Combine(tempDirectory, "bad.nvz");
        File.WriteAllBytes(path, [1, 2, 3, 4, 5, 6, 7, 8, 9]);

        var ex = Assert.Throws<NivaraIOException>(() => NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path));
        Assert.That(ex!.Message, Does.Contain(".nvz").IgnoreCase);
    }

    [Test]
    public void ScanNivaraAsQueryFrame_SelectedColumns_ProjectsColumns()
    {
        var path = Path.Combine(tempDirectory, "project.nvz");
        var frame = NivaraFrame.Create(
            ("A", NivaraColumn<int>.Create([1, 2, 3])),
            ("B", NivaraColumn<string>.Create(["x", "y", "z"])));
        frame.SaveNivara(path);

        var scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path, new NivaraReadOptions { SelectedColumns = ["B"] });
        using var loaded = scan.Collect();

        Assert.That(loaded.ColumnNames.ToArray(), Is.EqualTo(new[] { "B" }));
        Assert.That(loaded.GetColumn<string>("B").ToArray(), Is.EqualTo(new[] { "x", "y", "z" }));
    }

    [Test]
    public void ScanNivaraAsQueryFrame_ReleasesHandleAfterCollect()
    {
        var path = Path.Combine(tempDirectory, "handle.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));
        frame.SaveNivara(path);

        var scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path);
        using (var loaded = scan.Collect())
        {
            Assert.That(loaded.RowCount, Is.EqualTo(3));
        }

        Assert.DoesNotThrow(() =>
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        });
    }

    [Test]
    public void ScanNivaraAsQueryFrame_MissingFile_ThrowsFileNotFound()
    {
        var path = Path.Combine(tempDirectory, "missing.nvz");
        Assert.Throws<FileNotFoundException>(() => NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path));
    }

    [Test]
    public void ReadNivara_TruncatedPayload_ThrowsActionableError()
    {
        var path = Path.Combine(tempDirectory, "trunc.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3, 4])));
        frame.SaveNivara(path, new NivaraWriteOptions { Compression = NvzCompression.None });

        var bytes = File.ReadAllBytes(path);
        File.WriteAllBytes(path, bytes.Take(bytes.Length - 2).ToArray());

        var ex = Assert.Throws<NivaraIOException>(() => NivaraFrameNvzExtensions.LoadNivara(path));
        Assert.That(ex!.Message, Does.Contain("nvz").IgnoreCase);
    }

    [Test]
    public void ReadNivara_UnknownTypeCode_ThrowsActionableError()
    {
        var path = Path.Combine(tempDirectory, "badtype.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1])));
        frame.SaveNivara(path);

        var bytes = File.ReadAllBytes(path);
        // Skip magic (6) + length (8)
        var headerLen = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(6, 8));
        var manifestStart = 14;
        var manifestJson = System.Text.Encoding.UTF8.GetString(bytes, manifestStart, (int)headerLen);
        // Replace type code int32 with bad!! (same length to preserve manifest header length).
        var replaced = manifestJson.Replace("\"typeCode\":\"int32\"", "\"typeCode\":\"bad!!\"", StringComparison.Ordinal);
        var replacedBytes = System.Text.Encoding.UTF8.GetBytes(replaced);
        // Rebuild: magic + length + replaced manifest + payload (payload starts at manifestStart + headerLen)
        using var ms = new MemoryStream();
        ms.Write(bytes, 0, 6); // magic
        ms.Write(bytes, 6, 8); // length (unchanged)
        ms.Write(replacedBytes, 0, replacedBytes.Length);
        ms.Write(bytes, manifestStart + (int)headerLen, bytes.Length - manifestStart - (int)headerLen); // payload
        File.WriteAllBytes(path, ms.ToArray());

        var ex = Assert.Throws<NivaraIOException>(() => NivaraFrameNvzExtensions.LoadNivara(path));
        Assert.That(ex!.Message, Does.Contain("typeCode").IgnoreCase);
    }

    [Test]
    public void ScanNivaraAsQueryFrame_ReadError_ContainsSourceContext()
    {
        var path = Path.Combine(tempDirectory, "ctx.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));
        frame.SaveNivara(path, new NivaraWriteOptions { Compression = NvzCompression.None });

        var bytes = File.ReadAllBytes(path);
        bytes[^1] ^= 0xFF;
        File.WriteAllBytes(path, bytes);

        var scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path);
        var ex = Assert.Throws<Nivara.Exceptions.QueryExecutionException>(() => scan.Collect());
        Assert.That(ex!.InnerException, Is.InstanceOf<NivaraIOException>());
        var nio = (NivaraIOException)ex.InnerException!;
        Assert.That(nio.FilePath, Is.EqualTo(path));
        Assert.That(nio.OperationContext, Is.Not.Null.And.Not.Empty);
    }

    [Test]
    public void SaveNivara_DoesNotEmitAllValidValidityBlock_ForNonNullColumn()
    {
        var path = Path.Combine(tempDirectory, "novalid.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));
        frame.SaveNivara(path, new NivaraWriteOptions { Compression = NvzCompression.None });

        // Manifest is readable; inspect json to confirm validityBlock is absent/null.
        var bytes = File.ReadAllBytes(path);
        // Skip 6-byte magic "NIVARA"
        var headerLen = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(6, 8));
        var manifestJson = System.Text.Encoding.UTF8.GetString(bytes, 14, (int)headerLen);
        Assert.That(manifestJson, Does.Not.Contain("\"validityBlock\""));
    }
}
