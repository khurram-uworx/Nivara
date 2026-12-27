using Nivara.IO;
using Nivara.Query;

namespace Nivara.Samples.Incident;

public static class Ingestion
{
    public static QueryFrame LoadParquet(string path, params string[] columns)
        => columns.Length == 0
            ? NivaraParquetReader.ScanAsQueryFrame(path)
            : NivaraParquetReader.ScanAsQueryFrame(path, new ParquetReadOptions { Columns = columns });

    public static QueryFrame LoadCsv(string path)
        => Csv.ScanAsQueryFrame(path);

    public static async IAsyncEnumerable<NivaraFrame> StreamChunks(
        string path, int chunkSize, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
    {
        await using var frame = NivaraParquetReader.ScanAsQueryFrame(path);
        await foreach (var chunk in frame.AsStream(chunkSize, ct))
            yield return chunk;
        // The caller owns each yielded frame and must dispose it. The query frame
        // is disposed when this iterator is disposed, which await foreach does.
    }
}
