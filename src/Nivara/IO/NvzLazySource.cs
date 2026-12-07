using Nivara.Query;

namespace Nivara.IO;

internal sealed class NvzLazySource : IQuerySource
{
    readonly string filePath;
    readonly NvzManifest manifest;
    readonly List<NvzColumnDef> selectedColumns;
    readonly Schema schema;
    readonly NivaraReadOptions options;
    bool disposed;

    internal NvzLazySource(string filePath, NvzManifest manifest, List<NvzColumnDef> selectedColumns, Schema schema, NivaraReadOptions options)
    {
        this.filePath = filePath ?? throw new ArgumentNullException(nameof(filePath));
        this.manifest = manifest ?? throw new ArgumentNullException(nameof(manifest));
        this.selectedColumns = selectedColumns ?? throw new ArgumentNullException(nameof(selectedColumns));
        this.schema = schema ?? throw new ArgumentNullException(nameof(schema));
        this.options = options ?? throw new ArgumentNullException(nameof(options));
    }

    public Schema Schema
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return schema;
        }
    }

    public bool IsLazy => true;

    public bool CanReadInChunks => true;

    public int? EstimatedRowCount
    {
        get
        {
            var count = manifest.RowCount;
            return count > int.MaxValue ? int.MaxValue : (int)count;
        }
    }

    public IReadOnlyDictionary<string, IColumn> Execute()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            var manifestFromRead = NivaraNvzReader.ReadManifest(stream, filePath);
            var payloadStart = stream.Position;
            NvzFormat.ValidateEnvelope(manifestFromRead, filePath);

            var chunksByColumn = selectedColumns.ToDictionary(c => c.Name!, _ => new List<IColumn>(), StringComparer.Ordinal);
            foreach (var rowGroup in manifestFromRead.RowGroups!)
            {
                foreach (var colDef in selectedColumns)
                {
                    var name = colDef.Name!;
                    var rgCol = rowGroup.Columns![name];
                    var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, filePath, name);
                    var decoded = NivaraNvzReader.ReadColumnBlock(stream, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, filePath, name);
                    chunksByColumn[name].Add(decoded);
                }
            }

            return Assemble(chunksByColumn);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz file '{filePath}': {ex.Message}", filePath, "Nvz.Scan.Execute", ex);
        }
    }

    public async Task<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous | FileOptions.SequentialScan);
            var manifestFromRead = await NivaraNvzReader.ReadManifestAsync(stream, filePath, cancellationToken).ConfigureAwait(false);
            var payloadStart = stream.Position;
            NvzFormat.ValidateEnvelope(manifestFromRead, filePath);

            var chunksByColumn = selectedColumns.ToDictionary(c => c.Name!, _ => new List<IColumn>(), StringComparer.Ordinal);
            foreach (var rowGroup in manifestFromRead.RowGroups!)
            {
                cancellationToken.ThrowIfCancellationRequested();
                foreach (var colDef in selectedColumns)
                {
                    var name = colDef.Name!;
                    var rgCol = rowGroup.Columns![name];
                    var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, filePath, name);
                    var decoded = await NivaraNvzReader.ReadColumnBlockAsync(stream, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, filePath, name, cancellationToken).ConfigureAwait(false);
                    chunksByColumn[name].Add(decoded);
                }
            }

            return Assemble(chunksByColumn);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz file '{filePath}': {ex.Message}", filePath, "Nvz.Scan.ExecuteAsync", ex);
        }
    }

    public IReadOnlyDictionary<string, IColumn> ReadChunk(int chunkIndex, int chunkSize)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (chunkIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(chunkIndex));
        if (chunkSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(chunkSize));

        try
        {
            if (chunkIndex >= manifest.RowGroups!.Count)
                return new Dictionary<string, IColumn>();

            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            var manifestFromRead = NivaraNvzReader.ReadManifest(stream, filePath);
            var payloadStart = stream.Position;
            NvzFormat.ValidateEnvelope(manifestFromRead, filePath);

            var rowGroup = manifestFromRead.RowGroups![chunkIndex];
            return ReadRowGroup(stream, payloadStart, rowGroup);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz chunk {chunkIndex} from '{filePath}': {ex.Message}", filePath, "Nvz.Scan.ReadChunk", ex);
        }
    }

    public async ValueTask<IReadOnlyDictionary<string, IColumn>> ReadChunkAsync(int chunkIndex, int chunkSize, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (chunkIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(chunkIndex));
        if (chunkSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(chunkSize));

        cancellationToken.ThrowIfCancellationRequested();

        try
        {
            if (chunkIndex >= manifest.RowGroups!.Count)
                return new Dictionary<string, IColumn>();

            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous | FileOptions.RandomAccess);
            var manifestFromRead = await NivaraNvzReader.ReadManifestAsync(stream, filePath, cancellationToken).ConfigureAwait(false);
            var payloadStart = stream.Position;
            NvzFormat.ValidateEnvelope(manifestFromRead, filePath);

            var rowGroup = manifestFromRead.RowGroups![chunkIndex];
            return await ReadRowGroupAsync(stream, payloadStart, rowGroup, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz chunk {chunkIndex} from '{filePath}': {ex.Message}", filePath, "Nvz.Scan.ReadChunkAsync", ex);
        }
    }

    Dictionary<string, IColumn> ReadRowGroup(Stream stream, long payloadStart, NvzRowGroupDef rowGroup)
    {
        var result = new Dictionary<string, IColumn>(StringComparer.Ordinal);
        foreach (var colDef in selectedColumns)
        {
            var name = colDef.Name!;
            var rgCol = rowGroup.Columns![name];
            var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, filePath, name);
            result[name] = NivaraNvzReader.ReadColumnBlock(stream, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, filePath, name);
        }
        return result;
    }

    async Task<Dictionary<string, IColumn>> ReadRowGroupAsync(Stream stream, long payloadStart, NvzRowGroupDef rowGroup, CancellationToken cancellationToken)
    {
        var result = new Dictionary<string, IColumn>(StringComparer.Ordinal);
        foreach (var colDef in selectedColumns)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var name = colDef.Name!;
            var rgCol = rowGroup.Columns![name];
            var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, filePath, name);
            result[name] = await NivaraNvzReader.ReadColumnBlockAsync(stream, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, filePath, name, cancellationToken).ConfigureAwait(false);
        }
        return result;
    }

    IReadOnlyDictionary<string, IColumn> Assemble(Dictionary<string, List<IColumn>> chunksByColumn)
    {
        var frame = NivaraNvzReader.AssembleFrame(selectedColumns, chunksByColumn, (int)manifest.RowCount);
        var result = new Dictionary<string, IColumn>(StringComparer.Ordinal);
        foreach (var name in frame.ColumnNames)
            result[name] = frame.GetColumn(name);
        return result;
    }

    public void Dispose()
    {
        disposed = true;
    }
}
