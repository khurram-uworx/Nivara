using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Nivara;
using Nivara.AI;
using Nivara.Samples.Chat.Modes;
using System.Diagnostics;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// A retrieved chunk with the score and metadata the retrieval report prints. Shared by
/// <c>--rag</c> and <c>--rag-agent</c> so both modes report the same thing.
/// </summary>
public sealed record RetrievedChunk(
    string ChunkId,
    string Source,
    string Title,
    string Content,
    double Score);

/// <summary>
/// Pure ranking over the convention frame. Kept separate from <see cref="RagIndex"/> so it can be
/// tested without model files.
/// </summary>
public static class RagSearch
{
    /// <summary>
    /// Scores the frame's <c>Embedding</c> column against <paramref name="query"/>, applies the
    /// ACL filter first, and returns the top <paramref name="topK"/> rows in descending score order.
    /// </summary>
    /// <remarks>
    /// The frame rows must line up with <paramref name="chunks"/>. Top-K labels are positional, so a
    /// duplicate <see cref="RagChunk.ChunkId"/> cannot make the reported chunk differ from the
    /// scored row.
    /// </remarks>
    public static IReadOnlyList<RetrievedChunk> Rank(
        NivaraFrame frame,
        IReadOnlyList<RagChunk> chunks,
        float[]? query,
        string? aclGroup,
        int topK)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(chunks);
        if (frame.RowCount != chunks.Count)
            throw new ArgumentException(
                $"Frame row count ({frame.RowCount}) must match the chunk count ({chunks.Count}).",
                nameof(chunks));
        if (topK <= 0)
            return [];

        var workFrame = frame;
        IReadOnlyList<RagChunk> visible = chunks;
        if (!string.IsNullOrEmpty(aclGroup))
        {
            var mask = NivaraColumn.Create(chunks.Select(c => c.AclGroup == aclGroup).ToArray());
            workFrame = frame.FilterByMask(mask);
            visible = chunks.Where(c => c.AclGroup == aclGroup).ToArray();
        }

        if (visible.Count == 0)
            return [];

        var scores = workFrame.RowCosineSimilarity("Embedding", query);
        var top = scores.TopKDescending(topK);
        var results = new List<RetrievedChunk>(top.Length);
        foreach (var (label, score) in top)
        {
            if (!int.TryParse(label, out var row) || row < 0 || row >= visible.Count)
                continue;
            var chunk = visible[row];
            results.Add(new RetrievedChunk(chunk.ChunkId, chunk.Source, chunk.Title, chunk.Content, score));
        }
        return results;
    }
}

/// <summary>
/// Owns the chunk/embed/cache pipeline shared by <c>--rag</c> and <c>--rag-agent</c>, plus the
/// retrieval report and round-trip diagnostics. One implementation so the two modes cannot drift
/// again.
/// </summary>
public sealed class RagIndex : IDisposable
{
    readonly IEmbeddingGenerator<string, Embedding<float>> generator;
    readonly EmbedderInfo embedderInfo;
    readonly List<RagChunk> chunks;
    readonly NivaraFrame? frame;
    readonly VectorStoreCollection<string, DocumentChunk>? collection;
    readonly CommunityToolkit.VectorData.InMemory.InMemoryVectorStore? vectorStore;
    readonly string? aclGroup;
    readonly int topK;
    readonly bool useFrameForRetrieval;

    RagIndex(
        IEmbeddingGenerator<string, Embedding<float>> generator,
        EmbedderInfo embedderInfo,
        List<RagChunk> chunks,
        NivaraFrame? frame,
        VectorStoreCollection<string, DocumentChunk>? collection,
        CommunityToolkit.VectorData.InMemory.InMemoryVectorStore? vectorStore,
        string? aclGroup,
        int topK,
        bool useFrameForRetrieval)
    {
        this.generator = generator;
        this.embedderInfo = embedderInfo;
        this.chunks = chunks;
        this.frame = frame;
        this.collection = collection;
        this.vectorStore = vectorStore;
        this.aclGroup = aclGroup;
        this.topK = topK;
        this.useFrameForRetrieval = useFrameForRetrieval;
    }

    /// <summary>Whether retrieval runs over the convention frame (the default) rather than the legacy store.</summary>
    public bool UseFrame => useFrameForRetrieval && frame != null;

    /// <summary>Embedding dimension of the loaded model.</summary>
    public int Dimension => embedderInfo.Dimension;

    /// <summary>Whether any chunk passes the configured ACL filter. Always true when no group is set.</summary>
    public bool HasVisibleChunks => string.IsNullOrEmpty(aclGroup) || chunks.Any(c => c.AclGroup == aclGroup);

    /// <summary>The loaded convention frame (metadata + Embedding). Null when using the legacy in-memory store.</summary>
    public NivaraFrame? Frame => frame;

    /// <summary>Chunks in frame-row order.</summary>
    public IReadOnlyList<RagChunk> Chunks => chunks;

    /// <summary>Configured ACL group filter, or null when unfiltered.</summary>
    public string? AclGroupFilter => aclGroup;

    /// <summary>Configured retrieval top-K.</summary>
    public int DefaultTopK => topK;

    /// <summary>Creates corpus-bound SpaceOps MEAI tools over this index's frame.</summary>
    public IReadOnlyList<AIFunction> CreateSpaceOpsTools(int defaultTopN = 5) =>
        RagSpaceOpsTools.CreateAll(this, defaultTopN);

    /// <summary>
    /// Embeds a single text query with the same generator used to build the index.
    /// Returns <see langword="null"/> when the generator produces no vector.
    /// </summary>
    public async Task<float[]?> EmbedAsync(string text, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        try
        {
            var generated = await generator.GenerateAsync([text], cancellationToken: ct).ConfigureAwait(false);
            return generated.FirstOrDefault()?.Vector.ToArray();
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Loads the selected embedder, chunks the corpus, and either loads the parquet cache or embeds and saves it.
    /// Returns <see langword="null"/> after printing the reason when the model or corpus is missing.
    /// </summary>
    public static async Task<RagIndex?> BuildAsync(ModeContext ctx, CancellationToken ct = default)
    {
        var (generator, embedderInfo) = ResolveEmbedder(ctx);

        Console.WriteLine($"Loading embedding model ({embedderInfo.DisplayName})...");
        var sw = Stopwatch.StartNew();
        sw.Stop();
        Console.WriteLine($"  Backend:    {embedderInfo.Backend}");
        BackendMatrixPrinter.Print(new BackendMatrix(
            new ComponentBackend("embeddings", embedderInfo.DisplayName, "F32"),
            new ComponentBackend("llm", "not used", "n/a"),
            [],
            new ComponentBackend("laya-encoder", "not used", "n/a"),
            new ComponentBackend("laya-head-training", "not used", "n/a")));
        Console.WriteLine($"  Dimensions: {embedderInfo.Dimension}");
        Console.WriteLine($"  Model dir:  {embedderInfo.ModelDir}\n");

        var repoRoot = SampleRepoPaths.GetRepoRoot();
        var resolvedDocsDir = ctx.DocsDir ?? Path.Combine(repoRoot, "docs");
        var readmePath = Path.Combine(repoRoot, "samples", "NivaraChat", "README.md");
        var mdFiles = MultiViewIndex.DiscoverCorpusFiles(resolvedDocsDir, readmePath).ToArray();

        if (mdFiles.Length == 0)
        {
            Console.WriteLine($"No markdown files found in {resolvedDocsDir}");
            (generator as IDisposable)?.Dispose();
            return null;
        }

        var allChunks = new List<RagChunk>();
        foreach (var f in mdFiles)
        {
            var content = await File.ReadAllTextAsync(f, ct);
            allChunks.AddRange(RagChunker.ChunkMarkdown(content, f, repoRoot, ctx.ChunkSize));
        }

        Console.WriteLine($"Chunked {allChunks.Count} chunks from {mdFiles.Length} files (store={ctx.Store})...");
        sw.Restart();

        bool useFrame = !string.Equals(ctx.Store, "inmemory", StringComparison.OrdinalIgnoreCase);
        var indexPath = RagIndexCache.ResolvePath(ctx, resolvedDocsDir, embedderInfo);
        bool useCache = !ctx.NoCache && useFrame;
        NivaraFrame? frame = null;
        CommunityToolkit.VectorData.InMemory.InMemoryVectorStore? vectorStore = null;
        VectorStoreCollection<string, DocumentChunk>? collection = null;

        try
        {
            if (useCache && !ctx.Rebuild && RagIndexCache.IsValid(indexPath, resolvedDocsDir, mdFiles.ToList(), embedderInfo))
            {
                Console.WriteLine($"Loading cached index: {indexPath}");
                sw.Restart();
                var loaded = RagIndexCache.Load(indexPath, out int dim);
                allChunks = RagIndexCache.ToChunks(loaded, dim);

                // Reuse the cached frame's columns directly instead of round-tripping
                // through ToEmbeddings + BuildFrame (issue #926 cache parity cleanup).
                var cols = new List<(string Name, IColumn)>();
                foreach (var name in new[] { "ChunkId", "Source", "Title", "SectionPath", "AclGroup", "Content" })
                {
                    if (!loaded.HasColumn(name))
                        continue;
                    cols.Add((name, (IColumn)loaded.GetColumn<string>(name)));
                }
                var embeddingColumn = loaded.ToEmbeddingFrame("Embedding", dimension: dim)
                    .GetColumn<float[]>("Embedding");
                cols.Add(("Embedding", (IColumn)embeddingColumn));
                frame = NivaraFrame.Create(cols.ToArray());

                sw.Stop();
                Console.WriteLine($"  Loaded {allChunks.Count} chunks in {sw.ElapsedMilliseconds} ms\n");
            }
            else
            {
                Console.WriteLine($"Indexing {allChunks.Count} chunks from {mdFiles.Length} files (store={ctx.Store})...");
                sw.Restart();

                var embeddings = await EmbedAllAsync(generator, allChunks, Math.Max(1, ctx.BatchSize), ct).ConfigureAwait(false);
                Console.WriteLine();

                // Always build the NivaraFrame so SpaceOps tools can inspect corpus geometry,
                // even when retrieval uses the MEVD in-memory store.
                frame = BuildFrame(allChunks, embeddings);

                if (!useFrame)
                {
                    vectorStore = new CommunityToolkit.VectorData.InMemory.InMemoryVectorStore(new() { EmbeddingGenerator = generator });
                    collection = vectorStore.GetCollection<string, DocumentChunk>("nivaradocs");
                    await collection.EnsureCollectionExistsAsync(ct);
                    foreach (var chunk in allChunks)
                        await collection.UpsertAsync(new DocumentChunk { Key = chunk.ChunkId, Text = chunk.Content, Source = chunk.Source }, ct);
                }

                if (useCache)
                {
                    try
                    {
                        if (RagIndexCache.TrySave(indexPath, frame, resolvedDocsDir, mdFiles.ToList(), embedderInfo, ctx.ChunkSize))
                            Console.WriteLine($"  Cached index to {indexPath}");
                        else
                            Console.WriteLine("  Cache save skipped: another process is writing the index.");
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"  Cache save failed: {ex.Message}");
                    }
                }

                sw.Stop();
                Console.WriteLine($"  Indexed in {sw.ElapsedMilliseconds} ms\n");
            }
        }
        catch
        {
            (generator as IDisposable)?.Dispose();
            throw;
        }

        return new RagIndex(generator, embedderInfo, allChunks, frame, collection, vectorStore, ctx.AclGroup, ctx.TopK, useFrame);
    }

    static (IEmbeddingGenerator<string, Embedding<float>> Generator, EmbedderInfo Info) ResolveEmbedder(ModeContext ctx)
    {
        var args = Environment.GetCommandLineArgs();
        var embedder = SampleArgs.Get(args, "--embedder") ?? ChatEmbedderFactory.MiniLmKind;
        var modelDir = SampleArgs.Get(args, "--embedder-model-dir") ?? SampleArgs.Get(args, "--model-dir");
        return ChatEmbedderFactory.Create(embedder, modelDir, ctx.UseSilk);
    }

    static async Task<float[]?[]> EmbedAllAsync(
        IEmbeddingGenerator<string, Embedding<float>> generator,
        List<RagChunk> chunks,
        int batchSize,
        CancellationToken ct)
    {
        var embeddings = new float[]?[chunks.Count];
        for (int start = 0; start < chunks.Count; start += batchSize)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(batchSize, chunks.Count - start);
            var texts = new string[count];
            for (int j = 0; j < count; j++)
                texts[j] = chunks[start + j].Content;

            var batch = await EmbedBatchAsync(generator, texts, ct).ConfigureAwait(false);
            for (int j = 0; j < count; j++)
                embeddings[start + j] = batch[j];

            if ((start + count) % 50 == 0 || start + count == chunks.Count)
                Console.Write($"\r  Embedded {start + count}/{chunks.Count} chunks...   ");
        }

        return embeddings;
    }

    static async Task<float[]?[]> EmbedBatchAsync(
        IEmbeddingGenerator<string, Embedding<float>> generator,
        IReadOnlyList<string> texts,
        CancellationToken ct)
    {
        var result = new float[]?[texts.Count];
        var toEmbed = new List<(int Index, string Text)>();
        for (int i = 0; i < texts.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(texts[i])) { result[i] = null!; continue; }
            toEmbed.Add((i, texts[i]));
        }

        if (toEmbed.Count == 0)
            return result;

        try
        {
            var generated = await generator.GenerateAsync(toEmbed.Select(x => x.Text), cancellationToken: ct).ConfigureAwait(false);
            if (generated.Count == toEmbed.Count)
            {
                for (int k = 0; k < toEmbed.Count; k++)
                    result[toEmbed[k].Index] = generated[k].Vector.ToArray();
                return result;
            }
        }
        catch
        {
            // Fall back to per-item embedding below.
        }

        foreach (var (index, text) in toEmbed)
        {
            try
            {
                var generated = await generator.GenerateAsync([text], cancellationToken: ct).ConfigureAwait(false);
                result[index] = generated.FirstOrDefault()?.Vector.ToArray();
            }
            catch
            {
                result[index] = null!;
            }
        }

        return result;
    }

    /// <summary>Retrieves the top-K chunks for a query and reports how long retrieval took.</summary>
    public async Task<(IReadOnlyList<RetrievedChunk> Results, long ElapsedMs)> RetrieveAsync(
        string query, CancellationToken ct = default)
    {
        var sw = Stopwatch.StartNew();
        IReadOnlyList<RetrievedChunk> results;

        if (frame != null)
        {
            float[]? queryVector = null;
            try
            {
                var generated = await generator.GenerateAsync([query], cancellationToken: ct).ConfigureAwait(false);
                queryVector = generated.FirstOrDefault()?.Vector.ToArray();
            }
            catch { queryVector = null; }
            results = RagSearch.Rank(frame, chunks, queryVector, aclGroup, topK);
        }
        else
        {
            var found = new List<RetrievedChunk>();
            await foreach (var r in collection!.SearchAsync(query, topK, cancellationToken: ct))
            {
                var chunk = chunks.FirstOrDefault(c => c.ChunkId == r.Record.Key);
                found.Add(new RetrievedChunk(
                    r.Record.Key,
                    r.Record.Source,
                    chunk?.Title ?? r.Record.Source,
                    r.Record.Text,
                    r.Score ?? 0));
            }
            results = found;
        }

        return (results, sw.ElapsedMilliseconds);
    }

    /// <summary>Prints the retrieval report shared by both modes.</summary>
    public static void PrintRetrieved(IReadOnlyList<RetrievedChunk> results, long elapsedMs)
    {
        Console.WriteLine($"\n  Retrieved {results.Count} chunks ({elapsedMs} ms):");
        for (int i = 0; i < results.Count; i++)
        {
            var r = results[i];
            Console.WriteLine($"    #{i + 1}  {r.Score:F4}  [{r.Source}]  \"{r.Content[..Math.Min(100, r.Content.Length)]}...\"");
            Console.WriteLine($"          ChunkId={r.ChunkId}  Title={r.Title}");
        }
    }

    /// <summary>Prints the frame ↔ matrix ↔ GeneratedEmbeddings round-trip diagnostics.</summary>
    public void PrintRoundTrip()
    {
        if (frame == null)
            return;

        Console.WriteLine("\n  Round-trip:");
        var matrix = frame.ToEmbeddingMatrix("Embedding");
        var rebuilt = matrix.ToEmbeddingFrame("Embedding");
        Console.WriteLine($"    frame rows={frame.RowCount}, matrix cols={matrix.ColumnCount}, rebuilt rows={rebuilt.RowCount}");
        try
        {
            var gen = frame.ToGeneratedEmbeddings("Embedding", nullReplacement: (row, dim) => new float[dim]);
            Console.WriteLine($"    ToGeneratedEmbeddings count={gen.Count}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"    ToGeneratedEmbeddings: {ex.Message}");
        }
    }

    public void Dispose()
    {
        (generator as IDisposable)?.Dispose();
        vectorStore?.Dispose();
    }

    static NivaraFrame BuildFrame(List<RagChunk> chunks, float[]?[] embeddings)
    {
        var cols = new List<(string Name, IColumn)>
        {
            ("ChunkId", (IColumn)NivaraColumn.Create(chunks.Select(c => c.ChunkId).ToArray())),
            ("Source", (IColumn)NivaraColumn.Create(chunks.Select(c => c.Source).ToArray())),
            ("Title", (IColumn)NivaraColumn.Create(chunks.Select(c => c.Title).ToArray())),
            ("SectionPath", (IColumn)NivaraColumn.Create(chunks.Select(c => c.SectionPath).ToArray())),
            ("AclGroup", (IColumn)NivaraColumn.Create(chunks.Select(c => c.AclGroup).ToArray())),
            ("Content", (IColumn)NivaraColumn.Create(chunks.Select(c => c.Content).ToArray())),
            ("Embedding", (IColumn)NivaraColumn.Create(embeddings.Select(e => e).ToArray()!)),
        };
        return NivaraFrame.Create(cols.ToArray());
    }
}
