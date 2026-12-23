using Nivara.AutoDiff.Serialization;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Loads and saves canonical Nivara LoRA adapter artifacts (kind <c>lora_adapter</c>, version 1).
/// </summary>
public static class LoraAdapterIO
{
    /// <summary>The canonical artifact kind.</summary>
    public const string Kind = "lora_adapter";

    /// <summary>The canonical artifact format name.</summary>
    public const string FormatName = "nivara";

    /// <summary>The canonical artifact version.</summary>
    public const int Version = 1;

    /// <summary>
    /// Saves a canonical LoRA adapter artifact.
    /// </summary>
    /// <param name="path">Destination file path.</param>
    /// <param name="baseModelId">Base model identifier.</param>
    /// <param name="rank">LoRA rank.</param>
    /// <param name="alpha">LoRA alpha.</param>
    /// <param name="targets">Canonical target names.</param>
    /// <param name="slots">Ordered adapter slot data.</param>
    /// <param name="template">Optional template identifier.</param>
    /// <param name="trainableParams">Optional trainable parameter count.</param>
    /// <param name="metadata">Optional metadata.</param>
    public static void Save(
        string path,
        string baseModelId,
        int rank,
        float alpha,
        IReadOnlyList<string> targets,
        IReadOnlyList<LoraAdapterSlotData> slots,
        string? template = null,
        int? trainableParams = null,
        Dictionary<string, object>? metadata = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseModelId);
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(slots);

        var normalizedTargets = NormalizeTargets(targets);
        ValidateHeader(baseModelId, rank, alpha, normalizedTargets, slots.Count, source: null);

        var payload = new List<byte>();
        var manifestSlots = new List<LoraAdapterSlot>(slots.Count);
        for (int i = 0; i < slots.Count; i++)
        {
            var slot = slots[i] ?? throw new InvalidOperationException($"Adapter slot {i} is null.");
            ValidateSlotData(slot, i, rank, source: null);

            var aBytes = NivaraArtifactFormat.SerializeTensorValues(slot.A);
            var bBytes = NivaraArtifactFormat.SerializeTensorValues(slot.B);
            var aBlock = NivaraArtifactFormat.CreateBlock(aBytes, "float32", "none", CompressionLevel.Fastest, (ulong)payload.Count);
            payload.AddRange(aBlock.StoredBytes);
            var bBlock = NivaraArtifactFormat.CreateBlock(bBytes, "float32", "none", CompressionLevel.Fastest, (ulong)payload.Count);
            payload.AddRange(bBlock.StoredBytes);

            manifestSlots.Add(new LoraAdapterSlot
            {
                Index = slot.Index,
                Layer = slot.Layer,
                Target = slot.Target,
                InFeatures = slot.InFeatures,
                OutFeatures = slot.OutFeatures,
                A = new LoraAdapterTensorEntry
                {
                    DType = "float32",
                    Shape = [slot.InFeatures, rank],
                    Block = ToPublicBlock(aBlock)
                },
                B = new LoraAdapterTensorEntry
                {
                    DType = "float32",
                    Shape = [rank, slot.OutFeatures],
                    Block = ToPublicBlock(bBlock)
                }
            });
        }

        ValidateSlotCoverage(normalizedTargets, slots.Select(s => (s.Layer, s.Target)), source: null);

        var manifest = new LoraAdapterBundle
        {
            Format = FormatName,
            Kind = Kind,
            Version = Version,
            BaseModelId = baseModelId,
            Rank = rank,
            Alpha = alpha,
            Targets = normalizedTargets,
            Template = template,
            TrainableParams = trainableParams,
            Metadata = metadata,
            Slots = manifestSlots
        };

        using var ms = new MemoryStream();
        NivaraArtifactFormat.WriteEnvelope(ms, manifest, payload.ToArray());
        File.WriteAllBytes(path, ms.ToArray());
    }

    /// <summary>
    /// Loads a LoRA adapter from a canonical Nivara <c>.nva</c> artifact, a Hugging Face PEFT adapter directory,
    /// or a GGUF LoRA adapter file.
    /// </summary>
    /// <param name="path">Path to a canonical <c>.nva</c> adapter file, a PEFT adapter directory
    /// (<c>adapter_config.json</c> + <c>adapter_model.safetensors</c>), a PEFT <c>adapter_config.json</c> file,
    /// or a GGUF LoRA adapter file (<c>.gguf</c>).</param>
    /// <returns>The loaded adapter artifact.</returns>
    /// <exception cref="FileNotFoundException">The path does not exist.</exception>
    /// <exception cref="DirectoryNotFoundException">A PEFT adapter directory was expected but not found.</exception>
    /// <exception cref="InvalidOperationException">The adapter format is invalid or unsupported.</exception>
    public static LoraAdapterArtifact LoadAuto(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        if (Directory.Exists(path))
            return PeftLoraAdapterIO.Load(path);

        if (File.Exists(path))
        {
            if (string.Equals(Path.GetFileName(path), "adapter_config.json", StringComparison.OrdinalIgnoreCase))
            {
                var dir = Path.GetDirectoryName(path);
                if (string.IsNullOrEmpty(dir))
                    dir = ".";
                return PeftLoraAdapterIO.Load(path, Path.Combine(dir, "adapter_model.safetensors"));
            }

            if (LooksLikeGguf(path))
                return GgufLoraAdapterIO.Load(path);

            if (LooksLikeNivaraArtifact(path))
                return Load(path);

            throw new InvalidOperationException(BuildUnsupportedAdapterFormatMessage(path));
        }

        throw new FileNotFoundException(
            $"LoRA adapter not found: '{path}'. Expected a canonical Nivara adapter artifact (.nva), " +
            "a Hugging Face PEFT adapter directory containing adapter_config.json and adapter_model.safetensors, " +
            "or a GGUF LoRA adapter file (.gguf).",
            path);
    }

    static bool LooksLikeGguf(string path)
    {
        if (string.Equals(Path.GetExtension(path), ".gguf", StringComparison.OrdinalIgnoreCase))
            return true;

        try
        {
            using var stream = File.OpenRead(path);
            Span<byte> magic = stackalloc byte[4];
            if (stream.Read(magic) != 4)
                return false;
            return BinaryPrimitives.ReadUInt32LittleEndian(magic) == 0x46554747; // "GGUF"
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    static bool LooksLikeNivaraArtifact(string path)
    {
        try
        {
            using var stream = File.OpenRead(path);
            Span<byte> header = stackalloc byte[8];
            stream.ReadExactly(header);

            var manifestLength = BinaryPrimitives.ReadUInt64LittleEndian(header);
            var remaining = stream.Length - stream.Position;
            if (manifestLength == 0 || manifestLength > (ulong)remaining || manifestLength > 16 * 1024 * 1024)
                return false;

            var manifestBytes = new byte[(int)manifestLength];
            stream.ReadExactly(manifestBytes);

            using var document = JsonDocument.Parse(manifestBytes);
            if (document.RootElement.ValueKind != JsonValueKind.Object)
                return false;

            if (TryGetStringProperty(document.RootElement, "format", out var format)
                && string.Equals(format, FormatName, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }

            if (TryGetStringProperty(document.RootElement, "kind", out var kind)
                && IsKnownArtifactKind(kind))
            {
                return true;
            }

            return false;
        }
        catch (EndOfStreamException)
        {
            return false;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
        catch (JsonException)
        {
            return false;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    static bool TryGetStringProperty(JsonElement element, string propertyName, out string? value)
    {
        foreach (var property in element.EnumerateObject())
        {
            if (string.Equals(property.Name, propertyName, StringComparison.OrdinalIgnoreCase))
            {
                if (property.Value.ValueKind == JsonValueKind.String)
                {
                    value = property.Value.GetString();
                    return true;
                }

                value = null;
                return false;
            }
        }

        value = null;
        return false;
    }

    static bool IsKnownArtifactKind(string? kind)
        => string.Equals(kind, Kind, StringComparison.OrdinalIgnoreCase)
        || string.Equals(kind, "checkpoint", StringComparison.OrdinalIgnoreCase)
        || string.Equals(kind, "merged_model", StringComparison.OrdinalIgnoreCase);

    static string BuildUnsupportedAdapterFormatMessage(string path)
    {
        var fileName = Path.GetFileName(path);
        var extension = Path.GetExtension(path);

        var hint = string.Empty;
        if (string.Equals(extension, ".safetensors", StringComparison.OrdinalIgnoreCase)
            || string.Equals(extension, ".bin", StringComparison.OrdinalIgnoreCase))
        {
            hint = " For a Hugging Face PEFT adapter, pass the adapter directory containing adapter_config.json and adapter_model.safetensors (or pass the adapter_config.json file path), not a raw weights file.";
        }
        else if (string.Equals(extension, ".json", StringComparison.OrdinalIgnoreCase))
        {
            hint = " For a Hugging Face PEFT adapter, pass the adapter_config.json file path or the adapter directory containing adapter_config.json and adapter_model.safetensors.";
        }

        return $"Unsupported LoRA adapter format: '{fileName}'. Expected a canonical Nivara adapter artifact (.nva, lora_adapter v1), " +
            "a Hugging Face PEFT adapter directory containing adapter_config.json and adapter_model.safetensors, " +
            "a PEFT adapter_config.json file path, or a GGUF LoRA adapter file (.gguf)." +
            hint;
    }

    /// <summary>
    /// Loads a canonical LoRA adapter artifact and decodes slot tensors.
    /// </summary>
    /// <param name="path">Artifact file path.</param>
    /// <returns>The loaded adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"LoRA adapter artifact not found: {path}", path);

        var bytes = File.ReadAllBytes(path);
        using var ms = new MemoryStream(bytes);
        var (manifest, _, payload) = NivaraArtifactFormat.ReadEnvelope<LoraAdapterBundle>(ms, path, "lora_adapter");

        ValidateManifest(manifest, path);

        var slots = new List<LoraAdapterSlotData>(manifest.Slots.Count);
        for (int i = 0; i < manifest.Slots.Count; i++)
        {
            var slot = manifest.Slots[i] ?? throw NivaraArtifactFormat.Corrupt(path, $"Adapter slot {i} is null.");
            ValidateSlotManifest(slot, i, manifest.Rank, path);

            var a = ReadFloatTensor(slot.A!, manifest.Rank, slot.InFeatures, manifest.Rank, payload, path, $"slot[{i}].a");
            var b = ReadFloatTensor(slot.B!, manifest.Rank, slot.OutFeatures, manifest.Rank, payload, path, $"slot[{i}].b");

            // Shape convention: A is [inFeatures, rank], B is [rank, outFeatures]
            slots.Add(new LoraAdapterSlotData(slot.Index, slot.Layer, slot.Target ?? string.Empty, slot.InFeatures, slot.OutFeatures, a, b));
        }

        return new LoraAdapterArtifact(manifest, slots);
    }

    /// <summary>
    /// Validates a loaded adapter manifest and decoded slot data.
    /// </summary>
    /// <param name="artifact">The loaded artifact.</param>
    /// <param name="expectedBaseModelId">Optional expected base model id.</param>
    /// <param name="expectedTargets">Optional expected canonical targets.</param>
    public static void Validate(LoraAdapterArtifact artifact, string? expectedBaseModelId = null, IReadOnlyList<string>? expectedTargets = null)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ValidateManifest(artifact.Manifest, source: null);

        if (expectedBaseModelId is not null && !string.Equals(artifact.Manifest.BaseModelId, expectedBaseModelId, StringComparison.Ordinal))
            throw new InvalidOperationException(
                $"Cannot load LoRA adapter for base model '{expectedBaseModelId}': adapter was saved for base model '{artifact.Manifest.BaseModelId}'.");

        if (expectedTargets is not null)
        {
            var expected = NormalizeTargets(expectedTargets);
            var actual = NormalizeTargets(artifact.Manifest.Targets ?? []);
            if (!expected.SequenceEqual(actual, StringComparer.OrdinalIgnoreCase))
                throw new InvalidOperationException(
                    $"Cannot load LoRA adapter for targets [{string.Join(", ", expected)}]: adapter was saved for targets [{string.Join(", ", actual)}].");
        }

        if (artifact.Slots.Count != artifact.Manifest.Slots.Count)
            throw new InvalidOperationException($"Adapter slot data count mismatch: manifest has {artifact.Manifest.Slots.Count} slots but decoded {artifact.Slots.Count}.");

        for (int i = 0; i < artifact.Slots.Count; i++)
        {
            var s = artifact.Slots[i];
            var m = artifact.Manifest.Slots[i];
            ValidateSlotManifest(m, i, artifact.Manifest.Rank, source: null);
            if (s.Index != m.Index || s.Layer != m.Layer || !string.Equals(s.Target, m.Target, StringComparison.OrdinalIgnoreCase) ||
                s.InFeatures != m.InFeatures || s.OutFeatures != m.OutFeatures)
                throw new InvalidOperationException($"Adapter slot {i} metadata mismatch between manifest and decoded data.");
            if (s.A.Length != m.InFeatures * artifact.Manifest.Rank)
                throw new InvalidOperationException($"Adapter slot {i} A data length mismatch.");
            if (s.B.Length != artifact.Manifest.Rank * m.OutFeatures)
                throw new InvalidOperationException($"Adapter slot {i} B data length mismatch.");
        }
    }

    /// <summary>
    /// Parses and canonicalizes a comma-separated target list.
    /// </summary>
    /// <param name="targets">Target string (e.g. <c>q,v</c> or <c>Q,K,V,O,Gate,Up,Down</c>).</param>
    /// <returns>Distinct canonical target names in canonical order.</returns>
    public static string[] ParseTargets(string targets)
        => LoraTargetMapping.ParseCanonicalTargets(targets);

    /// <summary>
    /// Normalizes target names to canonical lowercase form, rejects duplicates, and returns them in canonical order.
    /// </summary>
    /// <returns>Distinct canonical target names in canonical order.</returns>
    public static string[] NormalizeTargets(IReadOnlyList<string> targets)
        => LoraTargetMapping.NormalizeCanonicalTargets(targets);

    static void ValidateManifest(LoraAdapterBundle manifest, string? source)
    {
        NivaraArtifactFormat.ValidateCommonEnvelope(manifest.Format, manifest.Kind, manifest.Version, Kind, source);
        if (string.IsNullOrWhiteSpace(manifest.BaseModelId))
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter baseModelId is missing.");

        var rawTargets = manifest.Targets ?? [];
        string[] targets;
        try
        {
            targets = NormalizeTargets(rawTargets);
        }
        catch (ArgumentException ex)
        {
            throw NivaraArtifactFormat.Corrupt(source, ex.Message);
        }

        ValidateManifestTargetList(rawTargets, targets, source);
        ValidateHeader(manifest.BaseModelId, manifest.Rank, manifest.Alpha, targets, manifest.Slots?.Count ?? -1, source);

        if (manifest.Slots is null)
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter slots are missing.");

        for (int i = 0; i < manifest.Slots.Count; i++)
        {
            if (manifest.Slots[i] is null)
                throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {i} is null.");
            ValidateSlotManifest(manifest.Slots[i], i, manifest.Rank, source);
        }

        ValidateSlotCoverage(targets, manifest.Slots.Select(s => (s.Layer, Target: s.Target ?? string.Empty)), source);
    }

    static void ValidateManifestTargetList(IReadOnlyList<string> rawTargets, string[] canonicalTargets, string? source)
    {
        if (rawTargets.Count != canonicalTargets.Length)
            throw NivaraArtifactFormat.Corrupt(source, $"LoRA adapter targets must be a distinct canonical set. Expected [{string.Join(", ", canonicalTargets)}], got [{FormatTargets(rawTargets)}].");

        for (int i = 0; i < canonicalTargets.Length; i++)
        {
            var actual = rawTargets[i]?.Trim().ToLowerInvariant() ?? string.Empty;
            if (!string.Equals(actual, canonicalTargets[i], StringComparison.Ordinal))
                throw NivaraArtifactFormat.Corrupt(source, $"LoRA adapter targets must be a distinct set in canonical order. Expected [{string.Join(", ", canonicalTargets)}], got [{FormatTargets(rawTargets)}].");
        }
    }

    static string FormatTargets(IReadOnlyList<string> targets)
        => string.Join(", ", targets.Select(t => (t?.Trim().ToLowerInvariant() ?? string.Empty)));

    static void ValidateHeader(string baseModelId, int rank, float alpha, IReadOnlyList<string> targets, int slotCount, string? source)
    {
        if (string.IsNullOrWhiteSpace(baseModelId))
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter baseModelId is missing.");
        if (rank <= 0)
            throw NivaraArtifactFormat.Corrupt(source, $"Invalid LoRA adapter rank {rank}. Rank must be > 0.");
        if (!float.IsFinite(alpha) || alpha <= 0f)
            throw NivaraArtifactFormat.Corrupt(source, $"Invalid LoRA adapter alpha {alpha}. Alpha must be finite and > 0.");
        if (targets is null || targets.Count == 0)
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter targets must not be empty.");
        if (slotCount < 0)
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter slots are missing.");
    }

    static void ValidateSlotManifest(LoraAdapterSlot slot, int i, int rank, string? source)
    {
        if (slot.Index != i)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot index mismatch at position {i}: file index={slot.Index}.");
        if (slot.Layer < 0)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {i} has invalid layer {slot.Layer}.");
        if (string.IsNullOrWhiteSpace(slot.Target))
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {i} is missing target.");
        _ = NormalizeTargets([slot.Target!])[0];
        if (slot.InFeatures <= 0 || slot.OutFeatures <= 0)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {i} has invalid features in={slot.InFeatures} out={slot.OutFeatures}.");

        ValidateTensorEntry(slot.A, i, "a", slot.InFeatures, rank, source);
        ValidateTensorEntry(slot.B, i, "b", rank, slot.OutFeatures, source);
    }

    static void ValidateSlotCoverage(IReadOnlyList<string> normalizedTargets, IEnumerable<(int Layer, string Target)> slots, string? source)
    {
        var targetSet = new HashSet<string>(normalizedTargets, StringComparer.OrdinalIgnoreCase);
        var seen = new HashSet<(int Layer, string Target)>();
        var layers = new SortedSet<int>();
        foreach (var (layer, rawTarget) in slots)
        {
            var target = NormalizeTargets([rawTarget]).Single();
            if (!targetSet.Contains(target))
                throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot target '{target}' is not declared in manifest targets [{string.Join(", ", normalizedTargets)}].");
            if (!seen.Add((layer, target)))
                throw NivaraArtifactFormat.Corrupt(source, $"Duplicate adapter slot for layer {layer} target '{target}'.");
            layers.Add(layer);
        }

        if (layers.Count == 0)
            throw NivaraArtifactFormat.Corrupt(source, "LoRA adapter slots are missing.");

        if (layers.Min != 0 || layers.Max != layers.Count - 1)
            throw NivaraArtifactFormat.Corrupt(source, $"LoRA adapter slots must form contiguous layer indices starting at 0. Found [{string.Join(", ", layers)}].");

        foreach (var layer in layers)
        {
            foreach (var target in normalizedTargets)
            {
                if (!seen.Contains((layer, target)))
                    throw NivaraArtifactFormat.Corrupt(source, $"LoRA adapter is missing slot for layer {layer} target '{target}'. Every declared target must have a slot in every layer.");
            }
        }
    }

    static void ValidateTensorEntry(LoraAdapterTensorEntry? entry, int slotIndex, string name, int expectedRows, int expectedCols, string? source)
    {
        if (entry is null)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {slotIndex} is missing tensor '{name}'.");
        if (string.IsNullOrWhiteSpace(entry.DType))
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {slotIndex} tensor '{name}' is missing dtype.");
        if (entry.Shape is null || entry.Shape.Length != 2)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {slotIndex} tensor '{name}' shape must have rank 2.");

        if (entry.Shape[0] != expectedRows || entry.Shape[1] != expectedCols)
            throw NivaraArtifactFormat.Corrupt(source,
                $"Adapter slot {slotIndex} tensor '{name}' shape mismatch: expected [{expectedRows}, {expectedCols}], got [{string.Join(", ", entry.Shape)}].");

        if (entry.Block is null)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {slotIndex} tensor '{name}' is missing block.");

        var elementCount = checked(expectedRows * expectedCols);
        var size = NivaraArtifactFormat.GetElementSize(entry.DType!, source, $"slot[{slotIndex}].{name}");
        var expectedBytes = checked((ulong)elementCount * (ulong)size);
        if (string.Equals(entry.Block.Compression, "none", StringComparison.Ordinal) && entry.Block.Length != expectedBytes)
            throw NivaraArtifactFormat.Corrupt(source, $"Adapter slot {slotIndex} tensor '{name}' block length mismatch.");
    }

    static void ValidateSlotData(LoraAdapterSlotData slot, int i, int rank, string? source)
    {
        if (slot.Index != i)
            throw new InvalidOperationException($"Adapter slot index mismatch at position {i}: slot index={slot.Index}.");
        if (slot.Layer < 0)
            throw new InvalidOperationException($"Adapter slot {i} has invalid layer {slot.Layer}.");
        if (string.IsNullOrWhiteSpace(slot.Target))
            throw new InvalidOperationException($"Adapter slot {i} is missing target.");
        NormalizeTargets([slot.Target]);
        if (slot.InFeatures <= 0 || slot.OutFeatures <= 0)
            throw new InvalidOperationException($"Adapter slot {i} has invalid features in={slot.InFeatures} out={slot.OutFeatures}.");
        if (slot.A is null || slot.B is null)
            throw new InvalidOperationException($"Adapter slot {i} is missing tensor data.");
        if (slot.A.Length != slot.InFeatures * rank)
            throw new InvalidOperationException($"Adapter slot {i} A data length mismatch.");
        if (slot.B.Length != rank * slot.OutFeatures)
            throw new InvalidOperationException($"Adapter slot {i} B data length mismatch.");
    }

    static float[] ReadFloatTensor(LoraAdapterTensorEntry entry, int rank, int rows, int cols, byte[] payload, string? source, string context)
    {
        var block = ToInternalBlock(entry.Block!);
        var bytes = NivaraArtifactFormat.ReadBlock(payload, block, verifyChecksum: true, source, context);
        var dtype = entry.DType ?? "float32";
        int expected = checked(rows * cols);

        if (string.Equals(dtype, "float32", StringComparison.OrdinalIgnoreCase) || string.Equals(dtype, "Single", StringComparison.Ordinal))
            return NivaraArtifactFormat.DeserializeTensorValues<float>(bytes, expected, context, source);

        if (string.Equals(dtype, "float64", StringComparison.OrdinalIgnoreCase) || string.Equals(dtype, "Double", StringComparison.Ordinal))
        {
            var d = NivaraArtifactFormat.DeserializeTensorValues<double>(bytes, expected, context, source);
            var f = new float[d.Length];
            for (int i = 0; i < d.Length; i++) f[i] = (float)d[i];
            return f;
        }

        throw NivaraArtifactFormat.Corrupt(source, $"Unsupported LoRA tensor dtype '{dtype}' for {context}. v1 supports float32 (and float64 read). ");
    }

    static LoraAdapterBlockRef ToPublicBlock(ArtifactBlockRef block)
        => new()
        {
            Offset = block.Offset,
            Length = block.Length,
            Encoding = block.Encoding,
            Compression = block.Compression,
            Checksum = block.Checksum
        };

    static ArtifactBlockRef ToInternalBlock(LoraAdapterBlockRef block)
        => new()
        {
            Offset = block.Offset,
            Length = block.Length,
            Encoding = block.Encoding,
            Compression = block.Compression,
            Checksum = block.Checksum
        };
}

/// <summary>
/// A loaded canonical LoRA adapter artifact (manifest + decoded slot tensors).
/// </summary>
/// <param name="Manifest">The adapter manifest.</param>
/// <param name="Slots">The decoded slot tensor data in manifest order.</param>
public sealed record LoraAdapterArtifact(LoraAdapterBundle Manifest, IReadOnlyList<LoraAdapterSlotData> Slots);

/// <summary>
/// Decoded tensor data for one LoRA adapter slot.
/// </summary>
/// <param name="Index">Slot index.</param>
/// <param name="Layer">Transformer layer index.</param>
/// <param name="Target">Canonical target name.</param>
/// <param name="InFeatures">Input feature count.</param>
/// <param name="OutFeatures">Output feature count.</param>
/// <param name="A">A matrix values (row-major, [inFeatures, rank]).</param>
/// <param name="B">B matrix values (row-major, [rank, outFeatures]).</param>
public sealed record LoraAdapterSlotData(
    int Index,
    int Layer,
    string Target,
    int InFeatures,
    int OutFeatures,
    float[] A,
    float[] B);
