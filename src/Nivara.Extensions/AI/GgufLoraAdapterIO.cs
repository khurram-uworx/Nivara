using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Nivara.AI;

/// <summary>
/// Imports and exports GGUF LoRA adapters (llama.cpp ecosystem) for Llama-family models.
/// </summary>
/// <remarks>
/// <para>Supported subset: GGUF v2/v3 little-endian LoRA adapter files (<c>general.type=adapter</c>,
/// <c>adapter.type=lora</c>) containing only Llama-family projection LoRA tensors
/// (<c>blk.{i}.attn_q/k/v/attn_output.weight</c>, <c>blk.{i}.ffn_gate/up/down.weight</c>).</para>
/// <para>GGUF tensor shapes follow ggml ne layout (lora_a ne=[in,rank], lora_b ne=[rank,out], logical
/// [rank,in]/[out,rank]) and are transposed on import to Nivara layout A [in,rank], B [rank,out] (same
/// transpose rule as PEFT).</para>
/// <para>Tensor dtypes: F32/F16/BF16 and the GGUF block-quantized Q4_0/Q8_0 (32-element blocks, fp16 block
/// scale; import dequantizes, export quantizes). Quantized tensors require both ne0 dimensions to be
/// multiples of 32.</para>
/// <para>Unsupported cases fail loudly: other quantized tensor types (Q4_1/Q5_*/Q6_K/…), token-embedding/norm/unknown
/// tensors, missing/invalid metadata, shape mismatches, or non-little-endian files.</para>
/// </remarks>
public static class GgufLoraAdapterIO
{
    const uint GgufMagic = 0x46554747; // "GGUF" LE
    const uint GgufVersion3 = 3;
    const uint GgufVersion2 = 2;
    const uint DefaultAlignment = 32;

    const int Q4_0BlockElements = 32;
    const int Q4_0BlockBytes = 18;
    const int Q8_0BlockElements = 32;
    const int Q8_0BlockBytes = 34;

    const string KeyGeneralType = "general.type";
    const string KeyAdapterType = "adapter.type";
    const string KeyAdapterLoraAlpha = "adapter.lora.alpha";
    const string KeyGeneralArchitecture = "general.architecture";
    const string KeyNivaraBaseModelId = "nivara.base_model_id";

    /// <summary>
    /// Loads a GGUF LoRA adapter file into a canonical Nivara LoRA adapter artifact.
    /// </summary>
    /// <param name="ggufPath">Path to a <c>.gguf</c> LoRA adapter file.</param>
    /// <returns>The imported adapter artifact.</returns>
    public static LoraAdapterArtifact Load(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF LoRA adapter file not found: {ggufPath}", ggufPath);

        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: false);
        return ReadCore(reader, ggufPath);
    }

    /// <summary>
    /// Exports a canonical Nivara LoRA adapter artifact to a GGUF LoRA adapter file (float32 weights).
    /// </summary>
    /// <param name="artifact">The canonical adapter artifact.</param>
    /// <param name="ggufPath">Destination <c>.gguf</c> file path.</param>
    /// <param name="architecture">GGUF <c>general.architecture</c> value. Defaults to metadata <c>gguf.architecture</c> or <c>llama</c>.</param>
    public static void Save(LoraAdapterArtifact artifact, string ggufPath, string? architecture = null)
        => Save(artifact, ggufPath, GgufLoraWeightDType.Float32, architecture, onWarning: null);

    /// <summary>
    /// Exports a canonical Nivara LoRA adapter artifact to a GGUF LoRA adapter file.
    /// </summary>
    /// <param name="artifact">The canonical adapter artifact.</param>
    /// <param name="ggufPath">Destination <c>.gguf</c> file path.</param>
    /// <param name="weightDType">Weight dtype for adapter tensors: F32/F16/BF16 or the quantized Q4_0/Q8_0
    /// (quantized types are lossy and require 32-element block alignment).</param>
    /// <param name="architecture">GGUF <c>general.architecture</c> value. Defaults to metadata <c>gguf.architecture</c> or <c>llama</c>.</param>
    public static void Save(LoraAdapterArtifact artifact, string ggufPath, GgufLoraWeightDType weightDType, string? architecture = null)
        => Save(artifact, ggufPath, weightDType, architecture, onWarning: null);

    /// <summary>
    /// Exports a canonical Nivara LoRA adapter artifact to a GGUF LoRA adapter file.
    /// </summary>
    /// <param name="artifact">The canonical adapter artifact.</param>
    /// <param name="ggufPath">Destination <c>.gguf</c> file path.</param>
    /// <param name="weightDType">Weight dtype for adapter tensors: F32/F16/BF16 or the quantized Q4_0/Q8_0
    /// (quantized types are lossy and require 32-element block alignment).</param>
    /// <param name="architecture">GGUF <c>general.architecture</c> value. Defaults to metadata <c>gguf.architecture</c> or <c>llama</c>.</param>
    /// <param name="onWarning">Optional callback invoked with a warning message when quantized export detects
    /// fp16 block-scale underflow (a non-zero block whose scale rounds to fp16 zero). No warning for all-zero
    /// blocks. Default: no warning.</param>
    /// <remarks>
    /// For Q4_0/Q8_0, the per-32-element block scale is stored as fp16 (ggml-compatible). If a non-zero block's
    /// scale rounds to fp16 zero, that block is stored/decoded as zeros (silent data loss in ggml, matching
    /// ggml behavior). Use <paramref name="onWarning"/> to surface this, or prefer float32/float16/bf16 export
    /// when fidelity matters.
    /// </remarks>
    public static void Save(LoraAdapterArtifact artifact, string ggufPath, GgufLoraWeightDType weightDType, string? architecture, Action<string>? onWarning)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        LoraAdapterIO.Validate(artifact);
        ValidateArtifactForExport(artifact);

        var resolvedArch = ResolveArchitecture(artifact, architecture);
        var dir = Path.GetDirectoryName(ggufPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        using var stream = File.Create(ggufPath);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: false);
        WriteCore(writer, artifact, weightDType, resolvedArch, onWarning);
    }

    static LoraAdapterArtifact ReadCore(BinaryReader reader, string source)
    {
        var magic = reader.ReadUInt32();
        if (magic != GgufMagic)
            throw new InvalidOperationException($"Not a GGUF file: '{source}' (bad magic 0x{magic:X8}).");

        var version = reader.ReadUInt32();
        if (version is not (GgufVersion2 or GgufVersion3))
            throw new NotSupportedException($"Unsupported GGUF version {version} in '{source}'. Only GGUF v2/v3 little-endian is supported.");

        var tensorCount = checked((long)reader.ReadUInt64());
        var kvCount = checked((long)reader.ReadUInt64());
        if (tensorCount < 0 || kvCount < 0)
            throw new InvalidOperationException($"Invalid GGUF header counts in '{source}'.");

        var metadata = new Dictionary<string, object?>(StringComparer.Ordinal);
        for (long i = 0; i < kvCount; i++)
        {
            var key = ReadGgufString(reader, source, $"metadata[{i}].key");
            var valueType = (GgufValueType)reader.ReadUInt32();
            metadata[key] = ReadMetadataValue(reader, valueType, source, key);
        }

        ValidateMetadata(metadata, source, out var alpha, out var baseModelId);

        var infos = new List<GgufTensorInfo>((int)Math.Min(tensorCount, int.MaxValue));
        for (long i = 0; i < tensorCount; i++)
        {
            var name = ReadGgufString(reader, source, $"tensor[{i}].name");
            var nDims = reader.ReadUInt32();
            if (nDims is 0 or > 4)
                throw new NotSupportedException($"Unsupported GGUF tensor rank {nDims} for '{name}' in '{source}'. Only 2D LoRA tensors are supported.");

            var dims = new ulong[nDims];
            for (uint d = 0; d < nDims; d++)
                dims[d] = reader.ReadUInt64();

            var type = (GgmlType)reader.ReadUInt32();
            var offset = reader.ReadUInt64();
            infos.Add(new GgufTensorInfo(name, dims, type, offset));
        }

        var alignment = GetAlignment(metadata);
        var dataStart = AlignUp((ulong)reader.BaseStream.Position, alignment);
        if ((ulong)reader.BaseStream.Length < dataStart)
            throw new InvalidOperationException($"GGUF file '{source}' is truncated before tensor data.");

        var tensors = ReadTensors(reader, infos, dataStart, source);
        var slots = BuildSlots(tensors, source);

        var presentTargets = LoraTargetMapping.NormalizeCanonicalTargets(slots.Select(s => s.Target).ToArray());
        var rank = InferRank(slots, source);
        var importMetadata = BuildImportMetadata(metadata);

        var tempPath = Path.Combine(Path.GetTempPath(), $"nivara-gguf-import-{Guid.NewGuid():N}.nva");
        try
        {
            LoraAdapterIO.Save(tempPath, baseModelId, rank, alpha, presentTargets, slots, metadata: importMetadata);
            return LoraAdapterIO.Load(tempPath);
        }
        finally
        {
            try { if (File.Exists(tempPath)) File.Delete(tempPath); } catch { }
        }
    }

    static void WriteCore(BinaryWriter writer, LoraAdapterArtifact artifact, GgufLoraWeightDType weightDType, string architecture, Action<string>? onWarning)
    {
        var metadata = BuildExportMetadata(artifact, architecture);
        var tensorSpecs = BuildTensorSpecs(artifact, weightDType, onWarning);

        writer.Write(GgufMagic);
        writer.Write(GgufVersion3);
        writer.Write((ulong)tensorSpecs.Count);
        writer.Write((ulong)metadata.Count);

        foreach (var kv in metadata)
            WriteMetadataKv(writer, kv.Key, kv.Value);

        ulong offset = 0;
        foreach (var tensor in tensorSpecs)
        {
            WriteGgufString(writer, tensor.Name);
            writer.Write((uint)2);
            writer.Write((ulong)tensor.Ne0);
            writer.Write((ulong)tensor.Ne1);
            writer.Write((uint)tensor.Type);
            writer.Write(offset);
            offset += (ulong)tensor.Bytes.Length;
            offset = AlignUp(offset, DefaultAlignment);
        }

        var dataStart = AlignUp((ulong)writer.BaseStream.Position, DefaultAlignment);
        WritePadding(writer, (long)dataStart - writer.BaseStream.Position);

        ulong written = 0;
        for (int i = 0; i < tensorSpecs.Count; i++)
        {
            var bytes = tensorSpecs[i].Bytes;
            writer.Write(bytes);
            written += (ulong)bytes.Length;
            if (i < tensorSpecs.Count - 1)
            {
                var aligned = AlignUp(written, DefaultAlignment);
                WritePadding(writer, (long)(aligned - written));
                written = aligned;
            }
        }
    }

    static List<GgufTensorSpec> BuildTensorSpecs(LoraAdapterArtifact artifact, GgufLoraWeightDType weightDType, Action<string>? onWarning)
    {
        var specs = new List<GgufTensorSpec>(artifact.Slots.Count * 2);
        foreach (var slot in artifact.Slots.OrderBy(s => s.Index))
        {
            var (aNe0, aNe1, aData) = ToGgufMatrixA(slot.A, slot.InFeatures, artifact.Manifest.Rank);
            var (bNe0, bNe1, bData) = ToGgufMatrixB(slot.B, artifact.Manifest.Rank, slot.OutFeatures);
            ValidateQuantizedDimensions(weightDType, slot, aNe0, bNe0);
            var baseName = ToGgufBaseName(slot.Layer, slot.Target);
            var (type, aBytes) = EncodeTensor(aData, weightDType, baseName + ".lora_a", onWarning);
            var (_, bBytes) = EncodeTensor(bData, weightDType, baseName + ".lora_b", onWarning);

            specs.Add(new GgufTensorSpec(baseName + ".lora_a", aNe0, aNe1, type, aBytes));
            specs.Add(new GgufTensorSpec(baseName + ".lora_b", bNe0, bNe1, type, bBytes));
        }

        specs.Sort(static (left, right) => StringComparer.Ordinal.Compare(left.Name, right.Name));
        // Recompute offsets after sort in WriteCore; offsets are assigned sequentially there.
        return specs;
    }

    static void ValidateQuantizedDimensions(GgufLoraWeightDType weightDType, LoraAdapterSlotData slot, int aNe0, int bNe0)
    {
        int blockElements = weightDType switch
        {
            GgufLoraWeightDType.Q4_0 => Q4_0BlockElements,
            GgufLoraWeightDType.Q8_0 => Q8_0BlockElements,
            _ => 0
        };
        if (blockElements == 0)
            return;

        if (aNe0 % blockElements != 0)
            throw new NotSupportedException($"GGUF {weightDType} export requires lora_a ne0 (inFeatures={aNe0}) to be a multiple of the {blockElements}-element block for layer {slot.Layer} target '{slot.Target}'.");
        if (bNe0 % blockElements != 0)
            throw new NotSupportedException($"GGUF {weightDType} export requires lora_b ne0 (rank={bNe0}) to be a multiple of the {blockElements}-element block for layer {slot.Layer} target '{slot.Target}'.");
    }

    static List<KeyValuePair<string, object>> BuildExportMetadata(LoraAdapterArtifact artifact, string architecture)
    {
        var baseModelId = string.IsNullOrWhiteSpace(artifact.Manifest.BaseModelId) ? "unknown" : artifact.Manifest.BaseModelId;
        return
        [
            new(KeyGeneralType, "adapter"),
            new(KeyAdapterType, "lora"),
            new(KeyGeneralArchitecture, architecture),
            new(KeyAdapterLoraAlpha, artifact.Manifest.Alpha),
            new(KeyNivaraBaseModelId, baseModelId),
        ];
    }

    static Dictionary<string, object>? BuildImportMetadata(Dictionary<string, object?> metadata)
    {
        var result = new Dictionary<string, object>(StringComparer.Ordinal);
        if (metadata.TryGetValue(KeyGeneralArchitecture, out var arch) && arch is string archText && !string.IsNullOrWhiteSpace(archText))
            result["gguf.architecture"] = archText;
        return result.Count == 0 ? null : result;
    }

    static void ValidateMetadata(Dictionary<string, object?> metadata, string source, out float alpha, out string baseModelId)
    {
        if (!metadata.TryGetValue(KeyGeneralType, out var generalTypeObj) || generalTypeObj is not string generalType || !string.Equals(generalType, "adapter", StringComparison.Ordinal))
            throw new InvalidOperationException($"GGUF file '{source}' is not a LoRA adapter (missing/invalid {KeyGeneralType}='adapter').");

        if (!metadata.TryGetValue(KeyAdapterType, out var adapterTypeObj) || adapterTypeObj is not string adapterType || !string.Equals(adapterType, "lora", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"GGUF file '{source}' is not a LoRA adapter (missing/invalid {KeyAdapterType}='lora').");

        if (!metadata.TryGetValue(KeyAdapterLoraAlpha, out var alphaObj) || alphaObj is null)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' is missing required metadata '{KeyAdapterLoraAlpha}'.");

        alpha = alphaObj switch
        {
            float f => f,
            double d => (float)d,
            int i => i,
            uint ui => ui,
            long l => l,
            ulong ul => ul,
            _ => throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has unsupported alpha type '{alphaObj.GetType().Name}'.")
        };

        if (!float.IsFinite(alpha) || alpha <= 0f)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has invalid {KeyAdapterLoraAlpha}={alpha.ToString(CultureInfo.InvariantCulture)}.");

        if (metadata.TryGetValue(KeyNivaraBaseModelId, out var baseModelIdObj) && baseModelIdObj is string bm && !string.IsNullOrWhiteSpace(bm))
            baseModelId = bm;
        else
            baseModelId = "unknown";
    }

    static Dictionary<string, (float[] Data, int[] Shape, GgmlType Type)> ReadTensors(
        BinaryReader reader,
        List<GgufTensorInfo> infos,
        ulong dataStart,
        string source)
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape, GgmlType Type)>(StringComparer.Ordinal);
        foreach (var info in infos)
        {
            if (info.Dims.Length != 2)
                throw new NotSupportedException($"Unsupported GGUF tensor '{info.Name}' rank {info.Dims.Length} in '{source}'. Only 2D LoRA adapter tensors are supported.");

            var ne0 = checked((int)info.Dims[0]);
            var ne1 = checked((int)info.Dims[1]);
            if (ne0 <= 0 || ne1 <= 0)
                throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' has invalid dimensions [{ne0},{ne1}].");

            long elementCount = (long)ne0 * ne1;
            long byteCount = GetTensorByteLength(info.Type, ne0, ne1, source, info.Name);
            ulong abs = checked(dataStart + info.Offset);
            if (abs + (ulong)byteCount > (ulong)reader.BaseStream.Length)
                throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' is truncated or out of bounds.");

            reader.BaseStream.Position = checked((long)abs);
            var bytes = reader.ReadBytes(checked((int)byteCount));
            if (bytes.Length != byteCount)
                throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' could not be fully read.");

            var data = DecodeTensor(bytes, info.Type, elementCount, source, info.Name);
            // Store GGUF logical shape as [rows, cols] = [ne1, ne0] for transpose logic.
            result[info.Name] = (data, [ne1, ne0], info.Type);
        }

        return result;
    }

    static List<LoraAdapterSlotData> BuildSlots(Dictionary<string, (float[] Data, int[] Shape, GgmlType Type)> tensors, string source)
    {
        var pairs = new Dictionary<(int Layer, string Target), (float[]? A, int[]? AShape, float[]? B, int[]? BShape)>();
        var unexpected = new List<string>();

        foreach (var (name, tensor) in tensors)
        {
            if (!TryParseTensorName(name, out var layer, out var target, out var matrix))
            {
                if (name.Contains(".lora_a", StringComparison.Ordinal) || name.Contains(".lora_b", StringComparison.Ordinal) || name.Contains("lora", StringComparison.Ordinal))
                    unexpected.Add(name);
                else
                    unexpected.Add(name);
                continue;
            }

            if (!pairs.TryGetValue((layer, target), out var pair))
                pair = (null, null, null, null);

            if (matrix == 'a')
            {
                if (pair.A is not null)
                    throw new InvalidOperationException($"Duplicate GGUF LoRA tensor '{name}' in '{source}'.");
                pair = (tensor.Data, tensor.Shape, pair.B, pair.BShape);
            }
            else
            {
                if (pair.B is not null)
                    throw new InvalidOperationException($"Duplicate GGUF LoRA tensor '{name}' in '{source}'.");
                pair = (pair.A, pair.AShape, tensor.Data, tensor.Shape);
            }

            pairs[(layer, target)] = pair;
        }

        if (unexpected.Count > 0)
        {
            unexpected.Sort(StringComparer.Ordinal);
            throw new NotSupportedException($"GGUF LoRA adapter '{source}' contains unsupported tensor(s): {string.Join(", ", unexpected.Take(8))}. Only Llama-family projection LoRA tensors (q/k/v/o/gate/up/down) are supported.");
        }

        var slots = new List<LoraAdapterSlotData>(pairs.Count);
        foreach (var ((layer, target), pair) in pairs.OrderBy(p => p.Key.Layer).ThenBy(p => TargetOrder(p.Key.Target)).ThenBy(p => p.Key.Target, StringComparer.Ordinal))
        {
            if (pair.A is null || pair.AShape is null || pair.B is null || pair.BShape is null)
                throw new InvalidOperationException($"GGUF LoRA adapter '{source}' is missing one side of the A/B pair for layer {layer} target '{target}'.");

            var (inFeatures, outFeatures, rank) = ValidateAndInferShape(pair.AShape, pair.BShape, layer, target, source);
            var a = Transpose(pair.A, rank, inFeatures);      // [rank,in] -> [in,rank]
            var b = Transpose(pair.B, outFeatures, rank);     // [out,rank] -> [rank,out]
            slots.Add(new LoraAdapterSlotData(slots.Count, layer, target, inFeatures, outFeatures, a, b));
        }

        if (slots.Count == 0)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' contains no supported LoRA tensor pairs.");

        for (int i = 0; i < slots.Count; i++)
        {
            if (slots[i].Index != i)
                slots[i] = slots[i] with { Index = i };
        }

        return slots;
    }

    static (int InFeatures, int OutFeatures, int Rank) ValidateAndInferShape(int[] aShape, int[] bShape, int layer, string target, string source)
    {
        // aShape is [ne1, ne0] = [rank, inFeatures] logical rows/cols for GGUF lora_a.
        // bShape is [ne1, ne0] = [outFeatures, rank].
        if (aShape.Length != 2 || bShape.Length != 2)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has non-2D tensor shapes for layer {layer} target '{target}'.");

        var rank = aShape[0];
        var inFeatures = aShape[1];
        var outFeatures = bShape[0];
        var rankB = bShape[1];

        if (rank <= 0 || inFeatures <= 0 || outFeatures <= 0)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has invalid tensor shape for layer {layer} target '{target}'.");

        if (rankB != rank)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has rank mismatch for layer {layer} target '{target}': lora_a rank {rank}, lora_b rank {rankB}.");

        return (inFeatures, outFeatures, rank);
    }

    static bool TryParseTensorName(string name, out int layer, out string target, out char matrix)
    {
        layer = -1;
        target = string.Empty;
        matrix = '\0';

        if (name.EndsWith(".lora_a", StringComparison.Ordinal))
            matrix = 'a';
        else if (name.EndsWith(".lora_b", StringComparison.Ordinal))
            matrix = 'b';
        else
            return false;

        var baseName = name[..^".lora_a".Length];
        return TryParseGgufBaseName(baseName, out layer, out target);
    }

    static bool TryParseGgufBaseName(string baseName, out int layer, out string target)
    {
        layer = -1;
        target = string.Empty;

        const string prefix = "blk.";
        if (!baseName.StartsWith(prefix, StringComparison.Ordinal))
            return false;

        var rest = baseName[prefix.Length..];
        var dot = rest.IndexOf('.');
        if (dot <= 0)
            return false;

        if (!int.TryParse(rest[..dot], NumberStyles.None, CultureInfo.InvariantCulture, out layer) || layer < 0)
            return false;

        var suffix = rest[(dot + 1)..];
        target = suffix switch
        {
            "attn_q.weight" => "q",
            "attn_k.weight" => "k",
            "attn_v.weight" => "v",
            "attn_output.weight" => "o",
            "ffn_gate.weight" => "gate",
            "ffn_up.weight" => "up",
            "ffn_down.weight" => "down",
            _ => string.Empty
        };

        return target.Length > 0;
    }

    static string ToGgufBaseName(int layer, string target)
    {
        var suffix = target switch
        {
            "q" => "attn_q.weight",
            "k" => "attn_k.weight",
            "v" => "attn_v.weight",
            "o" => "attn_output.weight",
            "gate" => "ffn_gate.weight",
            "up" => "ffn_up.weight",
            "down" => "ffn_down.weight",
            _ => throw new NotSupportedException($"Unsupported canonical LoRA target '{target}' for GGUF export. Supported: q, k, v, o, gate, up, down.")
        };
        return $"blk.{layer.ToString(CultureInfo.InvariantCulture)}.{suffix}";
    }

    static int TargetOrder(string target) => target switch
    {
        "q" => 0,
        "k" => 1,
        "v" => 2,
        "o" => 3,
        "gate" => 4,
        "up" => 5,
        "down" => 6,
        _ => 100
    };

    static int InferRank(IReadOnlyList<LoraAdapterSlotData> slots, string source)
    {
        int rank = slots[0].A.Length / slots[0].InFeatures;
        if (rank <= 0 || rank * slots[0].InFeatures != slots[0].A.Length)
            throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has inconsistent rank/inFeatures in slot 0.");
        foreach (var slot in slots)
        {
            var r = slot.A.Length / slot.InFeatures;
            if (r != rank)
                throw new InvalidOperationException($"GGUF LoRA adapter '{source}' has inconsistent ranks (expected {rank}, got {r} for layer {slot.Layer} target '{slot.Target}').");
        }
        return rank;
    }

    static string ResolveArchitecture(LoraAdapterArtifact artifact, string? architecture)
    {
        if (!string.IsNullOrWhiteSpace(architecture))
            return architecture.Trim();

        if (artifact.Manifest.Metadata is { } metadata
            && metadata.TryGetValue("gguf.architecture", out var value))
        {
            var text = value switch
            {
                string s => s,
                System.Text.Json.JsonElement { ValueKind: System.Text.Json.JsonValueKind.String } e => e.GetString(),
                _ => null
            };

            if (!string.IsNullOrWhiteSpace(text))
                return text.Trim();
        }

        return "llama";
    }

    static void ValidateArtifactForExport(LoraAdapterArtifact artifact)
    {
        if (artifact.Slots.Count == 0)
            throw new InvalidOperationException("Cannot export an empty LoRA adapter to GGUF.");

        var seen = new HashSet<(int Layer, string Target)>();
        foreach (var slot in artifact.Slots)
        {
            if (string.IsNullOrWhiteSpace(slot.Target))
                throw new InvalidOperationException($"Adapter slot {slot.Index} is missing target.");
            if (!seen.Add((slot.Layer, slot.Target)))
                throw new InvalidOperationException($"Duplicate adapter slot for layer {slot.Layer} target '{slot.Target}'.");
            _ = ToGgufBaseName(slot.Layer, slot.Target); // validates supported target
        }
    }

    static (int Ne0, int Ne1, float[] Data) ToGgufMatrixA(float[] a, int inFeatures, int rank)
    {
        // Nivara A is [inFeatures, rank] row-major. GGUF lora_a logical shape is [rank, inFeatures] (ne=[inFeatures, rank]).
        if (a.Length != inFeatures * rank)
            throw new InvalidOperationException("LoRA A tensor length does not match inFeatures*rank.");
        return (inFeatures, rank, Transpose(a, inFeatures, rank));
    }

    static (int Ne0, int Ne1, float[] Data) ToGgufMatrixB(float[] b, int rank, int outFeatures)
    {
        // Nivara B is [rank, outFeatures] row-major. GGUF lora_b logical shape is [outFeatures, rank] (ne=[rank, outFeatures]).
        if (b.Length != rank * outFeatures)
            throw new InvalidOperationException("LoRA B tensor length does not match rank*outFeatures.");
        return (rank, outFeatures, Transpose(b, rank, outFeatures));
    }

    static float[] Transpose(float[] source, int rows, int cols)
    {
        if (source.Length != rows * cols)
            throw new InvalidOperationException($"Cannot transpose tensor: source length {source.Length} does not match shape [{rows}, {cols}].");

        var transposed = new float[source.Length];
        for (int r = 0; r < rows; r++)
        {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++)
                transposed[(c * rows) + r] = source[rowOffset + c];
        }

        return transposed;
    }

    static (GgmlType Type, byte[] Bytes) EncodeTensor(float[] data, GgufLoraWeightDType dtype, string tensorName, Action<string>? onWarning)
    {
        return dtype switch
        {
            GgufLoraWeightDType.Float32 => (GgmlType.F32, ToF32Bytes(data)),
            GgufLoraWeightDType.Float16 => (GgmlType.F16, ToF16Bytes(data)),
            GgufLoraWeightDType.BFloat16 => (GgmlType.BF16, ToBF16Bytes(data)),
            GgufLoraWeightDType.Q4_0 => (GgmlType.Q4_0, ToQ4_0Bytes(data, tensorName, onWarning)),
            GgufLoraWeightDType.Q8_0 => (GgmlType.Q8_0, ToQ8_0Bytes(data, tensorName, onWarning)),
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "Unsupported GGUF LoRA weight dtype.")
        };
    }

    static float[] DecodeTensor(byte[] bytes, GgmlType type, long elementCount, string source, string tensorName)
    {
        return type switch
        {
            GgmlType.F32 => ReadF32(bytes, elementCount),
            GgmlType.F16 => ReadF16(bytes, elementCount),
            GgmlType.BF16 => ReadBF16(bytes, elementCount),
            GgmlType.Q4_0 => ReadQ4_0(bytes, elementCount, source, tensorName),
            GgmlType.Q8_0 => ReadQ8_0(bytes, elementCount, source, tensorName),
            _ => throw new NotSupportedException($"GGUF LoRA adapter '{source}' tensor '{tensorName}' has unsupported type {type}. Supported tensor types: F32, F16, BF16, Q4_0, Q8_0 (no other quantized types).")
        };
    }

    static long GetTensorByteLength(GgmlType type, int ne0, int ne1, string source, string tensorName)
    {
        var (blockElements, blockBytes) = GetBlockLayout(type, source, tensorName);
        if (ne0 % blockElements != 0)
            throw new NotSupportedException($"GGUF LoRA adapter '{source}' tensor '{tensorName}' has ne0={ne0}, which is not a multiple of the {type} block size {blockElements}.");

        long elementCount = (long)ne0 * ne1;
        return checked(elementCount / blockElements * blockBytes);
    }

    static (int BlockElements, int BlockBytes) GetBlockLayout(GgmlType type, string source, string tensorName) => type switch
    {
        GgmlType.F32 => (1, 4),
        GgmlType.F16 => (1, 2),
        GgmlType.BF16 => (1, 2),
        GgmlType.Q4_0 => (Q4_0BlockElements, Q4_0BlockBytes),
        GgmlType.Q8_0 => (Q8_0BlockElements, Q8_0BlockBytes),
        _ => throw new NotSupportedException($"GGUF LoRA adapter '{source}' tensor '{tensorName}' has unsupported type {type}. Supported tensor types: F32, F16, BF16, Q4_0, Q8_0 (no other quantized types).")
    };

    static float[] ReadQ4_0(byte[] bytes, long elementCount, string source, string tensorName)
    {
        if (elementCount % Q4_0BlockElements != 0 || bytes.Length != elementCount / Q4_0BlockElements * Q4_0BlockBytes)
            throw new InvalidOperationException($"Q4_0 tensor '{tensorName}' in '{source}' has an invalid byte length for {elementCount} elements.");

        var data = new float[elementCount];
        int blockCount = (int)(elementCount / Q4_0BlockElements);
        for (int b = 0; b < blockCount; b++)
        {
            int blockOffset = b * Q4_0BlockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(blockOffset, 2));
            int valueOffset = b * Q4_0BlockElements;
            for (int j = 0; j < Q4_0BlockElements / 2; j++)
            {
                int packed = bytes[blockOffset + 2 + j];
                data[valueOffset + j] = ((packed & 0x0F) - 8) * d;
                data[valueOffset + j + (Q4_0BlockElements / 2)] = ((packed >> 4) - 8) * d;
            }
        }

        return data;
    }

    static float[] ReadQ8_0(byte[] bytes, long elementCount, string source, string tensorName)
    {
        if (elementCount % Q8_0BlockElements != 0 || bytes.Length != elementCount / Q8_0BlockElements * Q8_0BlockBytes)
            throw new InvalidOperationException($"Q8_0 tensor '{tensorName}' in '{source}' has an invalid byte length for {elementCount} elements.");

        var data = new float[elementCount];
        int blockCount = (int)(elementCount / Q8_0BlockElements);
        for (int b = 0; b < blockCount; b++)
        {
            int blockOffset = b * Q8_0BlockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(blockOffset, 2));
            int valueOffset = b * Q8_0BlockElements;
            for (int j = 0; j < Q8_0BlockElements; j++)
                data[valueOffset + j] = (sbyte)bytes[blockOffset + 2 + j] * d;
        }

        return data;
    }

    static byte[] ToF32Bytes(float[] data)
    {
        var bytes = new byte[data.Length * 4];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    static byte[] ToF16Bytes(float[] data)
    {
        var bytes = new byte[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
            BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(i * 2, 2), (Half)data[i]);
        return bytes;
    }

    static byte[] ToBF16Bytes(float[] data)
    {
        var bf16 = new BFloat16[data.Length];
        for (int i = 0; i < data.Length; i++)
            bf16[i] = (BFloat16)data[i];

        var bytes = new byte[data.Length * 2];
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(bf16.AsSpan()).CopyTo(bytes);
        return bytes;
    }

    static byte[] ToQ4_0Bytes(float[] data, string? tensorName = null, Action<string>? onWarning = null)
    {
        if (data.Length % Q4_0BlockElements != 0)
            throw new InvalidOperationException($"Q4_0 quantization requires an element count divisible by {Q4_0BlockElements}, got {data.Length}.");

        int blockCount = data.Length / Q4_0BlockElements;
        var bytes = new byte[blockCount * Q4_0BlockBytes];
        int underflowBlocks = 0;
        for (int b = 0; b < blockCount; b++)
        {
            int valueOffset = b * Q4_0BlockElements;
            float amax = 0f;
            float max = 0f;
            for (int j = 0; j < Q4_0BlockElements; j++)
            {
                float v = data[valueOffset + j];
                float a = v < 0 ? -v : v;
                if (a > amax)
                {
                    amax = a;
                    max = v;
                }
            }

            float d = max / -8f;
            var scaleHalf = (Half)d;
            if (d != 0f && (float)scaleHalf == 0f)
                underflowBlocks++;

            float id = d != 0f ? 1f / d : 0f;
            int blockOffset = b * Q4_0BlockBytes;
            BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(blockOffset, 2), scaleHalf);
            for (int j = 0; j < Q4_0BlockElements / 2; j++)
            {
                int q0 = (int)((data[valueOffset + j] * id) + 8.5f);
                int q1 = (int)((data[valueOffset + j + (Q4_0BlockElements / 2)] * id) + 8.5f);
                if (q0 > 15) q0 = 15;
                if (q0 < 0) q0 = 0;
                if (q1 > 15) q1 = 15;
                if (q1 < 0) q1 = 0;
                bytes[blockOffset + 2 + j] = (byte)(q0 | (q1 << 4));
            }
        }

        ReportFp16ScaleUnderflow(onWarning, tensorName, "Q4_0", underflowBlocks, blockCount);
        return bytes;
    }

    static byte[] ToQ8_0Bytes(float[] data, string? tensorName = null, Action<string>? onWarning = null)
    {
        if (data.Length % Q8_0BlockElements != 0)
            throw new InvalidOperationException($"Q8_0 quantization requires an element count divisible by {Q8_0BlockElements}, got {data.Length}.");

        int blockCount = data.Length / Q8_0BlockElements;
        var bytes = new byte[blockCount * Q8_0BlockBytes];
        int underflowBlocks = 0;
        for (int b = 0; b < blockCount; b++)
        {
            int valueOffset = b * Q8_0BlockElements;
            float amax = 0f;
            for (int j = 0; j < Q8_0BlockElements; j++)
            {
                float v = data[valueOffset + j];
                float a = v < 0 ? -v : v;
                if (a > amax)
                    amax = a;
            }

            float d = amax / 127f;
            var scaleHalf = (Half)d;
            if (d != 0f && (float)scaleHalf == 0f)
                underflowBlocks++;

            float id = d != 0f ? 1f / d : 0f;
            int blockOffset = b * Q8_0BlockBytes;
            BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(blockOffset, 2), scaleHalf);
            for (int j = 0; j < Q8_0BlockElements; j++)
            {
                int q = (int)MathF.Round(data[valueOffset + j] * id, MidpointRounding.AwayFromZero);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                bytes[blockOffset + 2 + j] = unchecked((byte)(sbyte)q);
            }
        }

        ReportFp16ScaleUnderflow(onWarning, tensorName, "Q8_0", underflowBlocks, blockCount);
        return bytes;
    }

    static void ReportFp16ScaleUnderflow(Action<string>? onWarning, string? tensorName, string dtype, int underflowBlocks, int blockCount)
    {
        if (underflowBlocks <= 0 || onWarning is null)
            return;

        var name = string.IsNullOrWhiteSpace(tensorName) ? "<tensor>" : tensorName;
        onWarning($"GGUF LoRA export: {name} ({dtype}) has {underflowBlocks}/{blockCount} block(s) whose fp16 block scale underflowed to zero; ggml-compatible decode zeroes those blocks. Prefer float32/float16/bf16 export or ensure per-block max is representable.");
    }

    static float[] ReadF32(byte[] bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 4)
            throw new InvalidOperationException("F32 tensor byte length mismatch.");
        var data = new float[elementCount];
        Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return data;
    }

    static float[] ReadF16(byte[] bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 2)
            throw new InvalidOperationException("F16 tensor byte length mismatch.");
        var data = new float[elementCount];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(i * 2, 2));
        return data;
    }

    static float[] ReadBF16(byte[] bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 2)
            throw new InvalidOperationException("BF16 tensor byte length mismatch.");
        var src = MemoryMarshal.Cast<byte, BFloat16>(bytes.AsSpan());
        if (src.Length != elementCount)
            throw new InvalidOperationException("BF16 tensor element count mismatch.");
        var data = new float[elementCount];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)src[i];
        return data;
    }

    static void WriteMetadataKv(BinaryWriter writer, string key, object value)
    {
        WriteGgufString(writer, key);
        switch (value)
        {
            case string s:
                writer.Write((uint)GgufValueType.String);
                WriteGgufString(writer, s);
                break;
            case float f:
                writer.Write((uint)GgufValueType.Float32);
                writer.Write(f);
                break;
            case uint u:
                writer.Write((uint)GgufValueType.Uint32);
                writer.Write(u);
                break;
            case int i:
                writer.Write((uint)GgufValueType.Int32);
                writer.Write(i);
                break;
            case bool b:
                writer.Write((uint)GgufValueType.Bool);
                writer.Write((byte)(b ? 1 : 0));
                break;
            default:
                throw new NotSupportedException($"Unsupported GGUF metadata value type '{value.GetType().Name}' for key '{key}'.");
        }
    }

    static object? ReadMetadataValue(BinaryReader reader, GgufValueType valueType, string source, string key)
    {
        return valueType switch
        {
            GgufValueType.Uint8 => reader.ReadByte(),
            GgufValueType.Int8 => reader.ReadSByte(),
            GgufValueType.Uint16 => reader.ReadUInt16(),
            GgufValueType.Int16 => reader.ReadInt16(),
            GgufValueType.Uint32 => reader.ReadUInt32(),
            GgufValueType.Int32 => reader.ReadInt32(),
            GgufValueType.Float32 => reader.ReadSingle(),
            GgufValueType.Bool => ReadBool(reader, source, key),
            GgufValueType.String => ReadGgufString(reader, source, key),
            GgufValueType.Array => ReadArray(reader, source, key),
            GgufValueType.Uint64 => reader.ReadUInt64(),
            GgufValueType.Int64 => reader.ReadInt64(),
            GgufValueType.Float64 => reader.ReadDouble(),
            _ => throw new NotSupportedException($"GGUF metadata key '{key}' in '{source}' has unsupported value type {(uint)valueType}.")
        };
    }

    static bool ReadBool(BinaryReader reader, string source, string key)
    {
        var value = reader.ReadByte();
        return value switch
        {
            0 => false,
            1 => true,
            _ => throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has invalid bool value {value}.")
        };
    }

    static object ReadArray(BinaryReader reader, string source, string key)
    {
        var elementType = (GgufValueType)reader.ReadUInt32();
        var len = checked((long)reader.ReadUInt64());
        if (len < 0)
            throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has negative array length.");
        var values = new object?[len];
        for (long i = 0; i < len; i++)
            values[i] = ReadMetadataValue(reader, elementType, source, $"{key}[{i}]");
        return values;
    }

    static string ReadGgufString(BinaryReader reader, string source, string context)
    {
        var len = reader.ReadUInt64();
        if (len > int.MaxValue)
            throw new NotSupportedException($"GGUF string '{context}' in '{source}' is too large ({len} bytes).");
        var bytes = reader.ReadBytes(checked((int)len));
        if (bytes.Length != (int)len)
            throw new InvalidOperationException($"GGUF string '{context}' in '{source}' is truncated.");
        return Encoding.UTF8.GetString(bytes);
    }

    static void WriteGgufString(BinaryWriter writer, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    static ulong GetAlignment(Dictionary<string, object?> metadata)
    {
        if (!metadata.TryGetValue("general.alignment", out var value) || value is null)
            return DefaultAlignment;

        ulong alignment = value switch
        {
            uint u => u,
            int i when i > 0 => (ulong)i,
            ulong ul => ul,
            long l when l > 0 => (ulong)l,
            _ => throw new InvalidOperationException("GGUF metadata 'general.alignment' has unsupported/invalid type.")
        };

        if (alignment == 0 || (alignment & (alignment - 1)) != 0)
            throw new InvalidOperationException($"GGUF metadata 'general.alignment' must be a power of two, got {alignment}.");

        return alignment;
    }

    static ulong AlignUp(ulong offset, ulong alignment)
    {
        var rem = offset % alignment;
        return rem == 0 ? offset : checked(offset + (alignment - rem));
    }

    static void WritePadding(BinaryWriter writer, long count)
    {
        if (count < 0)
            throw new InvalidOperationException("Negative GGUF padding.");
        for (long i = 0; i < count; i++)
            writer.Write((byte)0);
    }

    enum GgufValueType : uint
    {
        Uint8 = 0,
        Int8 = 1,
        Uint16 = 2,
        Int16 = 3,
        Uint32 = 4,
        Int32 = 5,
        Float32 = 6,
        Bool = 7,
        String = 8,
        Array = 9,
        Uint64 = 10,
        Int64 = 11,
        Float64 = 12,
    }

    enum GgmlType : uint
    {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q8_0 = 8,
        BF16 = 30,
    }

    sealed record GgufTensorInfo(string Name, ulong[] Dims, GgmlType Type, ulong Offset);

    sealed record GgufTensorSpec(string Name, int Ne0, int Ne1, GgmlType Type, byte[] Bytes);
}
