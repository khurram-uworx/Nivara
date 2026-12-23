using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Computes and verifies provenance metadata for merged LoRA SafeTensors exports.
/// </summary>
/// <remarks>
/// <para>
/// The content hash is informational and unauthenticated: it identifies canonical adapter content but
/// does not prove origin or tamper resistance. Verification checks metadata against a caller-supplied
/// adapter artifact.
/// </para>
/// <para>
/// The canonical hash is stable across canonical <c>.nva</c>, PEFT, and GGUF float32 containers and
/// across both merged-export overloads. Lossy PEFT/GGUF dtypes (for example Float16/BFloat16/quantized
/// GGUF) may hash differently after conversion; bit-for-bit identity is not claimed for those forms.
/// </para>
/// </remarks>
public static class LoraAdapterProvenance
{
    const string DomainSeparator = "nivara.lora_adapter.content.v1";
    const string ProvenanceKind = "lora_merged";
    const string ProvenanceVersion = "1";

    /// <summary>
    /// Computes the canonical content SHA-256 for a LoRA adapter artifact.
    /// </summary>
    /// <param name="artifact">The adapter artifact.</param>
    /// <returns>Lowercase hexadecimal SHA-256 hash of the canonical adapter content.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="artifact"/> is <see langword="null"/>.</exception>
    /// <exception cref="InvalidOperationException">The artifact is structurally invalid.</exception>
    public static string ComputeContentSha256(LoraAdapterArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        LoraAdapterIO.Validate(artifact);

        var manifest = artifact.Manifest;
        var targets = LoraAdapterIO.NormalizeTargets(manifest.Targets ?? []);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, DomainSeparator);
        AppendString(hash, manifest.Format!);
        AppendString(hash, manifest.Kind!);
        AppendInt32(hash, manifest.Version);
        AppendString(hash, manifest.BaseModelId!);
        AppendInt32(hash, manifest.Rank);
        AppendFloat(hash, manifest.Alpha);
        AppendInt32(hash, targets.Length);
        foreach (string target in targets)
            AppendString(hash, target);

        AppendInt32(hash, artifact.Slots.Count);
        foreach (var slot in artifact.Slots)
        {
            AppendInt32(hash, slot.Index);
            AppendInt32(hash, slot.Layer);
            AppendString(hash, LoraAdapterIO.NormalizeTargets([slot.Target])[0]);
            AppendInt32(hash, slot.InFeatures);
            AppendInt32(hash, slot.OutFeatures);
            AppendFloats(hash, slot.A);
            AppendFloats(hash, slot.B);
        }

        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>
    /// Verifies merged-export provenance metadata against a LoRA adapter artifact.
    /// </summary>
    /// <param name="metadata">Metadata dictionary from a merged SafeTensors file header.</param>
    /// <param name="artifact">The adapter artifact expected to have produced the merged file.</param>
    /// <param name="failureReason">When the method returns <see langword="false"/>, describes the mismatch or missing/malformed metadata.</param>
    /// <returns><see langword="true"/> when the provenance metadata matches the artifact; otherwise <see langword="false"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="metadata"/> or <paramref name="artifact"/> is <see langword="null"/>.</exception>
    /// <exception cref="InvalidOperationException">The artifact is structurally invalid.</exception>
    public static bool TryVerifyMerged(
        IReadOnlyDictionary<string, string> metadata,
        LoraAdapterArtifact artifact,
        out string? failureReason)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentNullException.ThrowIfNull(artifact);

        string expectedHash = ComputeContentSha256(artifact);
        var manifest = artifact.Manifest;
        var targets = LoraAdapterIO.NormalizeTargets(manifest.Targets ?? []);

        if (!TryGetRequired(metadata, "nivara.provenance.kind", out var kind))
        {
            failureReason = "Missing required metadata key 'nivara.provenance.kind'.";
            return false;
        }

        if (!string.Equals(kind, ProvenanceKind, StringComparison.Ordinal))
        {
            failureReason = $"Provenance kind mismatch: expected '{ProvenanceKind}', got '{kind}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.provenance.version", out var provenanceVersion))
        {
            failureReason = "Missing required metadata key 'nivara.provenance.version'.";
            return false;
        }

        if (!string.Equals(provenanceVersion, ProvenanceVersion, StringComparison.Ordinal))
        {
            failureReason = $"Provenance version mismatch: expected '{ProvenanceVersion}', got '{provenanceVersion}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.base_model_id", out var baseModelId))
        {
            failureReason = "Missing required metadata key 'nivara.base_model_id'.";
            return false;
        }

        if (!string.Equals(baseModelId, manifest.BaseModelId, StringComparison.Ordinal))
        {
            failureReason = $"Base model id mismatch: expected '{manifest.BaseModelId}', got '{baseModelId}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.content_sha256", out var contentHash))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.content_sha256'.";
            return false;
        }

        if (!IsLowercaseHexSha256(contentHash))
        {
            failureReason = "Adapter content hash is malformed: expected 64-character lowercase hexadecimal SHA-256.";
            return false;
        }

        if (!string.Equals(contentHash, expectedHash, StringComparison.Ordinal))
        {
            failureReason = $"Adapter content hash mismatch: expected '{expectedHash}', got '{contentHash}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.format", out var format))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.format'.";
            return false;
        }

        if (!string.Equals(format, manifest.Format, StringComparison.Ordinal))
        {
            failureReason = $"Adapter format mismatch: expected '{manifest.Format}', got '{format}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.kind", out var adapterKind))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.kind'.";
            return false;
        }

        if (!string.Equals(adapterKind, manifest.Kind, StringComparison.Ordinal))
        {
            failureReason = $"Adapter kind mismatch: expected '{manifest.Kind}', got '{adapterKind}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.version", out var adapterVersion))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.version'.";
            return false;
        }

        var expectedVersion = manifest.Version.ToString(CultureInfo.InvariantCulture);
        if (!string.Equals(adapterVersion, expectedVersion, StringComparison.Ordinal))
        {
            failureReason = $"Adapter version mismatch: expected '{expectedVersion}', got '{adapterVersion}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.rank", out var rank))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.rank'.";
            return false;
        }

        var expectedRank = manifest.Rank.ToString(CultureInfo.InvariantCulture);
        if (!string.Equals(rank, expectedRank, StringComparison.Ordinal))
        {
            failureReason = $"Adapter rank mismatch: expected '{expectedRank}', got '{rank}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.alpha", out var alpha))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.alpha'.";
            return false;
        }

        var expectedAlpha = manifest.Alpha.ToString("R", CultureInfo.InvariantCulture);
        if (!string.Equals(alpha, expectedAlpha, StringComparison.Ordinal))
        {
            failureReason = $"Adapter alpha mismatch: expected '{expectedAlpha}', got '{alpha}'.";
            return false;
        }

        if (!TryGetRequired(metadata, "nivara.adapter.targets", out var targetsJson))
        {
            failureReason = "Missing required metadata key 'nivara.adapter.targets'.";
            return false;
        }

        var expectedTargets = JsonSerializer.Serialize(targets);
        if (!string.Equals(targetsJson, expectedTargets, StringComparison.Ordinal))
        {
            failureReason = $"Adapter targets mismatch: expected '{expectedTargets}', got '{targetsJson}'.";
            return false;
        }

        failureReason = null;
        return true;
    }

    static bool TryGetRequired(IReadOnlyDictionary<string, string> metadata, string key, out string value)
    {
        if (metadata.TryGetValue(key, out value!))
            return true;

        value = string.Empty;
        return false;
    }

    static bool IsLowercaseHexSha256(string value)
    {
        if (value.Length != 64)
            return false;

        for (int i = 0; i < value.Length; i++)
        {
            char c = value[i];
            bool isHex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            if (!isHex)
                return false;
        }

        return true;
    }

    static void AppendString(IncrementalHash hash, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        AppendInt32(hash, bytes.Length);
        hash.AppendData(bytes);
    }

    static void AppendInt32(IncrementalHash hash, int value)
    {
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        hash.AppendData(buffer);
    }

    static void AppendFloat(IncrementalHash hash, float value)
    {
        Span<byte> buffer = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, BitConverter.SingleToInt32Bits(value));
        hash.AppendData(buffer);
    }

    static void AppendFloats(IncrementalHash hash, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty)
            return;
        if (BitConverter.IsLittleEndian)
        {
            hash.AppendData(MemoryMarshal.AsBytes(values));
            return;
        }

        foreach (float value in values)
            AppendFloat(hash, value);
    }
}
