using System.Text.Json.Serialization;

namespace Nivara.AI;

/// <summary>
/// Canonical Nivara LoRA adapter artifact manifest (kind <c>lora_adapter</c>, version 1).
/// Stores adapter slot metadata and references to raw tensor blocks.
/// </summary>
public sealed class LoraAdapterBundle
{
    /// <summary>Gets or sets the artifact format name.</summary>
    [JsonPropertyName("format")]
    public string? Format { get; set; }

    /// <summary>Gets or sets the artifact kind.</summary>
    [JsonPropertyName("kind")]
    public string? Kind { get; set; }

    /// <summary>Gets or sets the artifact version.</summary>
    [JsonPropertyName("version")]
    public int Version { get; set; }

    /// <summary>Gets or sets the producer identifier.</summary>
    [JsonPropertyName("createdBy")]
    public string? CreatedBy { get; set; }

    /// <summary>Gets or sets the base model identifier the adapter targets.</summary>
    [JsonPropertyName("baseModelId")]
    public string? BaseModelId { get; set; }

    /// <summary>Gets or sets the LoRA rank.</summary>
    [JsonPropertyName("rank")]
    public int Rank { get; set; }

    /// <summary>Gets or sets the LoRA alpha scaling factor.</summary>
    [JsonPropertyName("alpha")]
    public float Alpha { get; set; }

    /// <summary>Gets or sets the canonical target projection names as a distinct set in canonical order.</summary>
    [JsonPropertyName("targets")]
    public string[] Targets { get; set; } = [];

    /// <summary>Gets or sets the optional prompt/template identifier.</summary>
    [JsonPropertyName("template")]
    public string? Template { get; set; }

    /// <summary>Gets or sets the optional trainable parameter count.</summary>
    [JsonPropertyName("trainableParams")]
    public int? TrainableParams { get; set; }

    /// <summary>Gets or sets optional metadata.</summary>
    [JsonPropertyName("metadata")]
    public Dictionary<string, object>? Metadata { get; set; }

    /// <summary>Gets or sets the ordered adapter slots.</summary>
    [JsonPropertyName("slots")]
    public List<LoraAdapterSlot> Slots { get; set; } = [];
}

/// <summary>
/// One LoRA adapter slot (a projection at a layer) in a canonical <see cref="LoraAdapterBundle"/>.
/// </summary>
public sealed class LoraAdapterSlot
{
    /// <summary>Gets or sets the slot index (must match order).</summary>
    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>Gets or sets the transformer layer index.</summary>
    [JsonPropertyName("layer")]
    public int Layer { get; set; }

    /// <summary>Gets or sets the canonical target projection name.</summary>
    [JsonPropertyName("target")]
    public string? Target { get; set; }

    /// <summary>Gets or sets the input feature count.</summary>
    [JsonPropertyName("inFeatures")]
    public int InFeatures { get; set; }

    /// <summary>Gets or sets the output feature count.</summary>
    [JsonPropertyName("outFeatures")]
    public int OutFeatures { get; set; }

    /// <summary>Gets or sets the A matrix tensor entry.</summary>
    [JsonPropertyName("a")]
    public LoraAdapterTensorEntry? A { get; set; }

    /// <summary>Gets or sets the B matrix tensor entry.</summary>
    [JsonPropertyName("b")]
    public LoraAdapterTensorEntry? B { get; set; }
}

/// <summary>
/// Tensor metadata/block reference for a LoRA adapter matrix.
/// </summary>
public sealed class LoraAdapterTensorEntry
{
    /// <summary>Gets or sets the tensor dtype name.</summary>
    [JsonPropertyName("dtype")]
    public string? DType { get; set; }

    /// <summary>Gets or sets the tensor shape.</summary>
    [JsonPropertyName("shape")]
    public int[]? Shape { get; set; }

    /// <summary>Gets or sets the payload block reference.</summary>
    [JsonPropertyName("block")]
    public LoraAdapterBlockRef? Block { get; set; }
}

/// <summary>
/// Payload block reference for a canonical Nivara artifact.
/// </summary>
public sealed class LoraAdapterBlockRef
{
    /// <summary>Gets or sets the payload offset (bytes, relative to payload start).</summary>
    [JsonPropertyName("offset")]
    public ulong Offset { get; set; }

    /// <summary>Gets or sets the stored byte length.</summary>
    [JsonPropertyName("length")]
    public ulong Length { get; set; }

    /// <summary>Gets or sets the block encoding name.</summary>
    [JsonPropertyName("encoding")]
    public string? Encoding { get; set; }

    /// <summary>Gets or sets the compression name (<c>none</c> or <c>brotli</c>).</summary>
    [JsonPropertyName("compression")]
    public string? Compression { get; set; }

    /// <summary>Gets or sets the lowercase-hex CRC32C checksum of stored bytes.</summary>
    [JsonPropertyName("checksum")]
    public string? Checksum { get; set; }
}
