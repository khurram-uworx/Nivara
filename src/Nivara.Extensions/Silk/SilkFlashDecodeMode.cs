namespace Nivara.Silk;

/// <summary>
/// Controls the decode-attention flash-decoding (kv-split + reduction) path (#1497).
/// <see cref="Off"/> keeps the existing single-pass split decode. <see cref="On"/> selects
/// the kv-split partial+reduce path and fails loudly when the configuration is impossible or
/// numerically unsound.
/// </summary>
public enum SilkFlashDecodeMode
{
    /// <summary>Use the existing single-pass split decode attention.</summary>
    Off = 0,

    /// <summary>
    /// Use flash-decoding (kv-split partial + reduction). Fails loudly when the requested
    /// configuration cannot be executed correctly.
    /// </summary>
    On = 1,
}
