namespace Nivara.Silk;

/// <summary>
/// Controls where the EmbeddingGemma-2 token embedding table is kept for the Silk forward path.
/// </summary>
public enum EmbeddingGemma2EmbeddingTableResidency
{
    /// <summary>
    /// Upload the embedding table to the device at init and run embedding lookup + scale and final L2
    /// normalization on device kernels (full Silk path). Higher device-memory use (~vocab*hidden*4 bytes).
    /// </summary>
    DeviceResident = 0,

    /// <summary>
    /// Keep the embedding table on host and run embedding lookup + scale and final L2 normalization on CPU
    /// (memory-saving hybrid). Lower device-memory use on shared-memory iGPU targets.
    /// </summary>
    HostResident = 1,
}
