using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Training;
using Nivara.IO;
using System.IO.Compression;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.AutoDiff.Serialization;

/// <summary>
/// Serializes and deserializes models and checkpoints as versioned Nivara binary artifacts
/// (envelope + manifest + raw tensor blocks). The canonical format stores model parameters,
/// optional trainable mixed master/native state, and optimizer state (kind <c>checkpoint</c>, version 1).
/// </summary>
public static class ModelSerializer
{
    const string DefaultCompression = "none";

    /// <summary>
    /// Saves a model's state dict to a binary artifact file.
    /// </summary>
    /// <param name="model">The model to save</param>
    /// <param name="path">The destination file path</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="model"/> is null</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    public static void Save<T>(Module<T> model, string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var manifest = BuildCheckpointManifest(model, epoch: null, loss: null, optimizerState: null);
        WriteManifest(path, manifest);
    }

    /// <summary>
    /// Loads a state dict from a binary artifact file into an existing model.
    /// </summary>
    /// <param name="model">The model to populate</param>
    /// <param name="path">The model file path</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="model"/> is null</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist</exception>
    public static void Load<T>(Module<T> model, string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file not found: {path}", path);

        model.LoadStateDict(ReadStateDict<T>(File.ReadAllBytes(path), path, requiresGrad: false));
    }

    /// <summary>
    /// Serializes a state dict to a canonical binary artifact payload.
    /// </summary>
    /// <param name="stateDict">The state dict to serialize</param>
    /// <returns>The binary artifact bytes</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stateDict"/> is null</exception>
    public static byte[] StateDictToBytes<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(stateDict);

        var (manifest, payload) = BuildStateDictManifest(stateDict);
        using var ms = new MemoryStream();
        NivaraArtifactFormat.WriteEnvelope(ms, manifest, payload);
        return ms.ToArray();
    }

    /// <summary>
    /// Deserializes a canonical binary artifact payload into a state dict.
    /// </summary>
    /// <param name="data">The binary artifact bytes</param>
    /// <param name="requiresGrad">Whether the deserialized tensors should require gradients</param>
    /// <returns>The deserialized state dict</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="data"/> is null</exception>
    /// <exception cref="InvalidOperationException">Thrown when the payload is malformed or uses an unsupported format</exception>
    public static Dictionary<string, ReverseGradTensor<T>> StateDictFromBytes<T>(
        byte[] data,
        bool requiresGrad = false) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(data);
        return ReadStateDict<T>(data, source: null, requiresGrad);
    }

    /// <summary>
    /// Saves a model, epoch metadata, and optimizer state as a binary checkpoint artifact.
    /// </summary>
    /// <param name="model">The model to save</param>
    /// <param name="epoch">The epoch result to record</param>
    /// <param name="path">The destination file path</param>
    /// <param name="optimizerState">Optional optimizer state to include</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="model"/> or <paramref name="epoch"/> is null</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    public static void SaveCheckpoint<T>(
        Module<T> model,
        EpochResult<T> epoch,
        string path,
        Dictionary<string, T[]>? optimizerState = null) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(epoch);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var manifest = BuildCheckpointManifest(model, epoch.Epoch, double.CreateChecked(epoch.Loss), optimizerState);
        WriteManifest(path, manifest);
    }

    /// <summary>
    /// Loads a checkpoint from a binary checkpoint artifact file.
    /// </summary>
    /// <param name="path">The checkpoint file path</param>
    /// <returns>The deserialized checkpoint</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist</exception>
    /// <exception cref="InvalidOperationException">Thrown when the artifact is malformed or uses an unsupported format</exception>
    public static Checkpoint<T> LoadCheckpoint<T>(string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        if (!File.Exists(path))
            throw new FileNotFoundException($"Checkpoint file not found: {path}", path);

        var bytes = File.ReadAllBytes(path);
        var (manifest, _, payload) = ReadCheckpointManifest(bytes, path);
        ValidateManifest(manifest, path, typeof(T).Name);

        var parameters = new Dictionary<string, ParameterData<T>>(StringComparer.Ordinal);
        foreach (var entry in manifest.Parameters ?? [])
        {
            ValidateParameterEntry(entry, typeof(T).Name, path);
            parameters[entry.Name!] = DeserializeParameterData<T>(entry, payload, path);
        }

        var optimizerState = new Dictionary<string, T[]>(StringComparer.Ordinal);
        foreach (var entry in manifest.OptimizerState ?? [])
        {
            ValidateOptimizerEntry(entry, typeof(T).Name, path);
            optimizerState[entry.Name!] = ReadTensorValues<T>(entry.Name!, entry.DType!, entry.Shape, entry.Block, payload, path, "optimizer state");
        }

        return new Checkpoint<T>
        {
            Version = manifest.Version,
            ModelDType = manifest.ModelDType ?? typeof(T).Name,
            Epoch = manifest.Epoch ?? 0,
            Loss = manifest.Loss ?? 0d,
            Parameters = parameters,
            OptimizerState = optimizerState
        };
    }

    static void WriteManifest<TManifest>(string path, (TManifest Manifest, byte[] Payload) built)
    {
        using var ms = new MemoryStream();
        NivaraArtifactFormat.WriteEnvelope(ms, built.Manifest!, built.Payload);
        File.WriteAllBytes(path, ms.ToArray());
    }

    static (CheckpointManifest Manifest, byte[] Payload) BuildStateDictManifest<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict) where T : struct, IFloatingPointIeee754<T>
    {
        var payload = new List<byte>();
        var parameters = new List<CheckpointParameterManifest>(stateDict.Count);

        foreach (var (name, tensor) in stateDict)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            ArgumentNullException.ThrowIfNull(tensor);
            parameters.Add(CreateParameterManifest(name, tensor, "parameter", payload));
        }

        var manifest = new CheckpointManifest
        {
            Format = NivaraArtifactFormat.FormatName,
            Kind = NivaraArtifactFormat.KindCheckpoint,
            Version = NivaraArtifactFormat.CurrentVersion,
            ModelDType = typeof(T).Name,
            Parameters = parameters,
            OptimizerState = []
        };

        return (manifest, payload.ToArray());
    }

    static (CheckpointManifest Manifest, byte[] Payload) BuildCheckpointManifest<T>(
        Module<T> model,
        int? epoch,
        double? loss,
        Dictionary<string, T[]>? optimizerState) where T : struct, IFloatingPointIeee754<T>
    {
        var trainableByMaster = new Dictionary<object, ITrainableMixedParameter>(ReferenceEqualityComparer.Instance);
        foreach (var mixed in model.GetTrainableMixedParameters())
            trainableByMaster[mixed.MasterParameter] = mixed;

        var payload = new List<byte>();
        var parameters = new List<CheckpointParameterManifest>();
        foreach (var (name, parameter) in model.GetParameters())
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            ArgumentNullException.ThrowIfNull(parameter);

            if (trainableByMaster.TryGetValue(parameter, out var mixed))
            {
                var entry = CreateParameterManifest(name, parameter.Tensor, "trainableMixedMaster", payload);
                entry.Native = CreateNativeManifest(name, mixed, payload);
                parameters.Add(entry);
            }
            else
            {
                parameters.Add(CreateParameterManifest(name, parameter.Tensor, "parameter", payload));
            }
        }

        var optimizerEntries = new List<CheckpointOptimizerManifest>();
        if (optimizerState != null)
        {
            foreach (var (name, values) in optimizerState)
            {
                ArgumentException.ThrowIfNullOrWhiteSpace(name);
                ArgumentNullException.ThrowIfNull(values);
                optimizerEntries.Add(CreateOptimizerManifest(name, values, payload));
            }
        }

        var manifest = new CheckpointManifest
        {
            Format = NivaraArtifactFormat.FormatName,
            Kind = NivaraArtifactFormat.KindCheckpoint,
            Version = NivaraArtifactFormat.CurrentVersion,
            ModelDType = typeof(T).Name,
            Epoch = epoch,
            Loss = loss,
            Parameters = parameters,
            OptimizerState = optimizerEntries
        };

        return (manifest, payload.ToArray());
    }

    static CheckpointParameterManifest CreateParameterManifest<T>(string name, ReverseGradTensor<T> tensor, string role, List<byte> payload)
        where T : struct, IFloatingPointIeee754<T>
    {
        var data = tensor.Data;
        var values = new T[data.Length];
        data.CopyTo(values, T.Zero);

        return new CheckpointParameterManifest
        {
            Name = name,
            Role = role,
            RequiresGrad = tensor.RequiresGrad,
            DType = typeof(T).Name,
            Shape = (int[])tensor.Shape.Clone(),
            Block = AppendBlock(values, typeof(T).Name, payload)
        };
    }

    static CheckpointNativeManifest CreateNativeManifest(string name, ITrainableMixedParameter mixed, List<byte> payload)
    {
        var nativeParameter = mixed.NativeParameter;
        return nativeParameter switch
        {
            Parameter<float> p => CreateNativeManifest(p, payload),
            Parameter<double> p => CreateNativeManifest(p, payload),
            Parameter<Half> p => CreateNativeManifest(p, payload),
            Parameter<BFloat16> p => CreateNativeManifest(p, payload),
            _ => throw new InvalidOperationException(
                $"Trainable mixed parameter '{name}' has unsupported native parameter type '{nativeParameter?.GetType().FullName ?? "<null>"}'.")
        };
    }

    static CheckpointNativeManifest CreateNativeManifest<TWeight>(Parameter<TWeight> parameter, List<byte> payload)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var tensor = parameter.Tensor;
        var values = new TWeight[tensor.Length];
        tensor.Data.CopyTo(values, TWeight.Zero);

        return new CheckpointNativeManifest
        {
            DType = typeof(TWeight).Name,
            Shape = (int[])tensor.Shape.Clone(),
            RequiresGrad = tensor.RequiresGrad,
            Block = AppendBlock(values, typeof(TWeight).Name, payload)
        };
    }

    static CheckpointOptimizerManifest CreateOptimizerManifest<T>(string name, T[] values, List<byte> payload)
        where T : struct, IFloatingPointIeee754<T>
    {
        return new CheckpointOptimizerManifest
        {
            Name = name,
            DType = typeof(T).Name,
            Shape = [values.Length],
            Block = AppendBlock(values, typeof(T).Name, payload)
        };
    }

    static ArtifactBlockRef AppendBlock<T>(T[] values, string dtype, List<byte> payload) where T : struct
    {
        var uncompressed = NivaraArtifactFormat.SerializeTensorValues(values);
        var block = NivaraArtifactFormat.CreateBlock(uncompressed, dtype.ToLowerInvariant(), DefaultCompression, CompressionLevel.Fastest, (ulong)payload.Count);
        payload.AddRange(block.StoredBytes);
        // Do not persist StoredBytes in manifest JSON.
        return new ArtifactBlockRef
        {
            Offset = block.Offset,
            Length = block.Length,
            Encoding = block.Encoding,
            Compression = block.Compression,
            Checksum = block.Checksum
        };
    }

    static (CheckpointManifest Manifest, long PayloadStart, byte[] Payload) ReadCheckpointManifest(byte[] bytes, string? source)
    {
        using var ms = new MemoryStream(bytes);
        return NivaraArtifactFormat.ReadEnvelope<CheckpointManifest>(ms, source, "checkpoint");
    }

    static void ValidateManifest(CheckpointManifest manifest, string? source, string expectedModelDType)
    {
        NivaraArtifactFormat.ValidateCommonEnvelope(manifest.Format, manifest.Kind, manifest.Version, NivaraArtifactFormat.KindCheckpoint, source);

        if (string.IsNullOrWhiteSpace(manifest.ModelDType))
            throw NivaraArtifactFormat.Corrupt(source, "Checkpoint modelDType is missing.");

        if (!string.Equals(manifest.ModelDType, expectedModelDType, StringComparison.Ordinal))
            throw NivaraArtifactFormat.Corrupt(source,
                $"Checkpoint model dtype '{manifest.ModelDType}' does not match requested type '{expectedModelDType}'.");

        manifest.Parameters ??= [];
        manifest.OptimizerState ??= [];
    }

    static void ValidateParameterEntry(CheckpointParameterManifest? entry, string expectedModelDType, string? source)
    {
        if (entry is null)
            throw NivaraArtifactFormat.Corrupt(source, "Checkpoint contains a null parameter entry.");

        if (string.IsNullOrWhiteSpace(entry.Name))
            throw NivaraArtifactFormat.Corrupt(source, "Parameter entry is missing a name.");

        NivaraArtifactFormat.ValidateDType(entry.Name, entry.DType, expectedModelDType, "Parameter", source);
        _ = NivaraArtifactFormat.GetElementCount(entry.Name, entry.Shape, source);

        if (string.IsNullOrWhiteSpace(entry.Role))
            throw NivaraArtifactFormat.Corrupt(source, $"Parameter '{entry.Name}' is missing role metadata.");

        if (entry.Role is not ("parameter" or "trainableMixedMaster"))
            throw NivaraArtifactFormat.Corrupt(source,
                $"Parameter '{entry.Name}' has unsupported role '{entry.Role}'. Expected 'parameter' or 'trainableMixedMaster'.");

        if (entry.Block is null)
            throw NivaraArtifactFormat.Corrupt(source, $"Parameter '{entry.Name}' is missing data block.");

        NivaraArtifactFormat.ValidateStoredBlockLength(entry.Name, entry.DType!, entry.Shape, entry.Block, source);

        if (entry.Role == "trainableMixedMaster")
        {
            if (entry.Native is null)
                throw NivaraArtifactFormat.Corrupt(source,
                    $"Parameter '{entry.Name}' is marked as trainableMixedMaster but is missing native metadata.");
            ValidateNativeEntry(entry.Name, entry.Native, source);
        }
        else if (entry.Native is not null)
        {
            throw NivaraArtifactFormat.Corrupt(source,
                $"Parameter '{entry.Name}' has role '{entry.Role}' but includes native metadata; native metadata is only valid for trainableMixedMaster.");
        }
    }

    static void ValidateNativeEntry(string name, CheckpointNativeManifest native, string? source)
    {
        if (string.IsNullOrWhiteSpace(native.DType))
            throw NivaraArtifactFormat.Corrupt(source, $"Parameter '{name}' has native metadata with missing dtype.");
        if (!NivaraArtifactFormat.IsSupportedDType(native.DType))
            throw NivaraArtifactFormat.Corrupt(source,
                $"Parameter '{name}' has unsupported native dtype '{native.DType}'.");
        _ = NivaraArtifactFormat.GetElementCount($"{name}.native", native.Shape, source);
        if (native.Block is null)
            throw NivaraArtifactFormat.Corrupt(source, $"Parameter '{name}' has native metadata with missing data block.");
        NivaraArtifactFormat.ValidateStoredBlockLength($"{name}.native", native.DType!, native.Shape, native.Block, source);
    }

    static void ValidateOptimizerEntry(CheckpointOptimizerManifest? entry, string expectedModelDType, string? source)
    {
        if (entry is null)
            throw NivaraArtifactFormat.Corrupt(source, "Checkpoint contains a null optimizer state entry.");
        if (string.IsNullOrWhiteSpace(entry.Name))
            throw NivaraArtifactFormat.Corrupt(source, "Optimizer state entry is missing a name.");
        NivaraArtifactFormat.ValidateDType(entry.Name, entry.DType, expectedModelDType, "Optimizer state", source);
        _ = NivaraArtifactFormat.GetElementCount(entry.Name, entry.Shape, source);
        if (entry.Block is null)
            throw NivaraArtifactFormat.Corrupt(source, $"Optimizer state '{entry.Name}' is missing data block.");
        NivaraArtifactFormat.ValidateStoredBlockLength(entry.Name, entry.DType!, entry.Shape, entry.Block, source);
    }

    static Dictionary<string, ReverseGradTensor<T>> ReadStateDict<T>(byte[] bytes, string? source, bool requiresGrad)
        where T : struct, IFloatingPointIeee754<T>
    {
        var (manifest, _, payload) = ReadCheckpointManifest(bytes, source);
        ValidateManifest(manifest, source, typeof(T).Name);

        var state = new Dictionary<string, ReverseGradTensor<T>>(StringComparer.Ordinal);
        foreach (var entry in manifest.Parameters ?? [])
        {
            ValidateParameterEntry(entry, typeof(T).Name, source);
            if (entry.Role is not ("parameter" or "trainableMixedMaster"))
                throw NivaraArtifactFormat.Corrupt(source,
                    $"Parameter '{entry.Name}' has unsupported role '{entry.Role}' for state dict deserialization.");

            state[entry.Name!] = DeserializeTensor<T>(entry.Name!, entry.DType!, entry.Shape, entry.Block!, payload, source, requiresGrad);
        }

        return state;
    }

    static ParameterData<T> DeserializeParameterData<T>(CheckpointParameterManifest entry, byte[] payload, string? source)
        where T : struct, IFloatingPointIeee754<T>
    {
        var values = ReadTensorValues<T>(entry.Name!, entry.DType!, entry.Shape, entry.Block!, payload, source, "parameter");

        NativeParameterData? native = null;
        if (entry.Native != null)
        {
            ValidateNativeEntry(entry.Name!, entry.Native, source);
            native = new NativeParameterData
            {
                Shape = (int[])entry.Native.Shape!.Clone(),
                DType = entry.Native.DType!,
                RequiresGrad = entry.Native.RequiresGrad,
                Data = Convert.ToBase64String(NivaraArtifactFormat.ReadBlock(payload, entry.Native.Block!, verifyChecksum: true, source, $"native parameter '{entry.Name}'"))
            };
        }

        return new ParameterData<T>
        {
            Shape = (int[])entry.Shape!.Clone(),
            Values = values,
            DType = entry.DType!,
            Role = entry.Role!,
            RequiresGrad = entry.RequiresGrad,
            Native = native
        };
    }

    static ReverseGradTensor<T> DeserializeTensor<T>(string name, string dtype, int[]? shape, ArtifactBlockRef block, byte[] payload, string? source, bool requiresGrad)
        where T : struct, IFloatingPointIeee754<T>
    {
        var values = ReadTensorValues<T>(name, dtype, shape, block, payload, source, "parameter");
        var column = NivaraColumn<T>.CreateFromOwnedArray(values);
        return new ReverseGradTensor<T>(column, requiresGrad, (int[])shape!.Clone());
    }

    static T[] ReadTensorValues<T>(string name, string dtype, int[]? shape, ArtifactBlockRef? block, byte[] payload, string? source, string kind)
        where T : struct
    {
        if (block is null)
            throw NivaraArtifactFormat.Corrupt(source, $"{kind} '{name}' is missing data block.");

        int length = NivaraArtifactFormat.GetElementCount(name, shape, source);
        var bytes = NivaraArtifactFormat.ReadBlock(payload, block, verifyChecksum: true, source, $"{kind} '{name}'");
        return NivaraArtifactFormat.DeserializeTensorValues<T>(bytes, length, $"{kind} '{name}'", source);
    }

    /// <summary>
    /// Saves a merged model state dict as a canonical merged-model artifact (kind <c>merged_model</c>, version 1).
    /// </summary>
    /// <param name="stateDict">Merged model tensors keyed by parameter name.</param>
    /// <param name="path">Destination file path.</param>
    /// <param name="baseModelId">Base model identifier.</param>
    /// <param name="sourceAdapter">Optional source adapter identifier/path used to produce the merge.</param>
    /// <param name="metadata">Optional metadata.</param>
    public static void SaveMergedModel<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict,
        string path,
        string baseModelId,
        string? sourceAdapter = null,
        Dictionary<string, object>? metadata = null) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(stateDict);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseModelId);

        var built = BuildMergedModelManifest(stateDict, baseModelId, sourceAdapter, metadata);
        WriteManifest(path, built);
    }

    /// <summary>
    /// Loads a merged-model artifact (kind <c>merged_model</c>, version 1).
    /// </summary>
    /// <param name="path">Artifact file path.</param>
    /// <returns>The loaded merged model artifact.</returns>
    public static MergedModelArtifact<T> LoadMergedModel<T>(string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Merged model file not found: {path}", path);

        var bytes = File.ReadAllBytes(path);
        using var ms = new MemoryStream(bytes);
        var envelope = NivaraArtifactFormat.ReadEnvelope<MergedModelManifest>(ms, path, "merged_model");
        var manifest = envelope.Manifest ?? throw NivaraArtifactFormat.Corrupt(path, "Manifest is missing.");
        ValidateMergedModelManifest<T>(manifest, path);

        var tensors = new Dictionary<string, ReverseGradTensor<T>>(manifest.Tensors!.Count, StringComparer.Ordinal);
        foreach (var entry in manifest.Tensors!)
        {
            if (entry.Name is null)
                throw NivaraArtifactFormat.Corrupt(path, "Merged model tensor name is missing.");
            if (tensors.ContainsKey(entry.Name))
                throw NivaraArtifactFormat.Corrupt(path, $"Duplicate merged model tensor '{entry.Name}'.");

            tensors[entry.Name] = DeserializeTensor<T>(entry.Name, entry.DType!, entry.Shape, entry.Block!, envelope.Payload, path, requiresGrad: false);
        }

        return new MergedModelArtifact<T>(
            baseModelId: manifest.BaseModelId!,
            sourceAdapter: manifest.SourceAdapter,
            modelDType: manifest.ModelDType!,
            metadata: manifest.Metadata,
            stateDict: tensors);
    }

    static (MergedModelManifest Manifest, byte[] Payload) BuildMergedModelManifest<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict,
        string baseModelId,
        string? sourceAdapter,
        Dictionary<string, object>? metadata) where T : struct, IFloatingPointIeee754<T>
    {
        var payload = new List<byte>();
        var tensors = new List<CheckpointParameterManifest>(stateDict.Count);

        foreach (var (name, tensor) in stateDict)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            if (tensor is null)
                throw new InvalidOperationException($"Merged model tensor '{name}' is null.");

            var entry = CreateParameterManifest(name, tensor, role: "parameter", payload);
            entry.RequiresGrad = false;
            tensors.Add(entry);
        }

        return (new MergedModelManifest
        {
            Format = NivaraArtifactFormat.FormatName,
            Kind = "merged_model",
            Version = NivaraArtifactFormat.CurrentVersion,
            CreatedBy = "Nivara.ModelSerializer",
            BaseModelId = baseModelId,
            SourceAdapter = sourceAdapter,
            ModelDType = typeof(T).Name,
            Metadata = metadata,
            Tensors = tensors
        }, payload.ToArray());
    }

    static void ValidateMergedModelManifest<T>(MergedModelManifest manifest, string source) where T : struct
    {
        var expectedDType = typeof(T).Name;
        NivaraArtifactFormat.ValidateCommonEnvelope(manifest.Format, manifest.Kind, manifest.Version, expectedKind: "merged_model", source);
        if (string.IsNullOrWhiteSpace(manifest.BaseModelId))
            throw NivaraArtifactFormat.Corrupt(source, "Merged model baseModelId is missing.");
        if (string.IsNullOrWhiteSpace(manifest.ModelDType))
            throw NivaraArtifactFormat.Corrupt(source, "Merged model modelDType is missing.");
        if (!string.Equals(manifest.ModelDType, expectedDType, StringComparison.Ordinal))
            throw NivaraArtifactFormat.Corrupt(source, $"Merged model dtype '{manifest.ModelDType}' does not match requested type '{expectedDType}'.");

        if (manifest.Tensors is null)
            throw NivaraArtifactFormat.Corrupt(source, "Merged model tensors are missing.");

        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in manifest.Tensors)
        {
            if (entry is null)
                throw NivaraArtifactFormat.Corrupt(source, "Merged model tensor entry is null.");
            if (string.IsNullOrWhiteSpace(entry.Name))
                throw NivaraArtifactFormat.Corrupt(source, "Merged model tensor entry is missing a name.");
            NivaraArtifactFormat.ValidateDType(entry.Name, entry.DType, expectedDType, "Merged model tensor", source);
            _ = NivaraArtifactFormat.GetElementCount(entry.Name, entry.Shape, source);
            if (entry.Block is null)
                throw NivaraArtifactFormat.Corrupt(source, $"Merged model tensor '{entry.Name}' is missing data block.");
            NivaraArtifactFormat.ValidateStoredBlockLength(entry.Name, entry.DType!, entry.Shape, entry.Block, source);
            if (!names.Add(entry.Name!))
                throw NivaraArtifactFormat.Corrupt(source, $"Duplicate merged model tensor '{entry.Name}'.");
        }
    }
}

/// <summary>
/// A merged-model artifact loaded by <see cref="ModelSerializer.LoadMergedModel{T}"/>.
/// </summary>
public sealed class MergedModelArtifact<T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>Creates a merged model artifact.</summary>
    public MergedModelArtifact(
        string baseModelId,
        string? sourceAdapter,
        string modelDType,
        Dictionary<string, object>? metadata,
        Dictionary<string, ReverseGradTensor<T>> stateDict)
    {
        BaseModelId = baseModelId;
        SourceAdapter = sourceAdapter;
        ModelDType = modelDType;
        Metadata = metadata;
        StateDict = stateDict;
    }

    /// <summary>Gets the base model identifier.</summary>
    public string BaseModelId { get; }

    /// <summary>Gets the source adapter identifier/path, when present.</summary>
    public string? SourceAdapter { get; }

    /// <summary>Gets the recorded model dtype name.</summary>
    public string ModelDType { get; }

    /// <summary>Gets optional metadata.</summary>
    public Dictionary<string, object>? Metadata { get; }

    /// <summary>Gets merged model tensors keyed by parameter name.</summary>
    public Dictionary<string, ReverseGradTensor<T>> StateDict { get; }
}

internal sealed class MergedModelManifest
{
    public string? Format { get; set; }
    public string? Kind { get; set; }
    public int Version { get; set; }
    public string? CreatedBy { get; set; }
    public string? BaseModelId { get; set; }
    public string? SourceAdapter { get; set; }
    [JsonPropertyName("dtype")]
    public string? ModelDType { get; set; }
    public Dictionary<string, object>? Metadata { get; set; }
    public List<CheckpointParameterManifest>? Tensors { get; set; }
}

internal sealed class CheckpointManifest
{
    public string? Format { get; set; }
    public string? Kind { get; set; }
    public int Version { get; set; }
    public string? CreatedBy { get; set; }
    public string? ModelDType { get; set; }
    public int? Epoch { get; set; }
    public double? Loss { get; set; }
    public Dictionary<string, object>? Metadata { get; set; }
    public List<CheckpointParameterManifest>? Parameters { get; set; }
    public List<CheckpointOptimizerManifest>? OptimizerState { get; set; }
}

internal sealed class CheckpointParameterManifest
{
    public string? Name { get; set; }
    public string? Role { get; set; }
    public bool RequiresGrad { get; set; } = true;
    [JsonPropertyName("dtype")]
    public string? DType { get; set; }
    public int[]? Shape { get; set; }
    public ArtifactBlockRef? Block { get; set; }
    public CheckpointNativeManifest? Native { get; set; }
}

internal sealed class CheckpointNativeManifest
{
    [JsonPropertyName("dtype")]
    public string? DType { get; set; }
    public int[]? Shape { get; set; }
    public ArtifactBlockRef? Block { get; set; }
    public bool RequiresGrad { get; set; }
}

internal sealed class CheckpointOptimizerManifest
{
    public string? Name { get; set; }
    [JsonPropertyName("dtype")]
    public string? DType { get; set; }
    public int[]? Shape { get; set; }
    public ArtifactBlockRef? Block { get; set; }
}
