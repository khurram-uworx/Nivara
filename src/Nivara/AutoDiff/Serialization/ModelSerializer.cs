using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Training;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Nivara.AutoDiff.Serialization;

/// <summary>
/// Serializes and deserializes models and checkpoints as versioned JSON files with base64 binary
/// payloads. The <c>nivara-training-v1</c> format stores model parameters, optional trainable
/// mixed master/native state, and optimizer state.
/// </summary>
public static class ModelSerializer
{
    const string FormatName = "nivara-training-v1";
    const int FormatVersion = 1;
    const string KindModel = "model";
    const string KindCheckpoint = "checkpoint";

    static readonly JsonSerializerOptions s_options = new()
    {
        WriteIndented = true
    };

    /// <summary>
    /// Saves a model's state dict to a JSON file.
    /// </summary>
    /// <param name="model">The model to save</param>
    /// <param name="path">The destination file path</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="model"/> is null</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    public static void Save<T>(Module<T> model, string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var file = new SerializationFile
        {
            Format = FormatName,
            Kind = KindModel,
            Version = FormatVersion,
            ModelDType = typeof(T).Name,
            Parameters = BuildModuleParameterEntries(model)
        };
        File.WriteAllText(path, JsonSerializer.Serialize(file, s_options));
    }

    /// <summary>
    /// Loads a state dict from a JSON file into an existing model.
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

        model.LoadStateDict(JsonToStateDict<T>(File.ReadAllText(path)));
    }

    /// <summary>
    /// Serializes a state dict to versioned JSON text.
    /// </summary>
    /// <param name="stateDict">The state dict to serialize</param>
    /// <returns>The JSON representation</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stateDict"/> is null</exception>
    public static string StateDictToJson<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(stateDict);

        var file = BuildModelFile(stateDict);
        return JsonSerializer.Serialize(file, s_options);
    }

    /// <summary>
    /// Deserializes versioned JSON text into a state dict.
    /// </summary>
    /// <param name="json">The JSON text</param>
    /// <param name="requiresGrad">Whether the deserialized tensors should require gradients</param>
    /// <returns>The deserialized state dict</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="json"/> is null or blank</exception>
    /// <exception cref="InvalidOperationException">Thrown when the JSON is malformed or uses an unsupported format</exception>
    public static Dictionary<string, ReverseGradTensor<T>> JsonToStateDict<T>(
        string json,
        bool requiresGrad = false) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);

        var file = DeserializeFile(json);
        ValidateFile(file, KindModel, typeof(T).Name);

        var state = new Dictionary<string, ReverseGradTensor<T>>();
        foreach (var (name, entry) in file.Parameters)
        {
            ValidateParameterEntry(name, entry, typeof(T).Name);
            if (entry.Role is not ("parameter" or "trainableMixedMaster"))
                throw new InvalidOperationException(
                    $"Parameter '{name}' has unsupported role '{entry.Role}' for state dict deserialization.");

            state[name] = DeserializeTensor<T>(name, entry, requiresGrad);
        }

        return state;
    }

    /// <summary>
    /// Saves a model, epoch metadata, and optimizer state as a JSON checkpoint file.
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

        var file = BuildCheckpointFile(model, epoch, optimizerState);
        var json = JsonSerializer.Serialize(file, s_options);
        File.WriteAllText(path, json);
    }

    /// <summary>
    /// Loads a checkpoint from a JSON checkpoint file.
    /// </summary>
    /// <param name="path">The checkpoint file path</param>
    /// <returns>The deserialized checkpoint</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="path"/> is null or blank</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist</exception>
    /// <exception cref="InvalidOperationException">Thrown when the JSON is malformed or uses an unsupported format</exception>
    public static Checkpoint<T> LoadCheckpoint<T>(string path) where T : struct, IFloatingPointIeee754<T>
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        if (!File.Exists(path))
            throw new FileNotFoundException($"Checkpoint file not found: {path}", path);

        var file = DeserializeFile(File.ReadAllText(path));
        ValidateFile(file, KindCheckpoint, typeof(T).Name);

        var parameters = new Dictionary<string, ParameterData<T>>();
        foreach (var (name, entry) in file.Parameters)
        {
            ValidateParameterEntry(name, entry, typeof(T).Name);
            parameters[name] = DeserializeParameterData<T>(name, entry);
        }

        var optimizerState = new Dictionary<string, T[]>();
        foreach (var (name, entry) in file.OptimizerState)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            ArgumentNullException.ThrowIfNull(entry);
            ValidateDType(name, entry.DType, typeof(T).Name, "optimizer state");
            if (entry.Length < 0)
                throw new InvalidOperationException(
                    $"Optimizer state '{name}' has invalid length {entry.Length}; expected a non-negative value.");
            optimizerState[name] = DeserializeBinary<T>(entry.Data, entry.Length, $"optimizer state '{name}'");
        }

        return new Checkpoint<T>
        {
            Version = file.Version,
            ModelDType = file.ModelDType,
            Epoch = file.Epoch,
            Loss = file.Loss,
            Parameters = parameters,
            OptimizerState = optimizerState
        };
    }

    static SerializationFile BuildModelFile<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict) where T : struct, IFloatingPointIeee754<T>
    {
        return new SerializationFile
        {
            Format = FormatName,
            Kind = KindModel,
            Version = FormatVersion,
            ModelDType = typeof(T).Name,
            Parameters = BuildParameterEntries(stateDict)
        };
    }

    static SerializationFile BuildCheckpointFile<T>(
        Module<T> model,
        EpochResult<T> epoch,
        Dictionary<string, T[]>? optimizerState) where T : struct, IFloatingPointIeee754<T>
    {
        var parameters = BuildModuleParameterEntries(model);

        var optEntries = new Dictionary<string, OptimizerStateEntry>();
        if (optimizerState != null)
        {
            foreach (var (name, values) in optimizerState)
            {
                ArgumentException.ThrowIfNullOrWhiteSpace(name);
                ArgumentNullException.ThrowIfNull(values);
                optEntries[name] = new OptimizerStateEntry
                {
                    DType = typeof(T).Name,
                    Length = values.Length,
                    Data = SerializeBinary(values)
                };
            }
        }

        return new SerializationFile
        {
            Format = FormatName,
            Kind = KindCheckpoint,
            Version = FormatVersion,
            ModelDType = typeof(T).Name,
            Epoch = epoch.Epoch,
            Loss = double.CreateChecked(epoch.Loss),
            Parameters = parameters,
            OptimizerState = optEntries
        };
    }

    static Dictionary<string, ParameterEntry> BuildParameterEntries<T>(
        IReadOnlyDictionary<string, ReverseGradTensor<T>> stateDict) where T : struct, IFloatingPointIeee754<T>
    {
        var entries = new Dictionary<string, ParameterEntry>();
        foreach (var (name, tensor) in stateDict)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            ArgumentNullException.ThrowIfNull(tensor);
            entries[name] = CreateParameterEntry(name, tensor, "parameter");
        }

        return entries;
    }

    static Dictionary<string, ParameterEntry> BuildModuleParameterEntries<T>(Module<T> model)
        where T : struct, IFloatingPointIeee754<T>
    {
        var trainableByMaster = new Dictionary<object, ITrainableMixedParameter>(ReferenceEqualityComparer.Instance);
        foreach (var mixed in model.GetTrainableMixedParameters())
            trainableByMaster[mixed.MasterParameter] = mixed;

        var entries = new Dictionary<string, ParameterEntry>();
        foreach (var (name, parameter) in model.GetParameters())
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            ArgumentNullException.ThrowIfNull(parameter);

            if (trainableByMaster.TryGetValue(parameter, out var mixed))
            {
                var entry = CreateParameterEntry(name, parameter.Tensor, "trainableMixedMaster");
                entry.Native = CreateNativeEntry(name, mixed);
                entries[name] = entry;
            }
            else
            {
                entries[name] = CreateParameterEntry(name, parameter.Tensor, "parameter");
            }
        }

        return entries;
    }

    static ParameterEntry CreateParameterEntry<T>(string name, ReverseGradTensor<T> tensor, string role)
        where T : struct, IFloatingPointIeee754<T>
    {
        var data = tensor.Data;
        var values = new T[data.Length];
        data.CopyTo(values, T.Zero);

        return new ParameterEntry
        {
            Shape = (int[])tensor.Shape.Clone(),
            DType = typeof(T).Name,
            Role = role,
            RequiresGrad = tensor.RequiresGrad,
            Data = SerializeBinary(values)
        };
    }

    static NativeParameterEntry CreateNativeEntry(string name, ITrainableMixedParameter mixed)
    {
        var nativeParameter = mixed.NativeParameter;
        return nativeParameter switch
        {
            Parameter<float> p => CreateNativeEntry(p),
            Parameter<double> p => CreateNativeEntry(p),
            Parameter<Half> p => CreateNativeEntry(p),
            Parameter<BFloat16> p => CreateNativeEntry(p),
            _ => throw new InvalidOperationException(
                $"Trainable mixed parameter '{name}' has unsupported native parameter type '{nativeParameter?.GetType().FullName ?? "<null>"}'.")
        };
    }

    static NativeParameterEntry CreateNativeEntry<TWeight>(Parameter<TWeight> parameter)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var tensor = parameter.Tensor;
        var values = new TWeight[tensor.Length];
        tensor.Data.CopyTo(values, TWeight.Zero);

        return new NativeParameterEntry
        {
            Shape = (int[])tensor.Shape.Clone(),
            DType = typeof(TWeight).Name,
            RequiresGrad = tensor.RequiresGrad,
            Data = SerializeBinary(values)
        };
    }

    static ParameterData<T> DeserializeParameterData<T>(string name, ParameterEntry entry)
        where T : struct, IFloatingPointIeee754<T>
    {
        var tensor = DeserializeTensor<T>(name, entry, entry.RequiresGrad);
        var values = new T[tensor.Length];
        tensor.Data.CopyTo(values, T.Zero);

        NativeParameterData? native = null;
        if (entry.Native != null)
        {
            ValidateNativeEntry(name, entry.Native);
            native = new NativeParameterData
            {
                Shape = (int[])entry.Native.Shape.Clone(),
                DType = entry.Native.DType,
                RequiresGrad = entry.Native.RequiresGrad,
                Data = entry.Native.Data
            };
        }

        return new ParameterData<T>
        {
            Shape = (int[])entry.Shape.Clone(),
            Values = values,
            DType = entry.DType,
            Role = entry.Role,
            RequiresGrad = entry.RequiresGrad,
            Native = native
        };
    }

    static ReverseGradTensor<T> DeserializeTensor<T>(string name, ParameterEntry entry, bool requiresGrad)
        where T : struct, IFloatingPointIeee754<T>
    {
        int length = GetElementCount(name, entry.Shape);
        var values = DeserializeBinary<T>(entry.Data, length, $"parameter '{name}'");
        var column = NivaraColumn<T>.CreateFromOwnedArray(values);
        return new ReverseGradTensor<T>(column, requiresGrad, (int[])entry.Shape.Clone());
    }

    static SerializationFile DeserializeFile(string json)
    {
        SerializationFile? file;
        try
        {
            file = JsonSerializer.Deserialize<SerializationFile>(json, s_options);
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Failed to deserialize checkpoint file: {ex.Message}", ex);
        }

        return file ?? throw new InvalidOperationException("Failed to deserialize checkpoint file: JSON payload was empty.");
    }

    static void ValidateFile(SerializationFile file, string expectedKind, string expectedModelDType)
    {
        if (string.IsNullOrWhiteSpace(file.Format))
            throw new InvalidOperationException("Checkpoint format is missing. Expected format 'nivara-training-v1'.");

        if (file.Format != FormatName)
            throw new InvalidOperationException(
                $"Unsupported checkpoint format '{file.Format}'. Expected '{FormatName}'.");

        if (file.Version != FormatVersion)
            throw new InvalidOperationException(
                $"Unsupported checkpoint version {file.Version}. Expected version {FormatVersion}.");

        if (string.IsNullOrWhiteSpace(file.Kind))
            throw new InvalidOperationException("Checkpoint kind is missing. Expected 'model' or 'checkpoint'.");

        if (file.Kind != expectedKind)
            throw new InvalidOperationException(
                $"Unsupported checkpoint kind '{file.Kind}'. Expected '{expectedKind}'.");

        if (string.IsNullOrWhiteSpace(file.ModelDType))
            throw new InvalidOperationException("Checkpoint modelDType is missing.");

        if (!string.Equals(file.ModelDType, expectedModelDType, StringComparison.Ordinal))
            throw new InvalidOperationException(
                $"Checkpoint model dtype '{file.ModelDType}' does not match requested type '{expectedModelDType}'.");

        file.Parameters ??= new Dictionary<string, ParameterEntry>();
        file.OptimizerState ??= new Dictionary<string, OptimizerStateEntry>();
    }

    static void ValidateParameterEntry(string name, ParameterEntry entry, string expectedModelDType)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(entry);

        ValidateDType(name, entry.DType, expectedModelDType, "parameter");
        _ = GetElementCount(name, entry.Shape);

        if (string.IsNullOrWhiteSpace(entry.Role))
            throw new InvalidOperationException($"Parameter '{name}' is missing role metadata.");

        if (entry.Role is not ("parameter" or "trainableMixedMaster"))
            throw new InvalidOperationException(
                $"Parameter '{name}' has unsupported role '{entry.Role}'. Expected 'parameter' or 'trainableMixedMaster'.");

        if (entry.Data is null)
            throw new InvalidOperationException($"Parameter '{name}' is missing data payload.");

        if (entry.Role == "trainableMixedMaster")
        {
            if (entry.Native is null)
                throw new InvalidOperationException(
                    $"Parameter '{name}' is marked as trainableMixedMaster but is missing native metadata.");
            ValidateNativeEntry(name, entry.Native);
        }
        else if (entry.Native is not null)
        {
            throw new InvalidOperationException(
                $"Parameter '{name}' has role '{entry.Role}' but includes native metadata; native metadata is only valid for trainableMixedMaster.");
        }
    }

    static void ValidateNativeEntry(string name, NativeParameterEntry native)
    {
        ArgumentNullException.ThrowIfNull(native);

        if (string.IsNullOrWhiteSpace(native.DType))
            throw new InvalidOperationException($"Parameter '{name}' has native metadata with missing dtype.");
        if (!IsSupportedDType(native.DType))
            throw new InvalidOperationException(
                $"Parameter '{name}' has unsupported native dtype '{native.DType}'.");
        _ = GetElementCount($"{name}.native", native.Shape);
        if (native.Data is null)
            throw new InvalidOperationException($"Parameter '{name}' has native metadata with missing data payload.");
    }

    static void ValidateDType(string name, string actual, string expected, string kind)
    {
        if (string.IsNullOrWhiteSpace(actual))
            throw new InvalidOperationException($"{char.ToUpperInvariant(kind[0])}{kind[1..]} '{name}' is missing dtype metadata.");
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
            throw new InvalidOperationException(
                $"{char.ToUpperInvariant(kind[0])}{kind[1..]} '{name}' has dtype '{actual}' but expected '{expected}'.");
    }

    static bool IsSupportedDType(string dtype) =>
        dtype is "Single" or "Double" or "Half" or "BFloat16";

    static int GetElementCount(string name, int[]? shape)
    {
        if (shape is null || shape.Length == 0)
            throw new InvalidOperationException($"Parameter '{name}' shape metadata is missing or empty.");

        int length = 1;
        foreach (var d in shape)
        {
            if (d <= 0)
                throw new InvalidOperationException(
                    $"Parameter '{name}' has invalid shape dimension {d}; all dimensions must be positive.");

            checked { length *= d; }
        }

        return length;
    }

    static string SerializeBinary<T>(T[] data) where T : struct
    {
        var bytes = MemoryMarshal.AsBytes(data.AsSpan());
        return Convert.ToBase64String(bytes);
    }

    static T[] DeserializeBinary<T>(string base64, int expectedLength, string context) where T : struct
    {
        byte[] bytes;
        try
        {
            bytes = Convert.FromBase64String(base64);
        }
        catch (FormatException ex)
        {
            throw new InvalidOperationException(
                $"Invalid base64 data for {context}: {ex.Message}", ex);
        }

        int expectedBytes = checked(expectedLength * Unsafe.SizeOf<T>());
        if (bytes.Length != expectedBytes)
            throw new InvalidOperationException(
                $"Binary data size mismatch for {context}: expected {expectedBytes} bytes ({expectedLength} x {Unsafe.SizeOf<T>()}), got {bytes.Length} bytes.");

        return MemoryMarshal.Cast<byte, T>(bytes).ToArray();
    }

    sealed class SerializationFile
    {
        public string Format { get; set; } = FormatName;
        public string Kind { get; set; } = KindModel;
        public int Version { get; set; } = FormatVersion;
        public string ModelDType { get; set; } = "";
        public int Epoch { get; set; }
        public double Loss { get; set; }
        public Dictionary<string, ParameterEntry> Parameters { get; set; } = new();
        public Dictionary<string, OptimizerStateEntry> OptimizerState { get; set; } = new();
    }

    sealed class ParameterEntry
    {
        public int[] Shape { get; set; } = [];
        public string DType { get; set; } = "";
        public string Role { get; set; } = "parameter";
        public bool RequiresGrad { get; set; } = true;
        public string Data { get; set; } = "";
        public NativeParameterEntry? Native { get; set; }
    }

    sealed class NativeParameterEntry
    {
        public int[] Shape { get; set; } = [];
        public string DType { get; set; } = "";
        public bool RequiresGrad { get; set; }
        public string Data { get; set; } = "";
    }

    sealed class OptimizerStateEntry
    {
        public string DType { get; set; } = "";
        public int Length { get; set; }
        public string Data { get; set; } = "";
    }
}
