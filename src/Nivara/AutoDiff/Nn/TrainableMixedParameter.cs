using System.Numerics;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Owns an authoritative <typeparamref name="TModel"/> master parameter and a synced native
/// <typeparamref name="TWeight"/> storage parameter for Tier A mixed-storage training.
/// The master is the optimizer-facing, F32/TModel training representation; native storage is
/// narrowed from master only at explicit sync boundaries.
/// </summary>
/// <typeparam name="TModel">The compute/master numeric type.</typeparam>
/// <typeparam name="TWeight">The native storage numeric type.</typeparam>
public sealed class TrainableMixedParameter<TModel, TWeight> : ITrainableMixedParameter
    where TModel : struct, IFloatingPointIeee754<TModel>
    where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    bool disposed;

    /// <summary>
    /// Initializes a trainable mixed parameter pair.
    /// </summary>
    /// <param name="name">The logical parameter name.</param>
    /// <param name="master">The authoritative master parameter.</param>
    /// <param name="native">The native storage parameter.</param>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    /// <exception cref="ArgumentException">Thrown when shapes do not match.</exception>
    public TrainableMixedParameter(string name, Parameter<TModel> master, Parameter<TWeight> native)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Master = master ?? throw new ArgumentNullException(nameof(master));
        Native = native ?? throw new ArgumentNullException(nameof(native));

        if (master.Length != native.Length)
            throw new ArgumentException(
                $"Master/native length mismatch for '{name}': master has {master.Length}, native has {native.Length}.",
                nameof(native));

        if (!ShapesEqual(master.Shape, native.Shape))
            throw new ArgumentException(
                $"Master/native shape mismatch for '{name}': master has [{string.Join(", ", master.Shape)}], native has [{string.Join(", ", native.Shape)}].",
                nameof(native));

        Master.PostStepSync = SyncNativeFromMaster;
    }

    /// <inheritdoc />
    public string Name { get; }

    /// <summary>Gets the authoritative master parameter.</summary>
    public Parameter<TModel> Master { get; }

    /// <summary>Gets the native storage parameter.</summary>
    public Parameter<TWeight> Native { get; }

    /// <inheritdoc />
    public int[] Shape => (int[])Master.Shape.Clone();

    /// <inheritdoc />
    public bool IsFrozen
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return !Master.Tensor.RequiresGrad;
        }
    }

    /// <inheritdoc />
    public Type MasterDType => typeof(TModel);

    /// <inheritdoc />
    public Type NativeDType => typeof(TWeight);

    /// <inheritdoc />
    public object MasterParameter => Master;

    /// <inheritdoc />
    public object NativeParameter => Native;

    /// <inheritdoc />
    public void SyncNativeFromMaster()
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        var masterTensor = Master.Tensor;
        var values = new TModel[masterTensor.Length];
        masterTensor.Data.CopyTo(values, TModel.Zero);

        var narrowed = new TWeight[values.Length];
        for (int i = 0; i < values.Length; i++)
            narrowed[i] = TWeight.CreateChecked(values[i]);

        var nativeData = NivaraColumn<TWeight>.CreateFromOwnedArray(narrowed);
        Native.Tensor = new ReverseGradTensor<TWeight>(nativeData, Native.Tensor.RequiresGrad, (int[])masterTensor.Shape.Clone());
    }

    /// <inheritdoc />
    public void SetRequiresGrad(bool requiresGrad)
    {
        ObjectDisposedException.ThrowIf(disposed, this);

        if (!requiresGrad)
        {
            SyncNativeFromMaster();
            RebuildParameterTensor(Master, requiresGrad: false);
            RebuildParameterTensor(Native, requiresGrad: false);
            return;
        }

        RebuildParameterTensor(Master, requiresGrad: true);
        RebuildParameterTensor(Native, requiresGrad: false);
        SyncNativeFromMaster();
    }

    /// <inheritdoc />
    public void Freeze() => SetRequiresGrad(false);

    /// <inheritdoc />
    public void Unfreeze() => SetRequiresGrad(true);

    /// <inheritdoc />
    public void Dispose()
    {
        if (disposed) return;
        Master.PostStepSync = null;
        Master.Dispose();
        Native.Dispose();
        disposed = true;
    }

    static void RebuildParameterTensor<TParam>(Parameter<TParam> parameter, bool requiresGrad)
        where TParam : struct, IFloatingPointIeee754<TParam>
    {
        var tensor = parameter.Tensor;
        var values = new TParam[tensor.Length];
        tensor.Data.CopyTo(values, TParam.Zero);
        var data = NivaraColumn<TParam>.CreateFromOwnedArray(values);
        parameter.Tensor = new ReverseGradTensor<TParam>(data, requiresGrad, (int[])tensor.Shape.Clone());
    }

    static bool ShapesEqual(int[] left, int[] right)
    {
        if (left.Length != right.Length) return false;
        for (int i = 0; i < left.Length; i++)
            if (left[i] != right[i]) return false;
        return true;
    }
}
