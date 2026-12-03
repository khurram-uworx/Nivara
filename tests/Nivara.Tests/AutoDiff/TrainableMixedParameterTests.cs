using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using NUnit.Framework;
using System.Linq;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class TrainableMixedParameterTests
{
    [Test]
    public void RegisterTrainableMixedParameters_MasterIsDiscoverable_AndNativeIsNotInGetParameters()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[] { BFloat16.CreateChecked(1f), BFloat16.CreateChecked(2f), BFloat16.CreateChecked(3f), BFloat16.CreateChecked(4f) }, requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var parameters = module.GetParameters();
        Assert.That(parameters.ContainsKey("Weight"), Is.True);
        Assert.That(parameters["Weight"], Is.SameAs(master));
        Assert.That(parameters.Values.Any(p => ReferenceEquals(p, (object)native)), Is.False);
    }

    [Test]
    public void GetTrainableMixedParameters_EnumeratesRegisteredPairs()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[] { BFloat16.CreateChecked(1f), BFloat16.CreateChecked(2f) }, requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var trainable = module.GetTrainableMixedParameters();
        Assert.That(trainable.Count, Is.EqualTo(1));
        Assert.That(trainable[0].Name, Is.EqualTo("Weight"));
        Assert.That(trainable[0].MasterDType, Is.EqualTo(typeof(float)));
        Assert.That(trainable[0].NativeDType, Is.EqualTo(typeof(BFloat16)));
    }

    [Test]
    public void SyncNativeFromMaster_NarrowsMasterValuesIntoNativeStorage()
    {
        var master = new Parameter<float>("Weight", new float[] { 1.5f, -2.25f, 3.0f, 4.5f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        mixed.SyncNativeFromMaster();

        for (int i = 0; i < master.Length; i++)
        {
            float expected = float.CreateChecked(BFloat16.CreateChecked(master.Tensor[i]));
            float actual = float.CreateChecked(native.Tensor[i]);
            Assert.That(actual, Is.EqualTo(expected).Within(1e-3f));
        }
    }

    [Test]
    public void Freeze_SyncsNativeAndDisablesGrad_ForMasterAndNative()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        master.Tensor = ReverseGradTensor<float>.FromArray(new float[] { 10f, 2f, 3f, 4f }, requiresGrad: true);
        module.Freeze();

        Assert.That(module.GetTrainableMixedParameters()[0].IsFrozen, Is.True);
        Assert.That(master.Tensor.RequiresGrad, Is.False);
        Assert.That(native.Tensor.RequiresGrad, Is.False);
        Assert.That(float.CreateChecked(native.Tensor[0]), Is.EqualTo(float.CreateChecked(BFloat16.CreateChecked(10f))).Within(1e-3f));
    }

    [Test]
    public void Unfreeze_RestoresMasterGrad_AndKeepsNativeSynced()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        module.Freeze();
        module.Unfreeze();

        Assert.That(master.Tensor.RequiresGrad, Is.True);
        Assert.That(native.Tensor.RequiresGrad, Is.False);
        Assert.That(mixed.IsFrozen, Is.False);
        Assert.That(float.CreateChecked(native.Tensor[0]), Is.EqualTo(float.CreateChecked(BFloat16.CreateChecked(1f))).Within(1e-3f));
    }

    [Test]
    public void SetRequiresGrad_TogglesTrainableMixedParameter()
    {
        var master = new Parameter<float>("Weight", new float[] { 5f, 6f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[2], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        module.SetRequiresGrad(false);
        Assert.That(master.Tensor.RequiresGrad, Is.False);
        Assert.That(native.Tensor.RequiresGrad, Is.False);

        module.SetRequiresGrad(true);
        Assert.That(master.Tensor.RequiresGrad, Is.True);
        Assert.That(native.Tensor.RequiresGrad, Is.False);
    }

    [Test]
    public void StateDict_IncludesMaster_AndLoadStateDict_RestoresAndSyncsNative()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);
        mixed.SyncNativeFromMaster();

        var state = module.StateDict();
        Assert.That(state.ContainsKey("Weight"), Is.True);

        state["Weight"] = ReverseGradTensor<float>.FromArray(new float[] { 9f, 8f, 7f, 6f }, requiresGrad: true);
        module.LoadStateDict(state);

        Assert.That(master.Tensor[0], Is.EqualTo(9f));
        Assert.That(float.CreateChecked(native.Tensor[0]), Is.EqualTo(float.CreateChecked(BFloat16.CreateChecked(9f))).Within(1e-3f));
    }

    [Test]
    public void ModuleDispose_DisposesTrainableMixedMasterAndNative()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[2], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);
        module.Dispose();

        Assert.Throws<ObjectDisposedException>(() => { var _ = master.Tensor; });
        Assert.Throws<ObjectDisposedException>(() => { var _ = native.Tensor; });
    }

    [Test]
    public void RegisterMixedParameters_FrozenStorageBehavior_RemainsUnchanged()
    {
        var mixed = new Parameter<BFloat16>("Mixed", new BFloat16[] { BFloat16.CreateChecked(1f), BFloat16.CreateChecked(2f) }, requiresGrad: false);

        using var module = new TestModule();
        module.RegisterMixedParameters(mixed);

        Assert.That(module.GetParameters().ContainsKey("Mixed"), Is.False);
        Assert.That(module.GetTrainableMixedParameters().Count, Is.EqualTo(0));
    }

    [Test]
    public void TrainableMixedMaster_CanBeSteppedByExistingOptimizer()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var optimizer = new SGD<float>(0.1f);
        optimizer.AddParameterGroup(module.GetParameters().Values);

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 1f, 1f, 1f, 1f });
        optimizer.Step();
        optimizer.ZeroGrad();

        Assert.That(master.Tensor[0], Is.EqualTo(0.9f).Within(1e-6f));
        Assert.That(float.CreateChecked(native.Tensor[0]), Is.EqualTo(float.CreateChecked(BFloat16.CreateChecked(0.9f))).Within(1e-3f));
    }

    [Test]
    public void SgdStep_SyncsTrainableMixedNativeStorage_BFloat16()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var optimizer = new SGD<float>(0.1f);
        optimizer.AddParameterGroup(module.GetParameters().Values);

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 1f, 2f, 3f, 4f });
        optimizer.Step();

        for (int i = 0; i < master.Length; i++)
        {
            float expectedMaster = 1f + i - 0.1f * (1f + i);
            Assert.That(master.Tensor[i], Is.EqualTo(expectedMaster).Within(1e-6f));
            float expectedNative = float.CreateChecked(BFloat16.CreateChecked(expectedMaster));
            Assert.That(float.CreateChecked(native.Tensor[i]), Is.EqualTo(expectedNative).Within(1e-3f));
        }
    }

    [Test]
    public void AdamStep_SyncsTrainableMixedNativeStorage_Half()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<Half>("Weight", new Half[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, Half>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var optimizer = new Adam<float>(0.01f);
        optimizer.AddParameterGroup(module.GetParameters().Values);

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 0.1f, 0.1f, 0.1f, 0.1f });
        optimizer.Step();

        Assert.That(master.Tensor[0], Is.LessThan(1f));
        for (int i = 0; i < master.Length; i++)
        {
            float expectedNative = float.CreateChecked(Half.CreateChecked(master.Tensor[i]));
            Assert.That(float.CreateChecked(native.Tensor[i]), Is.EqualTo(expectedNative).Within(1e-3f));
        }
    }

    [Test]
    public void AdamWStep_SyncsTrainableMixedNativeStorage_BFloat16()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var optimizer = new AdamW<float>(0.01f);
        optimizer.AddParameterGroup(module.GetParameters().Values);

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 0.1f, 0.1f, 0.1f, 0.1f });
        optimizer.Step();

        Assert.That(master.Tensor[0], Is.LessThan(1f));
        for (int i = 0; i < master.Length; i++)
        {
            float expectedNative = float.CreateChecked(BFloat16.CreateChecked(master.Tensor[i]));
            Assert.That(float.CreateChecked(native.Tensor[i]), Is.EqualTo(expectedNative).Within(1e-3f));
        }
    }

    [Test]
    public void Adam_StateDictRoundTrip_MixedNativeTrainingFlow_PreservesSync()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f, 3f, 4f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var module = new TestModule();
        module.RegisterTrainableMixedParameters(mixed);

        var optimizer = new Adam<float>(0.01f);
        optimizer.AddParameterGroup(module.GetParameters().Values);

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 0.1f, 0.2f, 0.3f, 0.4f });
        optimizer.Step();
        optimizer.ZeroGrad();

        var state = optimizer.StateDict();
        var masterAfterStep1 = Enumerable.Range(0, master.Length).Select(i => master.Tensor[i]).ToArray();

        master.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 0.1f, 0.2f, 0.3f, 0.4f });
        optimizer.Step();
        optimizer.ZeroGrad();
        var masterAfterStep2 = Enumerable.Range(0, master.Length).Select(i => master.Tensor[i]).ToArray();

        var restoredMaster = new Parameter<float>("Weight", masterAfterStep1, requiresGrad: true);
        var restoredNative = new Parameter<BFloat16>("Weight", new BFloat16[4], requiresGrad: false);
        var restoredMixed = new TrainableMixedParameter<float, BFloat16>("Weight", restoredMaster, restoredNative);
        using var restoredModule = new TestModule();
        restoredModule.RegisterTrainableMixedParameters(restoredMixed);

        var restoredOptimizer = new Adam<float>(0.01f);
        restoredOptimizer.AddParameterGroup(restoredModule.GetParameters().Values);
        restoredOptimizer.LoadStateDict(state);

        restoredMaster.Tensor.Grad = NivaraColumn<float>.Create(new float[] { 0.1f, 0.2f, 0.3f, 0.4f });
        restoredOptimizer.Step();

        for (int i = 0; i < restoredMaster.Length; i++)
        {
            Assert.That(restoredMaster.Tensor[i], Is.EqualTo(masterAfterStep2[i]).Within(1e-6f));
            float expectedNative = float.CreateChecked(BFloat16.CreateChecked(restoredMaster.Tensor[i]));
            Assert.That(float.CreateChecked(restoredNative.Tensor[i]), Is.EqualTo(expectedNative).Within(1e-3f));
        }
    }

    [Test]
    public void GetTrainableMixedParameters_RecursesIntoChildModules()
    {
        var master = new Parameter<float>("Weight", new float[] { 1f, 2f }, requiresGrad: true);
        var native = new Parameter<BFloat16>("Weight", new BFloat16[2], requiresGrad: false);
        var mixed = new TrainableMixedParameter<float, BFloat16>("Weight", master, native);

        using var child = new TestModule();
        child.RegisterTrainableMixedParameters(mixed);

        using var parent = new ParentModule(child);
        var trainable = parent.GetTrainableMixedParameters();

        Assert.That(trainable.Count, Is.EqualTo(1));
        Assert.That(trainable[0].Name, Is.EqualTo("Weight"));
    }

    sealed class TestModule : Module<float>
    {
        public override ReverseGradTensor<float> Forward(ReverseGradTensor<float> input) => input;
    }

    sealed class ParentModule : Module<float>
    {
        public ParentModule(Module<float> child)
        {
            RegisterModules(child);
        }

        public override ReverseGradTensor<float> Forward(ReverseGradTensor<float> input) => input;
    }
}
