using Nivara.Silk;
using NUnit.Framework;
using System.Numerics;
using System.Reflection;

namespace Nivara.Tests.Silk;

[TestFixture]
public sealed class SilkApiConsistencyTests
{
    [Test]
    public void TinyShakespeareSession_PublicApi_ExposesExpectedSurface()
    {
        var type = typeof(SilkTinyShakespeareSession);

        Assert.Multiple(() =>
        {
            Assert.That(type.IsPublic, Is.True);
            Assert.That(type.IsSealed, Is.True);
            Assert.That(typeof(IDisposable).IsAssignableFrom(type), Is.True);

            AssertPublicConstructor(type, [typeof(TinyShakespeareConfig), typeof(Dictionary<string, (float[] Data, int[] Shape)>)]);
            AssertPublicConstructor(type, [typeof(TinyShakespeareConfig), typeof(Dictionary<string, (BFloat16[] Data, int[] Shape)>)]);
            AssertPublicStaticOpen(type, [typeof(TinyShakespeareConfig), typeof(Dictionary<string, (float[] Data, int[] Shape)>)], type);
            AssertPublicStaticOpen(type, [typeof(TinyShakespeareConfig), typeof(Dictionary<string, (BFloat16[] Data, int[] Shape)>)], type);

            AssertPublicInstanceMethod(type, nameof(SilkTinyShakespeareSession.ForwardPrefill), [typeof(int[])], typeof(float[]));
            AssertPublicInstanceMethod(type, nameof(SilkTinyShakespeareSession.ForwardCached), [typeof(int), typeof(int)], typeof(float[]));
            AssertPublicInstanceMethod(type, nameof(SilkTinyShakespeareSession.ResetCache), Type.EmptyTypes, typeof(void));
            AssertPublicInstanceProperty(type, nameof(SilkTinyShakespeareSession.CachedLength), typeof(int));
            AssertPublicInstanceProperty(type, nameof(SilkTinyShakespeareSession.DeviceName), typeof(string));
            AssertPublicInstanceProperty(type, nameof(SilkTinyShakespeareSession.DeviceDescription), typeof(string));
        });
    }

    [Test]
    public void MobileNetV2Session_PublicApi_ExposesRuntimeOwningSurface()
    {
        AssertVisionSessionSurface(
            typeof(SilkMobileNetV2Session),
            typeof(SilkMobileNetV2GpuRunner),
            1001);
    }

    [Test]
    public void ResNet18Session_PublicApi_ExposesRuntimeOwningSurface()
    {
        AssertVisionSessionSurface(
            typeof(SilkResNet18Session),
            typeof(SilkResNet18GpuRunner),
            1000);
    }

    static void AssertVisionSessionSurface(Type sessionType, Type runnerType, int defaultNumClasses)
    {
        Assert.Multiple(() =>
        {
            Assert.That(sessionType.IsPublic, Is.True);
            Assert.That(sessionType.IsSealed, Is.True);
            Assert.That(typeof(IDisposable).IsAssignableFrom(sessionType), Is.True);

            AssertPublicConstructor(sessionType, [typeof(Dictionary<string, (float[] Data, int[] Shape)>), typeof(int)]);
            AssertPublicConstructor(sessionType, [typeof(Dictionary<string, (BFloat16[] Data, int[] Shape)>), typeof(int)]);
            AssertPublicConstructor(sessionType, [typeof(Dictionary<string, (Half[] Data, int[] Shape)>), typeof(int)]);

            AssertPublicStaticOpen(sessionType, [typeof(Dictionary<string, (float[] Data, int[] Shape)>), typeof(int)], sessionType);
            AssertPublicStaticOpen(sessionType, [typeof(Dictionary<string, (BFloat16[] Data, int[] Shape)>), typeof(int)], sessionType);
            AssertPublicStaticOpen(sessionType, [typeof(Dictionary<string, (Half[] Data, int[] Shape)>), typeof(int)], sessionType);

            AssertPublicInstanceMethod(sessionType, "Forward", [typeof(float[])], typeof(float[]));
            AssertPublicInstanceProperty(sessionType, "DeviceName", typeof(string));
            AssertPublicInstanceProperty(sessionType, "DeviceDescription", typeof(string));

            var floatCtor = sessionType.GetConstructor([typeof(Dictionary<string, (float[] Data, int[] Shape)>), typeof(int)]);
            Assert.That(floatCtor, Is.Not.Null);
            var numClasses = floatCtor!.GetParameters()[1];
            Assert.That(numClasses.HasDefaultValue, Is.True);
            Assert.That(numClasses.DefaultValue, Is.EqualTo(defaultNumClasses));

            Assert.That(runnerType.IsPublic, Is.True);
        });
    }

    static void AssertPublicConstructor(Type type, Type[] parameterTypes)
    {
        var ctor = type.GetConstructor(parameterTypes);
        Assert.That(ctor, Is.Not.Null, $"Expected public ctor {type.Name}({Format(parameterTypes)})");
    }

    static void AssertPublicStaticOpen(Type type, Type[] parameterTypes, Type returnType)
    {
        var method = type.GetMethod("Open", BindingFlags.Public | BindingFlags.Static, parameterTypes);
        Assert.That(method, Is.Not.Null, $"Expected public static Open on {type.Name}({Format(parameterTypes)})");
        Assert.That(method!.ReturnType, Is.EqualTo(returnType));
    }

    static void AssertPublicInstanceMethod(Type type, string name, Type[] parameterTypes, Type returnType)
    {
        var method = type.GetMethod(name, BindingFlags.Public | BindingFlags.Instance, parameterTypes);
        Assert.That(method, Is.Not.Null, $"Expected public method {type.Name}.{name}({Format(parameterTypes)})");
        Assert.That(method!.ReturnType, Is.EqualTo(returnType));
    }

    static void AssertPublicInstanceProperty(Type type, string name, Type propertyType)
    {
        var property = type.GetProperty(name, BindingFlags.Public | BindingFlags.Instance);
        Assert.That(property, Is.Not.Null, $"Expected public property {type.Name}.{name}");
        Assert.That(property!.PropertyType, Is.EqualTo(propertyType));
    }

    static string Format(Type[] parameterTypes) => string.Join(", ", parameterTypes.Select(t => t.Name));
}
