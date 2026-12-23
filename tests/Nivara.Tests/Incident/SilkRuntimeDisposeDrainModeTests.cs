using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Incident;

[TestFixture]
public sealed class SilkRuntimeDisposeDrainModeTests
{
    [Test]
    public void ResolveDisposeDrainMode_DefaultsToFinish()
    {
        Assert.That(SilkRuntime.ResolveDisposeDrainMode(null), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode(""), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("   "), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("auto"), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("unexpected"), Is.EqualTo("finish"));
    }

    [Test]
    public void ResolveDisposeDrainMode_NoneValues_DisableDrain()
    {
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("none"), Is.EqualTo("none"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("NONE"), Is.EqualTo("none"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("skip"), Is.EqualTo("none"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("off"), Is.EqualTo("none"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("0"), Is.EqualTo("none"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode(" none "), Is.EqualTo("none"));
    }

    [Test]
    public void ResolveDisposeDrainMode_FinishValues_SelectFinish()
    {
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("finish"), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("FINISH"), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("on"), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("1"), Is.EqualTo("finish"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode(" finish "), Is.EqualTo("finish"));
    }

    [Test]
    public void ResolveDisposeDrainMode_FlushValue_SelectsFlush()
    {
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("flush"), Is.EqualTo("flush"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode("FLUSH"), Is.EqualTo("flush"));
        Assert.That(SilkRuntime.ResolveDisposeDrainMode(" flush "), Is.EqualTo("flush"));
    }
}
