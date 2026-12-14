using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Incident;

[TestFixture]
public sealed class SilkAnalyticsContractTests
{
    [Test]
    public void GroupedHashReduce_IsPublicStatic_AndRequiresSilkRuntime()
    {
        // #1838 contract: GroupedHashReduce is a Silk-specific acceleration surface.
        // It is intentionally device-bound (SilkRuntime) with no same-name CPU public API.
        var method = typeof(SilkAnalytics).GetMethod(nameof(SilkAnalytics.GroupedHashReduce));

        Assert.That(method, Is.Not.Null);
        Assert.That(typeof(SilkAnalytics).IsPublic, Is.True);
        Assert.That(typeof(SilkAnalytics).IsAbstract && typeof(SilkAnalytics).IsSealed, Is.True, "SilkAnalytics should be a static class");
        Assert.That(method!.IsPublic, Is.True);
        Assert.That(method.IsStatic, Is.True);

        var parameters = method.GetParameters();
        Assert.That(parameters.Length, Is.GreaterThanOrEqualTo(1));
        Assert.That(parameters[0].ParameterType, Is.EqualTo(typeof(SilkRuntime)));
    }

    [Test]
    public void GroupedHashReduce_HasNoCpuRuntimeFreeOverload()
    {
        // No silent CPU fallback / no same-name CPU API in Nivara.Silk: every public
        // GroupedHashReduce overload requires a SilkRuntime as the first parameter.
        var overloads = typeof(SilkAnalytics)
            .GetMethods()
            .Where(m => m.Name == nameof(SilkAnalytics.GroupedHashReduce))
            .ToArray();

        Assert.That(overloads, Is.Not.Empty);
        foreach (var overload in overloads)
        {
            var parameters = overload.GetParameters();
            Assert.That(parameters.Length, Is.GreaterThanOrEqualTo(1), overload.ToString());
            Assert.That(parameters[0].ParameterType, Is.EqualTo(typeof(SilkRuntime)),
                "GroupedHashReduce must remain Silk-runtime-bound (no CPU-runtime-free overload).");
        }
    }
}
