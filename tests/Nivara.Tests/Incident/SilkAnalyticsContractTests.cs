using Nivara.Silk;
using NUnit.Framework;
using System.Reflection;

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

    [Test]
    public void AllPublicAnalyticsMethods_AreSilkRuntimeBound_NoCpuFallbackSurface()
    {
        // Library-knob contract (#1838, tightened by #1864): every public analytics method is an
        // explicit Silk-runtime-bound knob. No silent CPU fallback, no CPU-runtime-free overload.
        var methods = typeof(SilkAnalytics)
            .GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
            .Where(m => !m.IsSpecialName)
            .ToArray();

        var expected = new[]
        {
            nameof(SilkAnalytics.GroupedHashReduce),
            nameof(SilkAnalytics.RollingMean),
            nameof(SilkAnalytics.RollingMin),
            nameof(SilkAnalytics.RollingMax),
            nameof(SilkAnalytics.GroupedMultiStatReduce),
        };

        Assert.That(methods.Select(m => m.Name).Distinct().OrderBy(n => n, StringComparer.Ordinal),
            Is.EquivalentTo(expected.OrderBy(n => n, StringComparer.Ordinal)),
            "SilkAnalytics public method surface changed; update contract and sample/docs deliberately.");

        foreach (var method in methods)
        {
            var parameters = method.GetParameters();
            Assert.That(parameters.Length, Is.GreaterThanOrEqualTo(1), method.ToString());
            Assert.That(parameters[0].ParameterType, Is.EqualTo(typeof(SilkRuntime)),
                $"{method.Name} must remain Silk-runtime-bound (no CPU-runtime-free overload).");
        }
    }
}
