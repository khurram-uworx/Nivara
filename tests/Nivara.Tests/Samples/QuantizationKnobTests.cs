using Nivara.Samples;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class QuantizationKnobTests
{
    [TestCase("none", SilkWeightQuantization.None)]
    [TestCase("int8", SilkWeightQuantization.Int8Block32)]
    [TestCase("int4", SilkWeightQuantization.Int4Block32)]
    [TestCase(" INT8 ", SilkWeightQuantization.Int8Block32)]
    [TestCase("None", SilkWeightQuantization.None)]
    public void Parse_ValidValue_ReturnsExpected(string value, SilkWeightQuantization expected)
    {
        Assert.That(QuantizationKnob.Parse(value), Is.EqualTo(expected));
    }

    [Test]
    public void Parse_InvalidValue_ThrowsWithAllowedValues()
    {
        var ex = Assert.Throws<ArgumentException>(() => QuantizationKnob.Parse("nope"))!;
        Assert.That(ex.Message, Does.Contain("invalid value 'nope' for --quantization"));
        Assert.That(ex.Message, Does.Contain("Expected: none, int8, int4."));
    }

    [Test]
    public void Parse_Null_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>(() => QuantizationKnob.Parse(null!));
    }

    [TestCase("1", true)]
    [TestCase("true", true)]
    [TestCase("TRUE", true)]
    [TestCase("0", false)]
    [TestCase("false", false)]
    [TestCase("", false)]
    [TestCase(null, false)]
    public void IsEnvInt8Enabled_ParsesExpectedValues(string? envValue, bool expected)
    {
        Assert.That(QuantizationKnob.IsEnvInt8Enabled(envValue), Is.EqualTo(expected));
    }

    [Test]
    public void Resolve_ExplicitNone_WinsOverEnv()
    {
        var resolved = QuantizationKnob.Resolve(
            quantizationValue: "none",
            quantizationSpecified: true,
            quantInt8AliasSpecified: null,
            envValue: "1");

        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.None));
    }

    [Test]
    public void Resolve_ExplicitInt4_WinsOverEnv()
    {
        var resolved = QuantizationKnob.Resolve("int4", quantizationSpecified: true, envValue: "1");
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.Int4Block32));
    }

    [Test]
    public void Resolve_AliasWinsOverEnv()
    {
        var resolved = QuantizationKnob.Resolve(null, quantizationSpecified: false, quantInt8AliasSpecified: false, envValue: "1");
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.None));
    }

    [Test]
    public void Resolve_AliasInt8_WhenNoExplicitQuantization()
    {
        var resolved = QuantizationKnob.Resolve(null, quantizationSpecified: false, quantInt8AliasSpecified: true, envValue: "0");
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.Int8Block32));
    }

    [Test]
    public void Resolve_EnvFallback_WhenUnspecified()
    {
        var resolved = QuantizationKnob.Resolve(null, quantizationSpecified: false, quantInt8AliasSpecified: null, envValue: "true");
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.Int8Block32));
    }

    [Test]
    public void Resolve_DefaultNone_WhenNoInputs()
    {
        var resolved = QuantizationKnob.Resolve(null, quantizationSpecified: false, quantInt8AliasSpecified: null, envValue: null);
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.None));
    }

    [Test]
    public void Resolve_MissingExplicitValue_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.Resolve(null, quantizationSpecified: true))!;
        Assert.That(ex.Message, Does.Contain("missing value for --quantization"));
        Assert.That(ex.Message, Does.Contain("Expected: none, int8, int4."));
    }

    [Test]
    public void Resolve_ConflictingAliasAndExplicit_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.Resolve("none", quantizationSpecified: true, quantInt8AliasSpecified: true))!;
        Assert.That(ex.Message, Does.Contain("Conflicting quantization options"));
        Assert.That(ex.Message, Does.Contain("--quantization none"));
        Assert.That(ex.Message, Does.Contain("--quant-int8"));
    }

    [Test]
    public void Resolve_MatchingAliasAndExplicit_IsAccepted()
    {
        var resolved = QuantizationKnob.Resolve("int8", quantizationSpecified: true, quantInt8AliasSpecified: true, envValue: "0");
        Assert.That(resolved, Is.EqualTo(SilkWeightQuantization.Int8Block32));
    }

    [Test]
    public void ToCliValue_MapsKnownValues()
    {
        Assert.That(QuantizationKnob.ToCliValue(SilkWeightQuantization.None), Is.EqualTo("none"));
        Assert.That(QuantizationKnob.ToCliValue(SilkWeightQuantization.Int8Block32), Is.EqualTo("int8"));
        Assert.That(QuantizationKnob.ToCliValue(SilkWeightQuantization.Int4Block32), Is.EqualTo("int4"));
        Assert.That(QuantizationKnob.ToCliValue(SilkWeightQuantization.GgufRawQuantized), Is.EqualTo("gguf-raw"));
    }

    [Test]
    public void ValidateRequiresSilk_NonNoneWithoutSilk_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.ValidateRequiresSilk(SilkWeightQuantization.Int8Block32, useSilk: false))!;
        Assert.That(ex.Message, Is.EqualTo("--quantization (non-none) requires --silk."));
    }

    [Test]
    public void ValidateRequiresSilk_NoneWithoutSilk_DoesNotThrow()
    {
        Assert.DoesNotThrow(() => QuantizationKnob.ValidateRequiresSilk(SilkWeightQuantization.None, useSilk: false));
    }

    [Test]
    public void ValidateFineTuningScope_Int4_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.ValidateFineTuningScope(SilkWeightQuantization.Int4Block32, useSilk: true, mode: "ft-lora"))!;
        Assert.That(ex.Message, Does.Contain("supports only 'int8'"));
    }

    [Test]
    public void ValidateFineTuningScope_NonSilkFtLora_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.ValidateFineTuningScope(SilkWeightQuantization.Int8Block32, useSilk: false, mode: "ft-lora"))!;
        Assert.That(ex.Message, Does.Contain("supported only for --silk ft-lora"));
    }

    [Test]
    public void ValidateFineTuningScope_Int8SilkFtLora_DoesNotThrow()
    {
        Assert.DoesNotThrow(() => QuantizationKnob.ValidateFineTuningScope(SilkWeightQuantization.Int8Block32, useSilk: true, mode: "ft-lora"));
    }

    [Test]
    public void ValidateInferenceCpuQuantization_Int4_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            QuantizationKnob.ValidateInferenceCpuQuantization(SilkWeightQuantization.Int4Block32))!;
        Assert.That(ex.Message, Does.Contain("CPU quantization supports only 'int8'"));
    }

    [Test]
    public void ValidateInferenceCpuQuantization_Int8_DoesNotThrow()
    {
        Assert.DoesNotThrow(() => QuantizationKnob.ValidateInferenceCpuQuantization(SilkWeightQuantization.Int8Block32));
    }
}
