using Microsoft.Extensions.AI;
using Nivara.Samples.Chat.Qwen;
using NUnit.Framework;
using System.Security.Cryptography;

namespace Nivara.Tests.NivaraChat;

/// <summary>
/// Fast, model-free tests for the <c>--qwen worklog</c> showcase (issue #1764): the Hermes
/// <c>LogTime</c> parser/matcher that mirrors the run-of-record evaluator, the <c>LogTime</c>
/// <see cref="AIFunction"/> the MEAI loop invokes, and the committed adapter's identity.
/// </summary>
public class WorklogShowcaseTests
{
    const string SingleCall =
        "<tool_call>\n<function>LogTime</function>\n" +
        "<parameter=ticket>UI-77</parameter>\n" +
        "<parameter=hours>4</parameter>\n" +
        "<parameter=date>2026-07-11</parameter>\n" +
        "</tool_call>";

    const string SecondCall =
        "<tool_call>\n<function>LogTime</function>\n" +
        "<parameter=ticket>PAY-12</parameter>\n" +
        "<parameter=hours>2.5</parameter>\n" +
        "<parameter=date>2026-07-12</parameter>\n" +
        "</tool_call>";

    [Test]
    public void Parse_SingleCall_ReturnsTicketHoursDate()
    {
        var calls = WorklogToolCalls.Parse(SingleCall);

        Assert.That(calls, Has.Count.EqualTo(1));
        Assert.Multiple(() =>
        {
            Assert.That(calls[0].Ticket, Is.EqualTo("UI-77"));
            Assert.That(calls[0].Hours, Is.EqualTo(4m));
            Assert.That(calls[0].Date, Is.EqualTo("2026-07-11"));
        });
    }

    [Test]
    public void Parse_MultipleCalls_ReturnsAllInOrder()
    {
        var calls = WorklogToolCalls.Parse(SingleCall + "\n" + SecondCall);

        Assert.That(calls.Select(c => c.Ticket), Is.EqualTo(new[] { "UI-77", "PAY-12" }));
        Assert.That(calls[1].Hours, Is.EqualTo(2.5m));
    }

    [Test]
    public void Parse_PlainText_ReturnsEmpty()
    {
        Assert.That(WorklogToolCalls.Parse("I logged 4 hours on UI-77 yesterday."), Is.Empty);
    }

    [Test]
    public void Parse_EmptyOrWhitespace_ReturnsEmpty()
    {
        Assert.Multiple(() =>
        {
            Assert.That(WorklogToolCalls.Parse(""), Is.Empty);
            Assert.That(WorklogToolCalls.Parse("   \n\t "), Is.Empty);
        });
    }

    [Test]
    public void Parse_MissingParameter_SkipsCall()
    {
        const string missingDate =
            "<tool_call><function>LogTime</function>" +
            "<parameter=ticket>UI-77</parameter><parameter=hours>4</parameter>" +
            "</tool_call>";

        Assert.That(WorklogToolCalls.Parse(missingDate), Is.Empty);
    }

    [Test]
    public void Parse_NonNumericHours_SkipsCall()
    {
        const string badHours =
            "<tool_call><function>LogTime</function>" +
            "<parameter=ticket>UI-77</parameter><parameter=hours>four</parameter>" +
            "<parameter=date>2026-07-11</parameter></tool_call>";

        Assert.That(WorklogToolCalls.Parse(badHours), Is.Empty);
    }

    [Test]
    public void Parse_NonLogTimeFunction_SkipsCall()
    {
        const string wrongTool =
            "<tool_call><function>GetWeather</function>" +
            "<parameter=ticket>UI-77</parameter><parameter=hours>4</parameter>" +
            "<parameter=date>2026-07-11</parameter></tool_call>";

        Assert.That(WorklogToolCalls.Parse(wrongTool), Is.Empty);
    }

    [Test]
    public void IsClarification_QuestionWithoutCall_True()
    {
        Assert.Multiple(() =>
        {
            Assert.That(WorklogToolCalls.IsClarification("Which ticket should I log this against?"), Is.True);
            Assert.That(WorklogToolCalls.IsClarification("Could you specify how many hours?"), Is.True);
        });
    }

    [Test]
    public void IsClarification_CallPresent_False()
    {
        Assert.That(WorklogToolCalls.IsClarification(SingleCall), Is.False);
    }

    [Test]
    public void Matches_OrderInsensitive()
    {
        var expected = WorklogToolCalls.Parse(SingleCall + "\n" + SecondCall);
        var predicted = WorklogToolCalls.Parse(SecondCall + "\n" + SingleCall);

        Assert.That(WorklogToolCalls.Matches(expected, predicted), Is.True);
    }

    [Test]
    public void Matches_TicketOrdinalIgnoreCase()
    {
        var expected = WorklogToolCalls.Parse(SingleCall);
        var predicted = WorklogToolCalls.Parse(SingleCall.Replace("UI-77", "ui-77"));

        Assert.That(WorklogToolCalls.Matches(expected, predicted), Is.True);
    }

    [Test]
    public void Matches_DifferentDate_False()
    {
        var expected = WorklogToolCalls.Parse(SingleCall);
        var predicted = WorklogToolCalls.Parse(SingleCall.Replace("<parameter=date>2026-07-11<", "<parameter=date>2026-07-12<"));

        Assert.That(WorklogToolCalls.Matches(expected, predicted), Is.False);
    }

    [Test]
    public void Matches_WrongHours_False()
    {
        var expected = WorklogToolCalls.Parse(SingleCall);
        var predicted = WorklogToolCalls.Parse(SingleCall.Replace("<parameter=hours>4<", "<parameter=hours>3.5<"));

        Assert.That(WorklogToolCalls.Matches(expected, predicted), Is.False);
    }

    [Test]
    public void Matches_DifferentCallCount_False()
    {
        var expected = WorklogToolCalls.Parse(SingleCall + "\n" + SecondCall);

        Assert.That(WorklogToolCalls.Matches(expected, WorklogToolCalls.Parse(SingleCall)), Is.False);
    }

    [Test]
    public async Task LogTimeFunction_Invoke_WritesEntryAndReturnsIt()
    {
        var written = new List<string>();
        var tool = WorklogToolCalls.CreateLogTimeFunction("Test", written.Add);

        var result = await tool.InvokeAsync(new AIFunctionArguments
        {
            ["ticket"] = "UI-77",
            ["hours"] = 4d,
            ["date"] = "2026-07-11",
        });

        Assert.Multiple(() =>
        {
            Assert.That(tool.Name, Is.EqualTo(WorklogToolCalls.LogTimeName));
            Assert.That(written, Has.Count.EqualTo(1));
            Assert.That(written[0], Does.Contain("UI-77"));
            Assert.That(written[0], Does.Contain("4h"));
            Assert.That(written[0], Does.Contain("2026-07-11"));
            Assert.That(result?.ToString(), Is.EqualTo(written[0]));
        });
    }

    [Test]
    public void CommittedAdapter_HasRunOfRecordSha256()
    {
        var path = Path.Combine(FindRepoRoot(), "samples", "data", "worklog", "lora-adapter.nva");
        Assert.That(File.Exists(path), Is.True, $"Committed adapter not found at '{path}'.");

        var sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

        Assert.Multiple(() =>
        {
            Assert.That(new FileInfo(path).Length, Is.EqualTo(2_180_244));
            Assert.That(sha, Is.EqualTo("7522dff145b59f7dbb0c8822c3ff457e69e4bcdba9c0d02fd9f2fbc315a9e2d6"));
        });
    }

    static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Could not locate repo root (Nivara.slnx).");
    }
}
