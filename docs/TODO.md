# Cover SilkRuntime DownloadSByte/DownloadByte helper contract (#2050)

Branch: `khurram/2050`. Fixes #2050. No product behavior change. Helpers stay internal.

## GitHub issues log

- [ ] #2050 — dedicated contract coverage for `SilkRuntime.DownloadSByte` / `DownloadByte` (this plan).
- No other issue yet. Create one at discovery time if execution surfaces deferred work outside this plan, and record it here.

## Problem

PR #2049 added internal `SilkRuntime.DownloadSByte` and `SilkRuntime.DownloadByte` so INT8/INT4 quantizer parity tests can read packed weights back. Code-memory shows exactly two callers, both `[Category("Gpu")]` in `SilkQuantizerHelperParityTests`:

- `DownloadSByte` ← `Int8_Upload_And_UploadWidened_MatchCpuDequantized`
- `DownloadByte` ← `Int4_Upload_And_UploadWidened_MatchCpuDequantized`

Those tests prove quantizer upload parity, not the helper contract. They download whatever the quantizer emitted. They do not pin that the same device bits come back signed from `DownloadSByte` and unsigned from `DownloadByte`.

There is no non-GPU seam. `SilkRuntime` selects an OpenCL GPU and has no CPU fallback. Both helpers are blocking `clEnqueueReadBuffer` wrappers. A host-only test would have to fake OpenCL. Issue #2050 accepts a GPU-skipped test when no non-GPU seam exists.

## Proposed changes

Keep both helpers `internal`. Do not add a public `Upload(ReadOnlySpan<byte>)`. INT4 already uploads packed bytes through the public `Upload(ReadOnlySpan<sbyte>)` plus `MemoryMarshal.Cast<byte, sbyte>`.

Add one test to the existing runtime fixture `tests/Nivara.Tests/Gpu/SilkRuntimeTests.cs` (already `[Category("Gpu")]`):

```csharp
[Test]
public void DownloadSByte_And_DownloadByte_RoundTripSignBoundary()
{
    SilkRuntime runtime;
    try { runtime = new SilkRuntime(); }
    catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }

    using (runtime)
    {
        sbyte[] signed = [-128, -1, 0, 1, 127];
        nint buffer = runtime.AllocateBytes((ulong)signed.Length);
        try
        {
            runtime.Upload(buffer, signed);
            Assert.That(runtime.DownloadSByte(buffer, signed.Length), Is.EqualTo(signed));
            Assert.That(runtime.DownloadByte(buffer, signed.Length), Is.EqualTo(new byte[] { 128, 255, 0, 1, 127 }));
        }
        finally
        {
            runtime.Release(buffer);
        }
    }
}
```

Exact equality, not a tolerance. Skip only through `SilkTestGuards.IgnoreIfNoGpu`.

Out of scope:

- Zero-count read. `fixed` on an empty array yields a null pointer, and a zero-size `clEnqueueReadBuffer` is driver-sensitive.
- Forced OpenCL error path. Provoking a bad handle depends on the driver error code.
- Promoting the helpers, docs, or public API.

## Blast radius

- New test method only, in `tests/Nivara.Tests/Gpu/SilkRuntimeTests.cs`.
- Symbols touched at runtime (read-only): `SilkRuntime.AllocateBytes`, `Upload(nint, ReadOnlySpan<sbyte>)`, `DownloadSByte`, `DownloadByte`, `Release`. No signature change.
- Downstream callers of the helpers remain the two quantizer parity tests. This test does not change them.
- `docs/TODO.md` is excluded from the doc scan (`DocSnippetExtractor.ScanExcludedDocuments`). No `DocsCoveragePins` move for the plan file. No `docs/*.md` reader-facing change, so pins stay put unless a later review finds otherwise.
- No `PublicAPI` change. Helpers stay internal. No package-validation impact.

## Verification

- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkRuntimeTests"`
- The human authorized testing the branch / PR test plan after the PR exists. Do not start the full suite.

## Planned commits

1. `docs: plan DownloadSByte/DownloadByte contract coverage in TODO.md`
2. `Cover SilkRuntime byte download helpers across the sign boundary`
3. `docs: remove TODO.md — plan executed` after G2.

## Reminder

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.
