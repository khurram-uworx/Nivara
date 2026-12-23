# Issue 2026: SilkRuntime.Dispose drain workaround on modern Arc 140T drivers

## GitHub issues log

- [ ] #2026 — SilkRuntime.Dispose: verify Arc 140T drain workaround on modern drivers (this plan)

## Problem

Issue #1150 (Intel Arc 140T, closed): `SilkRuntime.Dispose()` native-AV'd in `clReleaseCommandQueue` when the queue was never flushed (construct+dispose path, no kernel compiled). Fix `21b90aec` added `cl.Finish(queue)` before `ReleaseCommandQueue`.

Issue #2024 (Intel Iris Xe 31.0.101.5333, closed / PR #2027, commit `411910ad`): on that driver `clFinish` AVs natively, `clFlush` AVs natively, and `clReleaseCommandQueue` without an explicit drain also AVs natively. Native AVs are not catchable by managed try/catch, so no drain choice is safe there (driver limitation). Fix kept `clFinish` as the default best-effort drain (preserves #1150) wrapped in try/catch (helps only managed exceptions) and documented the limitation.

Issue #2026 (open, bug, milestone 1.5.9): re-test the #1150 repro on current Intel Arc 140T drivers (this machine is Arc 140). If modern Arc no longer needs explicit drain, consider removing the drain call. If Arc still needs it, consider an opt-in/env-gated drain mode or a driver-sniffing guard with a safe default for working drivers. Constraints: do not regress #1150 on affected Arc; do not reintroduce #2024 native AV on Iris Xe 31.0.101.5333.

## Grounding / evidence (G1)

- Code-memory symbol navigation (`sql_query` on `SymbolRecord`/`RelationshipRecord`, `get_edit_context`/`impact_analysis`/`find_related_code`):
  - `Nivara.Silk.SilkRuntime` (sealed, public, `IDisposable`) — `src/Nivara.Extensions/Silk/SilkRuntime.cs:30-844`.
  - `Dispose()` — `src/Nivara.Extensions/Silk/SilkRuntime.cs:723-768` (current drain: raw `cl.Finish(queue)` in try/catch, then `cl.ReleaseCommandQueue`, then release context).
  - `Finish()` checked wrapper — `src/Nivara.Extensions/Silk/SilkRuntime.cs:630-635` (throws on non-zero status); `Dispose()` intentionally uses raw `cl.Finish` instead.
- Named repro: `Nivara.Tests.Gpu.SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized` (`tests/Nivara.Tests/Gpu/SilkDistilBertTrainerTests.cs:325-344`, `[Category("Gpu")]`) — construct+dispose `SilkRuntime`/trainer path, never calls Forward/Backward (the exact #1150 never-flushed-queue shape).
- History: `21b90aec` (#1150) added Finish-before-release; `411910ad` (#2024/#2027) wrapped in try/catch and documented Iris Xe native-AV limitation.
- OpenCL grounding (microsoft-learn / official semantics): `clFinish` blocks until previously queued commands complete; `clReleaseCommandQueue` decrements refcount and releases when zero — spec allows release after use, but driver bugs exist (the observed #1150/#2024 behavior). No managed workaround can catch a native AV; only avoidance/guarding can.
- This machine: Intel Arc 140 (user-confirmed). Empirical check required before choosing the fix.

## Blast radius

- Code: `src/Nivara.Extensions/Silk/SilkRuntime.cs` (`Dispose()` only; possibly a small private helper / env-var gate). No public API/shape change.
- Callers: every `SilkRuntime` owner disposes it (runners, trainers, tests, samples) — behavior change is only in disposal drain policy. Normal used-queue disposal is unaffected by draining (Finish on a drained queue is a no-op per #1150 note / OpenCL semantics); risk is driver-specific AV on drain or on no-drain.
- Tests: GPU tests under `tests/Nivara.Tests/Gpu/` that construct/dispose `SilkRuntime` (including the named repro). No CPU/unit test asserts drain behavior.
- Docs: `docs/SILK.md` may mention disposal behavior? (confirm; update only if it states the old guarantee). DocsCoveragePins unaffected unless a gated csharp block / citation count changes.

## Proposed changes (conditional on Arc 140 repro result)

1. **Empirical repro on this Arc 140 (G1 evidence / decision input):**
   - Run the named repro test on this device: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized"`.
   - Also run a minimal construct+dispose-only probe (no trainer, no kernel compile) to isolate the #1150 shape, because the named test constructs a trainer (which may compile/build). Record device/driver reported by `SilkRuntime`.
   - If the current code (Finish drain) passes on Arc 140: drain is still safe/needed-on-this-class default; keep it. If it crashes/AVs: escalate.

2. **Fix (planned, pending repro confirmation):** add a driver-sniffing / opt-in guard so the known-bad Iris Xe 31.0.101.5333 path avoids the native-AV drain, while Arc/working drivers keep the explicit drain (preserving #1150). Preferred shape:
   - Default: keep `clFinish` drain (preserves #1150 on Arc/working drivers) — same as today.
   - Skip drain when device/driver is the known-bad combination reported by #2024 (Intel Iris Xe + driver `31.0.101.5333`) OR when an explicit opt-out env var is set (e.g. `NIVARA_SILK_DISPOSE_DRAIN=none|finish|flush`, default `finish` / auto). The env var gives an escape hatch without code changes for unreported drivers.
   - Keep the try/catch around Finish (harmless, catches managed failures).
   - Do NOT use Flush as default (Flush also AVs on Iris Xe per #2024). Do NOT remove drain by default (would regress #1150).
   - Document the decision and the env var in the Dispose comment; mention in SILK docs only if there is an existing disposal note.

3. **Verification:**
   - Named repro test passes on this Arc 140 (`dotnet test -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized"`).
   - Construct+dispose probe passes on this Arc 140.
   - `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
   - Targeted Silk GPU tests pass on Arc 140 (as feasible).
   - Build Release.

4. **G2 review:** review branch as a whole + against this plan; revise DocsCoveragePins only if required (not expected). Then `git rm docs/TODO.md`.

## Planned commits

1. `docs: plan #2026 SilkRuntime dispose drain in TODO.md`
2. `fix(silk): guard SilkRuntime dispose drain for known-bad drivers` (code + comment + any small helper; only after repro confirms Arc 140 still needs drain)
3. `docs: remove TODO.md — plan executed` (after G2 clears)

## Verification checklist

- [ ] Named #1150 repro passes on Arc 140 (Release).
- [ ] Minimal construct+dispose probe passes on Arc 140.
- [ ] `dotnet build Nivara.slnx -c Release` clean for touched projects.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` clean.
- [ ] Targeted Silk GPU tests pass on Arc 140 (as feasible).
- [ ] DocsCoveragePins revised only if required (expected no).
- [ ] G2 review (branch-as-a-whole + against plan) clear before deleting TODO.
