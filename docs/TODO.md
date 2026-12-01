# TODO - #1567 Silk inference API consistency

## Problem

GitHub issue [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) (SILK-PARITY-05, milestone 1.5.5): Silk inference API/ergonomics are inconsistent across touched families, and the parity matrix/docs do not document the chosen story/exceptions.

Observed gaps (current `main` / `khurram/1567` base):

- **TinyShakespeare** (`SilkTinyShakespeareSession` / `SilkTinyShakespeareGpuRunner`): public session owns `SilkRuntime`, has `Open(config,tensors)`, `ForwardPrefill`, `ForwardCached`, `ResetCache`, `CachedLength`, `DeviceName`, `DeviceDescription`. Missing compared to Qwen/SmolLM causal sessions: BF16 tensor ctor/Open, quantization, flash-decode, queue profiling/decode profile APIs, argmax/forward convenience variants, `LoadAdapterBundle`, and disposed guard. Runner is internal, F32-only.
- **Vision** (`SilkMobileNetV2GpuRunner`, `SilkResNet18GpuRunner`): public sealed partial runners take an external `SilkRuntime` (caller-owned), expose `Forward(float[] inputNchw)`, no `Open`, no session wrapper. BF16/FP16/Narrow partials exist. Different ownership/entrypoint story than session-owning families.
- **Docs/matrix**: `docs/SILK-PARITY.md` rows for TinyShakespeare/vision are TBD with #1567 follow-up; `docs/SILK.md` describes runners but does not spell out canonical entrypoint/ownership/intentional exceptions for these surfaces.

## Decisions requiring human confirmation (G1 gate - do not assume)

1. **TinyShakespeare alignment boundary (recommended default):**
   - **Additive alignment:** add `BFloat16` tensor constructor + `Open` overloads that convert BF16 tensors to float (same pattern as Qwen/SmolLM), add `disposed` guard in `Dispose`, and tighten XML docs/SilkRuntime ownership messaging.
   - **Intentional exceptions (document, do not implement):** no quantization (`SilkWeightQuantization`), no flash-decode, no queue/decode profiling APIs, no `LoadAdapterBundle`/LoRA adapter decode, no extra Forward*/Argmax* convenience surface beyond existing `ForwardPrefill`/`ForwardCached` logits. Rationale: TinyShakespeare is a small F32-only demo/training checkpoint format; runner has no quant/flash/LoRA/argmax implementation. Any future feature work should be a separate issue.
   - **Question:** confirm this boundary is acceptable, or name specific APIs to add.

2. **Vision canonical entrypoint (recommended default):**
   - **Add thin session wrappers** `SilkMobileNetV2Session` and `SilkResNet18Session` (public sealed, own `SilkRuntime`, `Open(...)` factory, `DeviceName`/`DeviceDescription`, `Forward(float[] inputNchw)`, `Dispose()`). Keep existing runners public/runtime-injected as lower-level/advanced composition APIs; document ownership difference explicitly.
   - **Alternative:** runner-only canonical entrypoint, no new session types; document as intentional exception. Simpler but less discoverable/consistent.
   - **Question:** confirm session-wrapper approach, or choose runner-only.

## Proposed changes (after G1 cleared)

### A. TinyShakespeare session ergonomics (additive)

- `src/Nivara.Extensions/Silk/SilkTinyShakespeareSession.cs`
  - Add `BFloat16` tensor ctor: `SilkTinyShakespeareSession(TinyShakespeareConfig config, Dictionary<string,(BFloat16[] Data,int[] Shape)> tensors)` converting to float dictionary then delegating to existing runner path (same as Qwen/SmolLM).
  - Add `Open` overload for BFloat16 tensors.
  - Add `disposed` guard; dispose runner/runtime once.
  - Improve XML docs: state runtime ownership ("session owns the SilkRuntime it creates"), clarify F32-only runner / intentional exceptions where appropriate (short summary remarks; detailed exceptions in docs).

### B. Vision session wrappers (if decision 2 = wrappers)

- Add `src/Nivara.Extensions/Silk/SilkMobileNetV2Session.cs` and `src/Nivara.Extensions/Silk/SilkResNet18Session.cs`.
  - Pattern: public sealed `IDisposable`, creates `SilkRuntime`, constructs runner with default/explicit `numClasses` as appropriate; `Open(...)` factory; `DeviceName`, `DeviceDescription`, `Forward(float[] inputNchw)`; disposed guard; XML docs state runtime ownership.
  - Do not hide/remove existing runner APIs; runners remain public for callers managing `SilkRuntime` themselves.
  - Consider whether BF16/FP16/narrow tensor-loading entrypoints should be exposed on session; default to float-path parity first and document narrow/precision support as runner-level capability unless easy additive overload is justified.

### C. Docs / parity matrix

- `docs/SILK-PARITY.md`: update TinyShakespeare and vision inference rows (42-44) with chosen API story, ownership, intentional exceptions, status/evidence notes. Keep status honest (`Supported (best-effort / documented limits)` unless evidence supports stronger claim). Add/refresh #1567 gap/follow-up text.
- `docs/SILK.md`: document TinyShakespeare session contract and intentional exceptions; document vision canonical entrypoint and runtime ownership; ensure `Open`/ctor patterns and ownership messaging are clear for touched types. Follow ADR-005 for any gated C# snippets.
- `docs/VISION.md` and/or sample READMEs only if they claim entrypoint patterns that change; avoid scope creep.

### D. Tests

- Add/extend targeted tests for new public API shapes where feasible (session construction/Dispose guards/ownership behavior) following existing Silk test patterns; avoid requiring GPU in unit tests unless existing category already does. Prefer compile/API-shape tests or existing Gpu-categorized tests as appropriate.
- If no new GPU-dependent behavior is added, avoid adding GPU-only tests.

## Blast radius

- **Code:** `src/Nivara.Extensions/Silk/SilkTinyShakespeareSession.cs` (modified); possibly two new session files under `src/Nivara.Extensions/Silk/`; no expected changes to runner internals/behavior.
- **Public API (additive):** new ctors/Open overloads on `SilkTinyShakespeareSession`; possibly new public `SilkMobileNetV2Session`, `SilkResNet18Session` types. No breaking removals/renames/signature changes planned.
- **Docs:** `docs/SILK-PARITY.md`, `docs/SILK.md`, possibly `docs/VISION.md`/sample README touchups.
- **Tests:** Silk-related tests under `tests/Nivara.Tests/Gpu/` or API tests; docs gates (`Nivara.Tests.Docs` namespace) if docs/snippets change.
- **Downstream callers:** existing callers of current session/runner APIs remain valid. New wrappers are opt-in.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted build: `dotnet build Nivara.slnx -c Release` (or targeted projects if faster; confirm before full build if long).
- Targeted tests for touched areas (ask before running): Silk/TinyShakespeare/vision-related test filters as identified.
- If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running - long-ish but bounded).
- Review `DocsCoveragePins` if doc/reference/citation counts move (required by AGENTS change->test coupling).
- G2: branch review as whole + against this TODO before deleting TODO.

## Planned commits

1. `docs: plan #1567 Silk inference API consistency in TODO.md`
2. `Add TinyShakespeare session BF16 overloads and disposal guard` (if decision 1 confirmed)
3. `Add vision Silk session wrappers for MobileNetV2 and ResNet18` (if decision 2 confirmed)
4. `Document Silk TinyShakespeare/vision API contract and parity exceptions`
5. `test: cover #1567 Silk session API consistency` (if tests added)
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1567 — Silk inference API consistency: TinyShakespeare, vision entrypoints, documented exceptions (this plan)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. Do not rely on memory or wait until plan end.
