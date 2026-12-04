# TODO — Issue #1650: NivaraInference compare/compare_diag CLI mode exposure

## Problem

GitHub issue #1650 (`khurram-uworx/Nivara`, milestone 1.5.6): `samples/NivaraInference/README.md` positions comparison as a primary surface, but the CLI rejects `compare` as "Unsupported mode" for models that already dispatch it.

Root cause (confirmed in code):
- `SupportedModes` (`samples/NivaraInference/Program.cs::SupportedModes`, line 68-82) omits `compare` for `minilm`, `distilbert`, `distilbert_sst`, `modernbert`, `laya` (and omits `compare`/`compare_diag` for vision models even though the vision error text advertises them).
- `SilkModes` (`Program.cs::SilkModes`, line 87-98) omits `compare` for the same models.
- Dispatch already handles `compare` for those 5 + vision (CPU F32; Silk F32/BF16/FP16 where implemented) and handles `compare_diag` for `modernbert` and vision (`Program.cs:992-1152`).
- The Silk unsupported-mode message is hardcoded to `(Silk modes: default, benchmark)` (`Program.cs:731`), and the README still says "compare mode is not exposed in the CLI..." (`samples/NivaraInference/README.md:82`).

Related: #1646 / #1648 (precision dispatch/no-silent-widen), #1649 (native narrow benchmark/compare plumbing for minilm/distilbert/distilbert_sst).

## Grounding / evidence (G1)

- Code-memory MCP used to locate symbols: `SupportedModes`, `SilkModes`, `ConsumesNarrow`, `IsSupportedMode`, `ModeList` (all in `samples/NivaraInference/Program.cs`). Dispatch and guards read directly.
- microsoft-learn MCP was not available in this session (Code Mode catalog update removed it); this change is CLI wiring/validation only (no new .NET tensor/BCL API usage), so grounding is based on source + existing tests.
- No new .NET unstable types/APIs introduced.

## Blast radius

- `samples/NivaraInference/Program.cs`
  - `SupportedModes`, `SilkModes` data
  - `ConsumesNarrow` (precision-consumption guard) — affects narrow-precision rejection for minilm/distilbert/distilbert_sst and vision
  - `IsSupportedMode` unchanged
  - `ModeList` unchanged (already derives from `SupportedModes`)
  - unsupported-mode messages (vision message already mentions compare/compare_diag; Silk message becomes dynamic)
  - help text line mentioning compare modes (`:444`)
- `samples/NivaraInference/README.md` — stale "compare mode is not exposed..." note (line ~82)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — mode allow-list / accepted / rejected coverage

No src/Nivara or src/Nivara.Extensions runtime behavior changes. No public library API changes. No docs coverage pins expected to change (no `docs/*.md` file added/removed; README under `samples/` is outside docs coverage pin scan; no new citations).

## Proposed changes

1. **Expose compare/compare_diag in mode tables (minimal, explicit)**
   - `SupportedModes`: add `compare` for `minilm`, `distilbert`, `distilbert_sst`, `modernbert`, `laya`. Add `compare` and `compare_diag` for `mobilenet_v2` and `resnet18` to match existing dispatch/help text (consistency; vision mode already advertises them).
   - `SilkModes`: add `compare` for `minilm`, `distilbert`, `distilbert_sst`, `modernbert`, `laya`, `mobilenet_v2`, `resnet18`. Add `compare_diag` for `modernbert`, `mobilenet_v2`, `resnet18` only where dispatch exists.
   - Do NOT add `compare_diag` for minilm/distilbert/distilbert_sst/laya/smollm/qwen (no implementation; existing tests pin rejection).

2. **Make narrow-precision guard precise (no silent widen/misdispatch)**
   - Current risk: `ConsumesNarrow` returns true for minilm/distilbert/distilbert_sst for all modes, but CPU narrow dispatch only implements `""/benchmark` (compare/similarity/predict fall through to default inference path) — adding compare to SupportedModes would let `--precision bf16 minilm compare` (CPU) pass the guard and silently run default inference.
   - Fix `ConsumesNarrow`:
     - `minilm`/`distilbert`/`distilbert_sst`: `useSilk || mode is "" or mode == "benchmark"` (CPU narrow only supports default/benchmark; Silk narrow supports the model's Silk modes including compare/similarity/predict).
     - `mobilenet_v2`/`resnet18`: `useSilk && mode is not "compare_diag"` (vision narrow compare is supported on Silk via narrow flags; compare_diag routes to F32 diag path and must not silently consume narrow flag).
     - `laya`/`modernbert`: keep existing `mode is not ("compare" or "compare_diag")` (F32-only compare/diag).
   - This preserves loud rejection with model/mode/device/precision named by the existing guard.

3. **Help / messages**
   - Make Silk unsupported-mode message dynamic: show the model's actual Silk modes instead of hardcoded `(Silk modes: default, benchmark)`.
   - Update GPU help line (`:444`) to not overclaim; keep it accurate/simple.
   - Update `samples/NivaraInference/README.md:82` stale note to reflect that compare is exposed where implemented and narrow compare/diag combos reject loudly where unsupported.

4. **Tests (`InferenceCliArgumentTests.cs`)**
   - Add accepted compare cases that reach model-file lookup (no checkpoint): CPU F32 compare for minilm/distilbert/distilbert_sst/modernbert/laya; Silk compare for minilm/distilbert/distilbert_sst/modernbert/laya; vision compare/compare_diag accepted (CPU and Silk) as appropriate.
   - Add rejected unsupported-combo cases naming the guard: CPU narrow + compare for minilm/distilbert/distilbert_sst (bf16/fp16) => narrow-precision guard message; vision narrow + compare_diag on Silk => narrow-precision guard message; keep existing compare_diag rejects for distilbert/distilbert_sst/laya.
   - Add Silk compare accepted/rejected cases consistent with Silk mode lists.

## Decisions / red flags

- Vision compare/compare_diag: dispatch exists and help already advertised them, but they were not in SupportedModes/SilkModes so CLI rejected them. Plan makes them explicit/consistent (least surprise). If maintainers want vision excluded, narrow to the 5 named models.
- CPU narrow + similarity/predict for minilm/distilbert_sst is also currently silently misdispatched by the same ConsumesNarrow shape; the ConsumesNarrow tightening fixes this class. I will include tests/coverage only for the compare cases required by #1650 plus any directly necessary rejects; avoid broadening scope beyond the issue except for the correctness of the guard.
- No microsoft-learn MCP available this session; no new .NET API usage.

## Verification

- Ask before running tests (skill/AGENTS). When confirmed:
  - `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
  - If needed, wider Inference tests: `--filter "FullyQualifiedName~Inference"`
- Manual CLI smoke (no checkpoint required): rejected modes/combos should exit 1 with guard message before model-file lookup where applicable.

## Planned commits

1. `docs: plan compare/compare_diag CLI exposure in TODO.md` (this file)
2. `Expose compare/compare_diag modes and tighten narrow guards` (Program.cs + README.md)
3. `Test compare mode allow-list and narrow guard rejections` (InferenceCliArgumentTests.cs)
4. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] #1650 — NivaraInference: expose compare/compare_diag in CLI modes consistently (this work)
- [ ] (none new discovered yet; create immediately if found during execution)
