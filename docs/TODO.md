# Plan: #1771 — NivaraChat opt-in Silk quantized decode (Qwen/SmolLM)

Issue: https://github.com/khurram-uworx/Nivara/issues/1771 (OPEN, milestone 1.5.8)
Branch: `iceman/1771`

## Reminder (iterative-work)
As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log below. Don't rely on memory or wait until the end of the plan.

## Problem
Silk Qwen/SmolLM sessions and runners already contain quantization/profiling plumbing (`SilkWeightQuantization` in `SilkQwenSession`/`SilkSmolLMGpuRunner`, decode profiling counters in `SilkQwenGpuRunner`/`SilkQwenSession`). NivaraChat currently opens Silk sessions via the unquantized convenience path (`SilkQwenSession.Open(...)` / `SilkSmolLMSession.Open(...)`), which hardcodes `SilkWeightQuantization.None`. There is no NivaraChat CLI flag to select quantized decode; the only existing knob is the hidden session-level env var `NIVARA_QUANT_INT8` (auto-promotes `None -> Int8Block32` inside session ctors).

Issue asks for: opt-in NivaraChat flag/path for supported Silk quantized mode (start with int8), before/after benchmark + quality/smoke check on representative prompts (including ecommerce-extract PEFT showcase), and documented support/limits/fallback.

## INT4 evaluation (user follow-up)
INT4 plumbing exists end-to-end on the paths NivaraChat uses:
- `SilkWeightQuantization.Int4Block32 = 2` is public/shipped (Experimental).
- Qwen float runner supports INT4 (`int4Weights` + `UploadTInt4`, guard allows it) (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:356-363,2057+`); Qwen BF16/F16 runner partials also recognize INT4.
- SmolLM float runner supports INT4 (`int4Weights` + `UploadTInt4`) (`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs:168-170,1798+`). SmolLM BF16/F16 runner partials handle INT8 only (no int4 branch) — not used by NivaraChat (NivaraChat uses float-tensor session path after BF16->float conversion).
- Probes exercise INT4: `tests/Nivara.GpuProbe/OpenCl/QwenQuantProbe.cs`, `tests/Nivara.GpuProbe/OpenCl/SmolLMQuantProbe.cs`.
- Stale doc: `docs/SILK.md` INT8 section says "INT4 is deferred to a follow-up" — needs reconciliation.

Decision (planned): expose `--quantization <none|int8|int4>` (default `none`). `int8` = supported opt-in target per issue; `int4` = opt-in experimental (explicitly labeled). `q4k` excluded (Qwen GGUF-only constructor/path, different loading model). No new public Silk API required.

## Proposed changes

### 1) NivaraChat SmolLM (`samples/NivaraChat/SmolLM/SmollmMode.cs`)
- Add `Quantization` option to `SmollmOptions` (default `none`).
- Parse `--quantization <value>` (values: `none`, `int8`, `int4`; case-insensitive). Reject unknown values loudly. Reject `--quantization` with value other than `none` when `--silk` is not selected (fail-loudly wrong-knob; quantization applies to Silk session path). Reject missing value.
- Add help text line.
- In `RunSilk`, map option to `SilkWeightQuantization` and construct session via quantization-aware ctor instead of `Open(...)`:
  ```csharp
  var quantization = ParseQuantization(options.Quantization); // maps to SilkWeightQuantization
  var session = new SilkSmolLMSession(ToSilkConfig(config), sessionTensors,
      enableQueueProfiling: false, quantization, SilkFlashDecodeMode.Off, 256);
  ```
  (BF16 tensor dict overload exists; preserves current behavior when `none`.)
- Print selected quantization when not none (small UX aid).

### 2) NivaraChat Qwen (`samples/NivaraChat/Qwen/QwenMode.cs`)
- Add `Quantization` to `QwenOptions` (default `none`).
- Parse `--quantization <value>` with same validation.
- Add help text line.
- In `ExecuteSilk<T>`, replace `SilkQwenSession.Open(silkConfig, sessionTensors)` with quantization-aware ctor:
  ```csharp
  var quantization = ParseQuantization(options.Quantization);
  SilkQwenSession session = new SilkQwenSession(silkConfig, sessionTensors,
      enableQueueProfiling: false, quantization, SilkFlashDecodeMode.Off, 256);
  ```
- Print selected quantization.

### 3) Shared parsing helper (small, local)
- Duplicate tiny parse/map in each mode (keeps modes self-contained, consistent with existing style). Both modes already own their arg parsing.

### 4) CLI tests (`tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs`)
- Add tests: unknown quantization value rejected (`--smollm chat --silk --quantization nope` / `--qwen plain --silk --quantization nope`).
- Add tests: `--quantization` (non-none) without `--silk` rejected (wrong knob).
- Add tests: missing value rejected.
- Add tests: valid `--quantization int8 --silk` / `int4 --silk` passes validation (reaches normal missing-model path like existing tests).
- Keep existing unknown-option tests green.

### 5) Docs
- `samples/NivaraChat/README.md`: document `--quantization` for `--smollm`/`--qwen` Silk paths, supported values (`none`, `int8`, `int4` experimental), default, Silk-only requirement, env-var note (`NIVARA_QUANT_INT8` session-level fallback remains when none), and no-silent-fallback/quality caveat.
- `docs/SILK.md`: reconcile stale "INT4 is deferred to a follow-up" note; add short INT4 status/limits note (experimental, same block-32 format family, supported on float runner paths / probes) without overclaiming.
- `docs/QWEN.md`: mention INT4/quantization flag only minimally if needed; keep consistent with existing INT8 env-var note.

### 6) Evidence / measurement (human-run, not agent-run)
Do NOT run benchmarks in-agent. Provide/record commands for human:
- SmolLM/Qwen before/after (none vs int8, and int4 experimental) on same machine/model/prompt.
- Include ecommerce-extract PEFT showcase (`--qwen ecommerce-extract --silk ...`) as issue requires.
- Capture tok/s, model-ready time, output quality/smoke.
- Record results in PR/issue comment (and/or `release/vCurrent/` artifact note if produced).

## Blast radius
- Code: only `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs` (option parsing + session construction). No changes to `src/Nivara.Extensions/Silk/*` public API or runtime behavior.
- Tests: `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs` (CLI contract tests).
- Docs: `samples/NivaraChat/README.md`, possibly `docs/SILK.md` / `docs/QWEN.md` (small factual updates).
- No storage/kernel/AutoDiff/query/Arrow/IO behavior changes.
- Risk: low-medium (CLI wiring only) but quality/perf claims require real hardware measurement; INT4 is experimental.

## Verification steps
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code changes).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraChatCliArgumentTests"`.
- If `docs/SILK.md` or `docs/QWEN.md` touched: run docs gate `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running) and review DocsCoveragePins if citation/doc counts changed.
- Build sample: `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`.
- Manual smoke commands (human-run, real model files / GPU): 
  - `dotnet run --project samples/NivaraChat -c Release -- --smollm plain --silk --quantization int8 --text "The capital of France is"`
  - `dotnet run --project samples/NivaraChat -c Release -- --qwen plain --silk --quantization int8 --text "The capital of France is"`
  - ecommerce-extract PEFT showcase with `--quantization int8` (before/after) per issue.

## Planned commits (logical units)
1. `docs: plan #1771 NivaraChat Silk quantization flag` (this file)
2. `feat: add opt-in Silk quantization flag to NivaraChat smollm/qwen` (options + parsing + session wiring + help)
3. `test: cover NivaraChat quantization CLI validation` (CLI argument tests)
4. `docs: document NivaraChat Silk quantization support and limits` (README/SILK/QWEN updates)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log
- [ ] (none yet)

## Decisions / red flags to confirm (G1)
- Flag name/shape: `--quantization <none|int8|int4>` (default `none`) — covers int8 (issue) + int4 (experimental, already plumbed). OK?
- Quantization restricted to `--silk` path (fail loudly when `--quantization` is not `none` but `--silk` not selected)? Recommended for wrong-knob consistency.
- Env var `NIVARA_QUANT_INT8` remains session-level fallback when mode is none (existing behavior preserved). Explicit CLI `int8/int4` wins by passing explicit enum.
- Q4K not exposed (GGUF-only Qwen path, different constructor/loading). OK?
- SILK.md INT4 "deferred" note is stale; plan updates it factually.
