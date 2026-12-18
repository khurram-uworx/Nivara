# Plan: #1854 cross-sample CPU/Silk knob contract

## GitHub issues log

- [ ] #1854 — Define cross-sample CPU/Silk knob parity contract (names/defaults/validation) + gate (this plan).

## Problem

Issue #1854 (milestone 1.5.8): cross-sample CPU/Silk knob parity is not tracked as a first-class contract.
- NivaraInference and NivaraFineTuning have canonical `SupportMatrix` + tests (`samples/NivaraInference/SupportMatrix.cs`, `samples/NivaraFineTuning/SupportMatrix.cs`, `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`).
- NivaraChat / NivaraClassifier / NivaraIncident do not have an equivalent cross-sample knob/mode contract.
- `docs/SILK-PARITY.md` inventories modes but does not define a single knob-name/semantics/default/validation parity contract across samples.

Goal (issue): CPU-Silk 100% parity contract — no compromises; drift caught by tests.

## Grounding / evidence (G1 inputs)

- Code-memory MCP (`sql_query`) located: `NivaraInference.SupportMatrix` (`samples/NivaraInference/SupportMatrix.cs`), `NivaraFineTuning.SupportMatrix` (`samples/NivaraFineTuning/SupportMatrix.cs`), `Nivara.Tests.Inference.SilkParityContractGateTests` (`tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`), `NivaraChat.NivaraChatCli` (mode/flag allowlist validator), `NivaraChat.Qwen.QwenMode.ParseArgs/QwenOptions/ResolveQuantization`, `NivaraChat.SmolLM.SmollmMode.ParseArgs/SmollmOptions/ResolveQuantization`, NivaraClassifier `Options.Parse/PrintHelp`, NivaraIncident `Program.cs` raw args + `PrintUsage`.
- Microsoft-learn MCP: not directly applicable (no new .NET Tensor/BFloat16 API usage; this is repo CLI contract/docs/tests). No external API assumptions to ground beyond existing repo patterns.
- Existing pattern to follow: canonical source (`SupportMatrix` / CLI allowlist) + README/help text + CI-safe gate test that fails on drift (`SilkParityContractGateTests`).

## Blast radius

- Docs: `docs/SILK-PARITY.md` (add contract section/matrix). Possible small README/help clarifications: `samples/NivaraChat/README.md`, `samples/NivaraClassifier/README.md`, `samples/NivaraIncident/README.md` (only where needed to match contract wording; keep minimal).
- Tests: `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (extend) or a sibling contract test in same namespace; CI-safe (no GPU/model files).
- Code: no runtime behavior change intended. Possible tiny help-text/validation-message alignment only if required by contract (prefer doc/test alignment over behavior change). If a message change is needed, keep it explicit and covered.
- No public library API changes (`src/Nivara*` untouched). No package/baseline impact.

## Proposed changes

### 1) Add explicit "Sample knob parity contract" to docs/SILK-PARITY.md
Add a section (and matrix) covering at minimum: `--silk`, precision/native, quant/int8, flash-decode, kv-cache, adapter/merge-adapter, and device/threads knobs where applicable.

For each knob define:
- canonical name (+ accepted aliases, if any)
- accepted values
- default
- unsupported-combo behavior (must fail loudly) — name the guard/CLI and the rule
- applicability by sample/mode and device (CPU/Silk) — explicit `N/A (by design)` where not applicable

Planned contract rows (grounded in code):
- `--silk` (bool): enables Silk/OpenCL path. Default off. Applies per sample/mode as documented (Inference/FineTuning/Chat modes where supported; Classifier train/predict/benchmark/onnx-compare? verify; Incident grouped-aggregation only). Unsupported/unknown Silk mode/model must fail loudly (Inference `Unsupported mode for --silk...`, FineTuning `--silk is not supported for mode ...`, NivaraChat per-mode allowlist; Incident fails loudly if no OpenCL). Classifier also has `--auto-silk/--no-auto-silk` (device-selection knob; default auto on, heuristic).
- `--precision` (enum): canonical `f32|bf16|fp16|native`. Inference: canonical per-model/mode/device via `SupportMatrix.ValidatePrecisionSelection` (rejects with explicit message; no silent widen). FineTuning: `f32|bf16|fp16|native` with different semantics (`native/bf16` alias for qwen/smollm ft-* BF16-storage+F32-compute; DistilBERT supports only f32|bf16; fp16 rejected for qwen/smollm; Silk ft-* rejects f32). NivaraChat/Classifier/Incident: N/A (no `--precision` knob) — documented as intentional.
- quant/int8: canonicalize naming/semantics. FineTuning: `--quant-int8` / `--no-quant-int8` (+ env `NIVARA_QUANT_INT8=1|true`), Silk ft-lora only; non-Silk/other modes reject loudly. Chat Qwen/SmolLM: `--quantization none|int8|int4` (default none), requires `--silk` for non-none; invalid value rejected. Inference: env `NIVARA_SILK_INT8_DECODE` / documented decode opt-in (no `--quantization` CLI flag) — document as-is / name canonical env+flag mapping. Classifier/Incident: N/A.
- flash-decode: Inference `--flash-decode on|off` (default off) + `--flash-decode-kv-chunk <positive int>` (default 256) for smollm/qwen Silk decode paths; invalid value/chunk rejected loudly. Others: N/A.
- kv-cache: Inference `--no-kv-cache` (default cache on / flag disables) for qwen/smollm? (confirm). Chat Qwen/SmolLM/TinyShakespeare `--kv-cache` / `--no-kv-cache` (default on). Others: N/A.
- adapter/merge-adapter: Chat Qwen/SmolLM `--adapter <path>` / `--merge-adapter <path>`; merge wins if both set (warning), worklog rejects merge-adapter, qwen ecommerce-extract requires adapter/merge-adapter; with `--silk` merge uses CPU materialization (no runtime adapter buffers on Silk). FineTuning has adapter-related flows but different CLI shape (mode-specific) — document applicability. Inference/Classifier/Incident: N/A.
- device/threads: `--silk` is the device-selection knob where present. Threads/BLAS: Inference has `--threads/--blas-threads` for `--blas` cases? (confirm exact scope); Incident has `--blas --threads N --blas-threads N` (streamix only; `--threads/--blas-threads` without `--blas` rejected loudly). Classifier/Chat: N/A.

(Exact rows finalized during implementation against source/help.)

### 2) Extend contract tests (CI-safe)
Extend `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` with assertions that:
- `docs/SILK-PARITY.md` contains the new "Sample knob parity contract" section and required knob tokens/rows (names, key defaults/validation rules) — keeps doc honest.
- NivaraChat: `NivaraChatCli.Validate` rejects unknown/invalid combos per contract (e.g. `--rebuild`+`--no-cache` rejected, missing `--ollama`/`--embedder` rules, unknown mode/flag) and accepts representative valid cases. Also pin that delegated modes (`--qwen/--smollm/--tinyshakespeare`) delegate arg validation.
- NivaraChat Qwen/SmolLM sub-CLI: `ResolveQuantization`/arg rules reject non-none without `--silk` and invalid values (source-level or direct method tests if accessible; else source-token assertions).
- NivaraClassifier: `--silk/--auto-silk/--no-auto-silk` parsed; help contains canonical knob names/defaults; (if feasible) invalid option fails loudly.
- NivaraIncident: source/help contains `--silk` grouped-agg scope and `--threads/--blas-threads` blas-only rejection tokens; PrintUsage matches contract.

Prefer deterministic source/contract assertions (like existing tests) plus small direct API calls where public/internal-visible; no GPU, no model files, no network.

### 3) Update READMEs/help text to match contract
- `samples/NivaraClassifier/README.md` / help: ensure `--silk` / `--auto-silk` defaults/meaning match contract (minimal edits).
- `samples/NivaraIncident/README.md`: ensure `--silk` scope + blas/threads rules match contract.
- `samples/NivaraChat/README.md`: ensure quant/adapter/merge/kv-cache/silk wording matches contract for qwen/smollm/tinyshakespeare.
- Only touch `NivaraInference/README.md` / `NivaraFineTuning/README.md` if needed for contract consistency (they already have canonical matrices).

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code/doc edits).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (and any new contract test name).
- Docs changed => run Docs namespace: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- If docs counts/citations move, revise `DocsCoveragePins` in same commit.
- Build: `dotnet build Nivara.slnx -c Release` (if code touched).

## Planned commits

1. `docs: plan #1854 cross-sample Silk knob contract in TODO.md`
2. `docs: add cross-sample Silk knob parity contract` (SILK-PARITY.md + minimal README/help alignment)
3. `test: gate cross-sample Silk knob parity contract` (extend SilkParityContractGateTests; adjust DocsCoveragePins only if required)
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## G1 decision/red-flag check

- No new .NET/BCL tensor/numeric API usage. No microsoft-learn API grounding required beyond confirming no external API assumptions (recorded above).
- Potential red flag: "canonical name" for quant differs across samples (`--quant-int8` env+flag in FineTuning, `--quantization none|int8|int4` in Chat, env `NIVARA_SILK_INT8_DECODE` in Inference). Contract must normalize by documenting canonical per-surface name + semantics and explicitly marking divergence/alias rules; do not rename knobs (would be breaking CLI change) unless human confirms. Default plan: document/contract existing names, require loud validation, and record rename/unification as follow-up issue if needed.
- Potential red flag: Inference `--threads/--blas-threads` scope is not fully mapped in this checkout; confirm from source before finalizing matrix.
- Human confirmation needed before implementation begins (G1).
