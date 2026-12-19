# Issue #1861 — SmolLM/Qwen real-checkpoint CLI mode-gated CPU/Silk parity + release evidence

## GitHub issues log

- [ ] (none yet — add as discovered during execution)

## Problem
SmolLM/Qwen Silk parity has synthetic/component evidence (prefill/cached/BF16, KV-cache identity, tool-loop smoke, INT8/flash-decode behavior gates) but lacks:
- automated real-checkpoint CPU↔Silk parity for all claimed `NivaraInference` modes with an explicit supported/unsupported matrix;
- full flash-decode / INT8 / precision-native contract validation (no silent fallback) and evidence bundles;
- standardized device/driver release-evidence bundles for SmolLM/Qwen rows.

## Scope (confirmed)
- Branch `khurram/1861` off `main`.
- Use code-memory MCP for navigation; use microsoft-learn MCP for grounding.
- Work is isolated from unrelated changes.

## Planned changes
1. **Canonical mode/config matrix for SmolLM/Qwen parity** — add a canonical matrix description/contract test under `samples/NivaraInference` / `tests/Nivara.Tests/Inference` covering claimed modes (SmolLM default/benchmark/generate/profile; Qwen default/tools/benchmark/profile/distill/plain), CPU/Silk support, precision/native rules, INT8/quantization, flash-decode/kv-chunk, KV-cache, and explicit unsupported boundaries (`smollm ab --silk`, fp16 rejection, CPU int4, flash-decode without Silk, kv-chunk misuse).
2. **Real-checkpoint CPU↔Silk parity gates (GPU-gated, checkpoint-gated)** — extend/new fixtures under `tests/Nivara.Tests/SmolLM` and `tests/Nivara.Tests/Qwen` for real-checkpoint CPU-vs-Silk token/logit parity across claimed modes and the flash-decode on/off/kv-chunk, INT8 opt-in, and precision/native matrix. Tests ignore cleanly when OpenCL/checkpoints absent; CI-safe validation remains un-categorized.
3. **Expanded NivaraInference CLI smoke matrix** — extend `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` to paired CPU/Silk mode cases (synthetic + real-checkpoint), knob configs, negative loud-rejection cases; upgrade result metadata JSON schema (commit/branch, OS, .NET SDK/runtime, CPU/GPU/OpenCL driver, checkpoint hashes, per-case flags/parity). Add deterministic parity signal where needed.
4. **Standardized release-evidence capture** — extend/update capture script to emit canonical metadata + checkpoint hashes for SmolLM/Qwen; stage evidence manifests/artifacts under `release/vCurrent/silk-parity-evidences/` following `docs/SILK-PARITY-EVIDENCE.md` canonical template. Release-claim promotion only if complete bundle captured (human-run OpenCL); otherwise keep best-effort status.
5. **Docs** — update `docs/SILK-PARITY.md` (rows 38/39) and `docs/SILK-PARITY-EVIDENCE.md` (rows 119/120, capture instructions/matrix) in the same PR; revise `DocsCoveragePins` only if citation/doc counts change.
6. **PR conclusion** — push/create PR, run PR test plan, fix issues, update PR description (dandy) + concluding comment (tested/how) + unlocked-possibilities comment, review recent PRs (e.g. #1898/#1899) for format.

## Blast radius
- `samples/NivaraInference/SupportMatrix.cs`, `Program.cs`, `Qwen.cs` (matrix/parity signal only if needed), README/docs.
- `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs`, `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`, `InferenceCliArgumentTests.cs`, `tests/Nivara.Tests/SmolLM/*`, `tests/Nivara.Tests/Qwen/*`.
- `release/silk-cli-parity-smoke.cmd` (and/or new causal-LM capture script), `release/vCurrent/silk-parity-evidences/*`.
- `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/SMOLLM.md`, `docs/QWEN.md` (claim/evidence sections), `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` if needed.

## Verification
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted CI-safe tests: `SilkParityContractGateTests`, `InferenceCliArgumentTests`, matrix tests.
- Targeted GPU/checkpoint tests where OpenCL/checkpoints exist (local/human-run; checkpoint absent => clean ignore).
- Docs namespace tests if docs changed (`FullyQualifiedName~Nivara.Tests.Docs`), update pins as required.
- Ask before any full-suite/long-running verification.

## Planned commits
1. `docs: plan SmolLM/Qwen real-checkpoint parity and release evidence in TODO.md`
2. matrix contract + tests
3. real-checkpoint parity gates (flash/INT8/precision)
4. CLI smoke matrix + schema/script
5. evidence manifests + docs/pins
6. G2 review fixes; remove TODO.md
