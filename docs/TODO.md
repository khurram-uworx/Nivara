# Issue #1865 — NivaraGpt/MicroGpt: bring samples into CPU/Silk parity scope

## GitHub issues log

- [ ] #1865 — bring NivaraGpt and MicroGpt into Silk parity scope (this plan)
- [ ] (add any follow-ups discovered during execution immediately)

## Problem

Issue #1865: `samples/NivaraGpt` and `samples/MicroGpt` are CPU-only (no `--silk` / no Silk runtime path). `docs/SILK-PARITY.md` lists both as "Not supported (by design)" and `docs/SILK-PARITY-EVIDENCE.md` says "no parity test required; keep out of release claims unless product changes". Goal: 100% CPU/Silk parity across samples (no uncovered samples).

## Acceptance (from issue)

- Bring NivaraGpt and MicroGpt into Silk parity scope (implement Silk path + same knobs/validation) OR replace/retire as part of an explicit, approved parity decision (default is parity, no compromise).
- Add support-matrix/contract tests and README/docs updates.
- Update SILK-PARITY inventory accordingly.

## Grounding / constraints (G1)

- Ground with microsoft-learn MCP before implementation where relevant (Silk/OpenCL/Tensor APIs not the main risk here; sample CLI/weight bridge is).
- Use code-memory MCP for symbol navigation.
- Existing Silk GPT reference: `SilkTinyShakespeareSession` / `SilkTinyShakespeareGpuRunner` / `SilkTinyShakespeareTrainer` + `TinyShakespeareConfig` (`src/Nivara.Extensions/Silk/*TinyShakespeare*`). Sample bridge: `BatchedTransformer<T>.ToSilkWeights()/LoadFromSilkWeights()` (`samples/Nivara.Samples/Chat/Transformer/BatchedTransformer.cs`) used by `samples/NivaraChat/Transformer/TransformerMode.cs` (`--tinyshakespeare --silk`).
- Silk runner is F32-only, fixed architecture (LayerNorm + bias, q/k/v/o proj, mlp fc1/fc2 bias, tok_emb + final_norm, weight tying via tok_emb). No quant/flash-decode/LoRA surfaces (intentional).
- NivaraGpt CPU model (`NivaraGptModel<T>`) uses core `TransformerBlock<T>` (RMSNorm/LayerNorm selectable, dropout, optional no-weight-tying) — not directly the same weight layout as BatchedTransformer/Silk runner.
- MicroGpt CPU model is per-position manual (Karpathy-faithful) — not batched block layout.

## Proposed changes

### A. NivaraGpt (`samples/NivaraGpt`)
- Add `--silk` flag (default off = existing CPU path unchanged).
- Add loud arg validation for unknown options / missing values (consistent with sample discipline).
- When `--silk`: run a real Silk path using `SilkTinyShakespeareTrainer` (training) and `SilkTinyShakespeareSession` (generation) with `TinyShakespeareConfig` mapped from CLI config; use `BatchedTransformer<T>` as the CPU-side bridge model for Silk weight export/import (proven bridge). This keeps CPU NivaraGptModel path intact and adds real Silk execution.
- Knob validation (loud): `--silk` is supported; knobs that are CPU-only/unsupported on Silk path are rejected loudly with clear message (e.g. `--norm-type layernorm`? actually Silk runner uses LayerNorm; RMSNorm default in NivaraGpt CPU model differs - be explicit), `--no-weight-tying` unsupported on Silk (Silk runner uses tied tok_emb), `--no-dropout`/`--dropout` ignored? prefer explicit: reject unsupported combos or document N/A; keep behavior clear. (Finalize during implementation based on real runner constraints.)
- Fail loudly when `--silk` requested but OpenCL unavailable (no silent CPU fallback).
- README/help updates.

### B. MicroGpt (`samples/MicroGpt`)
- Add `--silk` flag (default off = existing CPU per-position path unchanged).
- Add loud arg validation.
- When `--silk`: run Silk path via `SilkTinyShakespeareTrainer`/`SilkTinyShakespeareSession` using `BatchedTransformer<T>` bridge with config mapped from CLI args (same names dataset/task). Real Silk execution; CPU path remains faithful Karpathy implementation.
- Reject unsupported Silk combos loudly (`--no-weight-tying` not supported by Silk runner's tied embedding contract; document). Fail loudly when OpenCL unavailable.
- README/help updates.

### C. Docs / inventory / contract tests
- Update `docs/SILK-PARITY.md`: move NivaraGpt/MicroGpt rows from "Not supported (by design)" to "Supported (best-effort / documented limits)" with explicit limits (F32-only Silk runner, tied weights required on Silk path, architecture differences noted, no quant/flash-decode/adapter). Update Known residuals bullet.
- Update `docs/SILK-PARITY-EVIDENCE.md`: replace "no Silk parity claim" with evidence mapping (CLI contract gate + manual/automated smoke note; GPU-gated runtime smoke optional/manual).
- Add CI-safe contract tests in `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` for NivaraGpt/MicroGpt (`--silk` flag/help tokens, loud rejection/no-fallback tokens, README mentions).
- Update sample READMEs.

## Blast radius

- `samples/NivaraGpt/Program.cs`, `samples/NivaraGpt/README.md` (and maybe small helper; no new projects)
- `samples/MicroGpt/Program.cs`, `samples/MicroGpt/README.md`
- `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`
- Possibly `samples/NivaraGpt/NivaraGpt.csproj` / `samples/MicroGpt/MicroGpt.csproj` only if Silk/BatchedTransformer refs needed (prefer minimal; SilkTinyShakespeareSession is in Nivara.Extensions; BatchedTransformer is in Nivara.Samples - may need project ref or avoid by using Silk types directly).
- No src/Nivara or src/Nivara.Extensions runtime behavior changes expected.

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"`
- Docs gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Build affected samples: `dotnet build samples/NivaraGpt/NivaraGpt.csproj -c Release` and `dotnet build samples/MicroGpt/MicroGpt.csproj -c Release`
- Manual smoke (if feasible): `--help` shows `--silk`; `--silk` without OpenCL fails loudly (environment-dependent).

## Planned commits

1. `docs: plan NivaraGpt/MicroGpt Silk parity in TODO.md`
2. `feat: add --silk path to NivaraGpt sample`
3. `feat: add --silk path to MicroGpt sample`
4. `test/docs: add Silk parity contract gates and update inventory`
5. (fixups as needed)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)
