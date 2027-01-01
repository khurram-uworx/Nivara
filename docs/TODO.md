# Plan: #2147 follow-ups (witness harness + F16/Q4_0 fused decode)

## GitHub issues log

- [ ] #2147 — Fused Silk decode kernels for native F16 and Q4_0 GGUF weights (open follow-up scope: harness + kernels)

## Problem

PR #2156 wired BF16 GGUF raw Qwen decode to existing fused BF16 kernels and recorded a real Silk witness (Qwen2.5-0.5B GGUF, Intel Iris Xe, FlashDecode Off):
- Q8_0 fused: 5.34 tok/s (7 tok)
- Q4_0 unfused: 6.76 tok/s (101 tok)
- F16 unfused: 3.75 tok/s (7 tok)
Witness does not show unfused dispatch is the limiter for F16/Q4_0 (Q4_0 faster than fused Q8_0; F16 bandwidth-bound).

Remaining follow-ups requested on branch/PR:
- (2) Reproducible dispatch witness harness/command.
- (3) F16/Q4_0 fused decode kernels.

## Grounding / evidence

- Existing harness already used: `dotnet run -c Release --project samples/NivaraInference -- qwen benchmark --silk --gguf <path>` (`Qwen.RunBenchmarkSilkFromGguf` / `RunPlainBenchmarkSilkFromGguf`, profile mode exists). No new probe/harness project needed.
- Dispatch points (GGUF raw, `SilkQwenGpuRunner.cs`): `RmsNormGemvQuant`, `GemmGemvAddQuant`, `RmsNormGemvSwiGluQuant`, `RmsNormLmHeadQuant`, `TryRmsNormGemvQkvRope`.
- F16 exists: `GemmF16`, `RmsNormLmHeadF16` only. No fused gemv/add/swiglu/rope.
- Q4_0 exists: `GemmQ4_0` only.
- BF16 fused family exists and now wired.
- Constraints (AGENTS/#2147): Silk-only; no silent fallback / no F32 widening; F16 kernels driver-sensitive, prefer scalar half loads; no vload4 over ushort* in F16 macro path; Q4_0 keep scalar byte load; bit-exact or stated tolerance vs current unfused decode on fixed prompt; unsupported types still throw.

## Decision / red flag (G1)

(3) conflicts with the measured witness and #2147 gate. Implementing F16/Q4_0 fused kernels now is an explicit override of "only if measurement says unfused path is the limiter".

**Human decision needed:**
- 3A) Implement F16+Q4_0 fused kernels anyway (override witness) — accept driver-sensitive F16 risk and no proven perf win.
- 3B) Implement Q4_0 only (lower driver risk than F16; still no witness).
- 3C) Do not implement new kernels; limit (3) to recording the witness/commands and keep unfused (recommended by evidence).

(2) is safe and can proceed regardless.

## Proposed changes

### (2) Reproducible witness harness (safe)
- Add a short doc/recipe in `docs/SILK.md` (or nearest existing Silk doc) with the exact human-run commands/models used for the GGUF raw fused-vs-unfused witness.
- No new harness code unless an existing mode is missing; `NivaraInference` benchmark/profile already covers it.

### (3) Only if explicitly approved (3A/3B)
- Add Silk kernels + launcher + runtime registration + Qwen GGUF raw dispatch for selected types.
- F16: scalar half loads only; follow existing gemv family shape; add rope/swiglu/gemv-add/lmhead? (`RmsNormLmHeadF16` exists).
- Q4_0: scalar byte loads; follow read_q4_0 path; add lmhead if needed.
- Add GPU-gated fixed-prompt parity tests comparing fused path to current unfused decode sequence (golden captured before wiring) / deterministic sequence.

## Blast radius

- (2): docs only.
- (3): `SilkKernels.cs`, `SilkLauncher.cs`, `SilkRuntime.cs` (registration), `SilkQwenGpuRunner.cs`, GPU tests. No public API.

## Verification

- format verify
- build Release
- targeted GPU tests (ask before running): `GgufRawNativeExecutionTests`, relevant Silk kernel parity tests.

## Planned commits

1. docs: plan #2147 follow-ups in TODO.md
2. docs: record GGUF raw witness harness commands
3. (if approved) F16/Q4_0 fused kernels + dispatch + tests
4. docs: remove TODO.md — plan executed
