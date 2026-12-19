# Issue #1859 follow-up — parity ergonomics + evidence capture + surface hardening

## GitHub issues log

- [ ] #1859 — continue on same PR/branch per user request (no new issues; implement suggestions)

## Problem

Follow-up suggestions after PR #1972: (1) "true narrow/quant/native implementation" was only defined-as-N/A; (2) formal device/driver evidence bundle for parity command not captured into manifest/artifact; (3) parity command ergonomics missing (`--num-classes`, `--tolerance`, JSON output for evidence capture).

## Decision (G1)

User asked to implement suggestions on same branch, no backward-compat concern. Practical interpretation:
- **Ergonomics (real):** add `--num-classes` (default 2), `--tolerance` (default 2e-4), `--json` (machine-readable output) to parity command; validate loudly.
- **Surface hardening (real, explicit):** add `--precision` knob to classifier CLI (`f32` only; bf16/fp16/native rejected loudly with clear "F32-only GPU classifier surface" message) and `--quantization` (`none` only; int8/int4 rejected loudly). This makes narrow/quant/native an explicit enforced contract (not silent omission) — consistent with repo knob-contract style. No fake kernels.
- **Narrow weight ingest (real, small):** add `SetWeights`/`SetWeightsCpuLayout` float-span-friendly overloads? Not needed; existing float[] is the contract. Skip fake work.
- **Evidence bundle:** run parity command on this machine, capture device/driver/SDK/commit metadata + JSON output into `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/` and update manifest.

I will NOT invent bf16/fp16 GPU kernels or quantized classifier kernels (no kernel/format exists; would be fake). If user wants actual kernels, that's a separate scoped project.

## Proposed changes

1. `samples/NivaraClassifier/Program.cs` - add `--num-classes`, `--tolerance`, `--json`, `--precision`, `--quantization`; validate (precision=f32 only, quantization=none only); make parity use configured numClasses/tolerance; emit JSON when requested.
2. `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` - pin new knobs/rejection tokens.
3. `samples/NivaraClassifier/README.md` + `docs/SILK-PARITY*.md` + manifest - document knobs and evidence.
4. Capture real evidence bundle files under `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/`.

## Verification
- build, format, targeted contract/docs/gpu tests, run parity command with --json.

## Commits
1. docs: plan #1859 follow-up ergonomics/evidence
2. feat: add classifier parity knobs and JSON evidence output
3. test/docs: pin parity knob contract and capture evidence bundle
4. docs: remove TODO.md — plan executed
