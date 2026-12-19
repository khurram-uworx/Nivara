# Issue #1861 follow-ups (same PR)

## GitHub issues log

- [ ] (none yet)

## Problem
PR #1974 left follow-up gaps:
- no stable machine-readable token-id signal for all causal-LM generation modes, so CLI smoke parity can only compare SmolLM `generate` token ids;
- INT8 real-checkpoint parity currently asserts exact token equality (may need hardware-calibrated tolerance after real OpenCL capture);
- real OpenCL evidence bundle still not captured (human-run, device required).

## Scope
- Same branch `khurram/1861` / PR #1974.
- Implement feasible follow-ups now; do not fake hardware evidence.

## Planned changes
1. Add stable `TOKEN_IDS:` emission for SmolLM/Qwen generation paths (default/generate/plain/tools/distill/benchmark where tokens are produced) behind an explicit `--emit-token-ids` flag; validate/advertise in mode matrix/CLI validation as needed.
2. Extend `SilkCliParitySmokeTests` to use `--emit-token-ids` for deterministic CPU<->Silk token-id parity on supported synthetic/real-checkpoint cases (where deterministic).
3. Make real-checkpoint INT8 parity tests tolerate evidence-backed divergence by asserting logit/argmax parity per step and reporting token equality (keep strict equality for non-INT8 f32/bf16/native where expected); keep behavior explicit.
4. Update docs/matrix/manifest notes for the new flag and capture workflow; keep status best-effort.

## Verification
- dotnet format whitespace
- targeted tests: InferenceCliArgumentTests, SilkParityContractGateTests, SmolLM/Qwen targeted tests, docs tests
- build Release

## Planned commits
1. docs: plan #1861 follow-ups in TODO.md
2. feat(cli): add --emit-token-ids parity signal
3. test(cli/gpu): extend parity smoke/gates for token-id signal and INT8 tolerance
4. docs: update matrix/docs/manifests for follow-ups
5. remove TODO
