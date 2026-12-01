# TODO: #1548 — Silk GemmBiasRope F16/act variants and LoRA-composed follow-up

## Status

- [x] Branch `khurram/1548` created
- [x] G1 cleared (B2 F16 + runner wiring; Bf16Act act-epilogue; LoRA-composed RoPE)
- [x] F16 GemmBiasRope kernel + launcher + parity tests + runner prefill dispatch
- [x] Bf16Act GemmBiasRope kernel + launcher + parity test (no activation-level BF16 Q/K prefill runner path exists; runner wiring N/A for now)
- [x] LoRA-composed Q/K prefill path (RoPE linearity: RoPE(base+bias)+RoPE(delta))
- [x] Build passes; format whitespace passes
- [ ] Targeted GPU tests (require GPU; run in PR test plan)
- [ ] G2 review, TODO removal, push/PR

## G1 decisions (cleared)

1. F16 scope B2 (full AC incl runner wiring) — confirmed.
2. Act-epilogue: Bf16Act (activation-level BF16 storage) — confirmed.
3. LoRA-composed RoPE — confirmed despite missing profiling evidence.

## Deviations / notes

- F16 runner wiring is hybrid: F16 constructor loads F32 base weights for full kernel coverage, plus F16 Q/K/V/O/gate/up/down copies in `LayerWeights` for F16 GemmBiasRope dispatch. `WqPrefill` returns F32 for non-F16-kernel ops.
- Bf16Act GemmBiasRope has no runner prefill consumer today (no activation-level BF16 Q/K prefill path); kernel+launcher+parity test added.
- LoRA-composed path is correct by RoPE linearity but not a single-kernel fusion; profiling gate from issue still applies to further optimization.
- No docs/citations changed; DocsCoveragePins not expected to change.

## GitHub issues log

- [ ] #1548 — Silk: GemmBiasRope F16/act variants and LoRA-composed follow-up (this plan)
