# Follow-up: NivaraChat knob contract gate/doc sync (#1855 / #1854)

## GitHub issues log

- [ ] #1855 — NivaraChat smollm/qwen flash-decode + precision knobs (implemented in this branch; this follow-up tightens contract/gate)
- [ ] #1854 — cross-sample CPU/Silk knob contract + gate (umbrella; this updates NivaraChat rows/tokens)

## Problem

PR #1969 added `--flash-decode`, `--flash-decode-kv-chunk`, and `--precision` to NivaraChat smollm/qwen, but `docs/SILK-PARITY.md` still marks NivaraChat as N/A for precision/flash-decode, and `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` does not pin the new knobs. This leaves doc/gate drift.

## Grounding (G1)

- Code-memory/source confirmed NivaraChat smollm/qwen now expose/validate the knobs (`samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`).
- Existing gate: `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (`SilkParityDoc_KnobContractSection_CoversRequiredKnobsAndRules`, `NivaraChat_KnobContract_SourceTokensPresent`) asserts SILK-PARITY tokens and NivaraChat source/README tokens.
- `docs/SILK-PARITY.md` knob contract table currently contains stale `NivaraChat: N/A` for precision and flash-decode rows.
- No new BCL/.NET API surface; doc/test-only contract sync.

## Blast radius

- `docs/SILK-PARITY.md` (knob contract rows + residual wording as needed)
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (extend/pin tokens)
- No runtime code changes.

## Proposed changes

1. Update SILK-PARITY knob contract table:
   - precision row: NivaraChat smollm/qwen support `--precision f32|bf16|fp16|native` (default native) with fail-loud canonical validation (same semantics as Inference contract; smollm fp16 rejected CPU generation/Silk, qwen fp16 rejected, qwen bf16 rejected on CPU for chat/plain/tools/worklog/ecommerce-extract). NivaraChat other modes remain N/A.
   - flash-decode row: NivaraChat smollm/qwen Silk only (`--flash-decode on|off`, `--flash-decode-kv-chunk <positive int>`, default off/256); same fail-loud coupling rules. Other NivaraChat modes N/A.
2. Update gate test:
   - Replace blunt `NivaraChat: N/A` expectation with precise assertions (NivaraChat N/A remains for unrelated knobs where true; precision/flash-decode rows now mention NivaraChat smollm/qwen).
   - Extend `NivaraChat_KnobContract_SourceTokensPresent` to assert flash-decode/kv-chunk/precision tokens in SmolLM/Qwen sources and README.
3. Keep residual #1855 mention factual (issue closed by PR) only if needed; avoid churn.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~NivaraChatCliArgumentTests"` (ask-before-tests satisfied by user’s explicit go-ahead)

## Planned commits

1. `docs: plan #1854 NivaraChat knob-contract sync`
2. `docs/tests: sync NivaraChat knob contract gate`
3. `docs: remove TODO.md — plan executed` (after G2)
