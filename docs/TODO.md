# Plan: #1350 — NivaraInference SmolLM/Qwen fp16 on Silk — decide & document

## Problem

NivaraInference (testbed/"manual car" sample) exposes `--precision fp16` for SmolLM on CPU and
`--silk --precision fp16` globally is rejected for anything outside the BERT-family/Laya set.
SmolLM/Qwen have no fp16 (Half) Silk storage path, and the issue asks whether one should be
added or the rejection confirmed with a clear measured reason.

- Qwen: `--precision fp16` is rejected globally (`Program.cs`) — Half's 5-bit exponent/range is
  insufficient for Qwen2.5-0.5B activations/RoPE/logits; no fp16 parity path exists.
- SmolLM: CPU accepts `--precision fp16` but the doc says Half is unusable for SmolLM
  generation (10-bit mantissa cannot hold accumulating attention geometry across 30 layers;
  logits go NaN, decode collapses to all-pad tokens, 0/32).
- Silk: no `SilkSmolLMGpuRunner`/`SilkQwenGpuRunner` fp16/Half partial exists; `--silk --precision fp16`
  is rejected for smollm/qwen.

NivaraChat (product/native abstraction) resolved the analogous #1267 by dropping precision flags
entirely and running a single native path (BF16 storage / F32 compute). NivaraInference is a
testbed and keeps the knobs, but impossible/unsound choices must fail loudly — no silent
coercion, no invisible fallback.

## Decision (G1 to confirm)

Do **not** implement an fp16 Silk path for SmolLM/Qwen. Confirm and document the rejection with
measured reasons, consistent with #1267's outcome (no fp16 storage path for Llama) but in the
NivaraInference-appropriate form: a guard-pinned, clearly worded rejection rather than a dropped
flag.

Rationale:
- SmolLM Half is numerically unsound for generation (`docs/SMOLLM.md`).
- Qwen Half range/precision is insufficient (`Program.cs` guard, `docs/QWEN.md`).
- Adding Half runners/sessions would create a dead-end/unsafe surface against measured failures.

## Proposed changes

1. **Docs consistency pass** — ensure the rejection reason is consistent and explicit across
   user-facing docs:
   - `docs/SMOLLM.md` — already records the Half unusability; verify wording mentions Silk
     rejection too (currently Silk fp16 rejection is documented in SILK/ACCELERATION, not SMOLLM).
   - `docs/QWEN.md` — already records fp16 rejection; verify Silk-specific mention.
   - `docs/SILK.md` — already states rejection for smollm/qwen (Half range); verify.
   - `docs/ACCELERATION.md` — already states rejection; verify.
   - `samples/NivaraInference/README.md` — line 70 mentions Qwen fp16 rejection; verify
     SmolLM-on-Silk fp16 is mentioned.
2. **Optional (manual-car strictness) — CPU SmolLM fp16 guard.** Currently CPU SmolLM accepts
   `--precision fp16` but produces NaNs. Under the manual-car rule this is a "knocks after you
   drive it" case. Decision needed: add an up-front guard rejecting CPU SmolLM fp16 with the
   measured reason, matching Qwen's global fp16 guard. This is a behavior change touching
   `Program.cs` and `InferenceCliArgumentTests` (accepted case at line 652 and the rejection
   surface). Mark as a distinct commit; escalate to human if scope is broader than desired.
3. **No code for Silk fp16 path** — explicitly no `SilkSmolLMGpuRunner.Fp16.cs` /
   `SilkQwenGpuRunner.Half.cs`, no session Half constructors, no dispatch branches.

## Verification steps

- Build: `dotnet build Nivara.slnx`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"` (ask first)
- Docs snippet gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~EveryGatedBlock_CompilesWithoutErrors"` (ask first)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- DocsCoveragePins review if any doc file count/citation changes.

## Planned commits

1. `docs: plan #1350 in TODO.md`
2. (G1 grounding) — no commit, review only
3. `docs: clarify Silk fp16 rejection reasons for SmolLM/Qwen (#1350)` — doc consistency
4. (optional) `feat(samples): reject CPU SmolLM fp16 up front with measured reason (#1350)`
   — only if human approves the strictness change
5. `docs: remove TODO.md — plan executed`

## GitHub issues log

- #1350 — this issue (decide/document fp16 path for SmolLM/Qwen on Silk)

## Blast radius

- Low for doc-only changes (docs/*.md, samples/NivaraInference/README.md).
- Medium if CPU SmolLM fp16 guard is added: `samples/NivaraInference/Program.cs` rejection
  logic + `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` accepted/reject cases.
- No changes to `src/Nivara.Extensions/Silk/` (intentional: no fp16 path added).

## Notes

- NivaraChat resolution (#1267) dropped precision flags entirely (native-only abstraction).
  NivaraInference keeps knobs; resolution here is explicit rejection, not flag removal.