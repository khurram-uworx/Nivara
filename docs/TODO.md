# TODO — #1811 Lock Qwen2.5 Q4_K_M artifact, tensor inventory, Ollama baseline

## Problem / goal

Issue #1811 (decision gate for `docs/plan/QWEN-Q4KM.md`): lock the exact Qwen2.5-0.5B-Instruct Q4_K_M GGUF artifact, inventory its tensor types, capture an Ollama baseline on this machine, and confirm/adjust D1-D5 so downstream tasks (#1812-#1818) have a concrete target.

User direction (this session): Ollama is running. Pull the Qwen 2.5 0.5B model in Ollama (Q4_K_M/GGUF variant expected), capture machine/Ollama stats for the baseline, then use the same GGUF file directly from Ollama's storage (no copy). Resolve Ollama GGUF path via `%USERPROFILE%` so code/commands remain universal/consistent.

## Planned changes

1. **Create plan + branch context (this file)**
   - Record execution plan for #1811 on branch `khurram/1811`.

2. **Grounding (G1)**
   - Use code-memory MCP to confirm GGUF loader surfaces (`GgufLoraAdapterIO`, `LlamaLoader`/`LlamaConfig`) and any existing GGUF-model assumptions.
   - Use microsoft-learn MCP only if a .NET/runtime API question arises; this task is artifact/decision-gate oriented.
   - Record blast radius.

3. **Lock artifact (Ollama-sourced)**
   - `ollama pull` the Qwen 2.5 0.5B model (confirm exact tag/name used).
   - Locate the GGUF blob under `%USERPROFILE%\.ollama\models\` (manifest -> blob) without copying.
   - Record artifact identity in `docs/plan/QWEN-Q4KM.md`: model/tag, source, GGUF path formula (`%USERPROFILE%\.ollama\models\...`), filename/blob, SHA256, size.

4. **Tensor-type inventory**
   - Inspect the GGUF with a small disposable/local probe (temp) to list tensor names, shapes, ggml types, and counts by type.
   - Summarize in `docs/plan/QWEN-Q4KM.md`: Q4_K tensors and companion types (Q6_K/F16/F32/Q5_* etc.) that must be supported (confirms D3 scope).

5. **Ollama baseline (human-run spirit, but user requested execution)**
   - Capture environment: CPU/GPU/driver/.NET/Ollama version, model details.
   - Run a small plain-prompt generation via Ollama for the locked model and record observed timings/stats (prefill/decode/total/tok/s/memory as available). Use the QWEN.md plain-prompt protocol shape where practical; note any deviations.
   - Record exact command and output summary in `docs/plan/QWEN-Q4KM.md`.

6. **Confirm D1-D5 / update tracking**
   - Confirm or adjust D1-D5 in `docs/plan/QWEN-Q4KM.md` based on inventory/baseline.
   - Mark Task 1 tracking row status/notes; update Handoff section.

7. **Review, docs pin, PR**
   - Review branch as a whole and against this TODO (G2).
   - Revise DocsCoveragePins only if required (top-level docs count/pins affected).
   - Remove `docs/TODO.md` only after G2 clears.
   - Push branch and create PR (user explicitly requested).
   - Test PR test plan / branch changes and fix issues.
   - Update PR description as dandy; add concluding PR comment with what was tested and how.

## Blast radius

- `docs/plan/QWEN-Q4KM.md` (decision-gate record) — main change.
- `docs/TODO.md` (temporary, removed before PR/push? removed after G2 per skill; but user also asked to push/create PR - follow skill: remove after G2, then push/PR).
- No production code changes expected for Task 1 unless a tiny helper/script is justified; prefer no src changes.
- Possible docs pin impact only if a top-level `docs/*.md` file is added/removed (not expected).

## Verification

- `git diff --stat` / review changes.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs change touches gated areas / pins need confidence (ask before running full/long suites per AGENTS/skill).
- Manual check: `docs/plan/QWEN-Q4KM.md` has artifact identity, inventory, baseline, D1-D5 confirmation, tracking updated.

## Planned commits

1. `docs: plan #1811 Qwen Q4_K_M artifact/baseline lock`
2. `docs: lock Qwen Q4_K_M artifact inventory and Ollama baseline` (or split if needed)
3. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [ ] #1811 — lock target GGUF artifact, tensor inventory, and Ollama baseline (this task)
- [ ] #1812-#1818 — follow-up implementation tasks (already created; not in scope here)
