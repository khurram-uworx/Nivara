# Streaming Phase 2 — What's Left

Phase 1 (in-memory budget gate, #325) is shipped: `BudgetEnforcement` (`Advisory` default /
`Enforced`), internal `MemoryBudget` (byte-aware acquire/release), and `NivaraExecutionContext`
configuration (`BudgetEnforcement`, `WithBudgetEnforcement`) are in place. Async streaming paths
gate chunks when enforced (`StreamingExecutionStrategy.executeCoreInternalAsync` and
`StreamChunksAsync` pure-streamable yield path), while `StreamingBudgetTracker` remains the
advisory diagnostic.

This file tracks only the remaining work.

## Remaining

### 1. Spill / external memory for boundary operators (#743)

- Add spill-to-disk / external-memory handling for operators that materialize accumulated data
  (Sort, GroupBy, Join, Distinct, partitioned-window drain, and similar boundary paths).
- The enforced gate limits in-flight chunk bytes during production; it does **not** make
  boundary materialization constant-memory. Phase 2 should define the operator-level spill
  contract (temp directory/lifecycle, format, merge/reconstruct) and the memory bound it
  actually guarantees.
- Scope candidates from the original #325 design discussion: external sort / hash-join style
  spill, bounded temp storage, cleanup on success/failure/cancel.

### 2. Enforced-gate coverage gaps

- **Sync streaming path:** `StreamingExecutionStrategy.ExecuteCore` uses `StreamingBudgetTracker`
  only; it does not apply `BudgetEnforcement`/`MemoryBudget`. Decide whether enforced mode must
  gate this path too, then implement or document the intentional limitation.
- **`StreamChunksAsync` non-pure-streamable branches:** the pure-streamable per-chunk yield path
  acquires/releases `MemoryBudget`. Review the window-flush / partitioned-window / boundary
  accumulation branches and apply consistent enforced gating where frames are produced, buffered,
  or yielded.

### 3. Verification gaps

- Add/confirm enforced-mode integration coverage for `AsStream`/`StreamChunksAsync` boundary and
  window paths, and for the sync streaming path decision above.
- Capture benchmark/evidence for enforced-mode memory behavior (peak in-flight bytes / RSS as
  appropriate) before claiming a hard memory bound.

## Not in scope

- `AsStream(enforced:)` shorthand (context route via `AsStream(NivaraExecutionContext)` exists).
- Hard process-level memory limits (GC/runtime/native allocations are outside Nivara's control).
- Budget-adaptive runtime chunk resizing (chunk size is derived/selected up front).
