# PR #2029 follow-up — close review gaps

## GitHub issues log

- (none)

> Reminder: if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.

## Problem

Two small gaps after #1952 fix:
- No direct GGUF import regression proving a GGUF whose tensors appear in non-canonical target order loads with canonical manifest targets/slot order.
- No changelog note for the intentional public behavior change to `LoraAdapterIO.NormalizeTargets`/`ParseTargets` (reject duplicates/out-of-canonical-order).

## Proposed changes

1. Add GGUF import regression test (non-canonical tensor order in file -> canonical `q,v` targets/slots).
2. Add `CHANGELOG.md` Unreleased note for the #1952 behavior change.

## Blast radius

- `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` (test only)
- `CHANGELOG.md` (docs/release note)

## Verification

- Targeted LoRA/GGUF filter (ask before running tests)
- docs tests not needed (no docs/ gated citation/snippet change; changelog is not in docs/ gate scope)

## Planned commits

1. `docs: plan PR 2029 follow-up gaps`
2. `test(lora): pin GGUF import canonical target ordering`
3. `docs: note #1952 target canonicalization in changelog`
4. `docs: remove TODO.md — plan executed`
