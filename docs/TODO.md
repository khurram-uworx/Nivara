# Plan: #1947 follow-ups — LoRA adapter completeness parity

## GitHub issues log

- [ ] (none yet)

## Problem

Follow-up to #1947 (same PR #1958): export-boundary completeness was fixed for PEFT only. Two gaps remain:
1. Canonical `LoraAdapterIO.Validate/ValidateManifest` does not enforce that manifest-declared targets are fully covered by slots across a contiguous layer range (sparse/missing-slot canonical artifacts can pass validation and fail only at PEFT export).
2. `GgufLoraAdapterIO.ValidateArtifactForExport` does not enforce contiguous layers starting at 0 or manifest-target completeness (inconsistent with PEFT export and with the load invariant we now require for PEFT).

## Grounding

- `PeftLoraAdapterIO.BuildSlots` requires contiguous layers starting at 0 and every declared target per layer.
- `GgufLoraAdapterIO.BuildSlots` infers targets from tensors and does not require contiguity or manifest-target coverage (more permissive loader), but export should not emit inconsistent artifacts.
- Canonical `LoraAdapterIO.ValidateManifest` validates per-slot fields/count but not (layer,target) completeness against manifest targets.
- Decision: enforce the same completeness invariant (contiguous layers from 0, no duplicate (layer,target), every declared target present per layer) in canonical validation and GGUF export validation. This tightens behavior but rejects malformed/internally inconsistent artifacts; it matches the PEFT invariant and issue #1947's direction.

## Proposed changes

- `src/Nivara.Extensions/AI/LoraAdapterIO.cs`: add completeness validation (contiguous layers starting at 0, duplicate (layer,target) rejection, declared target covered per layer) in manifest/decoded validation path used by `Validate`/`Load`.
- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`: align `ValidateArtifactForExport` with PEFT (contiguous layers, duplicate, manifest-target coverage).
- Tests: add canonical validation rejection tests and GGUF export rejection tests mirroring PEFT cases; keep existing passing tests green.

## Blast radius

- `LoraAdapterIO.Validate` (public) becomes stricter for malformed artifacts. `Load` uses it via manifest validation path. Save unaffected.
- `GgufLoraAdapterIO.Save` rejects malformed artifacts earlier (before write) like PEFT.
- No API signature changes.

## Verification

- format verify, build, targeted LoraAdapterIO tests.

## Planned commits

1. docs: plan #1947 follow-up completeness parity
2. fix: enforce LoRA adapter slot completeness in canonical/GGUF validation
