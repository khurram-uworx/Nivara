# Plan: Complete #1863 evidence capture on this device

## GitHub issues log

- [ ] #1863 — promote all Silk trainer rows to full CPU/Silk parity with release evidence (this work continues)

## Problem

Training-row GPU evidence bundles were captured for this device, but:
- classifier parity oracle (CLI) not refreshed in this pass
- matrix/manifest "Gaps blocking promotion" text still says "no captured device/driver evidence bundle" in places
- need to make per-row status factually reflect captured device-specific evidence and remaining true blockers (single-device, not cross-hardware/universal; LoRA real-checkpoint backward/step not captured)

## Proposed changes

1. Refresh `NivaraClassifier --command parity --silk --mode all --json` capture into `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/`.
2. Update the 6 training manifests + SILK-PARITY-EVIDENCE.md matrix rows to reflect captured device-specific evidence bundle (Intel iGPU, Windows) and keep only real remaining blockers (single-device/not universal, LoRA backward/step not captured, CI GPU-excluded by design).
3. Do NOT promote to universal/cross-hardware release claim; keep status best-effort but evidence-backed for this device.
4. Re-run manifest contract gate + docs gate (targeted) after edits.
5. Update PR.

## Blast radius

Docs/manifests + captured parity json/txt artifacts only.

## Verification

- classifier parity command (user confirmed device has what’s needed)
- `SilkParityContractGateTests` targeted
- docs gate targeted (ask already covered by prior confirmation; still targeted only)