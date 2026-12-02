# Laya inference CPU↔Silk parity evidence (staging)

**Status:** staging only — not a release claim. Promote the `laya-inference.md` bundle (and any captured `.trx`/`.log` artifacts) to `release/vX.Y.Z/` before any release claim, and only with a complete device/driver/checkpoint metadata bundle and reviewed limits.

Issues: [#1608](https://github.com/khurram-uworx/Nivara/issues/1608) (residual release-evidence gaps), [#1597](https://github.com/khurram-uworx/Nivara/issues/1597) (checklist/classification), [#1588](https://github.com/khurram-uworx/Nivara/issues/1588) / [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) (residual release-claim capture).
Canonical template: `docs/SILK-PARITY-EVIDENCE.md` § "Release-claim evidence bundle template (canonical)".
Laya checklist: `docs/SILK-PARITY-EVIDENCE.md` § "Laya inference evidence bundle checklist (#1597)".

## Release-claim blocker list (#1608)

This row does **not** have a complete captured release-claim evidence bundle. Do not upgrade `docs/SILK-PARITY.md` Laya row to `Supported (release claim)` until every blocker below is resolved or explicitly accepted in a reviewed release claim.

| Blocker | Status | Required to close |
|---|---|---|
| Consolidated device/driver release-evidence bundle | Missing | Capture a complete canonical bundle on a release-candidate commit with device/driver/OpenCL metadata, artifact paths, pass/fail/skip counts, and limits. |
| Local-checkpoint tests ignored in CI / local-only | Open | GPU-gated tests `Assert.Ignore` when OpenCL/checkpoints absent; CI/CD/RR cannot run them. Capture local/hardware evidence with full metadata; do not claim CI coverage. |
| Automated NivaraInference CLI end-to-end mode-gated parity smoke | Missing (human-run documented) | Either add automated mode-gated CLI smoke/gates where feasible, or capture explicit human-run CLI evidence with canonical metadata for every claimed mode. Current state: human-run checklist below, no automated CLI smoke. |
| BF16/FP16/native real-checkpoint claim boundaries not fully evidence-bundled | Open | Make per-precision boundaries explicit. Synthetic BF16/FP16/activation-BF16 session parity exists (`SilkLayaNarrowParityTests`); checkpointed native Half-storage CPU↔Silk parity exists (`SilkLayaNativeParityTests`). No consolidated real-checkpoint BF16/FP16/native release-evidence bundle is captured. Any release claim must name exact storage/compute dtype, checkpoint format, and device/driver. |
| Training-adjacent evidence boundary | Explicit | `SilkLayaHeadTrainer*` tests are training-adjacent evidence, not inference release-claim evidence. Do not count them as inference parity. |

## Captured run (local)

**Not captured in this staging pass.** No fabricated results. Capture on suitable hardware with local checkpoints and record the canonical template fields below.

| Field | Value |
|---|---|
| Matrix row / claim | Laya decision head inference — specify exact claim (synthetic narrow, checkpointed native Half CPU↔Silk, NivaraChat Silk smoke, CLI mode) |
| Evidence type | NUnit GPU-gated parity/smoke and/or human-run CLI checklist |
| Command / filter | TBD — see commands below |
| Date / commit / branch | TBD |
| Environment | TBD — OS, .NET SDK (`global.json`), CPU/GPU model, OpenCL driver/runtime version |
| Model/checkpoint provenance | TBD — `samples/data/laya/model.safetensors`, `encoder/config.json`, `rl_agent_config.json`, `tokenizer/tokenizer.json` (and any other files present). Record source (`convaiinnovations/laya`), revision/tag/download date, hashes/sizes. Local-only/gitignored; do not commit checkpoints. |
| Config | TBD — precision/native path, seq/valid length, prompt shape, warmup/iters for benchmark, seed where applicable |
| Artifacts | TBD — canonical script outputs: `release/vCurrent/laya-inference-narrow.trx`, `laya-inference-native.trx`, `laya-inference-smoke.trx`, `laya-inference.log` (gitignored by `*.log`) |
| Result | TBD — pass/fail/skip/ignore counts; key parity numbers/tolerances |
| Limits | Device-specific; not universal certification. Local checkpoints required (tests ignore when absent). CI/CD/RR do not run GPU-gated tests. No consolidated release-claim bundle. CLI coverage is human-run checklist unless automated smoke is added. BF16/FP16/native real-checkpoint boundaries must be named explicitly per claim. |

## Checkpoint acquisition / provenance / redaction

- **Required local files (not committed):** `samples/data/laya/model.safetensors`, `samples/data/laya/encoder/config.json`, `samples/data/laya/rl_agent_config.json`, `samples/data/laya/tokenizer/tokenizer.json` (include any other tokenizer/config files present). `samples/data/laya/` is gitignored.
- **Provenance:** record source model id (`convaiinnovations/laya`, per `docs/LAYA.md` / `docs/DECISION-MODELS.md`), revision/tag/commit or download date, file hashes/sizes when captured, and where obtained. Do not guess provenance; if unknown, mark unknown and do not claim release certification.
- **Redaction / safety:** do not commit checkpoints, tokens, credentials, private prompts, or generated private artifacts. Redact user-specific local paths from published logs except repo-relative checkpoint path shape. Release artifacts must contain only evidence metadata and sanitized outputs.

## Required human-run / release-claim commands

Canonical capture (writes deterministic outputs `laya-inference-narrow.trx`, `laya-inference-native.trx`, `laya-inference-smoke.trx`, and `laya-inference.log`; does not modify this `.md`):

```powershell
cmd /c release\laya-inference.cmd Current
```

Raw commands (equivalent, for manual runs):

```bash
# Synthetic narrow/activation parity (GPU, no checkpoint)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaNarrowParityTests" -v n --logger "trx;LogFileName=laya-inference-narrow.trx" --results-directory release\vCurrent

# Checkpointed native Half CPU↔Silk parity (GPU + local checkpoint required)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaNativeParityTests" -v n --logger "trx;LogFileName=laya-inference-native.trx" --results-directory release\vCurrent

# NivaraChat Laya Silk integration smoke (GPU + local checkpoint required; no numeric parity oracle)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LayaDecisionEngineSilkSmokeTests" -v n --logger "trx;LogFileName=laya-inference-smoke.trx" --results-directory release\vCurrent

# Device-free kernel registration guardrail (CI-eligible)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaHeadKernelRegistrationTests" -v n

# NivaraInference CLI modes (human-run, GPU where --silk; capture metadata per command)
dotnet run --project samples/NivaraInference -c Release -- laya --silk
dotnet run --project samples/NivaraInference -c Release -- laya --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- laya --silk train
# Diagnostic only (not in SupportedModes; not release-claim bundle):
dotnet run --project samples/NivaraInference -c Release -- laya compare
dotnet run --project samples/NivaraInference -c Release -- laya --silk compare
```

For every run record: date, commit SHA, branch/tag, OS, .NET SDK (`global.json`), CPU/GPU model, OpenCL driver/runtime, checkpoint path/hash/version, precision/native flags, command, raw artifact paths, pass/fail/skip/ignore counts, and explicit limits. Do not upgrade SILK-PARITY rows to "Supported (release claim)" without a complete bundle.
