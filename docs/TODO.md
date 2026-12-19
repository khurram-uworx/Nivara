# Issue #1859 — GPU text classifiers: CPU/Silk parity surface + numeric parity gate + release gate

## GitHub issues log

- [ ] #1859 — GPU text classifiers: move from F32-only best-effort to full CPU/Silk parity + release gate (this plan)
- [ ] (add any follow-ups discovered during execution immediately via `gh issue create --repo khurram-uworx/Nivara`)

## Problem

Issue #1859 (milestone 1.5.8): GPU text classifiers (`GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier` in `src/Nivara.Extensions/Silk/`) are F32-only best-effort. CPU references are AutoDiff generic models (`TextClassifierModel<T>` in core; `ConvTextClassifierModel<T>` / `TokenClassifierModel<T>` in samples). Existing evidence is component-level GPU-gated tests against CPU refs on identical weights; `samples/NivaraClassifier --silk` is demo/smoke only with no numeric CPU↔Silk CLI parity oracle/contract. Docs (`docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`) explicitly mark classifier rows as best-effort / not a release claim and say end-to-end CLI parity gate is "not applicable".

## Decision (G1 — needs human confirmation before implementation)

**Supported surface definition (proposed, "where applicable"):**
- **Dtype/precision:** F32 only for GPU text classifiers (weights, activations, optimizer, training, inference). CPU reference models remain generic `IFloatingPointIeee754<T>` (float/half/double/bf16-capable at type level) and are used as `float` in all classifier paths; the GPU classifier contract/parity is defined for F32.
- **Native weights:** N/A by design. Classifier artifacts are in-memory/JSON `ModelSerializer` + `SetWeights*` arrays (no safetensors/native classifier weight format). No native-weight loader surface exists or is claimed.
- **Quant (int8/int4):** N/A by design. No classifier quantization format/path exists (unlike LLM decode). Not claimed.
- **Rationale:** matches #1274 F32-only decision and current kernel/buffer reality; adding narrow/quant/native would be new kernel+format+API work with no real classifier checkpoint consumer. The issue's "where applicable" allows an explicit, defensible N/A definition; this plan delivers that definition + real numeric parity gate + CLI parity contract + evidence-bundle staging.

If you want bf16/fp16/quant/native actually implemented instead, stop here and redirect scope.

## Proposed changes

1. **CLI numeric parity contract (NivaraClassifier) — real oracle, not demo smoke**
   - Add `--command parity` (`Options.Parse`/help/wizard). Supported with `--mode linear|conv|token|all` (default `all`). Works with `--silk` (required for the Silk side; fails loudly if no OpenCL device — no silent CPU fallback). Also allow running CPU-vs-Silk self-check: command runs CPU reference and Silk on identical seeded weights/inputs and compares.
   - Deterministic self-contained oracle (no external model/data files): generate seeded random weights + seeded token/label inputs (reusing existing test-shape defaults), run CPU reference forward and Silk forward on identical weights, compare per-sample logits (max abs diff) and argmax equality. Print machine-readable summary (`mode, batch, seq, maxAbsLogitDiff, argmaxMismatches, PASS/FAIL`). Exit non-zero on mismatch or when `--silk` unavailable.
   - Tolerances: logits max-abs <= 2e-4 (matches existing component gate), argmax mismatches == 0 (same inputs/weights). Token mode compares per-token logits/argmax across batch*seq rows.
   - Wire into `Program.cs` (new `RunParity`), keep existing commands intact. No ONNX/load-model coupling.
   - Files: `samples/NivaraClassifier/Program.cs` (command + help + validation), optionally a small helper in same sample (only if needed; prefer minimal).

2. **CI-safe contract gate (tests)**
   - Extend `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` with `NivaraClassifier_ParityContract_SourceTokensPresent` (or extend existing classifier test) pinning: `--command parity`/`parity` command, mode tokens `linear|conv|token|all`, numeric oracle tokens (`maxAbs`, `argmax`, tolerance/FAIL/exit), fail-loudly/no-fallback tokens, and surface-definition tokens (F32-only / quant-native N/A as documented).
   - Add/extend a small CLI-args/command contract test if there is an existing pattern; otherwise keep in `SilkParityContractGateTests` (CI-safe, no GPU/model files) consistent with #1854.

3. **GPU-gated numeric parity smoke (end-to-end, optional but strengthens gate)**
   - Add `tests/Nivara.Tests/Gpu/GpuTextClassifierParityCommandTests.cs` (`[Category("Gpu")]`) that runs the parity core logic in-process (call into a small internal/testable parity helper) OR invokes the sample command path — prefer in-process against the real GPU classes to avoid shelling dotnet. It reuses the same seeded CPU-vs-Silk comparison for linear/conv/token and asserts maxAbs/argmax within contract. (This is the "real CPU↔Silk numeric parity gate" complementing existing component tests.)
   - Keep existing `GpuText*ClassifierTests` unchanged (they remain valid component gates).

4. **Docs / parity matrix / evidence manifest**
   - `docs/SILK-PARITY.md`: update NivaraClassifier row + GPU text classifier rows (47/59) + known residual #1859. Define supported surface explicitly (F32-only; quant/native N/A by design). Document the new `parity` command as the numeric CLI parity oracle (replacing "not applicable/demo-only smoke" boundary) — but keep release-claim promotion gated on device/driver evidence bundle.
   - `docs/SILK-PARITY-EVIDENCE.md`: update rows 124/137/194/198/200/238 to reflect the new parity command/gate, contract test, and that release claim still requires captured device/driver evidence bundle (staged manifest). Remove "no automated CLI parity gate (not applicable...)" once gate exists; keep "no device/driver artifact captured" until captured.
   - `samples/NivaraClassifier/README.md`: document `parity` command, surface definition (F32-only; quant/native N/A), and how to run/capture evidence.
   - `docs/SILK.md`: update classifier section if it states "no parity gate/not applicable" (keep consistent).
   - `release/vCurrent/silk-parity-evidences/gpu-text-classifiers.md`: ensure canonical template fields + commands include the new parity command.

5. **Blast radius / files (expected)**
   - `samples/NivaraClassifier/Program.cs` (CLI command/help/validation/run path)
   - `samples/NivaraClassifier/README.md`
   - `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (contract)
   - `tests/Nivara.Tests/Gpu/GpuTextClassifierParityCommandTests.cs` (new, GPU-gated)
   - `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK.md` (small)
   - `release/vCurrent/silk-parity-evidences/gpu-text-classifiers.md`
   - `docs/TODO.md` (this plan; removed at G2)
   No changes to `src/Nivara.Extensions/Silk/GpuText*Classifier.cs` or CPU model classes unless grounding shows a real defect; surface definition is the deliverable for (1) given N/A decisions.

## Verification

- `dotnet build Nivara.slnx -c Release` (after code edits).
- Ask before running tests. Targeted (CI-safe): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~NivaraClassifier|FullyQualifiedName~TextClassifierModelTests|FullyQualifiedName~TokenClassifierModelTests"`.
- Targeted GPU (local, may skip without OpenCL): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTokenClassifierTests|FullyQualifiedName~GpuTextClassifierParity"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Docs gate (docs change): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Manual smoke (human-run, device-dependent): `dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all` (captures evidence when run on real OpenCL device).

## Planned commits

1. `docs: plan #1859 classifier CPU/Silk parity gate`
2. `feat: add NivaraClassifier CPU/Silk numeric parity command` (CLI oracle + help/validation)
3. `test: add classifier parity contract and GPU parity gates`
4. `docs: define classifier parity surface and evidence contract` (SILK-PARITY/EVIDENCE/README/SILK/manifest)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Grounding / blast radius (G1)

- Code-memory symbols confirmed: 3 GPU classes (`Nivara.Silk.GpuTextLinearClassifier/Conv/TokenClassifier`) F32-only; CPU refs `Nivara.AutoDiff.Nn.TextClassifierModel<T>` (core) + sample `ConvTextClassifierModel<T>`/`TokenClassifierModel<T>` generic `IFloatingPointIeee754<T>`. Existing GPU tests compare to these CPU refs.
- Contract pattern reference: `SilkParityContractGateTests` (CI-safe source/README token pinning) and `docs/SILK-PARITY.md` sample knob parity contract (#1854). Evidence pattern: `docs/SILK-PARITY-EVIDENCE.md` + `release/vCurrent/silk-parity-evidences/*`.
- Blast radius: sample CLI only (new command) + tests + docs. No core/Extensions runtime API change. No package surface change. Low regression risk to existing commands (additive command). GPU tests remain `[Category("Gpu")]`.
- Red flag / decision: scope definition above (F32-only + quant/native N/A) must be confirmed; title says "move from F32-only" but acceptance says "where applicable" — proceeding with explicit definition unless redirected.
