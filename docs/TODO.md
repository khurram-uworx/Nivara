# #1914 — VDM: align abstention and confidence semantics across linear and cosine heads

## GitHub issues log

- [ ] #1914 — align abstention/confidence semantics across linear and cosine VDM choice heads (this plan)

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1914

`VdmLinearChoiceHead` and `VdmCosineAbstentionChoiceHead` report different meanings for `Choice` / `Confidence` / `NoneProbability` / `Abstained`, so `VdmDecisionClient` callers cannot interpret decisions consistently.

Confirmed current behavior (code-memory + source read):

- `VdmLinearChoiceHead.Predict` (`src/Nivara.Extensions/AI/VdmChoiceHead.cs`): `Confidence` is the top softmax probability over all options and is never rewritten on abstention. `NoneProbability` is the explicit none/no_match option mass (0 when no such option). `belowThreshold = AbstentionThreshold.HasValue && confidence < AbstentionThreshold.Value`; `abstained = IsNone(bestOption) || belowThreshold`; `choice = belowThreshold && noneIndex >= 0 ? Options[noneIndex] : bestOption` (threshold-only abstention keeps argmax choice when there is no explicit none option). `Calibrated` = temperature calibration transform applied.
- `VdmCosineAbstentionChoiceHead.Score` (`src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs`): always adds implicit canonical `"none"`, rejects caller none/no_match labels. On any abstention (`noneWins || belowThreshold`) it rewrites `Choice` to `"none"` and **rewrites `Confidence` to `NoneProbability`**. `Probabilities` always includes `"none"`. Always `Calibrated=false`; per-call `calibrationTemperature` only, no fitting helper.
- `VdmDecisionClient.DecideDistributionAsync` (`src/Nivara.Extensions/AI/VdmDecisionClient.cs`) refuses on `Abstained || IsNone(Choice)` and propagates head `NoneProbability`/`Calibrated`; refusal metadata confidence is set by client to 0. It does not consume head `Confidence` on the refusal path.

Semantic divergence (threshold-only abstention, none did not win): cosine rewrites `Confidence` to `NoneProbability` (wrong / inconsistent with linear and Hyperplane reference). Linear keeps top probability as `Confidence`. Natural-none case is numerically aligned (top overall == none mass) but the code path differs.

Reference (issue): Hyperplane `Answer` keeps top probability as `confidence`, sets answer to `"none"` when confidence < threshold, and does not alter probabilities.

## Blast radius

- `src/Nivara.Extensions/AI/VdmChoiceHead.cs` — `VdmChoiceDecision` XML contract (shared record). No shape change.
- `src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs` — `Score` abstention confidence assignment (behavior fix) + XML doc clarification.
- `src/Nivara.Extensions/AI/VdmDecisionMetadata.cs` — doc clarification only (metadata already defines refusal confidence as client-set 0).
- `src/Nivara.Extensions/AI/VdmDecisionClient.cs` — no logic change expected (already keys off Abstained/IsNone; refusal metadata already owns refusal confidence). Doc touch only if needed.
- `tests/Nivara.Tests/Vdm/CosineAbstentionChoiceHeadTests.cs` — update/add parity tests.
- `tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs` — keep as reference pins; add parity assertion only if needed.
- `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs` — confirm existing refusal wiring still holds.
- `samples/NivaraVdm/Program.cs` — display only; verify still makes sense.
- Public API: `VdmChoiceDecision`, both heads are in `src/Nivara.Extensions/PublicAPI.Shipped.txt` (not Unshipped). No API shape/signature change planned; behavior change is intentional and needs PR/release-note callout. No `PublicAPI.Unshipped.txt` change expected.

Downstream: `IVdmChoiceHead.DecideAsync` returns `VdmChoiceDecision?`; `VdmDecisionClient` is the in-repo consumer; sample prints decision fields. No other IVdmChoiceHead impls in repo (only test delegate).

## Grounding (G1)

- Ground with microsoft-learn MCP: confirm .NET `Math.Max(double,double)` / numeric semantics not needed; this is domain semantics, not BCL API. Main grounding is codebase/reference behavior.
- Ground with code-memory MCP: symbol/relationship lookup done (see issue analysis in session); confirmed `VdmDecisionClient` consumes `Abstained`/`IsNone(Choice)`/`NoneProbability`/`Calibrated`, not head `Confidence` on refusal path.
- Reference: Hyperplane `Answer` keeps top probability as confidence; answer becomes `none` on threshold; probabilities not altered (per issue).

### Decision / red flag (requires human-confirmed direction; following issue's preferred direction)

- **D1 (behavior change, shipped API):** Align cosine threshold-abstention confidence to top overall probability (`Math.Max(bestOptionProbability, noneProbability)`, i.e. the argmax/winner probability across all outcomes including none) — never rewrite to `NoneProbability` on abstention. This matches linear/reference semantics and the issue's preferred direction. Natural-none case remains identical (`noneProbability` is already the top overall when none wins). This is an intentional behavior change on shipped public API; PR will call it out explicitly (no compat suppression needed because shape is unchanged; behavior is documented).
- **D2 (no explicit none option in linear, threshold-only):** keep existing linear behavior (choice stays argmax, abstained=true, confidence=top prob, noneProbability=0). Already pinned by tests and matches current contract.
- **D3 (cosine calibration):** no fake calibration/ECE. Keep cosine `Calibrated=false` / heuristic semantics; document explicitly. No fitting helper added. (Issue allows "clarify ... or remain explicitly heuristic/uncalibrated".)

If D1 is not acceptable, stop before implementation.

## Proposed changes

1. **`VdmCosineAbstentionChoiceHead.Score`** (`src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs`)
   - Change `double confidence = abstained ? noneProbability : bestOptionProbability;` to `double confidence = Math.Max(bestOptionProbability, noneProbability);` (top overall probability; equals winner mass). Add a short comment tying to canonical contract / reference semantics.
   - Keep `choice = abstained ? NoneLabel : bestOption;` (cosine always has implicit none) and keep `NoneProbability`/`Probabilities` unchanged.
   - Update XML summary/remarks to state: confidence is top overall probability (not rewritten on abstention); implicit none is always present; heuristic/uncalibrated (`Calibrated` always false) unless/until a real calibration path exists.

2. **`VdmChoiceDecision` XML docs** (`src/Nivara.Extensions/AI/VdmChoiceHead.cs`)
   - Make the record doc the canonical cross-head contract: `Confidence` = top probability over all outcomes (winner mass), never rewritten on abstention. `NoneProbability` = mass of the none/no_match outcome for heads that model one (0 when a head has no none option). `Abstained` = natural none/no_match win OR top-probability below abstention threshold. `Choice` = argmax label except threshold-triggered abstention resolves to an explicit/implicit none option when the head has one; a head with no none option keeps argmax label but sets `Abstained=true`. `Calibrated` = calibration transform applied (not ECE/report certification).
   - Note cosine always models implicit canonical `none` and includes it in probabilities; linear may omit none option.

3. **`VdmDecisionMetadata` / `VdmDecisionClient` docs** (only if wording needs alignment)
   - Confirm metadata docs still accurate (client sets refusal Confidence=0). No behavior change.

4. **Tests**
   - `CosineAbstentionChoiceHeadTests.Heuristic_Threshold_MapsLowConfidenceToNone` (rename/adjust): assert abstained, choice is none, `Confidence` equals `baseDecision.Confidence` (top real-option probability / top overall) and is NOT rewritten to `NoneProbability`; `NoneProbability` unchanged; probabilities unchanged.
   - Add cosine natural-none test assertion that confidence is top overall (= noneProbability when none wins) and probabilities include none.
   - Add parity test(s) covering natural none, threshold-only abstention, and probability dictionary across both heads (new test method in cosine tests or a small new parity test class; keep focused).
   - Keep linear tests unchanged (they already pin the canonical semantics).

5. **Docs/sample sanity**
   - No `docs/` API docs file to update beyond code XML; sample output remains truthful.
   - Review DocsCoveragePins only if doc/citation counts change (expected: no `docs/*.md` change).

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs snippet gate / DocsCoveragePins review: no docs markdown changes expected; still confirm before PR.
- If PublicAPI files change (not expected): run both pack validations per AGENTS.

## Planned commits

1. `docs: plan VDM abstention/confidence alignment in TODO.md` (this file)
2. `Align cosine abstention confidence with VDM contract` (code + XML docs + tests)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## Notes

- As tasks execute, create GitHub issues immediately for deferred work/concerns (`gh issue create --repo khurram-uworx/Nivara`) and record them in the log above.
- Do not add fake calibration/ECE claims.
- Do not run full test suite without asking. Do not push without confirmation (user gave explicit push/PR instruction for this task).
