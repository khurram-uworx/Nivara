# Plan: close the #1927 follow-ups on khurram/1927

Branch: `khurram/1927` (PR #2116, base `4a0b79ea`). Do not open new issues. Update the existing PR when the work is verified.

As each task executes, if a further concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold it in memory.

## GitHub issues log

- (none yet)

## Problem

PR #2116 demonstrates cosine, custom, and AutoDiff heads in `--choice-heads`, then exits. Three gaps remain:

- `docs/DECISION-MODELS.md` does not point at `--choice-heads`.
- `POST /v1/systemone` always serves the trained linear head. Cosine and custom heads are not reachable from the endpoint.
- The #1927 comment's multi-agent organization was left out of that issue on purpose. It is in scope for this branch now: finance, engineering, security, and commercial agents with their own learned heads, plus an organizational head that reconciles their recommendations.

## Design choices (not left open)

- Head selection for the endpoint is a process flag, `--serve-head linear|cosine|keyword|learned`. It is not a new SystemOne JSON field. The documented curl body stays valid. Omitted flag remains `linear`, so the existing endpoint behavior does not change.
- `--serve-head` with `--no-serve` prints one decision from the client the endpoint would use and exits before the 300-epoch linear demo, so the CLI guard does not bind a port and does not pay for that demo.
- `--org` is a sample mode, not a new library type. Each agent is a `VdmDecisionClient` plus a seeded `VdmLinearChoiceHead` trained on frozen embeddings. `VdmDecisionClient.HeadId` names the agent. The organizational head is another learned client whose state text is the four recommendations.
- Earlier flags still win: `--benchmark`, `--space-ops`, `--space-ops-tools`, `--decision-log`, `--choice-heads`, then `--org`.

## Grounding (G1)

- No new BCL or MEAI type. Answers stay `ChoiceDecisionAnswer` / `UnansweredDecisionAnswer`. `TensorPrimitives.SoftMax` is already the sample softmax and is not reused here; agent training uses public `VdmLinearChoiceHead.Train`.
- `VdmDecisionClient.HeadId` is the public override for metadata identity. Built-in linear heads would otherwise all report `linear`.
- A docs bullet that does not add a new `*.md` path does not move `DocsCoveragePins`. If a markdown path is added, update `ExpectedDocumentReferenceCount` with arithmetic in the same commit and confirm with `DocsCoverageTests`. Do not add a `File.cs::Symbol` citation or a gated fence.

No grounding decision needs a human. The non-breaking endpoint flag is the reading of "serve cosine or a custom head".

## Blast radius

- `samples/NivaraVdm/Program.cs` — parse `--serve-head`; early `--org` and `--no-serve --serve-head` exits; endpoint client comes from one factory. Default serve path stays the calibrated linear head.
- `samples/NivaraVdm/ServeHeadDemo.cs` — factory plus the one-shot preview. New file.
- `samples/NivaraVdm/OrgDecisionDemo.cs` — four agents and the organizational head. New file.
- `samples/NivaraVdm/README.md` — document both modes. No new docs-path backtick unless the pin moves with it.
- `docs/DECISION-MODELS.md` — one prose bullet under the NivaraVdm sample section.
- `tests/Nivara.Tests/Samples/NivaraVdmCliArgumentTests.cs` — hash guards for the new flags.
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` — only if a markdown reference is added.

No `src/` change. No public API change. `/v1/systemone` JSON shape unchanged.

## Proposed changes

1. `--serve-head`. Validate after `--embedder`. Allowed: `linear`, `cosine`, `keyword`, `learned`. Unknown value throws `Unknown --serve-head value` and lists the allowed names. Cosine uses the CPU heuristic, or Silk cosine when `--silk` is set. Keyword is `KeywordMarginChoiceHead`. Learned is `SampleLearnedChoiceHead` trained on the six train seeds (not `acct-3` / `bill-3` / `ship-3`), CPU even under `--silk`. Linear is the existing calibrated `DemoLinearHead` when actually serving. The `--no-serve` preview uses the same non-linear factory and, for `linear`, a short seeded `VdmLinearChoiceHead` only so the preview can exit before the 300-epoch demo; the real server path keeps the calibrated demo head. Print `serve-head <name>: ...` with `VdmDecisionMetadata` on the billing choice request already proven by `--choice-heads`. When serving, print `head=<name>` and do not claim the linear demo head serves the endpoint unless the flag is omitted or `linear`.
2. `--org`. After the embedder is loaded, four agents decide `approve|revise|reject` on one proposal. Training texts for the preferred class include the proposal tokens so hash overlap can separate them. Each client sets `HeadId` to the agent name. The org client embeds `finance=<choice> engineering=<choice> security=<choice> commercial=<choice>` and a fifth seeded linear head trained on those composed strings reconciles them. Print `org-decision <name>:` lines, then `--org: demo complete.` Run once in Release and pin the observed selections only if they repeat.
3. Docs. Add a NivaraVdm bullet for `--choice-heads`, `--serve-head`, and `--org`. Prefer prose that reuses the existing README link so the reference pin does not move. Update the pin in the same commit if the extractor count changes.

## Verification

Targeted only. Do not start the full suite.

1. `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release`
2. `dotnet run --project samples/NivaraVdm -c Release --no-launch-profile -- --serve-head cosine --no-serve --embedder hash`
3. Same for `keyword` and `learned`.
4. `dotnet run --project samples/NivaraVdm -c Release --no-launch-profile -- --org --embedder hash` twice, and confirm the lines match.
5. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
6. `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraVdmCliArgumentTests|FullyQualifiedName~DocsCoverageTests"`

## Planned commits

1. `docs: plan choice-head follow-ups in TODO.md`
2. Add `--serve-head` and its CLI guard.
3. Add `--org` and its CLI guard.
4. Point `docs/DECISION-MODELS.md` at the new modes, and move `DocsCoveragePins` only if a reference was added.
5. Fix commits only if a run shows the org selections are unstable.
6. After G2, `docs: remove TODO.md — plan executed`.
