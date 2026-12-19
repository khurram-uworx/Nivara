# Follow-up: NivaraChat contract hardening (PR #1971 / #1857)

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issues here immediately when discovered)

## Problem

Post-implementation follow-ups requested by human on PR #1971:
1. Add `matrix` mention to NivaraChat `--help` and README CLI options (discoverability).
2. Tighten `--tinyshakespeare` arg validation to reject unknown options (same loud-fail contract as SmolLM/Qwen). Backward compatibility not required.
3. Clean up `docs/SILK-PARITY.md` NivaraChat inventory section (mangled/glued lines) and align it with canonical SupportMatrix.

## Grounding (G1)

- Codebase grounded via code-memory/source reads (already done in #1857): TransformerMode.ParseArgs currently ignores unknown args; SmolLM/Qwen reject with `Console.Error.WriteLine` + `Environment.Exit(1)`. No new .NET API.
- SILK-PARITY.md NivaraChat section had malformed glued table/heading lines (pre-existing).
- Blast radius: `samples/NivaraChat/Program.cs` (help text), `samples/NivaraChat/README.md` (CLI options + regenerated matrix), `samples/NivaraChat/Transformer/TransformerMode.cs` (arg validation), `samples/NivaraChat/SupportMatrix.cs` (tinyshakespeare note), `docs/SILK-PARITY.md` (inventory cleanup). Tests: `SilkParityContractGateTests` (already covers matrix/README parity and tinyshakespeare knob tokens).

## Proposed changes

1. Add `matrix` command to PrintUsage and README CLI options table.
2. Add strict unknown-option/missing-value validation in `TransformerMode.ParseArgs/ValidateArgs`.
3. Fix SILK-PARITY NivaraChat section formatting and align rows to canonical matrix (including Laya/adaptive + sub-CLI constraints).

## Verification

- Build NivaraChat + tests.
- Regenerate matrix and sync README.
- Targeted `SilkParityContractGateTests`.
- Docs namespace tests / coverage pins if ref counts move.
- `dotnet format whitespace --verify-no-changes --no-restore`.

## Planned commits

1. docs: plan NivaraChat follow-up hardening
2. feat/docs: expose matrix command in help and tighten tinyshakespeare validation
3. docs: clean up SILK-PARITY NivaraChat inventory
4. test/docs: fix pins if needed
5. docs: remove TODO.md — plan executed

## G1 status

No unresolved decision. User explicitly approved breaking behavior for #2.