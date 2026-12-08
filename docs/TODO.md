# TODO: #1757 retire legacy LoraAdapterSerializer (nivara-lora-adapter-v1)

Branch: `khurram/1757` (off `khurram/1755`) · PR target: `khurram/1755`
Issue: https://github.com/khurram-uworx/Nivara/issues/1757

## Problem

`src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs` (internal static, JSON+base64, `nivara-lora-adapter-v1`, per-single-`LoRALinear`) remains in source and is pinned by 7 tests in `tests/Nivara.Tests/AutoDiff/LoRALinearTests.cs`, while `docs/plan/IO.md` (P0/P3 locked) declares no legacy JSON+base64 runtime compat and names `LoraAdapterIO` (`lora_adapter` v1, binary Nivara envelope, no base64, multi-slot bundle, `Nivara.AI` in Extensions) as the single canonical LoRA artifact.

## Grounding (G1)

- Code-memory MCP (`sql_query`/`find_related_code`/`impact_analysis`): `LoraAdapterSerializer` symbol has no external `RelationshipRecord` targets; impact limited to in-file `LoadAdapter<T>`. Source grep confirms only code refs are the serializer definition and 7 tests in `LoRALinearTests.cs`; plan docs mention it (`docs/plan/IO-LORA-LENS.md:9`, `docs/plan/IO.md:27,62`).
- Legacy serializer contract (read): per-layer Save/Load for `LoRALinear<T>` and mixed `LoRALinear<TModel,TWeight>`; validates format/baseModelId/rank/alpha/targets/shapes; rejects merged save; stores A/B as base64 JSON (`nivara-lora-adapter-v1`).
- Canonical path (read): `LoraAdapterIO.Save/Load/Validate` + `LoraAdapterBundle/Slot/SlotData/Artifact` (`src/Nivara.Extensions/AI/LoraAdapterIO.cs`, `LoraAdapterBundle.cs`); application via `LoraCpuApplier.Apply<TModel,TWeight>` (`src/Nivara.Extensions/AI/LoraCpuApplier.cs`, mixed-generic only) and Silk loader. Existing canonical tests: `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs`.
- Plan/contract: `docs/plan/IO.md` states "No backward compatibility. No ... runtime reader for legacy JSON+base64 formats (`nivara-training-v1`, `nivara-lora-adapter-v1`, `nivara-lora-sft-adapters-v1`)"; P3 "Binary LoRA adapter v1 canonical bundle ... as default; **no legacy JSON+base64 read compat**"; "single canonical LoRA artifact for P3+ (supersedes ...)". `docs/plan/IO-LORA-LENS.md` records v1 serializer as internal legacy format.
- Test project refs: `tests/Nivara.Tests/Nivara.Tests.csproj` already references `Nivara.Extensions` (can use `Nivara.AI.LoraAdapterIO`).

### Decision / red flag (resolved by plan, recorded)

- Legacy serializer is per-single-`LoRALinear` (core generic); canonical is a multi-slot bundle (Extensions, float32 slot payloads). Migration must preserve the meaningful contract (round-trip identical logits on fresh base, single + mixed; reject mismatched rank/baseModel/alpha; reject unsupported/wrong format) without inventing a new public per-layer API.
- The legacy "save rejects merged adapter" guard is serializer-specific (canonical Save takes raw slot data, no `LoRALinear` reference). This guard is not applicable to the canonical raw-data API; merged-state is a `LoRALinear` invariant (`IsMerged`/Merge). The test is removed with this rationale (no public contract lost; canonical path cannot accept a merged LoRALinear object because it never takes one).
- `LoraCpuApplier.Apply` supports `LoRALinear<TModel,TWeight>` only (not single-generic `LoRALinear<T>`). Single-generic round-trip test will apply loaded slot data manually (read artifact, copy A/B tensors) while still using canonical `LoraAdapterIO.Save/Load` for the format/IO contract. Mixed test uses `LoraCpuApplier.Apply`.

## Blast radius

- **Delete:** `src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs` (internal, no external code refs).
- **Edit:** `tests/Nivara.Tests/AutoDiff/LoRALinearTests.cs` (migrate 7 `AdapterSerializer` tests to canonical `LoraAdapterIO`/bundle path; keep all other LoRA tests unchanged).
- **Edit (doc accuracy):** `docs/plan/IO.md` and `docs/plan/IO-LORA-LENS.md` — update references that present `LoraAdapterSerializer` as current source-of-truth code to note it was removed in favor of canonical `LoraAdapterIO` (keep historical plan context, but no dangling file reference).
- **No public API change.** No `LoraCpuApplier`/`LoraAdapterIO` behavior change. No `PublicAPI`/DocsCoveragePins citation impact expected (no `docs/*.md` file add/remove, no `File.cs:NN` citation change expected; confirm during G2).

## Proposed changes

1. Migrate the 7 tests in `LoRALinearTests.cs`:
   - `LoRALinear_AdapterSerializer_RoundTrip_IdenticalLogitsOnFreshBase` -> use `LoraAdapterIO.Save/Load` (1-slot bundle) + manual A/B apply to fresh `LoRALinear<float>`; assert identical logits.
   - `LoRALinear_AdapterSerializer_Mixed_RoundTrip_IdenticalLogitsOnFreshBase` -> use `LoraAdapterIO.Save/Load` + `LoraCpuApplier.Apply` on fresh `LoRALinear<float,BFloat16>`; assert identical logits.
   - `LoRALinear_AdapterSerializer_File_ContainsAdapterOnly_TensorsAndMetadata` -> assert canonical artifact manifest/slot structure (format/kind/version/baseModelId/rank/targets/1 slot, A/B shapes present, adapter-only).
   - Rejects mismatched rank/baseModel/alpha -> exercise canonical validation/apply rejection.
   - Rejects unsupported format -> `LoraAdapterIO.Load` on foreign bytes rejects.
   - Save rejects merged adapter -> remove (legacy-serializer-specific guard; canonical raw-data API has no LoRALinear object). Rationale recorded here and in commit message.
   Rename tests to reflect canonical path (`LoraAdapter_Canonical*` / similar) so names match what they test.
2. Delete `LoraAdapterSerializer.cs`.
3. Update `docs/plan/IO.md` and `docs/plan/IO-LORA-LENS.md` stale code references.
4. Build + targeted tests.
5. G2 review (branch-as-a-whole + against this plan), revise DocsCoveragePins only if required.
6. Remove `docs/TODO.md`.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoRALinearTests|FullyQualifiedName~LoraAdapterLoaderTests|FullyQualifiedName~SilkLoraAdapterLoaderTests"`
- Confirm no remaining `LoraAdapterSerializer` source refs (`grep` excluding bin/obj).
- Confirm DocsCoveragePins not affected (no docs/*.md add/remove, no citation edits) or revise if needed.

## Planned commits

1. `docs: plan #1757 LoraAdapterSerializer retirement in TODO.md`
2. `test: migrate LoRA adapter tests to canonical LoraAdapterIO path` (tests + any test-helper adjustments)
3. `refactor: remove legacy LoraAdapterSerializer` (delete serializer + update plan doc refs)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1757 — this issue (retire or formalize legacy LoraAdapterSerializer)
