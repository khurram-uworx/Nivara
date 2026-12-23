# Plan: #1953 LoRA merged adapter provenance hash public API

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is found during execution)

## Problem

Issue #1953 (follow-up to #1942 / PR #1951): merged LoRA SafeTensors exports embed
`nivara.adapter.content_sha256`, but the canonical hash computation is private
(`LoraMergedModelExporter.ComputeAdapterContentSha256`, `src/Nivara.Extensions/AI/LoraMergedModelExporter.cs:150-178`)
and there is no supported way for a consumer to recompute/verify merged-file provenance metadata.
Consumers cannot distinguish missing/malformed provenance from content mismatch without copying the
private encoder.

## Grounding / evidence (G1)

- Code-memory MCP (sql_query/get_edit_context/trace_dependency/impact_analysis): hash method is only
  called by `BuildProvenanceMetadata` (`:128-148`) -> `SaveMergedSafeTensorsCore` (`:93-119`); core
  validates via `LoraAdapterIO.Validate` (`:105`) before metadata build (`:111`). Helpers
  `AppendString/AppendInt32/AppendFloat/AppendFloats` (`:180-213`) encode the canonical byte stream.
- Existing contract (code + docs/LORA.md "Embedded provenance metadata"): domain separator
  `nivara.lora_adapter.content.v1`; UTF-8 strings prefixed by int32 LE byte length; ints int32 LE;
  floats as `BitConverter.SingleToInt32Bits` written int32 LE; sequence = format, kind, version,
  baseModelId, rank, alpha, target count + canonical targets, slot count + per-slot
  (index, layer, normalized target, inFeatures, outFeatures, A floats, B floats); output lowercase hex
  SHA-256. Excludes free-form metadata/template/trainableParams/container encoding/local paths.
  Stable across canonical `.nva`, PEFT, GGUF float32 and both exporter overloads; lossy PEFT/GGUF
  dtypes may differ (do not claim bit-for-bit identity for those).
- Runtime/BCL probe not required (uses stable BCL: IncrementalHash/SHA256/BinaryPrimitives/
  BitConverter.SingleToInt32Bits/MemoryMarshal.AsBytes/Convert.ToHexString). No new/unstable .NET type.
- Blast radius: new public static class/methods in `Nivara.Extensions` (Nivara.AI) + exporter delegates
  to it + tests + docs + PublicAPI.Unshipped. No core storage/runtime behavior changes; no existing
  public signature changes. Exporter hash output must remain byte-identical.

## Proposed changes

1. **Public API (single source of truth)** — add `src/Nivara.Extensions/AI/LoraAdapterProvenance.cs`:
   - `public static class LoraAdapterProvenance`
   - `public static string ComputeContentSha256(LoraAdapterArtifact artifact)`
     - `ArgumentNullException.ThrowIfNull(artifact)`; `LoraAdapterIO.Validate(artifact)` (normal
       validation, matches exporter contract); normalize targets via
       `LoraAdapterIO.NormalizeTargets(manifest.Targets ?? [])`; compute hash using the existing
       canonical encoding (moved from exporter). Returns lowercase hex SHA-256 identical to exporter.
   - `public static bool TryVerifyMerged(IReadOnlyDictionary<string, string> metadata,
     LoraAdapterArtifact artifact, out string? failureReason)`
     - normal arg validation: null metadata/artifact => ArgumentNullException.
     - returns `false` (with reason) for missing/malformed provenance or mismatch; never throws for
       missing keys / malformed hash.
     - checks: required keys present; `nivara.provenance.kind == "lora_merged"`;
       `nivara.provenance.version == "1"`; `nivara.base_model_id` matches manifest base model id
       (ordinal); `nivara.adapter.content_sha256` matches recomputed value (ordinal; malformed/non-hex
       = failed verification, not exception). Also diagnose format/kind/version/rank/alpha/targets
       mismatches (useful diagnostics per issue). Recomputation uses `ComputeContentSha256` (so
       artifact validation follows normal rules).

2. **Exporter delegation** — `LoraMergedModelExporter`:
   - remove private `ComputeAdapterContentSha256/Append*` hash implementation; call
     `LoraAdapterProvenance.ComputeContentSha256(artifact)` from `BuildProvenanceMetadata`.
   - keep metadata assembly/validation/targets JSON behavior unchanged.

3. **Tests** (`tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs` or a small focused test):
   - golden-vector test pins exact lowercase hex hash for a known small artifact (deliberate change detector).
   - `ComputeContentSha256` matches exporter-written metadata for both exporter overloads and loaded-artifact path
     (existing cross-container `.nva`/PEFT/GGUF float32 parity remains unchanged).
   - `TryVerifyMerged` returns true for real merged export metadata.
   - `TryVerifyMerged` returns false (reason) for wrong hash, missing key, wrong kind, wrong version,
     wrong base model id, malformed/non-hex hash; null args throw ArgumentNullException.
   - cover artifact-overload (no source) and path-overload metadata cases.

4. **Docs** (`docs/LORA.md`): add short verification example near "Embedded provenance metadata";
   state trust caveat + float32-vs-lossy scope (informational/unauthenticated; lossy dtypes may differ).

5. **Public API gate**: update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` with new API entries.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after formatting fix if needed).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~LoraAdapterProvenance"`
- If docs touched: Docs namespace gate as relevant (`FullyQualifiedName~Nivara.Tests.Docs`) only if needed (no new docs file/citation count change expected except content; TODO is excluded).
- Confirm PublicApiAnalyzers/build passes.

## Planned commits

1. `docs: plan #1953 LoRA provenance hash public API`
2. `feat: add public LoRA adapter provenance hash/verify API` (code + exporter delegation + public API txt)
3. `test: pin and verify LoRA merged provenance hash API` (golden vector + verify cases)
4. `docs: document LoRA merged provenance verification` (LORA.md example/caveat)
5. (if needed) docs/gate fixup commit
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes / risks

- Keep hash byte-identical; golden-vector test makes accidental encoder drift explicit.
- Do not claim tamper-proofing/authentication.
- "Canonical manifest target validation (duplicates/order can change hash)" is tracked separately;
  reuse existing normalization/validation policy.
- Follow-up issues discovered during execution will be created immediately and logged above.

Reminder (skill): as each task executes, if you find deferred work or a concern outside this plan,
create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number
in the GitHub issues log — don't rely on memory or wait until the end of the plan.
