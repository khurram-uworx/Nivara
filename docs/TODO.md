# SafeTensors metadata and merged LoRA export provenance (#1942)

## Problem

`LoraMergedModelExporter.SaveMergedSafeTensors` validates `expectedBaseModelId` and
`expectedTargets` before mutating the model, but the merged SafeTensors output carries no
provenance. `SafeTensorsWriter` cannot emit header `__metadata__`, and `SafeTensorsReader`
skips it, so a merged checkpoint cannot be traced back to its base model or adapter without
external notes.

Follow-up from #1871 / PR #1941.

## Acceptance criteria

- `SafeTensorsWriter` can write header metadata and `SafeTensorsReader` can read it back,
  with tests.
- `LoraMergedModelExporter` writes provenance metadata for merged checkpoints without
  changing tensor keys or payloads.
- Existing SafeTensors files without `__metadata__` still load unchanged.
- Docs describe the metadata contract and provenance fields.

## Proposed changes

### Core SafeTensors metadata (`src/Nivara/IO`)

Add metadata without changing existing method signatures (an added optional parameter would
remove the shipped member and break APICompat):

```csharp
SafeTensorsWriter.Write(path, tensors, IReadOnlyDictionary<string, string> metadata)
SafeTensorsReader.ReadMetadata(string path)
SafeTensorsReader.ReadMetadata(byte[] bytes)
```

- One writer overload per existing dtype (`float`, `int`, `long`, `Half`, `BFloat16`).
- SafeTensors `__metadata__` is string-to-string only.
- Metadata keys are sorted ordinally so output stays deterministic.
- Empty metadata omits `__metadata__`; existing no-metadata overloads remain byte-identical.
- Writer rejects null/whitespace metadata keys, null values, and tensor names equal to
  `__metadata__` (currently such a tensor is silently dropped by the reader).
- Reader returns an empty dictionary when metadata is absent.
- Malformed metadata (non-object, non-string value, duplicate key) throws
  `InvalidDataException` with a clear message.
- Mirror `ReadMetadata` on `SafeTensorsLoader`; update both packages'
  `PublicAPI.Unshipped.txt`.

### Merged export provenance (`src/Nivara.Extensions/AI`)

`LoraMergedModelExporter` attaches metadata automatically; exporter signatures stay unchanged.

| Key | Value |
| --- | --- |
| `nivara.provenance.kind` | `lora_merged` |
| `nivara.provenance.version` | `1` |
| `nivara.base_model_id` | `artifact.Manifest.BaseModelId` |
| `nivara.adapter.format` | manifest format |
| `nivara.adapter.kind` | manifest kind |
| `nivara.adapter.version` | invariant integer |
| `nivara.adapter.rank` | invariant integer |
| `nivara.adapter.alpha` | invariant round-trip float |
| `nivara.adapter.targets` | JSON array in manifest order |
| `nivara.adapter.content_sha256` | lowercase SHA-256 of canonical adapter content |
| `nivara.adapter.source` | basename only, path overload only |

- The content hash covers manifest identity (`format`/`kind`/`version`/base model id/rank/
  alpha/targets) plus every slot's index/layer/target/geometry and A/B IEEE-754 bits,
  encoded explicitly little-endian with domain separation. It excludes free-form manifest
  metadata, template, trainable params, and container encoding, so the same logical adapter
  hashes identically across `.nva`, PEFT, and GGUF and across both exporter overloads.
- Do not embed full local filesystem paths; use the file or directory name only.
- Metadata is informational, not authenticated. Document that readers must not treat it as
  a trust boundary.
- Only the header changes; tensor keys and payloads stay identical.
- The existing post-merge write-failure window is unchanged.

### Tests

- `SafeTensorsWriterTests`: metadata round-trip; deterministic ordering; empty/no metadata
  omission; absent metadata returns empty; existing tensor reads unchanged; all public dtype
  overloads pass metadata; malformed metadata rejected; reserved tensor name rejected; payload
  bytes unchanged when metadata is added.
- `LoraMergedModelExporterTests`: metadata fields match the artifact for both overloads;
  source basename only on path overload; deterministic hash; hash changes when weights/alpha/
  targets/rank change; exported tensors still load unchanged; metadata emitted on `float`,
  `Half`, and `BFloat16` dispatch paths.
- Docs namespace and snippet gate for `docs/SAFETENSORS.md` and `docs/LORA.md`; revise
  `DocsCoveragePins` only if new citations are introduced.

### Documentation

- `docs/SAFETENSORS.md`: metadata contract, string values, reserved key, validation, and API.
- `docs/LORA.md`: merged export provenance fields, hash semantics, source-name privacy, and
  the non-authenticated trust caveat.

## Blast radius

- `src/Nivara/IO/SafeTensorsWriter.cs`, `src/Nivara/IO/SafeTensorsReader.cs`: additive APIs
  plus stricter header validation. Existing callers of `Read`/`ReadDtypes`/`Write` keep their
  signatures and behavior; a tensor named `__metadata__` is now rejected instead of silently
  lost.
- `src/Nivara/AI/SafeTensorsLoader.cs`: additive forwarding API.
- `src/Nivara.Extensions/AI/LoraMergedModelExporter.cs`: header-only output change, automatic
  metadata; no signature change.
- `src/Nivara/PublicAPI.Unshipped.txt`,
  `src/Nivara.Extensions/PublicAPI.Unshipped.txt`: additive entries.
- `tests/Nivara.Tests/AutoDiff/SafeTensorsWriterTests.cs`,
  `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs`.
- `docs/SAFETENSORS.md`, `docs/LORA.md`, and possibly `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`.
- Downstream model loaders use `SafeTensorsReader.Read` / `SafeTensorsLoader.Read`, which keep
  returning tensors only; they are unaffected by metadata in the header.

## Verification

- Targeted Release tests:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SafeTensorsWriterTests|FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release --nologo`
- Full suite only with human confirmation.

## Planned commits

1. `docs: plan SafeTensors metadata and LoRA provenance in TODO.md`
2. `feat: add SafeTensors header metadata support`
3. `feat: embed merged LoRA provenance metadata`
4. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [ ] #1942 — this plan (follow-up from #1871 / PR #1941)
