# TODO: Packaging hygiene (#1176, fold #1164)

Branch: `khurram/1176`
Issues: #1176 (packaging/build reproducibility), #1164 (ship XML docs in package) — folded in because #1176 acceptance already requires package-content assertion including XML docs.

## Problem

Issue #1176 (medium, review, milestone 1.5.5) reports packaging/build reproducibility gaps:

1. `GeneratePackageOnBuild=true` in both library projects causes every `dotnet build` to emit `.nupkg`; stale packages accumulate in `bin/`.
2. Package version declared in three places: `PackageVersion` in `src/Nivara/Nivara.csproj`, `src/Nivara.Extensions/Nivara.Extensions.csproj`, and CD `-p:PackageVersion=${VERSION}`; RELEASING.md describes csproj as source of truth but CD overrides.
3. No `global.json`; CI pins floating `11.0.x`; RELEASING.md references `global.json` that does not exist.
4. No central package management; versions scattered across 18 csproj files; `Microsoft.SourceLink.GitHub` centrally pinned in `Directory.Build.props` and redundantly overridden via `PackageReference Update` in 15 projects.
5. No `NuGet.config`, no lock files; restore not locked/reproducible.
6. No package validation; CD uses `--skip-duplicate`, making duplicate publish a silent no-op.
7. Missing package metadata: `PackageProjectUrl`, `PackageIcon`.

Issue #1164 (medium, review, milestone 1.5.5) reports XML docs not shipped: `GenerateDocumentationFile` not set, no `*.xml` in build/package output despite 302 public types having XML comments. #1176 acceptance already requires package-content assertion including XML docs.

## Grounding (G1) - complete before implementation

- [x] Read #1176 and #1164 via `gh issue view --repo khurram-uworx/Nivara`.
- [x] Verified current tree state (csproj/props/yml/RELEASING/AGENTS, no global.json/Directory.Packages.props/NuGet.config/lock files).
- [x] Queried microsoft-learn MCP: Central Package Management, global.json, PackageReference lock files, package validation (EnablePackageValidation/baseline), dotnet pack/push/GeneratePackageOnBuild/skip-duplicate.
- [x] Used code-memory MCP (`sql_query`) to inspect indexed records; packaging files are primarily MSBuild/YAML/docs (not symbol-indexed) so authoritative blast radius came from grep/read of csproj/props/yml/docs.
- [x] **Decision (human, 2026-11-29): lock files scoped to `src/` only** (`src/Nivara`, `src/Nivara.Extensions`). Rationale: MS Learn cautions against committing lock files for shipped library/common-code projects; user chose narrower scope. Note: this is a deliberate deviation from #1176 acceptance criterion 4 literal wording ("packages.lock.json files are committed..."); PR will call it out explicitly.
- [x] **Decision (human, 2026-11-29): create placeholder package icon** at `assets/icon.png` (128x128).
- [x] **Decision (agent default, escalate if objection): CS1591** — enable `GenerateDocumentationFile=true`; if warnings are noisy, add `NoWarn=$(NoWarn);CS1591` and keep #1164 open for burn-down. Do not close #1164 unless all its acceptance criteria are met.
- [x] **Decision (agent default): PackageValidationBaselineVersion** — use `1.5.4` (latest published stable tag/release) unless validation proves unsuitable; document if changed.

### Microsoft Learn grounding notes

- CPM: `Directory.Packages.props` with `ManagePackageVersionsCentrally=true`; `PackageVersion` items centralize versions; `PackageReference` in projects must not have `Version` (NU1008). `GlobalPackageReference` is ideal for repo-wide dev dependency like SourceLink (`PrivateAssets=All` semantics). Nearest Directory.Packages.props wins; only one evaluated by default.
- global.json: pins SDK for CLI/MSBuild; independent of TFM. CI can honor via `setup-dotnet` `global-json-file`. `rollForward` tradeoff: `latestPatch` = pragmatic band pin; `disable` = strict reproducibility (needed for lock-file isolation per docs). Issue proposes `latestPatch` for 11.0 band.
- Lock files: `RestorePackagesWithLockFile=true` generates `packages.lock.json`; `RestoreLockedMode`/`--locked-mode` for CI. MS Learn cautions library/common code projects should generally not commit lock files because consumer resolution differs; apps/executables should. Nivara ships libraries - nuance must be documented.
- Package validation: `EnablePackageValidation` runs after Pack; `PackageValidationBaselineVersion` catches breaking changes/dropped TFMs. Does not assert package contents (xml/readme/dll presence) - separate CI inspection needed.
- `GeneratePackageOnBuild`: convenience; increases build time; explicit `dotnet pack --no-build` in CI/CD is clearer. `dotnet nuget push --skip-duplicate` treats 409 as warning (idempotent rerun) - means duplicate publish can be silent no-op, matching issue concern.

## Proposed changes

### A. Single version source

- `Directory.Build.props`: add `<VersionPrefix>1.5.5-preview</VersionPrefix>` (or `<Version>1.5.5-preview</Version>`; prefer `VersionPrefix` per issue) as the single source. Keep package metadata here.
- `src/Nivara/Nivara.csproj`: remove `<PackageVersion>1.5.5-preview</PackageVersion>`.
- `src/Nivara.Extensions/Nivara.Extensions.csproj`: remove `<PackageVersion>1.5.5-preview</PackageVersion>`.
- `.github/workflows/cd.yml`: keep `-p:PackageVersion=${{ env.VERSION }}` override at pack time (tag/input remains release authority), but make repo state have one source. Consider also passing `-p:Version=${{ env.VERSION }}` only where needed; document clearly.
- `RELEASING.md`: Step 3 updated to edit one place (Directory.Build.props VersionPrefix/Version). Remove claim that csproj PackageVersion is source of truth. Update Step 10 reset line.

### B. global.json + CI SDK pin

- Add `global.json` at repo root:
  ```json
  {
    "sdk": {
      "version": "11.0.100",
      "rollForward": "latestPatch"
    }
  }
  ```
  (Confirm exact version/rollForward against installed SDK and issue expectation.)
- `.github/workflows/ci.yml`: `setup-dotnet` with `global-json-file: global.json` (keep or remove `dotnet-version`; prefer global-json-file).
- `.github/workflows/cd.yml`: same.
- `RELEASING.md`: update prerequisite to reference `global.json`.

### C. Central Package Management

- Add `Directory.Packages.props`:
  ```xml
  <Project>
    <PropertyGroup>
      <ManagePackageVersionsCentrally>true</ManagePackageVersionsCentrally>
    </PropertyGroup>
    <ItemGroup>
      <!-- central versions -->
      <PackageVersion Include="Apache.Arrow" Version="23.0.0" />
      ...
      <GlobalPackageReference Include="Microsoft.SourceLink.GitHub" Version="11.0.100" />
    </ItemGroup>
  </Project>
  ```
- Remove `Version="..."` from all `<PackageReference Include="...">` in csproj files (all 18 projects). Keep metadata attributes like `PrivateAssets`, `IncludeAssets`, `NoWarn` on PackageReference items.
- Remove all `<PackageReference Update="Microsoft.SourceLink.GitHub" ... />` overrides (15 projects).
- Remove SourceLink `<PackageReference ... Version="11.0.100" ...>` from `Directory.Build.props`; move to GlobalPackageReference in Directory.Packages.props.
- Add `NuGet.config`? Issue says "No NuGet.config, no lock file..." and affected area includes `NuGet.config (new)`. CPM may emit NU1507 with multiple sources; add a minimal `NuGet.config` mapping nuget.org if needed, or at least document. Check existing nuget sources/default behavior.
- Verify restore/build/test after migration.

### D. Lock files (scoped per G1 decision)

- Enable `RestorePackagesWithLockFile` for `src/Nivara` and `src/Nivara.Extensions` only (user decision; MS Learn library nuance). Do **not** enable repo-wide by default unless revisited.
- CI: `dotnet restore --locked-mode` for the solution is acceptable if only src projects have lock files? Verify: locked mode applies to projects with lock files; projects without lock files behave normally. Confirm during implementation.
- Generate and commit `src/Nivara/packages.lock.json` and `src/Nivara.Extensions/packages.lock.json`.
- Document the deliberate deviation from #1176 criterion 4 literal scope in PR and in AGENTS/RELEASING as appropriate.

### E. Pack/build hygiene

- `src/Nivara/Nivara.csproj`, `src/Nivara.Extensions/Nivara.Extensions.csproj`: set `<GeneratePackageOnBuild>false</GeneratePackageOnBuild>` (or remove and default false; be explicit).
- `Directory.Build.props` or packable projects: keep pack metadata. Ensure `IsPackable` is false for tests/samples if needed (SDK default: libraries packable; test projects usually not packed - verify).
- CI/CD: already has explicit pack; confirm no plain build produces nupkg. Add `dotnet pack` smoke step in CI if useful? Issue says "CI asserts the .nupkg contents..." before publishing - CD has publish; CI may also verify pack.
- Clean up stale nupkg in bin? They are gitignored/build output; no action needed in git, but note.

### F. Package validation + content assertions + push behavior

- Add `<EnablePackageValidation>true</EnablePackageValidation>` and `<PackageValidationBaselineVersion>...</PackageValidationBaselineVersion>` for packable projects. Baseline version: latest published stable? Current is 1.5.5-preview; baseline may need to be 1.5.0 or last stable - check nuget/releases. **Decision point: baseline version choice.**
- Add package-content assertion in CI/CD before publish: inspect `.nupkg` for `lib/net11.0/Nivara.dll`, `README.md`, `lib/net11.0/Nivara.xml` (and Extensions equivalents). Can be a small script/step.
- CD: remove `--skip-duplicate` or make duplicate a failure; add post-push verification that version exists. Issue acceptance: "duplicate push is a failure, not a skip".
- Consider package validation baseline suppression mechanism if needed.

### G. XML docs (#1164 fold-in)

- `Directory.Build.props`: `<GenerateDocumentationFile>true</GenerateDocumentationFile>`.
- CS1591 handling: start with `<NoWarn>$(NoWarn);CS1591</NoWarn>` if warnings are noisy; create/keep #1164 tracking for burn-down, or fix if small. **Do not silently hide forever without tracking.**
- Verify `Nivara.xml` / `Nivara.Extensions.xml` produced in build output and included in nupkg.
- Add packaging test or CI assertion that xml is present in nupkg.

### H. Package metadata

- `Directory.Build.props`: add `<PackageProjectUrl>https://github.com/khurram-uworx/Nivara</PackageProjectUrl>`.
- Add package icon: `assets/icon.png` (128x128) and `<PackageIcon>icon.png</PackageIcon>` in Directory.Build.props; include in package via `<None Include="...assets/icon.png" Pack="true" PackagePath="\" />` or appropriate path. Need to confirm icon asset creation - no existing icon in repo.

### I. Docs / AGENTS / RELEASING

- `RELEASING.md`: update Step 3 (single version source), prerequisite/global.json reference, remove stale claims, align with new flow.
- `AGENTS.md`: update dependency/versioning guidance (CPM/Directory.Packages.props, global.json, lock files, GeneratePackageOnBuild false). Remove stale "exact-pinned in csproj" wording where it becomes inaccurate.
- `CHANGELOG.md` / docs as needed? Check if packaging changes are user-visible; maybe note in changelog unreleased section if present. Follow repo conventions.

## Verification

- `dotnet restore` (and `--locked-mode` in CI mode) succeeds.
- `dotnet build Nivara.slnx -c Release` succeeds; no `.nupkg` produced under `src/*/bin/Release`.
- `dotnet test ... -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"` passes (ask before running full suite per AGENTS).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- `dotnet pack src/Nivara/Nivara.csproj -c Release -o artifacts/packages` produces nupkg with dll, README.md, Nivara.xml; same for Extensions.
- Package validation passes (EnablePackageValidation/baseline as configured).
- CI workflow YAML sanity check (actionlint not installed? at least review manually).
- Docs coverage checks if docs/AGENTS/RELEASING touched in ways that trip pins (watch DocsCoveragePins; RELEASING.md is under release? release/ excluded from doc reference scan per AGENTS note; RELEASING.md at root - check). 

## Blast radius

- **Build/packaging**: all 18 csproj files, `Directory.Build.props`, new `Directory.Packages.props`, new `global.json`, maybe `NuGet.config`, lock files per project.
- **CI/CD**: `.github/workflows/ci.yml`, `.github/workflows/cd.yml`.
- **Docs/process**: `RELEASING.md`, `AGENTS.md`, possibly `CHANGELOG.md`.
- **Tests**: may add/adjust packaging assertion test; DocsCoveragePins may need update if docs/ counts affected (RELEASING.md is root, not docs/ - safe; AGENTS.md is root). Check `docs/` file count/citations not affected.
- **Runtime behavior**: none expected; packaging/build metadata only.
- **Risk**: lock-file churn; CPM migration touching every project; package validation/baseline may surface pre-existing API issues; CS1591 warnings may be numerous.

## Planned commits

1. `docs: plan #1176 packaging hygiene in TODO.md`
2. `build: centralize package versions with Directory.Packages.props` (CPM migration, remove Versions/Updates, SourceLink GlobalPackageReference)
3. `build: pin SDK with global.json and align CI workflows`
4. `build: stop pack-on-build and add package metadata/icon`
5. `build: enable package validation, lock files, and pack content checks` (may split if large)
6. `docs: update RELEASING.md and AGENTS.md for packaging workflow`
7. `test: add packaging/XML-doc assertions` (or fold into earlier commit if small)
8. `docs: remove TODO.md — plan executed` (after G2)

(Commit boundaries may adjust during execution; each commit stays one logical change.)

## GitHub issues log

- [ ] #1176 — Packaging hygiene: version declared in three places, no global.json, no lock file, a package on every build (this work)
- [ ] #1164 — Packages ship no XML documentation file (folded in; close only if all acceptance criteria met including CS1591 decision)
- [ ] (add any deferred/follow-up issues discovered during execution)

## Execution notes

- Follow iterative-work: commit after each logical change, no push before human confirmation. User explicitly requested end-to-end flow including push/PR/testing/fix/comment; honor explicit request while keeping commits local until push step.
- Ask before running long-running/full test suite. Targeted tests/builds may be run autonomously as appropriate.
- Create follow-up GitHub issues immediately if deferred work is found.
