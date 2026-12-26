# Broken references (negative control)

A resolvable document: `tests/Nivara.GpuProbe/ILGPU.md`.
A resolvable root-relative document: `AGENTS.md`.

A missing document: `docs/NoSuchDocumentAnywhere.md`.

A missing nested document: see `docs/gone/AlsoMissing.md` §2.

A missing relative document: `../../docs/also/Gone.md`.

A missing root-relative document: `MISSING-ROOT-DOC.md`.

A missing sibling link. `docs/BLAS.md` exists and must not satisfy this: [BLAS.md](BLAS.md).

A relative ADR link must not fall through to `docs/adr`: [ADR-001](../adr/001-autodiff-nonnullable-domain.md).

A missing code citation: `NoSuchFileAnyone.cs::Foo`.
