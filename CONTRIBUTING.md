# Contributing to Deriva

Deriva is first a learning project. A contribution is judged on whether it helps someone understand, not only on whether it works.

## Before you start

- Read the relevant sections of [PRD.md](PRD.md) and the current [PROJECT_STATUS.md](PROJECT_STATUS.md).
- Do not implement features from a later release. The roadmap order is deliberate.
- Discuss any new dependency first, and record the reason in `research/decisions/`.

## Every change that adds a concept

- **Theory and implementation tracks.** A new concept needs a theory lesson and, where code is involved, an implementation lesson. Each links to the other.
- **Glossary.** Add every new term to `docs/glossary/index.md`, with its definition, intuition, mathematical and programming meaning, related terms and the lesson that introduces it.
- **Complete files.** Implementation lessons give whole files, not fragments. Each comes with: why it exists, the primitives it uses and why, the alternatives rejected, how to run it, and its real output.
- **Runnable example.** Each implementation milestone includes at least one example under `examples/` in the lesson.
- **Tests.** Lesson code includes unit tests in `#[cfg(test)]` modules and integration tests in `crates/<crate>/tests/`. Numerical code needs correctness checks against known answers.
- **Honest output.** Paste real command output into lessons. Never label unverified code as tested.

## Checks

Run both before submitting:

```bash
scripts/build-docs.sh            # npm ci, npm test, npm run build
cd docs && npm run verify:code   # lesson Rust code compiles, passes checks, output matches
```

## Style

- Rust (in lessons): `rustfmt` defaults; clippy warnings are errors; every public item is documented; no `unsafe`.
- Errors: return `Result` with a typed error rather than panicking or returning `NaN`.
- Docs: introduce a symbol before using it; intuition first, then formal notation.
- Commits: `<type>: <description>`, where type is one of `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`.
