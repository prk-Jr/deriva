## 0016: Ship a generated reference engine alongside the course

- **Status:** Accepted; the folder is now `deriva/` and the scripts `product:*` (decision 0019)
- **Release:** After Part VIII
- **Date:** 2026-12-25

### Context

The repository has held only the course. Learners build the engine in their own project, outside the clone ([Numerical Derivatives, Step 0](/course/implementation/01-numerical-derivatives#create-learner-project)). A learner who is stuck, or who wants to check a finished part, has no complete engine to compare against. The root of the repository still held an unused `cargo new` placeholder (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`), which decision 0001 describes as kept "unused".

### Decision

Add `reference-engine/`: the complete workspace at the end of Part VIII, generated from the lessons by `docs/scripts/reference-engine.mjs`. It applies every file block in course order, as `verify-lesson-code.mjs` does; both scripts share `docs/scripts/lesson-files.mjs`. The lessons remain the single source of truth: files in `reference-engine/` are never edited by hand, except its `README.md` and `Cargo.lock`.

- `npm run reference:check` compares the folder with the final state of the lessons using only Node. Pull-request CI and the deployment workflow run it, so a lesson change without regeneration fails before merge. Versions of files that later parts replace are not in the final state; `verify:code` checks those.
- `npm run reference:write` regenerates the folder.
- `npm run reference:snapshot -- --through III --out DIR` writes the project as it stands after a part, because later parts replace earlier files. Snapshots are cumulative; a list with gaps is rejected because it could not build.

Remove the root placeholder. This supersedes the part of decision 0001 that keeps it.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| A separate solutions repository | Keeps answers further away from learners, but nothing keeps it in step with the lessons. |
| A hand-maintained copy | Drifts from the lessons as soon as one of them changes. |
| One stored snapshot per part | Eight overlapping copies of the same files; generated snapshots give the same result on demand. |
| A Git tag per part | Tags point to whole-repository states and would also need regenerating when lessons change. |
| Make the repository root the engine workspace | Mixes the course and the engine in one Cargo workspace, and learners might build inside the clone, which Step 0 avoids. |

### Consequences

Checkpoint answers are one folder away; the folder's README asks learners to build their own engine first. The check needs no Rust in CI, but it confirms only that the folder matches the lessons; building and testing the engine remains `verify:code` and `scripts/check.sh` inside the folder. GitHub's language statistics now count the engine's Rust.
