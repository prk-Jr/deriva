# Build & Release

How Deriva is built, checked and released. It is a course, so a "release" is a set of lessons whose acceptance criteria have all been met.

## Release model

Each release delivers one part of the [roadmap](/course/roadmap) (or a slice of one), with its own acceptance criteria. Release 0.1, *Mathematical Foundations*, is current; its checklist and evidence are in `PROJECT_STATUS.md` in the repository.

A release is complete only when:

- its theory and implementation lessons are written and cross-linked,
- the lesson code passes `npm run verify:code`,
- the site builds and every internal link and anchor resolves,
- visualizations work in light and dark themes and at phone width,
- glossary entries and technology decisions are recorded, and
- `PROJECT_STATUS.md` reflects reality, with nothing upcoming presented as done.

## Builds

| What | Command | Output |
| --- | --- | --- |
| Course website | `cargo build-docs` or `cd docs && npm run build` | `docs/.vitepress/dist/`, a static site |
| Full docs pipeline | `scripts/build-docs.sh` | `npm ci`, `npm test`, `npm run build` |
| Lesson code | `cd docs && npm run verify:code` | Pass or fail; nothing written into the repository |
| Your engine | `scripts/check.sh`, created in the lesson | Pass or fail |

## Continuous integration

**Upcoming.** The PRD plans GitHub Actions to run the docs build, the visualization tests and the lesson-code verification on every change. GPU tests will run separately on suitable runners. Until then, the commands above are the release gate and are run by hand.

## Versioning

- Releases are numbered `0.x` until the integrated engine (1.0).
- Upcoming lessons can be renamed or reordered before they are released. Published lessons keep their URLs.
