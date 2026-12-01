# Build & Release

How Deriva is built, checked and released. It is a course, so a "release" is a set of lessons whose acceptance criteria have all been met.

## Release model

Each release delivers one part of the [roadmap](/course/roadmap) (or a slice of one), with its own acceptance criteria. Release 0.1 covered *Mathematical Foundations*. The published course now includes Parts I–VIII. `PROJECT_STATUS.md` records the checklist and evidence for each milestone.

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

GitHub Actions runs the browser-math tests, builds the site and checks internal links on pushes to `main` and on manual dispatch. A successful build proceeds to GitHub Pages deployment. Run lesson-code verification separately, and run the opt-in Metal tests on suitable hardware.

## Versioning

- Releases are numbered `0.x` until the integrated engine (1.0).
- Upcoming lessons can be renamed or reordered before they are released. Published lessons keep their URLs.
