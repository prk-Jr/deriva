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

Three GitHub Actions workflows run:

| Workflow | When | What it runs |
| --- | --- | --- |
| CI (`ci.yml`) | Every pull request to `main`, pushes to `main`, manual dispatch | Visualization unit tests, the reference-engine check (`npm run reference:check`: `reference-engine/` matches the lessons), the site build and the link check; the reference engine's `scripts/check.sh` on Linux (rustfmt, clippy, every unit, integration and doc test) after checking that `Cargo.lock` matches the manifests; and Playwright browser tests against the build |
| Lesson code (`lessons.yml`) | Every pull request to `main`, pushes to `main`, weekly, manual dispatch | `npm run verify:code` on Linux with current stable Rust: every lesson's rustfmt, clippy and tests, every recorded output, and the same checks at each lesson milestone (`(milestone N)` blocks). A block titled `Output of (macOS): …` depends on the platform (Part I's `sin` table takes its last digits from the system maths library, [Floating-Point Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits)); Linux runs it but compares it exactly only in the weekly macOS job, which never blocks a pull request. The same job then checks the code on practice pages (`npm run verify:practice`). A second job applies every documented checkpoint bug in Parts I–III and checks the failing tests (`npm run checkpoints:check`) |
| Deploy (`docs.yml`) | Pushes to `main`, manual dispatch | The site checks and the reference-engine check again, then GitHub Pages deployment |

The Metal GPU tests are opt-in (`#[ignore]`) and need Apple silicon, so run them by hand on suitable hardware.

## Versioning

- Releases are numbered `0.x` until the integrated engine (1.0).
- Upcoming lessons can be renamed or reordered before they are released. Published lessons keep their URLs.
