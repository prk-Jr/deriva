## 0003: Documentation and visualization stack

- **Status:** Accepted
- **Date:** 2026-11-28
- **Release:** 0.1

### Context

The PRD specifies VitePress, Vue 3, TypeScript, Markdown and SVG, with Mermaid for static diagrams. It also asks not to introduce an elaborate visualization framework prematurely. Theory lessons need readable mathematical notation.

### Decision

| Package | Version | Purpose |
| --- | --- | --- |
| `vitepress` | 1.6.4 (exact) | Static site generator; latest stable release |
| `vue` | 3.5.45 (exact) | Interactive components. Pinned above VitePress's bundled minimum to pick up the fix for GHSA-g2v6-rqmx-r4w6 (an XSS issue in `@vue/server-renderer` ≤ 3.5.41). 3.5.46 was skipped because it had been published only 8 days before this decision. |
| `markdown-it-mathjax3` | 4.3.2 (exact) | Required by VitePress's built-in `markdown.math` option. Version 5.x replaced its MathJax dependency with less widely used forks, so the long-established 4.3.2 is used instead. |

- **No Mermaid yet.** Release 0.1 has no diagram that needs it, and the plugin adds a large dependency. It will be added when a lesson needs a static diagram.
- **Hand-written SVG in Vue** for the derivative explorer. There is no charting library: the plot needs only a curve, three lines and two points.
- **Explorer maths in a separate module** (`docs/.vitepress/theme/lib/finite-difference.ts`) that mirrors the Rust formulas and validation. It is tested with Node's built-in test runner (`npm test`), so it needs no test-framework dependency. That requires Node ≥ 22.18, which can run TypeScript files directly.
- **Lessons contain complete files, not excerpts.** The learner pastes each file in full; the Rust engine is not stored in the repository. `npm run verify:code` (`docs/scripts/verify-lesson-code.mjs`) extracts every code block titled with a file path into a temporary project. It runs the project's checks and compares every `Output of:` block with real output, so lesson code cannot silently drift. Alternative not chosen: keeping the engine in the repository and importing snippets. That was the first draft, but it conflicts with the goal that the learner writes the engine.
- **Decision records stay in `research/decisions/`** and are included into the site, so each has a single source.
- **`ignoreDeadLinks: false`.** The build fails on links to missing pages.

### Known issues

`npm audit` reports moderate advisories for `esbuild` ≤ 0.24.2 (GHSA-67mh-4wv8-2f99) through `vite` ≤ 6.4.3, which VitePress 1.6.4 depends on. They affect the **local development server** only: a malicious website could read responses from the dev server while it is running. No fix exists within VitePress 1.x. The production build is static HTML and is not affected. Mitigation: the dev server binds to `localhost` by default; do not pass `--host`. Revisit when VitePress 2 is stable.

### Consequences

- VitePress 2 is in alpha (2.0.0-alpha.21 at the time of writing). Migration will be its own task.
- Math renders at build time to SVG/CHTML, so pages need no client-side math library.
