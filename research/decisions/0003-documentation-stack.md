## 0003: Documentation and visualization stack

- **Status:** Accepted
- **Date:** 2026-11-28
- **Release:** 0.1

### Context

The PRD specifies VitePress, Vue 3, TypeScript, Markdown and SVG, with Mermaid for static diagrams. It also asks not to introduce an elaborate visualization framework prematurely. Theory lessons need readable mathematical notation.

### Decision

| Package | Version | Purpose |
| --- | --- | --- |
| `vitepress` | 1.6.4 (exact) | Static site generator |
| `vue` | 3.5.45 (exact) | Interactive components. The locked server renderer checks attribute names through `@vue/shared` 3.5.45. Its [attribute-name check](https://raw.githubusercontent.com/vuejs/core/v3.5.45/packages/shared/src/domAttrConfig.ts) rejects carriage returns. |
| `markdown-it-mathjax3` | 4.3.2 (exact) | Required by VitePress's built-in `markdown.math` option. The pin uses MathJax 3. |

- **No Mermaid.** The lessons use Markdown, rendered equations, the SVG instruments and, from Part VI, hand-written inline SVG diagrams.
- **Hand-written SVG in Vue** for the derivative explorer. There is no charting library: the plot needs only a curve, three lines and two points.
- **Explorer maths in a separate module** (`docs/.vitepress/theme/lib/finite-difference.ts`) that mirrors the Rust formulas and validation. It is tested with Node's built-in test runner (`npm test`), so it needs no test-framework dependency. The project requires Node ≥ 22.18, the version that enabled type stripping by default on the Node 22 release line.
- **Lessons contain complete files, not excerpts.** The learner pastes each file in full; the Rust engine is not stored in the repository. `npm run verify:code` (`docs/scripts/verify-lesson-code.mjs`) extracts every code block titled with a file path into a temporary project. It runs the selected lessons’ checks and compares their `Output of:` blocks with the captured output. Alternative not chosen: keeping the engine in the repository and importing snippets. That was the first draft, but it conflicts with the goal that the learner writes the engine.
- **Decision records stay in `research/decisions/`** and are included into the site, so each has a single source.
- **`ignoreDeadLinks: false`.** The build fails on links to missing pages.

### Known issues

The lockfile resolves VitePress 1.6.4 through Vite 5.4.21 to esbuild 0.21.5. [GHSA-67mh-4wv8-2f99](https://github.com/evanw/esbuild/security/advisories/GHSA-67mh-4wv8-2f99) concerns esbuild’s own development server, including loopback binding. GitHub Pages serves the static build artifact.

### Consequences

- VitePress 2 is in alpha (2.0.0-alpha.21 at the time of writing). Migration will be its own task.
- The production build renders equations to SVG. The browser receives the rendered markup.
