## 0013: GitHub Pages project deployment and browser-local progress

- **Status:** Accepted
- **Date:** 2026-11-30

### Context

The public course is a static VitePress site. GitHub Pages serves the project at `https://<owner>.github.io/deriva/`, while local development normally starts at `http://localhost:5173/`. The learner explicitly marks their own progress and can carry those marks to another browser.

### Decision

Use `DOCS_BASE` for the site base, with `/` as the default. Build with `DOCS_BASE=/deriva/` in the GitHub Actions workflow. VitePress rewrites Markdown links and the default theme logo. Custom component links and snapshot requests use `withBase`. The configured favicon uses the same base during HTML generation. Check page links, anchors and assets against the deployed prefix before uploading the artifact.

Keep the existing versioned localStorage key and store base-free curriculum paths. Normalize VitePress routes before the lesson lookup. JSON import accepts a list of available lesson paths and merges validated completions with local marks. Export writes a JSON list that the learner can copy between browser origins.

Run the Node tests and build in a read-only checkout job. Grant the deployment job Pages write and OIDC permissions and send it the verified artifact. Pin the official actions to full commit SHAs. The Pages job exercises the static course site. Rust lesson replays and opt-in GPU checks run separately.

### Alternatives

A custom domain could serve the course at `/` but would add DNS and certificate setup. A hosted progress service could sync changes automatically but would add an account, server and data retention policy. The project site and a user-managed JSON file meet the current publishing and portability requirements.

### Consequences

The repository owner selects **GitHub Actions** under **Settings → Pages → Source**. To inspect the production URL structure locally, use `DOCS_BASE=/deriva/` for the build, link check and preview and open `http://localhost:4173/deriva/`. LocalStorage belongs to the origin, so moving between the local preview and the public origin uses the JSON transfer.
