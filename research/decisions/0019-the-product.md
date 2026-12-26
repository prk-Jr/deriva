## 0019: Present the engine as the product the course builds

- **Status:** Accepted
- **Release:** After Part VIII
- **Date:** 2026-12-26
- **Supersedes:** the naming and framing of decision 0016; its generation mechanism is kept

### Context

Decision 0016 added the finished engine as `reference-engine/`, "for comparison". The name made it sound like an answer key beside the course. The owner's view is the other way round: Deriva is a product, and the course teaches people to build it. A learner should see, from the repository root, the thing they are building.

### Decision

- The folder is renamed `deriva/`, the product's own name. Its README describes the product first (what it does, its crates, how to run it), then how to build it yourself with the course, then the maintenance rule.
- The npm scripts become `product:check`, `product:write` and `product:snapshot`; the script is `docs/scripts/product.mjs`, and `PRODUCT_DIR` overrides the folder for tests. Course pages, the README, `AGENTS.md`, the handoff and the workshop pages call it the product.
- The lessons remain the source of truth, and the product is still generated from them. The product and the course cannot drift apart: pull-request CI and deployment still fail when the folder differs from the lessons.
- The required CI check keeps its name, `Engine (fmt, clippy, tests)`, so branch protection is unchanged.

### Alternatives considered

| Alternative | Why not |
| --- | --- |
| Make the product the source of truth and check lessons against it | Edits would start in the product, and every lesson change would need a matching product change checked file by file; generating the product from the lessons gives the same guarantee with one source. Possible later if the product grows beyond the course. |
| Keep the folder name and change only the wording | A folder called `reference-engine/` keeps telling readers it is an answer key. |
| `engine/` or `product/` | `deriva/` names the product itself, which is what a learner builds in their own project too. |

### Consequences

Links to `reference-engine/` in older pull requests and in dated sections of `PROJECT_STATUS.md` keep the old name, as historical records. Contributors run `npm run product:write` after changing lesson code.
