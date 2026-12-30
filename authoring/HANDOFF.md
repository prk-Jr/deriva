# Deriva — handoff for the next session

**Checkpoint:** 2026-12-30, after Part XII (Training Better Networks: new `sqrt`, `max` and `gather` operations, learning-rate schedules, gradient clipping, dropout with training modes and batch normalization), the Visual Lab learner walkthrough and its fixes (#57), and Part XI (Shipping Deriva: data loading, versioned model files, the `deriva` umbrella crate and the `deriva` command-line program for all three model types), 21 figures for the theory pages of Parts IV–X (#53), and before them Parts IX and X, four Part VIII experiments, GPU backends beyond Metal and the Convolution and Attention Explorers (#45–#52). All twelve parts and the Visual Laboratory's ten instruments are available at [prk-jr.github.io/deriva](https://prk-jr.github.io/deriva/).

This file lets a new Claude Code thread, or OpenAI Codex, continue without the previous conversation. It adds no rules of its own. The guardrails below are collected from `AGENTS.md`, `PRD.md`, `authoring/SPEC.md` and decisions the owner made during the work, with their source given.

## Paste this to start the next session

> Read `AGENTS.md`, `PRD.md`, `PROJECT_STATUS.md`, `authoring/HANDOFF.md` and `authoring/SPEC.md` completely before doing anything. Continue the Deriva course from the checkpoint in `HANDOFF.md`, following its "Remaining work", "How to run the work" and "Review before publishing" sections. Do not commit, push or delete anything outside your own temporary directory unless I ask. Report in the format given in `AGENTS.md`. Stop after each part and give me the report before starting the next.

## 1. State at this checkpoint

Figures measured on the Part XII branch (2026-12-30). Earlier records remain in `PROJECT_STATUS.md`.

| Check | Result |
| --- | --- |
| `cd docs && npm test` | 189 passed, 0 failed |
| Pages build and link check with `DOCS_BASE=/deriva/` | 239 HTML pages, 67,812 checked links, zero problems |
| `npm run test:e2e` (Playwright) | 662 tests listed in 6 files: every built page once in the light theme (status, console, TeX, overflow and axe WCAG 2.2 AA), plus key pages and instruments in both themes |
| `npm run check:external` (weekly CI) | 158 external URLs: 140 ok, 0 broken, 18 refused by publishers (not counted as failures) |
| Learner walkthroughs | Every implementation lesson of Parts I–X, and every practice page, followed literally from an empty folder or a per-part snapshot, including the Metal tests on Apple M3; every command, recorded output and test count matched (fixes in #38 and #39). Part XI had an independent review that re-ran its commands and outputs, but no separate learner walkthrough yet |
| Cumulative I–XII replay (`verify:code`, macOS, 2026-12-30) | 69 lesson files, 93 final outputs and 26 milestone outputs matched; Linux CI runs the same replay and compares every output not marked `Output of (macOS)` |
| `verify:practice` | 17 practice pages with code verified |
| Apple M3 Metal (2026-12-02 record) | 422 workspace tests passed with ignored tests enabled, including the Part VI–VIII hardware cases |
| Curriculum | 199 of 199 items available, in twelve parts |

Environment: macOS on Apple Silicon, Rust 1.99.1 and Node 24 locally; Ubuntu runners and Node 22 in GitHub Actions.

Changes reach `main` only through pull requests with signed commits; the owner merges them.

### Continuous integration and branch protection

| Workflow | Job | When | What it runs |
| --- | --- | --- | --- |
| `ci.yml` | Site | pull requests and pushes to `main` | `npm test`, `product:check`, build with `DOCS_BASE=/deriva/`, `check:links` |
| `ci.yml` | Engine (fmt, clippy, tests) | pull requests and pushes to `main` | `cargo fetch --locked`, then `deriva/scripts/check.sh` |
| `ci.yml` | Browser tests | pull requests and pushes to `main` | Playwright and axe suites in `docs/tests/e2e/` against the built site, including `every-page.spec.ts` |
| `lessons.yml` | Verify lesson code (all parts) | pull requests, pushes to `main`, weekly and manual runs | `verify:code` for Parts I–XII on Linux, then `verify:practice` |
| `lessons.yml` | Verify checkpoint bugs (Parts I–III) | pull requests, pushes to `main`, weekly and manual runs | `checkpoints:check` |
| `lessons.yml` | Verify lesson code on macOS (weekly) | schedule or manual dispatch | `verify:code`, comparing the `Output of (macOS):` blocks too |
| `docs.yml` | build and deploy | pushes to `main` | `npm test`, `product:check`, build, link check, GitHub Pages deployment |
| `gpu.yml` | GPU tests on lavapipe (Vulkan on the CPU) | pull requests and pushes that touch `deriva/` | the opt-in GPU tests of `deriva-gpu` and `deriva-engine` on Mesa's software Vulkan driver (not a required check) |
| `release.yml` | Build ×5, then Draft the GitHub release | `v*` tags; pull requests that change the release files (build, test and smoke only) | `deriva-cli` for macOS arm64/x86-64, Linux x86-64/arm64 and Windows; the `deriva-io`, `deriva` and `deriva-cli` tests on each; a smoke test of each packed archive; on a tag, a **draft** release with `SHA256SUMS` for the owner to publish (decision 0024; not a required check) |
| `links.yml` | Check external links | weekly (Mondays) and manual dispatch | `check:external`; refused, down or unreachable sites are listed but do not fail the run |

`main` requires the Site, Browser tests, Engine and Verify lesson code (all parts) checks, with the branch up to date before merging; force pushes and deletion are blocked. `lessons.yml` cancels an older run on the same ref, so a manual dispatch on `main` cancels a push run that is still going. GitHub's macOS runners sometimes fail with "job was not acquired"; re-run the job.

What exists:

- `docs/`: the site. The course is in `docs/course/` (Part I at `theory/`, `implementation/`, `practice/`; Parts II–XII at `part-2/` through `part-12/`). The Visual Lab is in `docs/visual-lab/` with components in `docs/.vitepress/theme/`.
- `docs/.vitepress/curriculum.ts`: the single source for sidebar, roadmap and progress pages. An item with a `link` is available; without one it is Upcoming.
- `docs/scripts/lesson-files.mjs`: the shared parser for lesson file blocks, output blocks and milestones (`lessonPlan`, `finalFiles`).
- `docs/scripts/verify-lesson-code.mjs` (`verify:code`): extracts every complete file from the implementation lessons, in course order, into one temporary project; runs the checks after each lesson and at each milestone; diffs every `Output of:` block.
- `docs/scripts/verify-practice.mjs` (`verify:practice`): builds each practice page's acceptance tests, solutions and experiments on the lessons through its part.
- `docs/scripts/checkpoint-bugs.mjs` with `checkpoint-bugs.json` (`checkpoints:check`, `checkpoints:record`): applies each documented Part I–III debugging change and checks which tests fail.
- `docs/scripts/product.mjs` (`product:check`, `product:write`, `product:snapshot`): keeps the product, `deriva/`, equal to the lessons.
- `docs/scripts/check-links.mjs`: links, anchors and static files in a built site.
- `docs/scripts/check-external-links.mjs` (`check:external`): every external URL and `#anchor` in the Markdown, weekly in `links.yml`.
- `docs/tests/e2e/`: Playwright smoke, lab-control, progress, accessibility (axe), embedded-instrument and every-page tests. `E2E_PORT` (default 4173) lets two runs share a machine.
- `docs/glossary/`: five section pages (`a-c` … `s-z`); the index redirects old `/glossary/#term` links.
- `research/decisions/0001–0025`: decision records.
- `.github/release/`: the release archive README, release notes template, smoke test and third-party licence script used by `release.yml`.
- Part IV evidence: `authoring/work/additions/part-4/{COMPLETION,REPORT,REVIEW,implementation-evidence,mutation-evidence,coordinator-evidence}.md` plus raw captures (git-ignored). Preserve these for the final review.
- Part V evidence: `authoring/work/additions/part-5/` includes completion/review, runtime/mutation logs, benchmark raw/derived data and explicit source/binary provenance limitations (git-ignored). Preserve it.
- Part VI evidence is retained locally in the ignored authoring scratch directory. The public findings page records the tested Metal stack and measured results.
- Part VII author, reviewer, timing and checkpoint evidence is retained locally in the ignored authoring scratch directory.
- Part VIII experiment, review and publication evidence is retained locally. The CPU experiment links to its public raw output.
- `authoring/`: everything needed to continue (below).
- Deriva is the product, and the course teaches people to build it. The learner builds their own copy from the lessons in their own project. The product, `deriva/`, is **generated** from the lessons (decisions 0016 and 0019); after changing any lesson file block, run `npm run product:write` and commit the result, or CI and the deployment workflow fail at `product:check`.

## 2. Guardrails (all pre-existing)

From the owner, during this work:

1. The repository holds the **course**, not the engine. Lessons give **complete files** to paste, never fragments.
2. **Theory** explains every concept, including what each thing is called and why, and every Rust or library primitive before use.
3. **Implementation**, for every file: why it exists; the primitives used and why; simpler alternatives and why they were rejected; how to run it; its exact output.
4. Each part has Theory, Implementation, Practice & Experiments, and a Checkpoint (explain, implement, debug, justify). Part VIII has research groups instead.
5. The sidebar shows the whole roadmap; unwritten items are Upcoming. Progress is marked only by the learner and shown without percentages.
6. Run docs with `cargo run-docs` / `cargo build-docs` from the repository root.

From `AGENTS.md` and `PRD.md`:

7. Never invent test results, outputs, timings, measurements or citations. Never claim a command succeeded without running it. Never present unverified code as tested.
8. Explain every dependency before introducing it. Prefer minimal dependencies. No Rayon, GPU libraries or BLAS without a justified milestone (Parts V and VI are that milestone).
9. Correctness before optimisation. No performance claims without measurement.
10. Record significant decisions in `research/decisions/`. Update `PROJECT_STATUS.md` when work is completed. Report in the `AGENTS.md` completion format.
11. Ask before irreversible architectural decisions.

From `authoring/SPEC.md` (its addendum lists what went wrong in waves 1–2):

12. NaN stays visible in values **and** gradients; test both.
13. Mutation-test new code: introduce one deliberate bug at a time and check a test fails.
14. Explicit heading ids must be unique on a page and differ from the H1's automatic slug.
15. No timings in `Output of:` blocks. Report repeated timings with their spread.
16. Cite only sources you checked.

Operational rules from the owner:

17. No commits or pushes unless asked.
18. Do not stop or kill processes by name pattern (`pkill -f vitepress` once stopped the owner's server). Stop only processes you started.
19. Do not delete files outside your own temporary directory.
20. No personal data in network requests.

## 3. Remaining work

### 3.1 Course publication checkpoint

All 11 Part VIII manifest pages are available. Its experiments keep the current CPU policy and CPU training in place. The Metal addition follows the existing checked forward boundary. See [decision 0015](../research/decisions/0015-research-kernel-experiments.md).

**Part IV is complete.** Its eight implementation lessons contain the verified source. The original neural network prototype is in a local, unpublished archive. The twenty manifest pages, 55 glossary terms, references and decision 0010 are merged. Independent review found boundary, coverage, teaching and rendering issues that the authors repaired.

**Part V is complete.** Its nineteen course pages and the benchmarking workshop, 67 glossary terms, references and decision 0011 are merged. The five implementation lessons contain the verified CPU source (22 complete learner files). The original CPU prototype is in a local, unpublished archive. Runtime Rayon 1.12.0 and dev-only Criterion 0.7.0 are pinned and explained. The CPU kernels operate on plain tensors. The benchmarks are exploratory and describe a limited timing campaign.

**Part VI is complete.** The six complete-file implementation lessons are the maintained source for the learner's `deriva-gpu`. The original prototypes and probe are in a local, unpublished archive. The tested path is native Metal, with checked f32 transfers and forward kernels.

**Part VII is complete.** The forward graph runs supported operations over the CPU reference, Part V kernels or checked Metal `f32` kernels. CPU `f64` training dispatch selects only the forward matmul and both backward products. Model archives contain the architecture and parameters. A fresh optimizer starts a different continuation in the demonstrated Adam fixture. See [decision 0014](../research/decisions/0014-systems-execution.md).

**Part XI is complete.** It turns the course's engine into a usable product: four theory pages (crates and API surfaces, command-line programs, file formats and versioning, loading and validating data), five implementation lessons and practice pages. It adds three crates, so the product has twelve: `deriva-io` (CSV, image and text loaders, and a versioned `DRVAIO` model container), `deriva` (an umbrella crate with a prelude) and `deriva-cli` (the `deriva` binary with `train-tabular`, `predict-tabular`, `make-shapes`, `train-images`, `predict-images`, `train-text`, `generate` and `inspect`; exit codes 0, 1 and 2). Model files are size-checked and their shapes capped before anything is allocated. An independent review found nine problems, including a training run piped to `head` that exited 0 without saving its model; all nine were fixed in the lessons and re-verified. See [decision 0023](../research/decisions/0023-shipping-deriva.md).

**Part XII is complete.** Five theory pages, six implementation lessons and practice pages. Its first lesson reprints `deriva-tensor`'s `ops.rs`, `autograd.rs` and `backward.rs` from Part VII with additions only (`sqrt`, `maximum`, `max_axis`, `gather`, `scatter_add`, `Var::set_grad`); this is the first part since Part VII to replace tensor files, approved by the owner. The new crate `deriva-train` adds schedules (applied by rescaling each optimizer step, so no Part IV file changes), global-norm clipping, a shared training/evaluation mode, inverted dropout and batch normalization; the umbrella crate exports it. Its experiments each reproduce the earlier part's published numbers before comparing anything. See [decision 0025](../research/decisions/0025-training-better-networks.md).

**Implementation depth.** Explain the reasons for each file's primitives and libraries and give concrete trade-offs for alternatives. The 13 audited Part IV/V implementation lessons have been revised to the Part VI standard. The independent review checked all 66 complete-file appearances and verified all 105 fences against originals authenticated by the archived SHA-256 manifest.

### 3.2 Fact-check (completed)

The whole-course pass checked citations, historical dates and names, mathematics, standards, pinned API behavior and the scope of hardware observations. It verified the Rosenbrock and Part III bibliography records and rechecked Part II’s four DOI citations. Work that exceeded the primary evidence was narrowed or removed.

The ignored `authoring/work/fact-check/` directory contains `LEDGER.tsv` with 3,590 claim rows, `CORRECTIONS.tsv` with their exact edits and sources, and `REVIEW.md` with the independent review. The reviewers checked all 327 changed-claim rows and 336 confirmed rows using seed `20261201`. The two owner-approved changes inside fenced blocks affect Rust comments only. The preservation check matched every other fence and all explicit heading IDs against the Part VIII release. The fresh cumulative replay matched 40 recorded outputs across 43 lessons.

### 3.3 Facts the remaining parts must handle

Measured with the archived probe at the original checkpoint and reproduced twice for Part VI on Apple M3 Metal with wgpu 30.0.2:

- GPU compute runs (Metal backend, integrated GPU). Timestamp queries and subgroups are supported. **`f64` is not supported**, so GPU results are `f32`.
- In WGSL on this backend, **`tanh(x)` returned NaN for x = 50, 88, 100, 1e30 and infinity** (expected about 1). Implement tanh stably (for example via `exp(-2|x|)`) and test large inputs.
- **`select(0.0, 1.0, v != v)` returned 0 for NaN**, so this shader-side predicate cannot validate NaN inputs on the tested stack. The output alone does not identify a compiler optimization. Part VI checks inputs on the CPU.
- **`max(NaN, 0.0)` returned 0** in the shader. This is the same NaN-swallowing trap fixed in Parts II and III.

Part III (`deriva-tensor`):

- `Var::relu` gives a NaN gradient for NaN input, and an infinite incoming gradient on an inactive unit now gives NaN.
- The API summary is in `authoring/reference/part-3-tensor-api.md`.

The homepage has a pre-existing VitePress 1.6.4 hydration-style warning: `VPHomeContent.vue` initializes window width to 0 on the server, while the client adds `--vp-offset`. The same warning reproduces in the earlier build before the availability edits; HTTP 200 and no overflow. Part IV–VI page checks pass without warnings. This is a follow-up site issue, not an unverified lesson in these parts.

### 3.4 Open issues needing an owner decision

| Issue | Where | Options |
| --- | --- | --- |
| Decision 0007 is "Accepted (pending owner review)" | `research/decisions/0007-scalar-autograd-graph.md` | Approve, or change the autograd design (Rc nodes vs arena) |
| The PRD was renamed `intial-prd.md` → `PRD.md` | repository root | Keep or revert |
| Very deep graphs overflow the stack on drop (Parts II and III, documented) | engine code | Iterative `Drop`, as a lesson or experiment |

## 4. How to run the work

Each part goes through one pipeline. With a single agent (Codex or one thread), run the stages in order. With parallel workers (Claude subagents), run independent parts at the same time. Every published part must pass stage C, run by someone other than its author.

```text
A. Author  ──►  B. Self-check  ──►  C. Independent review  ──►  D. Fix  ──►  E. Publish  ──►  F. Status
                                         ▲                       │
                                         └───── re-review ◄──────┘
```

**Order and parallelism.** All eight parts are published, the whole-course fact-check was re-audited, and the owner’s P1 and P2 findings were addressed in separate releases. Keep CPU and GPU numerical policies explicit. Hold heavy compilation, testing and site work during controlled timing windows.

**A. Author.** Work from `authoring/SPEC.md`, including the addendum, with this brief per part. Use the manifest entries for the part and the part-specific notes in 3.1 and 3.3. Hand-off files go to `authoring/work/additions/part-N/`, ending with `REPORT.md`.

**B. Self-check (author).**

```bash
cd docs
VERIFY_TARGET_DIR="$TMPDIR/deriva-target-partN" npm run verify:code -- --parts I,II,III,<N>
npm test
# one-time: playwright-core next to a copy of the page checker (ES modules ignore NODE_PATH)
mkdir -p "$TMPDIR/pw" && (cd "$TMPDIR/pw" && npm init -y >/dev/null && npm i playwright-core@1.64.1) && cp ../authoring/tools/check-pages.mjs "$TMPDIR/pw/"
CHECK_PAGES="$TMPDIR/pw/check-pages.mjs" ../authoring/tools/sitecheck.sh "$TMPDIR/deriva-site-partN" 4400 "<other unfinished part dirs>" <routes of your pages>
npm run verify:practice          # practice pages on the lessons through their part
npm run product:write            # after any lesson file block changes; commit deriva/
npm run checkpoints:check        # if Part I–III tests or checkpoint bugs changed
DOCS_BASE=/deriva/ npm run build && DOCS_BASE=/deriva/ npm run check:links && npm run test:e2e
```

Mutation-test the part's code (SPEC addendum 2) and list survivors with reasons.

**C. Independent review.** A different agent or session reviews; the author never reviews itself. It receives the part's pages and code, not the author's conclusions.

1. Re-run `verify:code` with a **fresh** target directory. A reused target directory once served a stale binary.
2. Mutate the derivative rules, backward pass, validation and NaN handling. Every survivor must be either equivalent (explained) or given a test.
3. Probe edge cases: NaN, ±∞, `-0.0`, empty tensors, overflow, broadcast shapes, and gradients against finite differences on non-trivial shapes.
4. Check claims against code: counts, test names and quoted outputs; "exact", "identical" and "faster" claims; tolerances.
5. Run `sitecheck.sh` and look at screenshots of visual components. Check light and dark themes, phone width, and that pages without `.vp-doc` are not silently skipped.
6. Check that the teaching matches the owner's requirements (guardrails 1–4): primitives explained before use, alternatives with reasons, complete files, how to run, exact output.

Report defects to the author, with the input that reproduces each one.

**D. Fix.** The author fixes, re-runs B, and states what changed. The reviewer re-checks only what changed, plus the cumulative verify.

**E. Publish** (coordinator, after review passes):

```bash
python3 authoring/tools/merge_glossary.py authoring/work/additions/part-N/glossary.md
python3 authoring/tools/publish.py <PART> <next ADR number> <slug> --dry-run   # read the plan
python3 authoring/tools/publish.py <PART> <next ADR number> <slug>
cd docs && node -e "import('./.vitepress/curriculum.ts')" && npm run build && npm run check:links
```

`publish.py` is **not idempotent**: run it once per part and review the diff. It refuses to re-link a part that is already published. Extra pages not in the manifest (for example Part III's `10-tensor-differentiation.md`) must be added to `curriculum.ts` by hand.

**F. Status.** Update `PROJECT_STATUS.md` (checklist, evidence and known limits) and this file's section 1.

### Tool notes (learned the hard way)

- `verify:code` reads `VERIFY_TARGET_DIR` and `VERIFY_KEEP=1`. Use one target directory per worker, outside the repository.
- In zsh, unquoted `$VAR` is not split into words. Run route lists through `bash` (as `sitecheck.sh` does).
- `sitecheck.sh` fails loudly if the page checker cannot run or checks fewer pages than requested. An earlier version printed a page count even when the checker crashed, so treat any silent "pass" with suspicion.
- Never build the site inside `docs/` while others are writing; use `sitecheck.sh`, which builds a copy.
- VitePress shows a code-block title only inside `::: code-group`; the verifier relies on those titles.
- Long tab titles and wide inline maths are now contained by `docs/.vitepress/theme/style.css`. Do not shorten verifier titles to avoid overflow.
- API usage limits can stop agents mid-task. Their work up to that point is kept on disk, so check it before restarting.
- Keep agent worktrees under `.claude/worktrees/` in the repository (excluded in `.git/info/exclude`) and have agents make local checkpoint commits as they go. A cleanup of the session's temporary folder once deleted two finished, uncommitted instruments, and the Part IX and X reference hand-offs had to be rebuilt from the published pages. Squash or re-sign checkpoint commits before pushing.
- Integrate branches with `main` by merge commits, not rebases (owner's preference).
- Give every snapshot, worktree and `verify:code` run its own Cargo target directory. Sharing one across different snapshots served a stale crate and produced "method not found" errors.
- A rebase drops commit signatures. Re-sign with `git commit --amend --no-edit -S` (or `git rebase --exec 'git commit --amend --no-edit -S'`) before pushing. Local `git log --show-signature` reports an unknown signer unless `gpg.ssh.allowedSignersFile` is set; GitHub still verifies it.
- When the same path appears twice in one lesson (milestones, or a later lesson replacing a file), the last block wins. Never write blocks to disk keyed by path alone when editing pages with scripts, or one version overwrites the other.
- Parallel `npm run test:e2e` runs need different `E2E_PORT` values.

- Check the active Node version: starting a tool shell in `docs/` can select old Node20 even when the root shell selects24. Use the documented minimum or newer explicitly.
- If the registry is unreachable but sources are already cached, `CARGO_NET_OFFLINE=true` avoids false DNS failures. It cannot fetch dependencies on a clean machine. A failed Cargo exit is not a mutation kill: require compiled test execution and actual named failed tests.
- For future timing work, retain the exact compiled artifact/hash before any smoke rebuild overwrites its path. Part V preserves computational source/config/raw data but explicitly lacks the original timed-byte hash. Criterion analysis time is separate from its per-case measurement window.

## 5. Definition of done for a part

All of these, with evidence in the report:

- [ ] Every manifest page for the part exists; extra pages are listed.
- [ ] `verify:code --parts I,…,N` passes from a fresh target directory.
- [ ] Mutation results reported; survivors explained or tested.
- [ ] Independent review (stage C) done, and its defects fixed and re-checked.
- [ ] `npm test`, the site build, `check:links` and `test:e2e` pass with the part published.
- [ ] `verify:practice` passes; `product:write` has been run and `deriva/` committed; `checkpoints:check` passes if checkpoint tests changed.
- [ ] Every page passes `check-pages.mjs` at 375 px.
- [ ] Glossary, references, decisions and findings merged.
- [ ] `PROJECT_STATUS.md` updated; nothing Upcoming presented as done.

## 6. End-to-end review and deferred P3 estimates

The owner’s findings and release reports are retained locally under `authoring/work/e2e-review/`. Batch 3a covered the short P3 items and documented the Part IV dataset-copy and confusion-matrix limits. Batch 3b covered Part VI GPU readability, including the four diagrams, the WGSL annotation and the implementation tables. The items below remain deferred. Closed on 2026-12-26: the kernel-selection output (it is in Part VIII) is saved as `.txt` with a filter hint (#23); Part III checkpoint bugs B, D and E were replaced and the spoiler removed (#24); the Lab's tanh-neuron snapshot uses the lesson's numbers (#25); Part V's parallel test primitives moved to Rayon §5 (#26); Part V theory has compiled snippets for scoped threads, mutex guards, atomics, `par_chunks_mut().zip()`, `install` and `map_init`, and the testing-strategy page covers concurrency and determinism (#27); Part III theory has figures for axis reductions, the matrix product and the worked autograd graph, with a note linking the Part II graph instruments.

| Remaining P3 item | Estimated size and risk |
| --- | --- |
| Fact-check ledger source and line hygiene | 1–2 days, medium audit risk because baseline line numbers and indirect citations need distinct treatment. |
