# Deriva — handoff for the next session

**Checkpoint:** 2026-12-01, after the end-to-end review corrections. All eight parts and the Visual Laboratory are available at [prk-jr.github.io/deriva](https://prk-jr.github.io/deriva/). P3 estimates are recorded below for the owner to prioritize.

This file lets a new Claude Code thread, or OpenAI Codex, continue without the previous conversation. It adds no rules of its own. The guardrails below are collected from `AGENTS.md`, `PRD.md`, `authoring/SPEC.md` and decisions the owner made during the work, with their source given.

## Paste this to start the next session

> Read `AGENTS.md`, `PRD.md`, `PROJECT_STATUS.md`, `authoring/HANDOFF.md` and `authoring/SPEC.md` completely before doing anything. Continue the Deriva course from the checkpoint in `HANDOFF.md`, following its "Remaining work", "How to run the work" and "Review before publishing" sections. Do not commit, push or delete anything outside your own temporary directory unless I ask. Report in the format given in `AGENTS.md`. Stop after each part and give me the report before starting the next.

## 1. State at this checkpoint

The current figures were measured during the end-to-end corrections. Earlier records remain in `PROJECT_STATUS.md`.

| Check | Result |
| --- | --- |
| `cd docs && npm test` | 85 passed, 0 failed |
| Pages build and link check with `DOCS_BASE=/deriva/` | 171 HTML pages, 36,967 checked links, zero problems |
| Final cumulative I–VIII replay | 43 lessons passed, 40 outputs matched |
| Apple M3 Metal | 422 workspace tests passed with ignored tests enabled, including the Part VI–VIII hardware cases |
| Phone-width Chrome | 47 changed routes passed for Batch 1 and 93 for Batch 2 at 375 px |
| Curriculum | 138 of 138 items available |

Environment: macOS on Apple Silicon, Rust 1.99.1, Node 24.12.0 for the local correction pass and Node 22 in Pages CI.

The release commits are signed on the public repository's `main` branch. The owner’s P1 and P2 findings were published in separate releases.

What exists:

- `docs/`: the site. The course is in `docs/course/` (Part I at `theory/`, `implementation/`, `practice/`; Parts II–VIII at `part-2/` through `part-8/`). The Visual Lab is in `docs/visual-lab/` with components in `docs/.vitepress/theme/`.
- `docs/.vitepress/curriculum.ts`: the single source for sidebar, roadmap and progress pages. An item with a `link` is available; without one it is Upcoming.
- `docs/scripts/verify-lesson-code.mjs`: extracts every complete file from the implementation lessons, in course order, into one temporary project; runs the checks after each lesson; diffs every `Output of:` block.
- `docs/scripts/check-links.mjs`: links, anchors and static files in a built site.
- `research/decisions/0001–0015`: decision records.
- Part IV evidence: `authoring/work/additions/part-4/{COMPLETION,REPORT,REVIEW,implementation-evidence,mutation-evidence,coordinator-evidence}.md` plus raw captures (git-ignored). Preserve these for the final review.
- Part V evidence: `authoring/work/additions/part-5/` includes completion/review, runtime/mutation logs, benchmark raw/derived data and explicit source/binary provenance limitations (git-ignored). Preserve it.
- Part VI evidence is retained locally in the ignored authoring scratch directory. The public findings page records the tested Metal stack and measured results.
- Part VII author, reviewer, timing and checkpoint evidence is retained locally in the ignored authoring scratch directory.
- Part VIII experiment, review and publication evidence is retained locally. The CPU experiment links to its public raw output.
- `authoring/`: everything needed to continue (below).
- The engine itself is **not** in the repository, by the owner's decision. `Cargo.toml` and `src/lib.rs` are the original `cargo new` scaffold; the learner builds the engine from the lessons.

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
| `ln(x)` for x < 0: value NaN but gradient finite (e.g. −1 at −1) | Both engines: Part II `op.rs`, Part III `backward.rs` | Make the gradient NaN in both, with tests and text; affects quoted outputs and checkpoint bug counts |
| The PRD was renamed `intial-prd.md` → `PRD.md` | repository root | Keep or revert |
| `src/` and `Cargo.toml` were recreated from the scaffold contents after an early deletion; there was no commit to compare against | repository root | Compare with a fresh `cargo new --lib deriva` if it matters |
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

- Check the active Node version: starting a tool shell in `docs/` can select old Node20 even when the root shell selects24. Use the documented minimum or newer explicitly.
- If the registry is unreachable but sources are already cached, `CARGO_NET_OFFLINE=true` avoids false DNS failures. It cannot fetch dependencies on a clean machine. A failed Cargo exit is not a mutation kill: require compiled test execution and actual named failed tests.
- For future timing work, retain the exact compiled artifact/hash before any smoke rebuild overwrites its path. Part V preserves computational source/config/raw data but explicitly lacks the original timed-byte hash. Criterion analysis time is separate from its per-case measurement window.

## 5. Definition of done for a part

All of these, with evidence in the report:

- [ ] Every manifest page for the part exists; extra pages are listed.
- [ ] `verify:code --parts I,…,N` passes from a fresh target directory.
- [ ] Mutation results reported; survivors explained or tested.
- [ ] Independent review (stage C) done, and its defects fixed and re-checked.
- [ ] `npm test`, the site build and `check:links` pass with the part published.
- [ ] Every page passes `check-pages.mjs` at 375 px.
- [ ] Glossary, references, decisions and findings merged.
- [ ] `PROJECT_STATUS.md` updated; nothing Upcoming presented as done.

## 6. End-to-end review and deferred P3 estimates

The owner’s findings and both batch reports are retained locally under `authoring/work/e2e-review/`. P3 remains deferred. The estimates below include verification effort and identify the main risk for each item.

| P3 item | Estimated size and risk |
| --- | --- |
| Part VI annotated WGSL kernel | 2–4 hours, medium risk of introducing a shader example that teaches unsafe tail or barrier behavior. |
| Part VI grid, workgroup and ID diagram | 2–3 hours, low risk if the example maps each index by hand. |
| Part VI upload, submit and readback diagram | 3–5 hours, medium risk of conflating queue completion, mapping and host access. |
| Part VI reduction and tile-loop diagrams | 4–6 hours, medium risk of showing the wrong active lanes or barrier placement. |
| Part VI range derivation table, worked chain and collapsible proof | 3–5 hours, medium risk of mixing the observed value with its conservative carried bound. |
| Part VI ceiling division, overflow and conversion explanation | 2–3 hours, low risk with worked `u32` limits and checked conversion. |
| Part VI split Rust errors from wgpu error reporting | 1–2 hours, low risk with the existing physical validation evidence. |
| Part VI primitive tables and relocation of implementation-specific text | 4–6 hours, medium risk of breaking explanation links or moving prerequisites too late. |
| Part V short snippets for scoped threads, mutexes, atomics and Rayon | 4–6 hours, medium risk because each snippet needs to compile and preserve its synchronization contract. |
| Part V move the test toolkit after its prerequisites | 2–3 hours, low risk of broken lesson anchors and misplaced dependencies. |
| Part V cache inspection commands and typical line sizes | 1–2 hours, low risk if OS commands and hardware examples are distinguished. |
| Part III reduction, matrix and autograd visuals | 1–2 days, medium risk of visual mappings disagreeing with tensor shapes or gradient order. |
| Part III checkpoint replacement bugs and spoiler removal | 4–8 hours, medium risk because each bug needs a distinct failing diagnostic and verified answer. |
| Part IV dataset subset copy cost or contiguous slice change | 1–2 hours to document the cost, or 4–6 hours for a code change with tests. Medium risk of changing logical row order or handling of views. |
| Part IV checked confusion-matrix allocation | 2–4 hours, medium risk because overflow and allocation errors should remain distinguishable. |
| Part VII model save restriction | 30–60 minutes, low risk if the text follows the actual construction and save API. |
| Part VII worker-limit wording | 30 minutes, low risk. Check the command and fixture rather than inferring core placement. |
| Part VII duplicate practice title | 1–2 hours, low risk if the route and saved progress key stay stable. |
| Part VII kernel-selection output format | 2–4 hours, medium risk if consumers assume the current mixed format. |
| Part I checkpoint numbering | 30–60 minutes, low risk of mismatched answer numbers. |
| Part I gradient-descent validation order | 30–60 minutes, low risk with direct code comparison. |
| Part I `signum(0.0)` note | 30 minutes, low risk after verifying signed-zero behavior. |
| Part I exercise evaluation point | 30 minutes, low risk after recomputing the answer at `x = 1`. |
| Part I use or remove the order-of-accuracy term | 30–60 minutes, low risk of leaving a glossary link without context. |
| Part I “del” terminology | 30 minutes, low risk with a primary notation source. |
| Part II finite-difference threshold wording | 30–60 minutes, low risk if tied to the actual experiment. |
| Part II tanh-neuron Lab numbers | 1–3 hours, medium risk of mixing the lesson and instrument fixtures. |
| Part II decision 0001 link | 15 minutes, low risk with an anchor check. |
| Part II `f64` trait list | 30 minutes, low risk with a current Rust trait check. |
| Part III full summation value | 30–60 minutes, low risk if reproduced on the recorded stack. |
| Part III indexing bullet and `Index` wording | 30–60 minutes, low risk of overstating the indexing contract. |
| Part III `is_leaf` constant-only case | 30–60 minutes, low risk with the constant-only fixture. |
| Part III tolerance wording | 30 minutes, low risk by naming the estimate read in code. |
| Part III missing gradient-check table rows | 1–2 hours, low risk if transcribed from the complete original run. |
| Part III matrix-size wording | 30 minutes, low risk with a workload-specific description. |
| Part III graph reuse wording | 30 minutes, low risk if reuse is scoped to shared handles. |
| Part III `#f32` destination | 15 minutes, low risk with a link check. |
| Part IV `slope` doc comment | 30–60 minutes, low risk after comparing the actual convention. |
| Part IV optimizer lesson’s early-stopping pointer | 30 minutes, low risk with a destination check. |
| Part V `--quiet` command consistency | 30–60 minutes, low risk after replaying the documented invocation. |
| Part V workshop crate-structure refresh | 1–2 hours, low risk if crate ownership and the learner path remain clear. |
| Part V workshop concurrency and determinism testing | 2–3 hours, medium risk of conflating data-race safety with numerical reproducibility. |
| Part VI buffer ownership wording | 30–60 minutes, low risk with wgpu’s device and queue API definitions. |
| Part VI tiled matmul read-count wording | 1–2 hours, low risk if logical reads are distinguished from physical memory traffic. |
| Part VI experiment size claim | 30–60 minutes, low risk by stating exactly which observed sizes support it. |
| Fact-check ledger source and line hygiene | 1–2 days, medium audit risk because baseline line numbers and indirect citations need distinct treatment. |
