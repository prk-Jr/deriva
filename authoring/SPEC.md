# Deriva course authoring spec (for content agents)

Paths are relative to the repository root (VitePress site in `docs/`).
Hand-off files: `authoring/work/additions/<your-id>/` (git-ignored). Build output and scratch projects: a temporary directory outside the repository, never inside it.
Planned URL for every page you must write: `authoring/manifest.json` (fields: part, group, title, path). A page at URL `/course/part-2/theory/01-what-is-automatic-differentiation` is the file `docs/course/part-2/theory/01-what-is-automatic-differentiation.md`. Use exactly these paths and titles.

## What the owner asked for (non-negotiable)

Deriva is an educational + research course where the learner (an experienced programmer with limited maths) builds a deep-learning engine in Rust **by pasting complete files from the lessons**. The repository does **not** contain the engine; lessons do.

- **Theory lessons** explain everything, including *what each thing is called and why*: terminology (node, tensor, stride, kernel, warp…), the mathematics (intuition first, then notation; define every symbol before use), and the Rust/library primitives the implementation will use (`Rc`, `RefCell`, `Weak`, `Arc`, `Mutex`, Rayon, `wgpu`, …): what each is, why it exists, how it works, when to use it, costs, alternatives.
- **Implementation lessons** give **complete files** (never fragments to splice) that the learner pastes into named paths. For every file: why it exists; a table of the primitives/libraries it uses and *why here* (linking the theory section that explains each); the simpler or alternative approaches and *why they were not chosen*; how to run it; and the **exact** output for the given inputs. They reference the theory they rely on, inline, at the point of use.
- **Practice & Experiments**: exercises (by hand, predict-then-run, explain) with answers in `::: details` blocks; experiments (question, prediction, what to change, run, reference results measured by you, record in journal).
- **Checkpoint** per part: (1) explain without docs, (2) implement something independently (with a verified reference solution), (3) debug an incorrect implementation (bugs whose failing tests you actually observed), (4) explain architectural decisions.
- PRD rules: theory before use; never present unverified code as tested; never invent outputs, timings, measurements or citations; prefer minimal dependencies; explain every dependency before requiring it (what it is, execution model, why appropriate, alternatives, overheads); correctness before optimisation; never claim performance without measurement.

## Read these first (style and level references)

- `PRD.md` §4 (educational requirements), §5 (visual lab), §6.7 (snapshot format), §8.
- `docs/course/theory/02-derivatives.md`, `docs/course/theory/08-rust-building-blocks.md` (theory style).
- `docs/course/implementation/01-numerical-derivatives.md` (implementation style and the code baseline: workspace, `crates/deriva-core`, `scripts/check.sh`).
- `docs/course/practice/*.md` (practice, experiments, checkpoint style).
- `docs/glossary/*.md` (entry format; one page per letter range), `docs/reference/*.md`.

## Page formats

**Theory page front matter:**
```yaml
---
track: theory
lesson: Part II · Theory lesson 3
status: available
prerequisites:
  - text: <title>
    link: <url>
companions:
  - text: <implementation lesson title>
    link: <url>
---
```
Then `# Title`, `<LessonMeta />`, an intro paragraph, `## Learning objectives`, numbered sections (`## 1. …`) answering PRD §4.1's nine questions (what/why/problem solved/terminology/math foundation/relation to earlier concepts/where used in deep learning/misconceptions/what to explain independently), `## Key ideas {#key-ideas}` (3–6 bullets restating what the page taught, adding nothing new), `## Common misconceptions`, `## Knowledge check` (Conceptual / Mathematical / Programming / Investigation, answers in `::: details Answers`), `## Completion criteria` (checkbox list), `## Next`, and a final line `New terms from this lesson: [term](/glossary/<section>#slug), …` (sections `a-c`, `d-f`, `g-m`, `n-r`, `s-z`).

**Implementation page front matter:** `track: implementation`, `lesson: Part II · Implementation lesson 2`, prerequisites (theory lessons), companions. Sections: learning objective; before you start (table of theory prerequisites, tools); what you will build (file tree + public API overview marked "Overview only"); one `## Step N — …` per file or small group of files containing: why; primitives table; alternatives not chosen; the complete file; run commands and exact output; then experiments, common mistakes and debugging (real compiler error texts only, captured by you), completion criteria, next.

**A complete file** must be written exactly like this (VitePress shows the title only inside a code group, and the verifier extracts these blocks):

````markdown
::: code-group

```rust [crates/deriva-autograd/src/value.rs]
…entire file…
```

:::
````

**Exact program output**, which the verifier re-runs and diffs byte for byte:

````markdown
::: code-group

```text [Output of: cargo run --quiet --example backward_pass]
…exact stdout…
```

:::
````

Only use `Output of:` for deterministic stdout (no timings, no thread-order-dependent text, no unseeded randomness). If the output is deterministic on one platform but differs on others (for example last digits from the system maths library), title it `Output of (macOS): <command>`: CI on Linux then runs the command without comparing it, and the weekly macOS job compares it exactly. Benchmark numbers go in normal ```text blocks labelled "measured on Apple Silicon (M-series), Rust 1.99.1; your numbers will differ".

**Milestones.** A long implementation lesson should let the learner run something every couple of hundred pasted lines instead of only at the end. A milestone is a point where the files written so far, possibly with a smaller intermediate version of some file, build and run with a stated result. Write the intermediate version as a complete file titled `<path> (milestone N)`, and record what the learner sees in a block titled `Output of (milestone N): <command>` (or `Output of (milestone N, macOS): <command>`):

````markdown
::: code-group

```rust [crates/deriva-tensor/examples/tensor_autograd.rs (milestone 1)]
…entire first version…
```

:::

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example tensor_autograd]
…exact stdout…
```

:::
````

Rules, enforced by the verifier: every milestone has at least one `Output of (milestone N)` block; milestones are numbered 1, 2, … in page order; every `(milestone N)` file is followed later in the same lesson by the untagged final block for the same path (only untagged blocks reach later lessons, checkpoints and the product, `deriva/`). At milestone N the verifier writes every file block of the page up to the last block tagged N, in page order, runs the full checks (`scripts/check.sh`), then compares the milestone's outputs. Prefer a small first version of the lesson's own example with exact, platform-independent numbers; a `cargo test` command is also allowed, and for milestone outputs only the order of the `test … ok` lines and the timings are ignored. An intermediate file must keep everything that earlier lessons' code and tests use, and be clippy- and fmt-clean. In one or two sentences, say which path to save it under (without the suffix), what to run, what to expect, and that the complete file later replaces it. Give milestone headings explicit ids.

Headings containing math (`$…$`) or code get unpredictable anchors: add an explicit id, `## Title with $x$ {#short-id}`. Do not write `{{` in prose (Vue interpolation). Use `$…$` / `$$…$$` for maths (MathJax).

## Code rules

- **The code is cumulative across the course.** The verifier processes implementation lessons in order — Part I (`docs/course/implementation/*.md`), then `docs/course/part-2/implementation/*.md`, … — writing each lesson's file blocks into one project. Read the earlier lessons your part builds on to know the existing API.
- Root `Cargo.toml` already has `members = ["crates/*", "examples"]`: **a new crate is any folder `crates/<name>/` with a `Cargo.toml`; never edit the root `Cargo.toml`, `examples/Cargo.toml` or `rust-toolchain.toml`.** Put each part's runnable examples in its own crate's `examples/` folder (`crates/deriva-autograd/examples/backward_pass.rs`), which Cargo discovers automatically; example names must be unique across the workspace; run with `cargo run --example <name>` from the root.
- Crate manifests inherit `version.workspace`, `edition.workspace`, `rust-version.workspace` and `[lints] workspace = true` like `crates/deriva-core/Cargo.toml`. Workspace lints: `missing_docs = "warn"`, `unsafe_code = "forbid"`, clippy all; `scripts/check.sh` runs clippy with `-D warnings`, so every public item needs docs and code must be clippy-clean and `cargo fmt`-clean. (If GPU code truly needs `unsafe`, it must not: wgpu's safe API suffices.)
- When a lesson changes an existing file, show the **complete new version** of that file.
- Crate plan (create only what your part needs): `deriva-autograd` (Part II), `deriva-tensor` (Part III, including tensor autograd, self-contained — do not depend on deriva-autograd), `deriva-nn` (Part IV, depends on deriva-tensor), `deriva-cpu` (Part V, depends on deriva-tensor), `deriva-gpu` (Part VI, depends on deriva-tensor), Part VII may add `deriva-engine`. `deriva-core` is owned by Part I.
- Dependencies: only with a theory/technology section justifying them. Use real, published versions (check with `cargo search <crate> --limit 1` or `cargo info`); prefer versions at least two weeks old. The verifier builds from scratch with network access.

## Verification you must run (and report honestly)

From `docs/`, with your own target dir to avoid lock contention:

```bash
VERIFY_TARGET_DIR=$TMPDIR/deriva-target-<you> npm run verify:code -- --parts I,II,III,<yours>
```

The verifier replays lessons in course order; `--parts` limits it to those parts. Include every earlier part your code depends on. You can instead pass explicit lesson files in course order, starting with `course/implementation/01-numerical-derivatives.md` (it creates the workspace). Fix until it passes. Capture every `Output of:` block from a real run, never by hand.

For practice/checkpoint reference results and debugging answers: run them in a scratch copy of the extracted project (set `VERIFY_KEEP=1` to keep the temp project and print its path) and quote real numbers and real failing test names.

**Do not build the site inside `docs/`** while others write in parallel (shared cache and output). Use `authoring/tools/sitecheck.sh <temp dir> <port> "<other parts' dirs>" <your routes>`, which builds a copy, checks links and anchors, and loads pages at phone width. The reviewer runs it again before publishing. Do make sure your Markdown is valid (balanced `:::` containers, closed code fences).

## Files you may and may not edit

- Edit only the pages assigned to you in the manifest (and new files under your own part's directory, e.g. `docs/course/part-2/…`; the Lab agent owns `docs/visual-lab/*`, `docs/.vitepress/theme/components/*` for new instruments, `docs/.vitepress/theme/lib/*`, `docs/public/snapshots/*` and `docs/.vitepress/theme/index.ts`; the Part I agent owns `docs/course/theory/0[3-5]-*.md`, `docs/course/implementation/0[2-3]-*.md` and may update `docs/course/practice/*.md` to cover the new Part I material).
- **Never edit:** `docs/.vitepress/curriculum.ts`, `config.ts`, `sidebar.ts`, `docs/glossary/*`, `docs/reference/*`, `docs/research-notes/*`, `research/*`, `README.md`, `PROJECT_STATUS.md`, `AGENTS.md`, other parts' pages. The coordinator merges your additions.
- Links: link freely to existing pages and to pages **you** create. Link to glossary anchors you are adding as `/glossary/<section>#your-term`, where the section is `a-c`, `d-f`, `g-m`, `n-r` or `s-z` by the term's first letter. The coordinator will merge them. Do not link to other parts' unwritten pages; mention them in plain text ("Part III, Tensor Computing").

## Hand-off files (write these; coordinator merges)

Under `authoring/work/additions/<your-id>/` (e.g. `part-2`, `lab`):

- `glossary.md` — new entries, exact existing format (`### Term` + bullets Definition / Intuition / Mathematics / Programming / Related / Introduced in with links). Slugs: lowercase, spaces → `-`.
- `notation.md`, `rust-concepts.md`, `algorithms.md`, `technology-decisions.md`, `bibliography.md` — rows/entries to add to the matching reference pages (only real, checkable bibliography entries).
- `decisions.md` — any significant design decision as a record in the format of `research/decisions/0002-*.md` (context, decision, alternatives, consequences).
- `research.md` — research questions answered, findings with real measured evidence, future investigations.
- `REPORT.md` — your final report (below).

## Final report (also your reply), under 400 words

Pages written (paths); crates/files the lessons create; exact verification commands and results (pass/fail, counts); what could not be verified and why; dependencies introduced with versions; known gaps or shallow spots; anything the coordinator must do (links to switch on, cross-part assumptions).

## Graph snapshot format (Part II engine ↔ Visual Lab)

Versioned JSON, independent of the frontend (PRD §6.7). Version 1:

```json
{
  "format": "deriva-graph-snapshot",
  "version": 1,
  "graph_id": "d = (a * b) + a",
  "stage": "backward",
  "nodes": [
    { "id": "a", "op": "input", "label": "a", "inputs": [], "value": 2.0, "grad": 4.0 },
    { "id": "b", "op": "input", "label": "b", "inputs": [], "value": 3.0, "grad": 2.0 },
    { "id": "n0", "op": "mul", "label": "×", "inputs": ["a", "b"], "value": 6.0, "grad": 1.0 },
    { "id": "d", "op": "add", "label": "+", "inputs": ["n0", "a"], "value": 8.0, "grad": 1.0 }
  ],
  "steps": [
    { "kind": "seed", "node": "d", "grad_after": 1.0, "note": "dd/dd = 1" },
    { "kind": "propagate", "node": "d", "target": "n0", "local_derivative": 1.0, "contribution": 1.0, "grad_after": 1.0 },
    { "kind": "propagate", "node": "d", "target": "a", "local_derivative": 1.0, "contribution": 1.0, "grad_after": 1.0 },
    { "kind": "propagate", "node": "n0", "target": "a", "local_derivative": 3.0, "contribution": 3.0, "grad_after": 4.0, "note": "accumulates: 1 + 3" },
    { "kind": "propagate", "node": "n0", "target": "b", "local_derivative": 2.0, "contribution": 2.0, "grad_after": 2.0 }
  ],
  "metadata": {}
}
```

- `stage`: `"forward"` (grads null), `"gradients"` (grads 0, before backward), `"backward"` (final grads).
- `op`: `input`, `add`, `sub`, `mul`, `div`, `neg`, `pow`, `exp`, `log`, `tanh`, `relu`; nodes listed in topological order; `steps` in execution order of the backward pass.
- Numbers are JSON numbers; non-finite values are not allowed.

## Addendum: lessons from wave 1 (binding)

1. **NaN stays visible.** `f64::max/min`, `powf` and comparisons can swallow NaN. A NaN input must give a NaN (or error) in values AND gradients; test both.
2. **Mutation-test your own code** before reporting: one deliberate bug per rule/branch; a survivor means a missing test (or say why it is equivalent). Use a fresh build per bug. Quote only results you observed.
3. Never claim exactness, "identical" or "faster" beyond what you measured. Step sizes and error formulas are order-of-magnitude. Repeat timings and report spread.
4. Explicit heading ids must be unique on the page and differ from the H1's automatic slug. Avoid em dashes in headings you link to.
5. Citations only if you checked them (Crossref/DOI/official page); otherwise leave them out.
6. Verify cumulatively: `npm run verify:code -- --parts I,II,III,<yours>` with your own VERIFY_TARGET_DIR.
7. Glossary: read docs/glossary/*.md first; do not redefine existing terms.
8. The tensor API is summarised in `authoring/reference/part-3-tensor-api.md`; the code is in docs/course/part-3/implementation. Do not modify deriva-tensor unless your brief allows it.
9. Do not delete files outside your own scratch folder; do not start or kill servers by name pattern; do not contact the network except for crates and citation checks. No personal data in any request.
10. Other agents work in parallel: verify only parts I, II, III and your own.
