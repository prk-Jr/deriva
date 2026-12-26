# AGENTS.md — Deriva Development Instructions

## Project identity

You are working on Deriva, an educational and research-oriented deep-learning engine built using Rust.

The primary purpose is to help the project owner understand deep-learning systems from first principles while progressively implementing them.

The product requirements and long-term architecture are defined in `PRD.md`.

Read that document before making architectural or educational decisions. Current progress is recorded in `PROJECT_STATUS.md`, and past technical decisions in `research/decisions/`.

To continue authoring the course, start from `authoring/HANDOFF.md` (state, remaining work, review pipeline) and `authoring/SPEC.md` (authoring rules).

## Core development philosophy

Follow this cycle:

Theory → Visualize → Implement → Inspect → Experiment.

Learning quality is as important as software functionality.

Do not generate large amounts of unexplained code.

Every significant implementation must have corresponding educational documentation.

## Working rules

1. Work incrementally.
2. Inspect existing files before modifying them.
3. Preserve existing working functionality.
4. Do not invent test results.
5. Do not claim commands succeeded unless they were executed successfully.
6. Explain dependencies before introducing them.
7. Prefer minimal dependencies.
8. Keep the project buildable after each milestone.
9. Do not implement future roadmap features prematurely.
10. Do not silently change architecture.
11. Record significant decisions in `research/decisions/`.
12. Update `PROJECT_STATUS.md` when work is completed.

## Educational requirements

Every subject must have a theory and implementation track.

Implementation lessons must link to relevant theory lessons.

Explain mathematical notation, terminology, algorithms and technology decisions.

Provide runnable examples and explicit commands.

Include tests and expected outputs.

## Visualization requirements

Progressively reveal concepts.

For computational graphs:

- Operations belong inside nodes.
- Forward values are visible.
- Gradients are introduced when the lesson reaches them.
- Backward propagation is shown progressively.
- Gradient accumulation must be visible.
- The graph must preserve previous information as new concepts are introduced.

Use educationally meaningful animations rather than decorative animations.

## Engineering requirements

Use idiomatic Rust.

Keep unit and integration tests separate.

Prefer mathematical correctness over optimization.

Do not add Rayon, GPU libraries, BLAS or other performance dependencies without a justified implementation milestone.

Keep documentation independent from the Rust computation engine.

## Repository scope

Deriva is a **product**, a deep-learning engine in Rust, and this repository holds both the product and the **course** that teaches people to build it. The product is `deriva/`. The learner builds their own copy in their own project by following the implementation lessons, which contain every file in full. The product is **generated from the lessons** (decisions 0016 and 0019), so the two cannot drift apart. Never edit its files by hand, apart from its `README.md` and `Cargo.lock`: change the lesson, then run `npm run product:write`. Do not add other crates unless the owner asks.

Each module has two tracks:

- **Theory** explains every concept and term, including the Rust primitives used.
- **Implementation** gives complete, copy-paste-ready files. For each file it explains why each primitive or library is used, the simpler alternatives and why they were rejected, how to run it, and its exact output. It references the theory sections it relies on.

## Repository commands

Documentation (Node ≥ 22.18), from `docs/`:

```bash
npm run dev           # local preview at http://localhost:5173
npm test              # visual-lab maths tests
npm run build         # static site
npm run verify:code   # extract lesson files into a temp project; run checks; diff outputs (needs cargo)
npm run check:links   # after a build: every internal link and #anchor resolves
npm run check:external   # every external link and #anchor (network; weekly in CI, not a PR gate)
npm run verify:practice   # code and outputs on practice pages, each on the lessons through its part
npm run test:e2e      # after a build: Playwright browser tests (first run: npx playwright install chromium)
npm run product:check     # the product (deriva/) matches the lessons (Node only; runs in CI)
npm run product:write     # regenerate deriva/ after changing lesson code
```

`scripts/build-docs.sh` runs `npm ci`, `npm test` and `npm run build`.

From the repository root, `cargo run-docs` and `cargo build-docs` (aliases in `.cargo/config.toml`) run the same npm scripts through the `xtask/` helper. `xtask` is its own workspace (empty `[workspace]` table), so it must not be added to the engine workspace's `members`.

Conventions that are easy to miss:

- In implementation lessons, a complete file is a code block titled with its path, inside a single-tab `::: code-group` (VitePress shows titles only in code groups). `verify:code` extracts these blocks; when a path repeats, the last block wins.
- Milestones let a learner run something part-way through a long lesson. A block titled `<path> (milestone N)` is an intermediate, still complete, version of a file, and `Output of (milestone N): <command>` (or `Output of (milestone N, macOS): …`) records what the learner sees at that point. `verify:code` writes every file block in page order up to the last block tagged N, runs the same checks, and compares the milestone's outputs (for `cargo test` it ignores the order of `test` lines and the timings); then it checks the final files as usual. Every milestone needs at least one such output block, numbers run 1, 2, … in page order, and each milestone file must be followed later in the same lesson by an untagged block for the same path, so milestone versions never reach later lessons, checkpoints or the product (`deriva/`). The parsing lives in `docs/scripts/lesson-files.mjs` (`lessonPlan`).
- Real command output goes in a block titled `Output of: <command>`; `verify:code` runs the command and diffs the output. Output that depends on the platform (for example digits from the system maths library) is titled `Output of (macOS): <command>`; other platforms run the command but compare it only on macOS. Re-capture output whenever lesson code changes.
- The checkpoints' debugging exercises (one documented change, "which tests fail?") are specified in `docs/scripts/checkpoint-bugs.json` and checked in CI by `npm run checkpoints:check`. After changing such an exercise, or tests it affects, run `npm run checkpoints:record` and make the checkpoint text agree.
- After changing any lesson file block, run `npm run product:write` and commit the regenerated `deriva/`, otherwise pull-request CI and the deployment workflow fail at `product:check`.
- The docs build fails on links to missing pages, but not on broken `#anchors`; run `npm run check:links` after building. Headings containing math get unpredictable slugs, so give them an explicit id (`## Title {#id}`).
- The sidebar, roadmap and progress page are generated from `docs/.vitepress/curriculum.ts`. To publish an item, write its page and add its `link` there. Items without a link show as Upcoming.

## Working process

For every milestone:

1. Read the relevant PRD sections.
2. Inspect the repository.
3. Identify prerequisites.
4. Present a concise implementation plan.
5. Implement the milestone.
6. Run relevant commands.
7. Fix failures.
8. Verify documentation links.
9. Update project status.
10. Report completed work and outstanding issues.

If a requirement is ambiguous, ask before making an irreversible architectural decision.

## Completion report

Every milestone report must include:

- Files created.
- Files modified.
- Features implemented.
- Commands executed.
- Tests passed.
- Tests failed.
- Documentation status.
- Known limitations.
- Recommended next milestone.

Never claim that a milestone is complete when its acceptance criteria have not been met.
