# Project Status

**Last updated:** 2026-12-31 (Part XII walkthrough fixes)
**Continue from:** [`authoring/HANDOFF.md`](authoring/HANDOFF.md)

## Scope of this repository

Deriva is a product, a deep-learning engine in Rust, and this repository holds the product (`deriva/`) and the **course** that teaches people to build it. The learner builds their own copy in their own project from the implementation lessons, which print every file in full. The product is generated from those lessons (decisions 0016 and 0019), so the two cannot drift apart.

## Course content

| Part | Status | Pages | Crate the lessons build |
| --- | --- | --- | --- |
| I · Mathematical & Programming Foundations | **Published** | 8 theory, 3 implementation, exercises, experiments, checkpoint | `deriva-core` (finite differences, numerical gradients, gradient descent) |
| II · Automatic Differentiation | **Published** | 9 theory, 7 implementation, exercises, experiments, checkpoint | `deriva-autograd` (scalar reverse-mode engine, graph snapshots) |
| III · Tensor Computing | **Published** | 10 theory (one beyond the plan), 6 implementation, exercises, experiments, checkpoint | `deriva-tensor` (strided views, broadcasting, reductions, matmul, tensor autograd) |
| IV · Neural Networks | **Published** | 9 theory, 8 implementation, exercises, experiments, checkpoint | `deriva-nn` (layers, activations, losses, optimizers, training and evaluation) |
| V · CPU & Parallelism | **Published** | 11 theory, 5 implementation, exercises, experiments, checkpoint; benchmarking workshop | `deriva-cpu` (sequential/scoped/Rayon kernels, fixed reductions, six matrix methods and benchmarks) |
| VI · GPU Computing | **Published** | 10 theory, 6 implementation, exercises, experiments, checkpoint | `deriva-gpu` (native Metal compute, explicit transfers, bounded f32 kernels and CPU comparison) |
| VII · Deep Learning Systems | **Published** | 8 theory, 6 implementation, exercises, experiments, checkpoint | `deriva-engine` (forward backends, loop fusion, last-use release, model archives and CPU matmul dispatch) |
| VIII · Research & Advanced Topics | **Published** | 4 research foundations, 5 advanced theory, 2 implementation experiments and the Iris capstone, 1 projects guide | CPU selector and Metal fusion experiments in existing learner crates; the capstone's parser, example and tests in `deriva-engine` |

Also published:
- **Visual Laboratory:** ten instruments (Function, Derivative and Gradient explorers; Computational Graph Inspector; Backpropagation Animator; Tensor Explorer; Neural Network Playground; CPU/GPU Execution Inspector; Convolution Explorer; Attention Explorer).
- **Learning Journey:** start, how-to-use, roadmap and progress pages, with opt-in, browser-local completion tracking and no percentages.
- **Engineering Workshop:** every planned page, including Benchmarking, is published.
- **Reference Library:** glossary of 536 terms, notation, Rust concepts, algorithms, technology decisions, bibliography.
- **Research Journal:** questions, experiments, findings, future investigations.
- **Decision records:** 0001–0025.

Curriculum: **140 of 140** planned items are available.

## Earlier verification record (Parts I–III checkpoint)

Environment: macOS on Apple Silicon, Rust 1.99.1, Node.js 24.12.0.

| Check | Result |
| --- | --- |
| `npm run verify:code` from a clean target directory | All 16 implementation lessons of Parts I–III pass cumulatively, and every `Output of:` block is identical |
| `npm test` | 77 passed, 0 failed |
| `npm run build` | Builds. One expected warning: large chunks from MathJax-heavy pages |
| `npm run check:links` | 9,840 internal links and anchors across 84 pages, 0 broken |
| Headless Chrome at 375 px | 83 pages: no horizontal overflow, console errors or unrendered maths |
| Independent review per part | Done for Parts I–III and the Lab. Defects found and fixed: NaN swallowed by `relu`/`pow` (Part II) and by the `relu` gradient (Part III); an untested seed-accumulation path; the Lab's `pow` rule at exponent 0; a duplicate heading id that broke the build; overflowing code-tab titles and wide inline maths |
| Mutation testing (by the reviewer) | Part II: 14 deliberate code bugs, all caught (a 15th edit hit a comment, so tested nothing). Part III: 17, all caught except 2 that do not change behaviour (one a no-op, one only adds work). Authors ran their own sets as well |

## Part IV verification record (2026-11-30)

All twenty manifest pages are published. The eight implementation lessons create 34 complete learner files, including eight runnable examples; no engine crate was added to this repository. The checkpoint has a separate complete reference file.

| Check | Result |
| --- | --- |
| `npm run verify:code -- --parts I,II,III,IV` | Author and independent reviewer each replayed all 24 implementation lessons with fresh target directories; every exact stdout block matched |
| Final extracted `cargo test -p deriva-nn` | 8 unit + 69 integration + 1 doc test passed (78 total) |
| Checkpoint `cargo test -p deriva-nn --test nn_checkpoint` | 3 passed; independent coordinator and reviewer re-executed the corrected reference |
| `npm test` after publication | 77 passed, 0 failed |
| `npm run build` after publication | Builds; 104 generated HTML pages |
| `npm run check:links` after publication | 14,362 internal links and anchors across 104 pages, 0 broken |
| Final Chrome checks, 375 px | All 20 Part IV pages in light and dark (40 combinations), plus architecture, roadmap and progress in both themes (6 combinations): HTTP 200, no overflow, console errors/warnings, raw maths/containers or duplicate heading ids |
| Independent review | Specification/teaching and mathematical/code quality approved; 19 distinct rule mutations and 3 checkpoint debug mutations detected after regression fixes; extra boundary and noncontiguous-input gradient probes pass |
| Author mutation checks | 23/24 initially detected; targeted stale-gradient regression catches the survivor. Added activation regressions also catch both inherited ReLU mutation survivors |
| Existing Neural Network Playground | Light/dark interaction and screenshots inspected: 100 steps advances loss from 0.78239 to 0.05185; Reset reproduces initialization |

Merged 55 glossary terms, notation, Rust concepts, algorithms, bibliography, technology decisions, findings and [decision 0010](research/decisions/0010-neural-networks.md). README, homepage, architecture and footer now describe Parts I–IV accurately; the curriculum expands Part IV and keeps V–VIII Upcoming.

Detailed author report, independent review, mutation history and raw captures remain in `authoring/work/additions/part-4/` (git-ignored): `REPORT.md`, `REVIEW.md`, `implementation-evidence.md`, `mutation-evidence.md`, `coordinator-evidence.md` and `COMPLETION.md`. No unresolved Part IV verification failure remains; earlier deliberate failing tests and repaired build/container failures are recorded rather than hidden.

## Part V verification record (2026-11-30)

All nineteen Part V manifest pages plus the benchmarking workshop are published. The five implementation lessons provide 22 complete learner files, four deterministic examples and a Criterion target; checkpoint code is a separate complete file. No engine crate or computation code was added to the repository scaffold.

| Check | Result |
| --- | --- |
| Final independent `CARGO_NET_OFFLINE=true npm run verify:code -- --parts I,II,III,IV,V` | Fresh target 3 replayed all 29 lessons and every exact output, including the 40-line Criterion smoke test |
| Author cumulative and final delta | Fresh offline 29-lesson replay passed; two later test-only packing cases were explicitly installed and full workspace checks plus all five outputs passed again |
| Final extracted `cargo test -p deriva-cpu` | 19 unit + 51 integration + 1 doc test passed (71 total) |
| Checkpoint and independent probes | Checkpoint 2 tests pass; reviewer 8 boundary/probe tests pass; both intentionally broken checkpoint variants fail as documented |
| Author / independent mutations | Author 17 distinct bugs caught after 2 coverage repairs; independent 36 runtime bugs caught after 5 initial survivors were repaired and rechecked on fresh targets. Registry/build failures are not counted as kills |
| Benchmark audit | 18 cases × 3 precompiled runs in an exclusive team window; reviewer checked all 54 raw timing intervals and all published estimates/medians/spreads |
| `npm test` after publication | 77 passed, 0 failed |
| `npm run build` / `npm run check:links` | Builds 124 pages; 19693 internal links and anchors, 0 broken |
| Final Chrome checks at 375 px | All 20 new routes in light/dark plus architecture, roadmap, progress, inspector and Part IV transition checkpoint: 50/50 combinations clean, with correct completion controls and theory-companion metadata |
| Learner progress / visual behavior | Both themes: new theory mark persists and clears manually; implementation remains independent; Part V written counts are 11 theory / 5 implementation. Inspector playback, reset, balanced chunks, output values and reduction 55 checked; light/dark screenshots inspected |

Merged 67 glossary terms, reference/bibliography/findings and [decision 0011](research/decisions/0011-cpu-execution.md). Navigation, workshop link, current part, availability descriptions, adopted/deferred references and the Part IV→V transition are updated. Runtime dependency Rayon is pinned to 1.12.0; Criterion 0.7.0 is dev-only with defaults disabled, each explained before use. Declared crate Rust minimums were checked; execution was on Rust 1.99.1, not Rust 1.85.

Benchmark values retain wide intervals and run-to-run variation; they establish neither an optimal dispatch threshold nor a universal speedup. The original timed executable hash was not retained before a documentation/test rebuild; raw data, source/configuration, Cargo.lock and explicitly labelled later provenance are preserved. No exact timed-byte identity or independent statistical speedup replication is claimed.

Evidence, exact commands, historical infrastructure failures, mutation repairs and limitations are in `authoring/work/additions/part-5/` (git-ignored), especially `COMPLETION.md`, `REPORT.md`, `REVIEW.md`, `implementation-evidence.md`, `mutation-evidence.md`, `coordinator-evidence.md`, benchmark records and raw captures. No unresolved Part V verification failure remains.

## Part VI verification record (2026-11-30)

All nineteen manifest pages are available. The six implementation lessons provide complete learner files for native Metal initialization, logical tensor transfers, element-wise kernels, multi-pass sums, tiled rank-two matrix multiplication and CPU/GPU comparison. The independent reviewer verified the final cumulative extraction and executed the hardware suite on Apple M3 Metal. Hardware tests are explicitly opt-in. See the [completion record](authoring/work/additions/part-6/COMPLETION.md) and the independent review in the same directory.

| Check | Result |
| --- | --- |
| Final independent cumulative I–VI replay | All 35 implementation lessons and verified outputs passed |
| Metal reproductions | Built-in tanh returned NaN at 50, 88, 100, 1e30 and positive infinity. The shader's `v != v` flag was zero for NaN and `max(NaN, 0.0)` returned zero. Both the archived probe and the Part VI test reproduced the observations |
| Metal safeguards | The hardware suite checks host non-finite rejection, stable tanh for large finite inputs, device ownership, readback, boundary shapes and CPU comparison |
| Timing study | Three release runs with five repetitions for each of three lengths. CPU and GPU paths use different precision. Raw observations, medians, ranges, timing boundaries and executable/source provenance are retained |
| `npm test` | 77 passed, 0 failed |
| `npm run build` and `npm run check:links` | 143 pages, 25,477 internal links and anchors, zero broken |
| Chrome at 375 px in light and dark | 46 page/theme checks passed, covering 19 new routes and four affected routes. The GPU inspector also passed playback and reset checks |

The learner crate uses wgpu 30.0.2 and pollster 1.0.1. The crate declares Rust 1.87 based on the pinned wgpu requirement. The complete course was executed on Rust 1.99.1. See [decision 0012](research/decisions/0012-gpu-execution.md) for the memory and numerical policies. The [Part IV/V depth audit](authoring/work/additions/part-6/IV-V-DEPTH-AUDIT.md) records the original file-level explanation gaps.

## Parts IV and V implementation depth revision

Revised the prose in all 13 audited lessons. The independent review covered all 66 complete-file appearances. Each original document matched the archived full-document SHA-256. All 105 fences matched byte for byte, including the 13 `Output of:` fences. Independent cumulative I–VI replay passed 35 lessons and 32 stdout comparisons. The revision build and link check passed across 143 pages and 25,522 links and anchors. Chrome passed all 26 light and dark combinations at 375 px. The local evidence directory `authoring/work/additions/iv-v-depth-revision/` holds `REVIEW.md` and `block-hashes.json`.

## GitHub Pages publication

The course is live at [prk-jr.github.io/deriva](https://prk-jr.github.io/deriva/) from the public repository's `main` branch. The [Pages workflow](.github/workflows/docs.yml) uses Node 22 and builds with `DOCS_BASE=/deriva/`. Both jobs passed in the [initial deployment](https://github.com/prk-Jr/deriva/actions/runs/46464564835). For the local root preview, run `cd docs && npm run dev` and open `http://localhost:5173/`. For a production-style preview, set `DOCS_BASE=/deriva/` for `npm run build` and `npm run preview` in `docs/`, then open `http://localhost:4173/deriva/`. [Decision 0013](research/decisions/0013-github-pages.md)

| Check | Result |
| --- | --- |
| Node 22.23.5 clean offline install and `npm test` | 85 tests passed |
| `npm run build` and `npm run check:links` at `/` and `/deriva/` | Each build has 143 pages and 26,806 checked URLs, with zero problems |
| Chrome at 375 px on each base | Checked lesson persisted through reload in the checkbox, sidebar and Learning Progress page. Both bases passed JSON download, valid merge and invalid import rejection |
| Live GitHub Pages and Chrome at 375 px | All 14 requested routes returned HTTP 200. The 13 HTML pages rendered without overflow, console messages or raw markup. The snapshot parsed as version 1 JSON. Chrome loaded CSS, JavaScript, the logo and fonts from `/deriva/`, persisted a completion through reload, cleared it on untick and opened a search result |
| Learner workspace licence change | All 35 Parts I–VI lessons replayed and all 32 deterministic outputs matched |
| `actionlint .github/workflows/docs.yml` | Passed |

## Part VII verification record (2026-11-30)

All 17 manifest pages are in the curriculum. The six implementation lessons provide 29 complete file appearances. The two practice examples add two learner files. Part VII supplies complete replacements for the learner's `autograd.rs` and `backward.rs`. All 99 earlier course files match their pre-Part VII hashes. The learner crate uses existing workspace dependencies. [Decision 0014](research/decisions/0014-systems-execution.md)

| Check | Result |
| --- | --- |
| Two fresh `npm run verify:code -- --parts I,II,III,IV,V,VI,VII` runs | 41 lessons passed and 38 deterministic outputs matched in both the coordinator and independent runs |
| Physical Apple M3 Metal | Combined Part VI and VII run passed 51 tests, including both new opt-in Metal tests and the Part VI checkpoint. Independent Metal run passed 49 library and integration tests and six additional edge probes separately |
| Training and numerical correctness | Fixed-seed losses and final parameter bits matched across the reference and six Part V methods. Tests verified centered finite differences, NaN propagation into the affected gradients and fresh Adam divergence after loading |
| Mutations | The author and coordinator detected 47 deliberate changes across forward execution, training, archive validation and the checkpoint. The review added a scratch trace that caught two substitutions of the CPU method, including a hardwired reference that passed the ordinary suite |
| `npm test`, Pages build and phone-width site check | 85 Node tests passed. The `/deriva/` build contains 160 pages. Link validation and the 17 Part VII page checks passed. Independent Chrome checks covered both themes at 375 px |

The forward executor supports a small set of operations and exposes shape and device errors. It uses the CPU `f64` reference as the correctness source and compares Metal `f32` values with a justified tolerance. Fusion is CPU-only. The memory measurement counts live values. Training dispatch is limited to the existing CPU `f64` matmul forward and two backward products. Model files store bounded, versioned dense architectures and finite `f64` parameters. Restoring a model starts with fresh optimizer state. The 21 paired CPU timing intervals describe one workload and device. Author and independent evidence is retained in the local, ignored Part VII work directory.

## Part VIII verification record (2026-12-01)

All 11 manifest pages are available. Part VIII includes three research foundations lessons, five advanced theory lessons, two kernel experiments and an independent research project guide. The glossary gained 19 entries. [Decision 0015](research/decisions/0015-research-kernel-experiments.md)

| Check | Result |
| --- | --- |
| `npm run verify:code -- --parts I,II,III,IV,V,VI,VII,VIII` | Coordinator and independent runs used fresh targets. Each passed 43 implementation lessons and matched 40 deterministic outputs. |
| Physical Apple M3 Metal | The combined run passed 55 tests, including the two new opt-in tests. The fused sample matched the recorded output. |
| `npm test` | 85 passed. |
| `DOCS_BASE=/deriva/ sitecheck.sh` | 171 pages and 36,711 links and assets checked. All 11 Part VIII pages and Learning Progress passed at 375 px with zero problems. |
| Author and independent mutations | Four CPU and five physical GPU author mutations were caught. Independent review added a scratch probe that detected a two-dispatch substitute that passed numerical checks. |

The CPU experiment compares the existing threshold with three repeated timing runs on one Apple M3 and four Rayon workers. It checks both candidates against the CPU reference and publishes the raw samples. The custom checked Metal kernel is forward-only. It fuses add and ReLU for equal shapes and compares its results against the CPU reference with a stated tolerance. The experiment counts dispatches and does not measure GPU speed. No new registry dependencies were introduced.

The Part VII follow-up added a learner-visible trace of the actual Part V method at the kernel entry point. Both planted backend substitutions failed the named training test. The fresh I–VII replay passed all 41 lessons and matched all 38 outputs. [Dispatch fix](https://github.com/prk-Jr/deriva/commit/c8ac98ce67fb4f2bf3ceaeebde441acbbc13201d) · [Pages deployment](https://github.com/prk-Jr/deriva/actions/runs/46574666930)

Author, timing and independent review records are retained in the local ignored work directory.

## Whole-course fact-check (2026-12-01)

The fact-check covered Parts I–VIII, the Reference Library, Research Journal, Visual Laboratory and the workshop and architecture pages. The ledger records 3,590 claims: 3,263 confirmed, 187 corrected, 139 softened and 1 removed. Independent reviewers rechecked all 327 changed-claim rows and 336 of the final confirmed rows using seed `20261201`.

The bibliography now links the checked Rosenbrock and Part III publications and the four Part II DOIs. The corrections clarify historical attributions, version-specific API contracts, floating-point guarantees and the scope of the recorded experiments. The owner approved two comment-only corrections in Parts I and II. The fresh I–VIII replay passed 43 lessons and matched 40 recorded outputs. All 42 recorded-output fences and 506 explicit heading IDs matched the baseline.

The ledger, correction list, review and verification evidence are retained locally under the ignored `authoring/work/fact-check/` directory.

## End-to-end review, Batch 1 (2026-12-01)

Resolved P1’s factual corrections and blocked learner steps. The re-audit checked all 327 changed fact-check rows, corrected 11 rows with inaccurate or incomplete wording, and added direct evidence where prior citations were insufficient. The course now gives a single Part I reading order, an explicit learner-project setup, upfront Metal requirements, and a step-by-step Part VII replacement sequence. The revised CPU reduction fixture independently rejects a direct left fold. The Part VIII GPU experiment distinguishes observed numerical output from what can be inferred by inspecting its dispatch path.

The clean lesson replay passed 43 lessons and matched 40 outputs. On Apple M3 Metal, all 422 workspace tests passed with ignored tests included. Node passed 85 tests. The `/deriva/` build and link check passed, and Chrome checked all 47 changed routes at 375 px. The owner’s review, re-audit and independent verification evidence remain local.

## End-to-end review, Batch 2 (2026-12-01)

Closed P2’s explanation gaps, inconsistent navigation and unrunnable experiments. Part I now houses the shared Rust explanations, the course’s Next links follow the curriculum, and the Part II theory pages embed the relevant Visual Lab instruments. Parts IV, V and VII give test counts captured from fresh learner runs. Part IV includes captured debugging examples and rejects unsupported XOR modes. Part VII includes a new timing capture with raw measurements and provenance.

On Apple M3 Metal, the pinned Naga and wgpu versions accepted two shader modules with divergent barriers. The lesson distinguishes that observation from WGSL’s uniformity requirement. The probe ended at module creation for those shaders. P3 has an effort and risk estimate for each item in the handoff.

Node passed 85 tests. The workspace passed 422 tests on Apple M3 with the ignored tests enabled. The `/deriva/` build resolved 36,967 internal links across 171 pages. Chrome at 375 px passed all 93 changed routes and replayed a learner-exported graph in all five affected embeds and instruments.

## End-to-end review, Batch 3a (2026-12-02)

The short P3 corrections align explanations with the learner code, restore the full Part III gradient-check table, and refresh the cache and workspace guidance. The Part IV lessons document the dataset-copy cost and the unchecked confusion-matrix allocation. Part VII’s Systems Experiments page keeps its existing route and saved progress key.

## End-to-end review, Batch 3b (2026-12-02)

Part VI now shows how invocations map to indices, how the host submits and reads GPU work, and why every lane reaches the reduction and tiling barriers. The WGSL annotation follows the element-wise source. A bound table and worked chain distinguish the carried estimate from the exact product. The theory separates Rust return values from wgpu validation, and the implementation lessons explain primitives and APIs in separate rows.

## Second correctness review and Visual Lab controls (2026-12-25)

Eight read-only reviewers (one per part, Parts VII and VIII together, plus one for cross-cutting pages and the Visual Lab maths) looked only for incorrect claims. Each finding was checked against the lesson source before it was fixed, and the disputed numbers were rerun (the Part II largest-parameter values, the Cargo example-only package, the descent rates). A few figures are the reviewers' own measurements, not rerun: the 2 MiB copy time, Bug F's second failing test, and Experiment 5 still passing `cargo test`. In total: more than 40 corrections across Parts I–VII, the glossary, references, research notes, decision records 0001 and 0003, and the README. Part VIII had no findings. Lesson code changed only in doc comments (Parts I, III and VII), with no change to recorded output.

The Derivative Explorer, Gradient Explorer and Neural Network Playground now pair each slider with a typed number box (`NumberControl.vue`, `lib/controls.ts` with tests). Log sliders stop at 1–9 times each power of ten, so displayed values are round; typed values can go beyond the slider range within stated bounds (except the Gradient Explorer's start point, which stays inside the plotted area), and invalid input is rejected with a message. The Gradient Explorer experiment now uses rates 0.3, 0.4, 0.33 and 0.34, rechecked with the instrument maths.

## Pull-request CI and browser tests (2026-12-25)

Pull requests now run checks before merging. `ci.yml` runs the visualization unit tests, the site build, the link check and a Playwright suite (`docs/tests/e2e/`, 60 tests: page and instrument smoke tests, lab number controls, lesson progress) at 375 px in light and dark. `lessons.yml` runs `verify:code` on macOS when lesson or script files change, on pushes to `main` and weekly. A first run on Linux passed every lesson check and matched 39 of 40 recorded outputs; Part I's `sin` table differed in its last digits, as Floating-Point Precision §3 explains, so the job uses the platform the outputs were recorded on. `@playwright/test` 1.65.2 is the only new dependency (development only). Two planted regressions (accepting `h = 0`, rounding typed values to four digits) were each caught by the intended browser tests.

## Generated reference engine (2026-12-25)

`reference-engine/` holds the finished engine (Parts I–VIII, 169 files) generated from the lesson file blocks by `docs/scripts/reference-engine.mjs`, which shares its extraction with `verify-lesson-code.mjs` through `lesson-files.mjs` (decision 0016). `npm run reference:check` runs in pull-request CI and the deployment workflow and fails when the folder differs from the lessons; `reference:write` regenerates it; `reference:snapshot -- --through <part>` writes the project after a part (cumulative lists only). The CI `Engine (fmt, clippy, tests)` job runs the folder's `scripts/check.sh` on every pull request, after `cargo fetch --locked`. `scripts/reference-engine.test.mjs` (12 tests, in `npm test`) runs the script against scratch copies: drift detection, repair, ignored OS files, the lock-file reminder and snapshot rules. The unused root `cargo new` scaffold was removed. The folder passes its own `scripts/check.sh` and, on Apple M3, the opt-in Metal tests.

## ln gradient outside its domain (2026-12-25)

`ln` of a negative number is NaN, but both engines returned the finite `1/x` (−1 at −1) as its slope, so a broken value came with an ordinary-looking gradient. Part II's `Op::Log` now returns NaN for negative inputs, and the Part III and Part VII `backward.rs` replace negative elements by NaN before dividing (`ln_domain`), which keeps every other result bit-identical. The Visual Lab's graph rule matches. Tests: an extra assertion in Part II's domain test (counts unchanged), a new `ln_does_not_hide_its_domain_in_the_backward_pass` in `deriva-tensor/tests/autograd.rs` (now 13; Part III integration total 44), and a lab test. Each failed before the fix.

## Checkpoint acceptance tests (2026-12-25)

Every checkpoint implementation task except Part III's `Var::sqrt` now shows an acceptance test file before its hidden solution: a complete integration test that calls the signature stated in the task and checks only the behaviour the task asks for. Values the learner is asked to predict are not asserted; tests compare with the formula, finite differences, the engine's backward pass, the lesson's recursive search, a recorded fixed-tree result or the default kernel. The Part I and Part III references became small new modules plus the complete `lib.rs`; Part II's iterative sort is the complete `graph.rs`; Parts IV–VI keep their solution in `tests/<task>/mod.rs`, which the acceptance file declares as a module; Part II's dual numbers and Part VII's dispatch check are examples that the acceptance file includes with `#[path]`. `npm run verify:practice` checks every acceptance file against its reference, and Part II's `backward_pass` trace and `dual_numbers` output are now recorded blocks. `Var::sqrt` has none: its `Op` variant and node constructor are private to `backward.rs` and `autograd.rs`, so a checked reference would reprint both. Part IV and V debugging answers were re-observed with the new tests; the checkpoint bug sets are unchanged.

## Runnable milestones in long lessons (2026-12-25)

The six heaviest implementation lessons now stop part-way so the learner runs something before pasting everything (decision 0018). Lines pasted before the first run: Part I lesson 1, 489 → 147; Part II lesson 6, 938 → 243; Part III lesson 6, 825 → 261; Part IV lesson 1, 653 → 136; Part IV lesson 6, 1,103 → 247; Part VII lesson 6, about 756 → 490. There are 12 milestones in total, each a block titled `<path> (milestone N)` (a complete intermediate file) or a run on the files so far, with an `Output of (milestone N): …` block. `lesson-files.mjs` parses them (`lessonPlan`, with unit tests in `npm test`). `verify:code` replays each page in order up to every milestone, runs the full checks and compares the milestone output; for `cargo test`, it ignores the order of the test lines and the timings. The lessons' final files are unchanged: `reference:check` passes without regeneration, and per-part snapshots match the previous lessons. Milestone blocks never reach `reference-engine/`, checkpoints or practice projects.

## Iris capstone (2026-12-25)

Part VIII ends with [Capstone: Iris Classifier](docs/course/part-8/implementation-experiments/iris-capstone.md) and its theory companion [Evaluating on Held-Out Data](docs/course/part-8/research-foundations/held-out-evaluation.md) (decision 0017). The learner runs the unchanged engine on the UCI Iris dataset (CC BY 4.0, printed byte for byte as `crates/deriva-engine/data/iris.csv`): a standard-library parser that rejects malformed rows with line numbers, a seeded 120/30 split, Part IV's `Standardizer`, training through `fit_with_backend` with the Part V packed kernel, and a Part VII save and reload with bit-identical logits. With settings fixed before the first run, the default split gives 27 of 30 held-out flowers; the theory page records 27 to 30 (mean 29.1) over split seeds 1 to 20 on Apple M3. The lesson adds a shared module, an example and 11 integration tests to `deriva-engine`, with no dependency or `Cargo.lock` change. A lenient parser that skipped bad rows failed 5 of the 11 tests, and twelve one-rule mutations of the shared module (finite check, blank lines, field count, line and field numbers, species order, split order, seed, error text, size check, saved size) each failed at least one test. Four glossary terms and two bibliography entries were added. Pull-request CI on Linux matched the capstone's recorded output (13 lines).

## Verification, accessibility and site changes (2026-12-25 to 2026-12-26)

Pull requests #5–#20 changed how the course is checked. The earlier sections record each feature; this one lists what changed in the checks themselves.

- **Lesson code on Linux.** `verify:code` runs for Parts I–VIII on every pull request on Ubuntu. Outputs titled `Output of (macOS): …` run there but are compared only by the weekly macOS job, which supersedes the macOS-only arrangement described under "Pull-request CI" above. It is a required check.
- **Practice pages.** `verify:practice` builds every practice page's acceptance tests, solutions and experiments on the lessons through its part (11 pages with code). Parts V–VII exercises gained code-writing tasks, and a review corrected their explanations and added tests that kill seven planted bugs.
- **Checkpoint debugging.** `checkpoints:check` applies each of the 25 documented Part I–III bugs and compares the failing tests with `checkpoint-bugs.json`.
- **Gaps closed by mutation.** New tests catch mutations that previously survived in the lesson code.
- **Accessibility.** Axe checks in the browser suite; roving tab focus in the Tensor Explorer grid; a live summary in the Derivative Explorer.
- **Site.** A size line in each lesson's header; instruments load on demand and link prefetching is off, which halved the theme bundle (49.6 KB to 24.2 KB gzipped); the glossary is split into five pages, with old links redirected; six lessons embed the instrument they describe.
- **Branch protection.** `main` requires Site, Browser tests, Engine and Verify lesson code (all parts). The workflows and jobs are listed in the handoff, §1.

Measured on `main` at `15aa560`: `npm test` 133 passed; 178 pages and 39,443 links with zero problems; 126 Playwright tests; on Linux CI, 44 lesson files with 40 final outputs and 12 milestones matched, and 11 practice pages.

## Rust review fixes (2026-12-26)

A review of the lesson code found four behaviour bugs, twelve mutants that the tests did not catch, and incomplete doc comments. Each behaviour fix has an assertion that failed before the fix. Each of the twelve mutants passed the old tests and fails the new ones. No Rust test function was added, so every recorded `cargo test` count is unchanged; one Lab unit test was added.

- **Allocation limit.** `element_count` (Part III `shape.rs`) also returns `SizeOverflow` when the count exceeds `isize::MAX / 8`, the most `f64` values one allocation can hold. Before, `Tensor::zeros(&[usize::MAX / 8, 1])`, deriva-cpu `matmul` and `matmul_with` (all six methods) for `[usize::MAX / 8, 0] × [0, 1]`, both CPU `sum_axis` on `[0, usize::MAX / 8]`, and `loss::one_hot(&[0], usize::MAX / 8)` panicked with "capacity overflow". Part III `reduce_axis` no longer reserves a lane buffer when there are no lanes, so `Tensor::zeros(&[0, usize::MAX / 8]).sum_axis(1, false)` gives an empty result instead of panicking. The `SizeOverflow` message now reads "has too many elements to store" (one recorded output re-captured).
- **`ln` slope at `-0.0`.** Part II `Op::Log`, Part III and Part VII `ln_domain`, and the Visual Lab rule gave `-inf` at `-0.0`. They now give `+inf`, as at `0.0`. Positive inputs give bit-identical results.
- **`sum_to_shape` errors.** Both `ShapeMismatch` errors now put the tensor's shape on the left and the target on the right. This adds `sum_to_shape_adds_the_copies` to Part III checkpoint bug D's failing set, which now has 11 tests (re-recorded, page updated).
- **Mutants now killed.** New assertions in existing tests now catch twelve mutants that the old tests let through: `Var::mean` dividing by `len + 1`; `mean_axis` dividing by `len.max(2)`; `Standardizer` with a `1e-3` constant threshold; `METHOD_TRACE` recording only after the shape check; the model archive's `<=` on `MAX_PARAMETERS`, `MAX_PARAMETERS = 1 << 21`, `MAX_WIDTHS = 16` and a 7-byte magic check; and four Metal `magnitude_bound` mutants (sum without its length factor, matmul without `k`, matmul without `4k`, tanh bound 0.5).
- **Doc comments.** `NotFinite` is now documented on `log_softmax`, `cross_entropy`, `Standardizer::fit` and `Standardizer::apply`. `one_hot` now lists `SizeOverflow`, and `NonFiniteResult` now covers an overflowing difference of samples. `norm` now states where squaring overflows (above about 1.3e154) and underflows to 0 (below about 1.6e-162), and what that means for the descent tolerance.

Verified on Apple M3: `scripts/check.sh` and the Metal suite in `reference-engine/`; `verify:code` (44 lesson files, 41 final outputs, 12 milestones); `verify:practice` (11 pages); `checkpoints:check`; `npm test` 135 passed.

## The engine is the product (2026-12-26)

The finished engine is presented as the product the course builds, not as a reference answer (decision 0019). `reference-engine/` is now `deriva/`, with a product README (what it does, its seven crates, how to run it, how to build it yourself); the scripts are `product:check`, `product:write` and `product:snapshot` (`docs/scripts/product.mjs`). It is still generated from the lessons and checked in CI, so the course and the product cannot drift apart. The required check `Engine (fmt, clippy, tests)` keeps its name. Dated sections above keep the old folder name.

## Whole-site checks and learner walkthroughs (2026-12-26)

- **Every page in the browser (#31, #36, #37).** `every-page.spec.ts` loads all 177 built pages at 375 px and checks the status, console, unrendered TeX, horizontal overflow and axe-core's WCAG 2.2 AA rules. The first sweeps found two inline equations too wide for a phone (now display equations) and, in the dark theme, a homepage button at 4.17:1 contrast (now 7.4:1). The homepage joined the axe pages tested in both themes.
- **External links (#32).** `npm run check:external` checks the course's 158 external URLs and their anchors, weekly in CI. Its first run fixed three: a renamed Rust Reference anchor, a removed WGSL anchor and Pixar's moved *Shade Trees* PDF (now cited by DOI).
- **The product's front doors (#34, #35).** The README, homepage and architecture page present `deriva/` as the product the course builds; the README's run commands were run.
- **Learner walkthroughs (#38, #39).** Agents followed every implementation lesson literally, from an empty folder (Parts I–II) or from `product:snapshot` after Parts II and IV, including every Metal test on Apple M3. Every command, recorded output, test count and quoted error matched. They found stale doc-test line numbers in an unchecked excerpt, milestone commands given only in tab titles (all 12 now have a command block), a step that tested a file before anything compiled it, a wrong test-helper comment, three unexplained primitives, unanchored theory links and an experiment without its code.

## Key ideas recaps and repository details (2026-12-26)

The owner approved both open suggestions. Every Part I–VII theory page (65) now has a `## Key ideas {#key-ideas}` section before its misconceptions: three to six bullets restating what the page taught, adding nothing new, each checked against its page by an independent reviewer. `authoring/SPEC.md` adds the section to the theory template. The GitHub repository now has a description ("Deriva: a deep-learning engine in Rust, built from first principles, and the course that teaches you to build it"), the site as its website and the topics rust, deep-learning, autograd, tensors, gpu and education.

## GPU backends beyond Metal (2026-12-26)

Part VI's device code selects its wgpu backend by operating system: Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows (decision 0020, amending 0012). Every host-side rule is unchanged (`f32` only, element and magnitude caps, NaN and infinity rejection). Part VI theory 2 gains a section on backends, adapters and portability; the probe's NaN rows are labelled as Metal observations, and the `tanh(1)` probe tolerance follows WGSL's 1e-5 bound. A new non-required workflow (`gpu.yml`) runs the opt-in GPU tests of `deriva-gpu` and `deriva-engine` on Mesa's lavapipe, a Vulkan driver on the CPU. Recorded GPU outputs stay labelled with the Apple M3 / Metal stack. Hardware Vulkan was type-checked only, and DX12 has never been built.

## Four Part VIII implementation experiments (2026-12-26)

Part VIII gains four implementation experiments, each linked from its theory page: Hessian-vector products (central differences of reverse-mode gradients, not forward-over-reverse), CSR sparse matrix products (bit-identical to `Tensor::matmul`; timings only in labelled text), int8 quantization of the Iris capstone model (no held-out prediction changed), and simulated reduced-precision training (storage rounding on the f64 engine, not hardware mixed precision). They add twelve files to `deriva-engine` (examples, support modules and 52 tests) with no dependency change; 66 of 68 mutants were killed and the two survivors are equivalent. Six glossary terms were added.

## Part X: Attention and Transformers (2026-12-26)

Part X adds 7 theory lessons, 5 implementation lessons and practice pages (exercises, 9 experiments, a checkpoint with six debugging bugs) for a new crate, `deriva-attention`, built only from existing `Var` operations (decision 0021): one-hot embeddings, sinusoidal positions, a masked stable softmax, multi-head attention, layer norm with the square root composed from `exp` and `ln`, a pre-norm transformer block, a k-back task and a character language model trained on a public-domain excerpt of the Declaration of Independence. No earlier crate or lesson changed and no dependency was added. Verified on Apple M3: `verify:code` for Parts I–VIII and X (49 lessons, 47 outputs, 17 milestones), `verify:practice` (13 pages), the Part X checkpoint bugs, and 36 of 36 mutants killed. Training outputs are `Output of (macOS)` (platform maths); Linux runs them without comparing. 43 glossary terms were added.

## Part IX: Convolutional Networks (2026-12-26)

Part IX adds 6 theory lessons, 5 implementation lessons and practice pages (exercises, experiments, and a checkpoint that builds max pooling from existing operations, with five debugging bugs) for a new crate, `deriva-vision`, built from existing `Var` operations (decision 0022): patch extraction as a `matmul` with a constant 0/1 selection matrix, a `Conv2d` layer, average pooling as a constant matrix, and seeded synthetic 8×8 shape images. In the capstone, with settings fixed before the first run, a CNN with global average pooling (1,316 parameters) classified shapes at unseen positions with accuracy 0.835 against 0.225 for an MLP (1,315 parameters) and 0.270 for a CNN with a flattened head; over model seeds 1–10 the CNN scored 0.820–0.935 and the other two 0.200–0.365 (chance 0.25). No earlier crate or lesson changed and no dependency was added. Verified on Apple M3: `verify:code` for Parts I–IX (49 lessons, 46 outputs, 13 milestones), `verify:practice`, the Part IX checkpoint bugs, and 40 of 41 mutants killed (the survivor is caught by recorded outputs). Trained outputs are `Output of (macOS)`. 25 glossary terms were added.

## Visual Lab instruments, content reviews and walkthroughs of the new material (2026-12-28)

- **Instruments (#49, #50).** The Convolution Explorer (Part IX: filter, stride, padding, receptive field, selection-matrix columns, average pooling) and the Attention Explorer (Part X: scaled scores, the row-maximum shift, masked softmax, outputs, ties and NaN rows named) are embedded in Part IX theory 2 and Part X theory 4. Each has a tested maths library with fixtures from the course's own Rust output and was independently reviewed; the Lab has ten instruments.
- **Content reviews (#51).** Independent reviewers reproduced every recorded output, test count and capstone seed of Parts IX and X and the four Part VIII experiments, and confirmed 25 problems in the prose, all fixed. The most important: the Part X k-back result without position codes matches an order-blind rule (519 of 1,400), so it shows the mask restricts answers to visible tokens, not that order leaks through it.
- **Learner walkthroughs.** Agents followed the Part IX and X implementation lessons and practice pages literally from per-part snapshots; every command, output and count matched. Ten followability fixes were made, among them the overlapping-pooling experiment's printing calls, the attention output projection's parameter index (6), `--no-fail-fast` for lesson 2's experiments, and checkpoint counts that exclude the learner's own checkpoint files.
- **Reference pages.** Notation, Rust Concepts, Algorithms and Technology Decisions gained Part IX and Part X sections (about 120 rows), rebuilt from the published pages after the authors' hand-off files were lost with a temporary folder.

## Part XI: Shipping Deriva and figures for Parts IV–X (2026-12-29)

- **Figures (#53).** 21 inline SVG figures for the theory pages of Parts IV, V, VII, VIII, IX and X (which had none), from the neuron and training loop to the attention head and the language model's loss; charts use only recorded numbers, and an independent review recomputed every value. The lesson word counter no longer counts SVG text.
- **Part XI.** 4 theory lessons, 5 implementation lessons and practice pages for three new crates (decision 0023): `deriva-io` (strict CSV, image and text loaders; one versioned container, `DRVAIO`, for MLP, CNN and transformer model files, with sizes checked before allocation), `deriva` (an umbrella crate with a prelude) and `deriva-cli` (the `deriva` program: train, predict, generate and inspect for all three model types, standard-library argument parsing, exit codes 0/1/2). Run with its defaults, the program reproduces Part VIII (27/30), Part IX (0.900 seen, 0.835 unseen) and Part X (loss 2.4545, the same generated text) through files and new processes. No earlier crate or lesson changed and no dependency was added. Verified on Apple M3: `verify:code` for all eleven parts (63 lessons), `verify:practice` (15 pages), the Part XI checkpoint bugs, and mutation testing (deriva-io 74 of 75 mutants killed, deriva-cli 19 of 20; both survivors explained). 33 glossary terms were added.
- **Release binaries (decision 0024).** `release.yml` builds the `deriva` program for macOS (arm64, x86-64), Linux (x86-64, arm64; glibc 2.35+) and Windows on native runners, runs the `deriva-io`, `deriva` and `deriva-cli` tests on each, smoke-tests every packed archive, and on a `v*` tag creates a draft GitHub release with `SHA256SUMS` and third-party licence notices. Not published to crates.io (the name `deriva` is taken; `deriva-ml` is reserved in the decision if that changes).

## Visual Laboratory learner walkthrough (2026-12-30)

An agent used every instrument and its lesson embeds as a learner would, in both themes and at 390 px, and 13 findings were fixed:
- **Wrong text.** The tanh experiment now gives 1 − tanh²(0.7) ≈ 0.6347, and the finite-difference experiment says to work on paper, because there is no control for a. The GPU reduction model no longer says spare threads do no work: they load 0 and reach every barrier, and they are drawn active. The Part V and Part VI embed instructions now describe what the instrument does. The Gradient Explorer caption says "stronger colour" instead of "darker", which was wrong in the dark theme. The Attention Explorer tells underflow (0 / 0) from overflow (inf / inf).
- **Display.** Plot tick labels and grid cells now use compact numbers that fit (1e47, 9e6, 493), and every grid cell gives its full value as its title and accessible name. A typed x far outside a function's range centres the plot on the point. A diverged gradient-descent point stays pinned to the plot edge, labelled "left the plot".
- **Interaction.** Hovering a tensor cell no longer selects it. Play buttons that reach the end use `aria-disabled`, so keyboard focus stays on them. A snapshot with no backward steps hides the playback panel.
- **Progressive reveal.** Two new props hide what a lesson has not taught yet: `:stages="['A']"` on the Computational Graph Inspector (Part II theory 3) and `reveal="network"` on the Neural Network Playground (Part IV theory 1, which shows no training or loss). The Function stage of the Derivative Explorer has its own caption.

Unit tests and browser tests were added for each change.

## Part XII: Training Better Networks (2026-12-30)

- **Pages.** 5 theory lessons (square roots, maxima and gathers; learning-rate schedules; exploding gradients and clipping; dropout and training modes; batch normalization), 6 implementation lessons and practice pages (exercises, experiments, checkpoint with bugs A–F). Decision 0025.
- **Code.** `deriva-tensor`'s `ops.rs`, `autograd.rs` and `backward.rs` are reprinted from Part VII with additions only: `sqrt`, `maximum`, `max_axis`, `gather`, `scatter_add` and `Var::set_grad`, each with a gradient rule and stated corner conventions. A new crate, `deriva-train`, holds a gather-based cross-entropy, step, cosine and warmup schedules, global-norm clipping, the `Scheduled` wrapper (steps at the base rate, then rescales the change, exact up to rounding), a shared training/evaluation mode handle, inverted dropout, `fit_with_mode` and batch normalization with running statistics. The umbrella crate exports it as `deriva::train`. No new third-party dependency.
- **Experiments.** Each first reproduces the earlier part's published numbers (Part IX 0.0170 / 0.580 / 0.225 and 0.900 / 0.835, Part X 2.4545). Dropout lowered Part IX's MLP validation loss but not its accuracy over 10 seeds; schedules beat the constant rate on the Part X model (one seed); over 10 seeds, clipping kept every SGD run finite at rate 1.0 (four unclipped runs diverged) but rescued only 3 of 10 at rate 0.3, while batch norm never collapsed at 0.3 and had the best mean accuracy at every rate; batch norm in the Part IX CNN improved accuracy in all five seeds (practice). An independent review found single-seed over-claims, a wrong exercise answer and a clipping overflow; all were fixed and the E2 and E4 claims now rest on ten seeds.
- **Verification (Apple M3).** `verify:code` for all twelve parts (69 lesson files, 93 final and 26 milestone outputs), `verify:practice` (17 pages), 48 checkpoint bugs, 51 earlier Part VII–XI outputs re-run on the Part XII snapshot, mutation testing (23 of 27 killed, 4 equivalent, plus the two survivors the review found, now killed). 17 glossary terms added.

## Part XII learner walkthrough (2026-12-31)

An agent followed the Part XII lessons and practice pages literally from the Part XI snapshot; every command, output and ten-seed claim reproduced. 7 findings and 11 nits were fixed: the checkpoint's debug command gains `--no-fail-fast` and a note to move the section 2 file aside; `errors_match_part_iv_in_the_same_order` gains a case (`[3]`) that makes the "swap the checks" experiment fail a test; lesson 6 says its dropout training loss was measured with dropout active (0.3132 in evaluation mode, E7) and no longer asserts seed variation or a clipping mechanism it did not measure; experiment E2-batch now asks for batch sizes 32–300 and records measured results. Verified on Apple M3: `verify:code` for all twelve parts, `verify:practice`, `checkpoints:check`, build, link check and the Part XII browser sweep.

## Known limitations and open decisions

- **Owner decisions pending:** decision 0007 review; keep or revert the PRD rename. See the handoff, §3.4.
- **Known engine limits:** deep graphs overflow the stack on drop (Parts II and III, documented).
- **Documentation build dependencies:** `npm audit` reports advisories in build-time tools only (Vite and esbuild in the local `npm run dev` server, which listens on localhost; cheerio via `markdown-it-mathjax3` 4.3.2, which parses only the course's own Markdown). VitePress 1.6.4 is the latest stable release, and `markdown-it-mathjax3` 5.x replaces the vulnerable chain with a native-addon dependency, so neither is adopted yet. The published site ships none of these.
- **Part IV limits:** distinct untied parameter handles; rank-based weight-decay policy; parameter-only early-stop restoration; evaluation still creates a transient graph; biased finite-bit index sampling; platform-dependent transcendental rounding. Small synthetic successes do not establish broader generalization.
- **Pre-existing homepage warning:** the VitePress 1.6.4 `VPHomeContent.vue` wrapper emits a Vue hydration-style warning (`--vp-offset`). Reproduced in the earlier prepublication build as well as the updated homepage. HTTP 200, no overflow; all Part IV pages are clean. No dependency or theme workaround was introduced.
- **Part V limits:** standalone plain-tensor CPU operations do not replace autograd or accelerate the trainer automatically; pure deterministic closures are a numerical precondition; fixed trees are build/platform policies, not exact-real or NaN-payload guarantees. Benchmark constants are teaching choices and the short four-worker campaign is exploratory; original timed-byte hash is unavailable.
- **Part VI limits:** bounded f32 operations over plain tensors, with recorded results from Metal on Apple M3; Vulkan runs in CI on lavapipe only, hardware Vulkan is untested and DX12 has never been built. GPU autograd and integration with training require later work. Timing observations cover this hardware and these boundaries. The shader probe does not identify which compiler lowering produced the observed NaN behavior.
- **CI scope:** pull requests run the Node tests, build, link check, browser tests, the product's checks, the Linux lesson replay, practice pages and checkpoint bugs. The macOS output comparison runs weekly, and the opt-in Metal suite runs only on a Mac with a GPU, by hand.
- **Development dependency:** the course lockfile includes esbuild 0.21.5. The upstream advisory concerns esbuild’s own development server. GitHub Pages serves the static build. See [decision 0003](research/decisions/0003-documentation-stack.md).

## Next milestone

The handoff lists the one remaining deferred P3 item (fact-check ledger hygiene, in the git-ignored authoring files), including the fact-check ledger work (§6), and the two owner decisions (§3.4).
