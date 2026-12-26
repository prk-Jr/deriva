## 0018: Runnable milestones inside long implementation lessons

- **Status:** Accepted
- **Release:** After Part VIII
- **Date:** 2026-12-25

### Context

The longest implementation lessons asked learners to paste about 490 to 1,100 lines before anything ran, and several said so explicitly ("after copying the remaining files…"). A mistake made early then surfaced only at the end, mixed with everything else. Lessons must contain complete files, never fragments (`authoring/SPEC.md`), and `verify:code` kept only the last block per path in a lesson, so an intermediate version of a file would never have been checked.

### Decision

Allow milestones: a block titled `<path> (milestone N)` is a complete intermediate version of a file, and `Output of (milestone N): <command>` records what the learner sees at that point. `docs/scripts/lesson-files.mjs` (`lessonPlan`) parses them. `verify:code` replays the page in order up to the last block of each milestone, runs the full checks and compares the milestone outputs. Then it checks the final, untagged files exactly as before. For `cargo test` milestone outputs, the order of `test … ok` lines and the timings are ignored. The parser rejects milestones without an output block, numbers out of order, malformed suffixes, and milestone files that no later untagged block replaces, so the final state of every lesson, and therefore `reference-engine/` and the checkpoint exercises, is unchanged.

The six heaviest lessons (Part I lesson 1, Part II lesson 6, Part III lesson 6, Part IV lessons 1 and 6, Part VII lesson 6) gained one to three milestones each.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| Split long lessons into more pages | Changes the curriculum and URLs; each page still ends with one large paste. |
| Unchecked "run this now" prose | Cheap, but nothing would catch an intermediate file that stops compiling. |
| Separate milestone-only files (`examples/milestone_1.rs`) | They would stay in the learner's project but not in `reference-engine/`, so the two would differ. |
| Patches or "add these lines" fragments | Breaks the complete-files rule that the course is built on. |

### Consequences

Learners run something after 136 to 490 pasted lines instead of about 490 to 1,100. The cost is some duplicated code, because the intermediate versions are pasted and then replaced, and each milestone adds one full check run to `verify:code`. Intermediate files must keep everything that earlier lessons' code uses and be clippy- and fmt-clean.
