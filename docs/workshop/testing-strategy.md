# Testing Strategy

Deriva is numerical code, where the dangerous bugs are not crashes but plausible-looking wrong numbers. Its tests are designed around that.

## Levels of testing

| Level | Where | What it proves | Example |
| --- | --- | --- | --- |
| Unit tests | `#[cfg(test)] mod tests` in the same file | Small pieces satisfy the assertions run against them, including tests of private helpers and validation cases | `rejects_steps_that_do_not_change_x` |
| Integration tests | `crates/<crate>/tests/` | The public API supports the mathematical claims of the course | `central_difference_is_second_order_accurate` |
| Doc tests | Code blocks in `///` comments | Documented examples still compile and run | The example on `forward_difference` |
| Lesson-code verification | `cd docs && npm run verify:code` | Extracts complete files into a temporary project, runs the selected lessons’ checks and compares recorded output exactly; also stops at each lesson milestone (`(milestone N)` blocks) and checks the files written so far and the milestone's output | Replays 43 implementation lessons across Parts I–VIII, with milestones in six of them |
| Practice-page code | `cd docs && npm run verify:practice` | Builds the lessons through each practice page's part, adds the page's files (checkpoint solutions with their acceptance tests, experiment programs), runs the checks and compares recorded output | Part VII's `systems_experiment` output |
| Checkpoint debugging exercises | `cd docs && npm run checkpoints:check` | Applies every documented one-line bug in the Part I–III checkpoints to the lesson code and checks that exactly the tests named in `scripts/checkpoint-bugs.json` fail, so the answers cannot drift from the code | Part III bug A fails four tests and the crate's documentation test |
| Visualization tests | `cd docs && npm test` | Node checks the extracted TypeScript math and validation used by the instruments | Derivative and finite-difference fixtures in `finite-difference.test.ts` |
| Browser tests | `cd docs && npm run build && npm run test:e2e` | Playwright loads the built site in Chromium at 375 px, light and dark: pages and instruments render without console errors or horizontal scrolling, the lab number controls accept and reject input as documented, lesson progress survives a reload, and axe-core finds no WCAG 2.2 AA violations on key pages and every instrument, with keyboard focus and blocked-storage checks | `lab-controls.spec.ts` checks that a typed `h = 3.14159` is kept exactly and that `0` is rejected |
| Generated-input tests | In the learner’s Rust test suite | Fixed seeds supply varied inputs for checking specific invariants | Part III checks add, multiply and sum identities across generated contiguous and permuted tensors |
| End-to-end training examples | Runnable examples in the learner workspace | Replay the recorded results on specific fixtures | Part IV’s XOR and first classification model |

## Techniques for numerical correctness

1. **Exact cases.** Choose inputs where theory gives an exact answer and every value is exactly representable, then use `assert_eq!`. Example: $h = 0.5$ on $x^2$ ([Numbers §3](/course/theory/06-numbers-inside-a-computer#_3-most-decimals-are-not-exact)).
2. **Analytic comparisons with justified tolerances.** Compare against a hand-derived derivative, with a tolerance chosen from the expected error size, not picked until the test passes.
3. **Shape-of-error tests.** Check *how* the error changes, such as halving $h$ halving or quartering the error. A buggy formula can pass one tolerance check by luck; it is very unlikely to pass a convergence-rate check.
4. **Validation tests.** Every rejected input class gets a test. Accuracy tests never notice weak validation.
5. **Cross-implementation checks.** Compare TypeScript and Rust on shared fixtures with appropriate tolerances. Rust’s `f64::sin` does not promise bit-identical results across platforms or versions.

## Testing the tests

A deliberately broken implementation tests whether an existing assertion can detect that defect. While writing the course, deliberate bugs were introduced into the lesson code one at a time (a missing halving, a flipped sign, a removed check, weakened validation), and each one made at least one test fail. The [Part I Checkpoint](/course/practice/part-1-checkpoint#_3-debug-an-incorrect-implementation) has you repeat this.

The lesson verifier was tested the same way: changing one digit of a lesson's printed output, or breaking a formula in a lesson's code, made `npm run verify:code` fail.

## Rules

- Never paste output into a lesson that was not produced by running the command.
- Re-capture output whenever lesson code changes, then run `npm run verify:code`.
- Keep unit and integration tests separate.
