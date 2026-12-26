# Testing Strategy

Deriva is numerical code, where the dangerous bugs are not crashes but plausible-looking wrong numbers. Its tests are designed around that.

## Levels of testing

| Level | Where | What it proves | Example |
| --- | --- | --- | --- |
| Unit tests | `#[cfg(test)] mod tests` in the same file | Small pieces satisfy the assertions run against them, including tests of private helpers and validation cases | `rejects_steps_that_do_not_change_x` |
| Integration tests | `crates/<crate>/tests/` | The public API supports the mathematical claims of the course | `central_difference_is_second_order_accurate` |
| Doc tests | Code blocks in `///` comments | Documented examples still compile and run | The example on `forward_difference` |
| Lesson-code verification | `cd docs && npm run verify:code` | Extracts complete files into a temporary project, runs the selected lessons’ checks and compares recorded output exactly; also stops at each lesson milestone (`(milestone N)` blocks) and checks the files written so far and the milestone's output | Replays 44 implementation lessons across Parts I–VIII, with milestones in six of them |
| Practice-page code | `cd docs && npm run verify:practice` | Builds the lessons through each practice page's part, adds the page's files (checkpoint solutions with their acceptance tests, experiment programs), runs the checks and compares recorded output | Part VII's `systems_experiment` output |
| Checkpoint debugging exercises | `cd docs && npm run checkpoints:check` | Applies every documented one-line bug in the Part I–III checkpoints to the lesson code and checks that exactly the tests named in `scripts/checkpoint-bugs.json` fail, so the answers cannot drift from the code | Part III bug A fails four tests and the crate's documentation test |
| Visualization tests | `cd docs && npm test` | Node checks the extracted TypeScript math and validation used by the instruments | Derivative and finite-difference fixtures in `finite-difference.test.ts` |
| Browser tests | `cd docs && npm run build && npm run test:e2e` | Playwright loads the built site in Chromium at 375 px: every built page once in the light theme, and key pages and instruments in light and dark, render without console errors, unrendered TeX or horizontal scrolling, and every page passes axe-core's WCAG 2.2 AA rules; the lab number controls accept and reject input as documented, lesson progress survives a reload, and axe-core finds no WCAG 2.2 AA violations on key pages and every instrument, with keyboard focus and blocked-storage checks | `lab-controls.spec.ts` checks that a typed `h = 3.14159` is kept exactly and that `0` is rejected |
| Generated-input tests | In the learner’s Rust test suite | Fixed seeds supply varied inputs for checking specific invariants | Part III checks add, multiply and sum identities across generated contiguous and permuted tensors |
| End-to-end training examples | Runnable examples in the learner workspace | Replay the recorded results on specific fixtures | Part IV’s XOR and first classification model |

## Techniques for numerical correctness

1. **Exact cases.** Choose inputs where theory gives an exact answer and every value is exactly representable, then use `assert_eq!`. Example: $h = 0.5$ on $x^2$ ([Numbers §3](/course/theory/06-numbers-inside-a-computer#_3-most-decimals-are-not-exact)).
2. **Analytic comparisons with justified tolerances.** Compare against a hand-derived derivative, with a tolerance chosen from the expected error size, not picked until the test passes.
3. **Shape-of-error tests.** Check *how* the error changes, such as halving $h$ halving or quartering the error. A buggy formula can pass one tolerance check by luck; it is very unlikely to pass a convergence-rate check.
4. **Validation tests.** Every rejected input class gets a test. Accuracy tests never notice weak validation.
5. **Cross-implementation checks.** Compare TypeScript and Rust on shared fixtures with appropriate tolerances. Rust’s `f64::sin` does not promise bit-identical results across platforms or versions.

## Testing parallel code

Parallel code can be wrong in three separate ways, and each needs a different check. Part V's tests (in `deriva-cpu`) cover all three.

1. **Data races.** Safe Rust rejects them at compile time: a closure shared by workers must be `Sync`, and two workers cannot hold `&mut` to the same slice. No test is needed, or could reliably find one. Tests stay necessary for the logic the compiler cannot see, such as a partition that skips or repeats an element. `every_element_is_written_for_any_number_of_threads` runs every length from 0 to 19 against 1, 2, 3, 8 and 30 workers, including more workers than elements.
2. **Numerical reproducibility.** Race-free is not reproducible. A floating-point sum depends on how it is grouped, so a parallel reduction must fix its grouping independently of the pool. `sums_and_means_have_the_same_bits_in_every_pool` compares `to_bits()` against the sequential result in pools of 1, 2, 3, 4, 7 and 8 threads, at sizes on both sides of the parallel threshold. `repeated_runs_in_one_pool_give_one_result` repeats one sum 200 times. These tests only mean something if a different grouping would change the bits, so `the_data_of_these_tests_does_expose_the_grouping` checks that it does on the same data. A reproducibility test whose inputs every grouping sums identically proves nothing.
3. **Scheduling and failure.** Whether work actually left the calling thread, and what happens when a worker panics, are not visible in any output value. Tests record `thread::current().id()` in a `Mutex<HashSet<_>>` (`small_tensors_stay_on_the_calling_thread`, `the_work_is_split_over_the_requested_threads`) and use `catch_unwind` or `#[should_panic]` to check that a worker's panic reaches the caller (`a_panic_in_a_task_reaches_the_caller`). Assert only what the scheduler guarantees: a count of distinct threads can be checked for the scoped version, which starts exactly the threads it partitions for, but Rayon may run any job on any worker.

Never time a test that records thread identities: the lock is instrumentation and changes the timing. See [Rayon §5](/course/part-5/theory/10-rayon#parallel-test-primitives) for the primitives and [Synchronization](/course/part-5/theory/09-synchronization#atomics) for why race-free addition is still not reproducible.

## Testing the tests

A deliberately broken implementation tests whether an existing assertion can detect that defect. While writing the course, deliberate bugs were introduced into the lesson code one at a time (a missing halving, a flipped sign, a removed check, weakened validation), and each one made at least one test fail. The [Part I Checkpoint](/course/practice/part-1-checkpoint#_3-debug-an-incorrect-implementation) has you repeat this.

The lesson verifier was tested the same way: changing one digit of a lesson's printed output, or breaking a formula in a lesson's code, made `npm run verify:code` fail.

## Rules

- Never paste output into a lesson that was not produced by running the command.
- Re-capture output whenever lesson code changes, then run `npm run verify:code`.
- Keep unit and integration tests separate.
