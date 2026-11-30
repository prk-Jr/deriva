# Testing Strategy

Deriva is numerical code, where the dangerous bugs are not crashes but plausible-looking wrong numbers. Its tests are designed around that.

## Levels of testing

| Level | Where | What it proves | Example |
| --- | --- | --- | --- |
| Unit tests | `#[cfg(test)] mod tests` in the same file | Small pieces behave exactly, including private helpers and every validation rule | `rejects_steps_that_do_not_change_x` |
| Integration tests | `crates/<crate>/tests/` | The public API supports the mathematical claims of the course | `central_difference_is_second_order_accurate` |
| Doc tests | Code blocks in `///` comments | Documented examples still compile and run | The example on `forward_difference` |
| Lesson-code verification | `cd docs && npm run verify:code` | The files printed in lessons build, pass every check and print exactly the documented output | Extracts the 10 lesson files into a temporary project |
| Visualization tests | `cd docs && npm test` | The browser explorer uses the same formulas and validation as the Rust code | 17 tests in `finite-difference.test.ts` |
| Property-based tests | Upcoming | Invariants over many random inputs | Planned when tensor shapes arrive (Part III) |
| End-to-end training tests | Upcoming | Small networks actually learn | Planned for Part IV |

## Techniques for numerical correctness

1. **Exact cases.** Choose inputs where theory gives an exact answer and every value is exactly representable, then use `assert_eq!`. Example: $h = 0.5$ on $x^2$ ([Numbers §3](/course/theory/06-numbers-inside-a-computer#_3-most-decimals-are-not-exact)).
2. **Analytic comparisons with justified tolerances.** Compare against a hand-derived derivative, with a tolerance chosen from the expected error size, not picked until the test passes.
3. **Shape-of-error tests.** Check *how* the error changes, such as halving $h$ halving or quartering the error. A buggy formula can pass one tolerance check by luck; it is very unlikely to pass a convergence-rate check.
4. **Validation tests.** Every rejected input class gets a test. Accuracy tests never notice weak validation.
5. **Cross-implementation checks.** The TypeScript explorer and the Rust code are tested against the same inputs, with a tolerance, because `sin` differs between platforms in the last bit.

## Testing the tests

A test that never fails proves nothing. While writing the course, deliberate bugs were introduced into the lesson code one at a time (a missing halving, a flipped sign, a removed check, weakened validation), and each one made at least one test fail. The [Part I Checkpoint](/course/practice/part-1-checkpoint#_3-debug-an-incorrect-implementation) has you repeat this.

The lesson verifier was tested the same way: changing one digit of a lesson's printed output, or breaking a formula in a lesson's code, made `npm run verify:code` fail.

## Rules

- Never paste output into a lesson that was not produced by running the command.
- Re-capture output whenever lesson code changes, then run `npm run verify:code`.
- Keep unit and integration tests separate.
