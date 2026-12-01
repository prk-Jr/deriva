## 0002: Numerical differentiation API

- **Status:** Accepted
- **Date:** 2026-11-28
- **Release:** 0.1

### Context

Release 0.1 requires forward and central differences with input validation. The PRD asks for explicit error handling, documented public APIs and minimal dependencies.

### Decision

```rust
pub fn forward_difference<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>;
pub fn central_difference<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>;
```

- **Free functions**, not a trait or struct. There is only one implementation of each method, and nothing to configure beyond `h`.
- **`F: Fn(f64) -> f64`.** Accepts closures, named functions and function pointers. `Fn` rather than `FnMut` rejects closures that directly modify captured state. It does not prove purity (interior mutability and I/O remain possible), so purity is documented as the caller's responsibility.
- **`f64` only.** Generic numeric types would add complexity with no current consumer.
- **The caller chooses `h`.** There is no default and no automatic step selection. Choosing `h` is the lesson's central experiment; a hidden default would hide it. Recommended values are documented.
- **Typed errors, with no dependency.** `DerivativeError` is a `Copy` enum with six variants: `NonFinitePoint`, `InvalidStep`, `StepTooSmall`, `StepTooLarge`, `NonFiniteEvaluation` and `NonFiniteResult`. `Display` and `std::error::Error` are implemented by hand, without `thiserror`.
- **`StepTooSmall` and `StepTooLarge`.** Each sample point (`x + h`, and `x - h` for the central method) must be finite and different from `x`. This guarantees two distinct samples. It does **not** guarantee accuracy: `f(x + h)` can still round to `f(x)`, and steps barely above the spacing are accepted but inaccurate. The lessons say so explicitly.
- **Central quotient without doubling the step.** The code computes `(f(x+h) - f(x-h)) / h * 0.5` instead of dividing by `2h`, because `2h` overflows for `h` near `f64::MAX`. Multiplying by `0.5` is exact unless the result is subnormal (below about 2.2e-308), where it can round a second time and differ in the last bit, or unless the first division `/ h` overflows although the halved value would not. The example output was unchanged by this change.
- **The plain formula as the denominator.** The functions divide by `h` (or `2h`), not by the step actually realised in floating point, `(x + h) - x`. That keeps the code identical to the formula taught. Using the realised step is a known refinement and a candidate experiment.

### Alternatives considered

| Alternative | Why not now |
| --- | --- |
| Return `f64` and let `NaN` signal errors | `NaN` propagates silently; the course stresses visible failure |
| Panic on invalid input | Libraries should let callers decide |
| `thiserror` | Saves about 20 lines; the hand-written impl is itself educational |
| A forward-difference step-size heuristic (e.g. `sqrt(ε)·max(1, \|x\|)`) | Hides the experiment; can be added later as a separate helper |
| A `Differentiator` trait | No second implementation yet; revisit when automatic differentiation arrives |

An independent review of the first draft found the purity claim, the missing overflow checks and the overflowing `2h`. All three were corrected before the API was published in the lesson.

### Consequences

- Gradient checking in later releases can reuse these functions directly.
- Multi-variable gradients (Release 0.2) will need a new API over `&[f64]`; this API does not constrain that.
