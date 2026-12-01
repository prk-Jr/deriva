## 0006: Numerical gradients and gradient descent API

- **Status:** Accepted
- **Date:** 2026-11-30
- **Release:** 0.2–0.3

### Context

Part I needs multi-input numerical gradients and a basic optimizer, building on decision 0002.

### Decision

- `forward_gradient` and `central_gradient` take `&[f64]`, return `Vec<f64>`, and call the one-input functions through a closure for each coordinate.
- `GradientError::Coordinate { index, source }` wraps `DerivativeError`.
- `gradient_descent(f, gradient, start, settings)` takes the gradient as a function. Divergence is a `StopReason`; errors mean the request could not run.
- `descent_step` updates `&mut [f64]` in place and panics on mismatched lengths.

### Alternatives considered

| Alternative | Why not |
| --- | --- |
| A reusable scratch buffer, `n + 1` evaluations | Duplicates the formulas and their validation |
| Const-generic arrays | Dimensions are usually known only at run time |
| Finite differences inside the optimizer | Ties it to one gradient source |
| An `Optimizer` trait | Only one algorithm until Part IV |

### Consequences

- A gradient costs `2n` evaluations and one allocation per evaluation.
- In the demonstrated diverging run, the numerical gradient reports `StepTooSmall` because the step no longer changes the large coordinate.
