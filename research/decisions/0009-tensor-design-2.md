## 0009: Tensor autograd representation

- **Status:** Accepted
- **Date:** 2026-11-30
- **Release:** 0.6

### Context

Reverse mode must handle shared nodes, broadcasting and parameter updates, independently of `deriva-autograd`.

### Decision

`Var` holds `Rc<Node>`; an `Op` enum holds saved tensors. The pass uses an explicit stack and a pass-local gradient map; `sum_to_shape` is applied once, after every rule. Gradients accumulate across passes.

### Alternatives considered

| Alternative | Why not now |
| --- | --- |
| Tape/arena with indices | Every operation needs the tape |
| Boxed closures as rules | Not inspectable, no exhaustiveness check |
| Reading parents' values in backward | Wrong after `set_value` |

### Consequences

`Var` is not `Send`. Dropping a chain of 1,000,000 nodes overflowed the stack (100,000 was fine).
