## 0007: Scalar autograd graph representation

- **Status:** Accepted (pending owner review)
- **Date:** 2026-11-30
- **Release:** 0.4–0.5

### Context

Part II needs a graph whose nodes are shared, mutable (gradients) and outlived by parameters. It must teach ownership and topological sorting, and export snapshots.

### Decision

- `Value(Rc<Node>)`, with `Cell<f64>` for data and gradient and `RefCell<Option<String>>` for the name. `op` and `inputs` are immutable, so the graph is acyclic by construction and `Weak` is unnecessary.
- `enum Op` with forward and local-derivative rules, instead of `Box<dyn Fn>` closures.
- `backward` resets computed nodes and accumulates into leaves.
- `pow` takes a constant exponent. For a real-valued varying exponent, the usual exponent derivative $x^n\ln x$ assumes a positive base. The fixed exponent keeps squares defined for negative inputs.
- Snapshots are hand-written JSON. The constant exponent is exported as an input node with placeholder grad 0, labelled `2 (constant)`, and listed in `metadata.constant_exponents`.
- NaN stays visible: relu and pow give NaN value and derivative for NaN (including x^0 and 1^NaN), instead of following `f64::max` and `powf`. Traces that do not replay from zero are refused.

### Alternatives considered

| Alternative | Why not now |
| --- | --- |
| Arena / tape with index handles | Contiguous, `Copy` handles, free ordering, no recursive drop; but lifetimes in user types, and parameters must be moved to each new tape |
| `Rc<RefCell<Node>>` | Every read is a run-time-checked borrow |
| Closures per node | Opaque to snapshots and unit tests; can capture cycles |
| Reset all gradients, or none | No accumulation across passes; or stale messages re-sent (measured: 15 instead of 8) |
| `serde` | Dependencies for a write-only format |

### Consequences

- A graph is confined to one thread.
- Sorting and dropping recurse. See [Topological Sorting](/course/part-2/theory/08-topological-sorting#recursion-limit) for the measured distinction between traversal and drop.
- No performance comparison with an arena was made, so none is claimed. Part III may choose differently.
