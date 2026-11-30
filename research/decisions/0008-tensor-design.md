## 0008: Tensor storage and views

- **Status:** Accepted
- **Date:** 2026-11-30
- **Release:** 0.6

### Context

Transposes, slices, broadcasting and saved values should not copy data. Part V will share tensors between threads.

### Decision

`Tensor { storage: Arc<[f64]>, shape: Vec<usize>, strides: Vec<usize>, offset: usize }`, immutable, with non-negative strides counted in elements. Broadcasting is a stride-0 view. A reshape is a view if contiguous and otherwise copies. Fallible methods return `Result<_, TensorError>`; operators on `&Tensor` panic.

### Alternatives considered

| Alternative | Why not now |
| --- | --- |
| Owned contiguous `Vec<f64>`, copy on transpose | Simplest, but hides views and copies saved tensors |
| Borrowed views | Lifetimes are awkward in a stored graph |
| `Rc<[f64]>` | Not `Send`; about 2 ns cheaper per clone (measured) |
| Shared mutable storage | Aliasing |
| `ndarray` | Building it is the goal |

### Consequences

Clones are cheap; a small view keeps all its storage alive; every operation allocates; kernels should use `as_slice` and fall back to `to_vec`.
