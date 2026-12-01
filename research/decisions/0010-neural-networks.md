## 0010: Neural-network composition and first-order training

- **Status:** Accepted within the Part IV teaching scope
- **Date:** 2026-11-30
- **Release:** Part IV

### Context

The course already builds immutable `f64` tensors and a single-threaded `Var` graph. Part IV needs layers, losses, optimizers and reproducible small experiments without introducing a separate differentiation engine or storing an engine crate in this repository.

### Decision

The lessons create `deriva-nn` over the existing `deriva-tensor` API. Dense maps use row batches and weight shape `[inputs, outputs]`; a `Layer` trait and `Sequential` of boxed trait objects compose maps and fixed activation rules. Parameters remain distinct trainable leaf handles shared between model and optimizer. Custom tied-weight deduplication is outside this bounded contract.

Losses include equal-shape mean squared error and logits-based cross-entropy built from shifted log probabilities. The row maximum is a constant snapshot, since a common shift cancels. Non-finite shifted logits are errors. SGD and Adam keep plain tensor state; they do not differentiate through update history. SGD's coupled L2 decay precedes momentum and applies to matrix parameters, excluding this model family's bias vectors.

Explicit seeded generator arguments control initialization and shuffling. The generator and finite-bit scaling are small teaching implementations with documented bias and platform-dependent normal-sample rounding; they are not a production statistical-quality guarantee. Synthetic data keeps examples local and inspectable.

Training, validation and test roles remain separate. Standardization fits training statistics only. Evaluation reuses forward, creating a transient graph without backward. Early stopping restores model parameters only. A fresh optimizer begins a new run from those parameters. Replaying the earlier trajectory would require the matching optimizer and random state.

### Alternatives considered

| Alternative | Why not in this milestone |
| --- | --- |
| A scalar object per neuron | Duplicates tensor operation and gradient machinery and creates a much larger graph |
| An enum for every layer type | Valid for a fixed set, but requires library edits for custom layer implementations |
| Generic tuple composition | Can avoid runtime dispatch, but complicates runtime-selected architectures before correctness is established |
| External NN and RNG libraries | Hide the mechanisms this part teaches; a maintained RNG remains appropriate for stronger distributional requirements |
| Fused cross-entropy derivative | Adds another backward rule before the composition has been inspected and gradient-checked |
| Differentiable optimizer history | Retains training graphs and belongs to higher-order optimization research |
| A no-grad execution context and full training-state serialization | Useful extensions, but unnecessary to demonstrate ordinary first-order training and model selection |

### Consequences

The learner can inspect every operation using existing tensor primitives. Each training batch builds a new graph of tensor operations. There is allocation and dynamic-dispatch overhead, and this part makes no speed claim. Models are small, CPU-only `f64` examples. Broader backend integration, checkpoint serialization and production sampling remain later work. This decision leaves the pending scalar graph-design decision unchanged.
