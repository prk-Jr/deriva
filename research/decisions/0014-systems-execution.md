## 0014: Separate forward execution and CPU training dispatch

- **Status:** Accepted
- **Release:** Part VII
- **Date:** 2026-11-30

### Context

The course has a double-precision tensor reference, CPU kernel variants and a native Metal backend over checked binary32 buffers. It also has an eager tensor autograd graph and a trainer. Integrating these pieces needs explicit rules for values, precision and gradients.

### Decision

An ordered forward graph executes through an explicit backend interface. The reference CPU path is the correctness source. The supported Part V kernels operate over the same `f64` tensors and can be selected explicitly. The Metal path uses supported Part VI `f32` kernels and keeps its host-side shape, size, magnitude and non-finite checks. Compare GPU results with the CPU reference using a justified tolerance for each fixture. Hardware-dependent tests require an explicit command on the physical adapter.

Training stays on CPU in `f64`. A synchronous training entry point scopes one CPU matmul function. Each eager matmul node retains that choice alongside its saved operands, and both gradient products call the same function. The default remains the original reference matrix multiplication. Layers, saved tensor placement, element-wise operations, loss, optimizer and precision stay as in the earlier lessons. Part VII supplies complete replacements for `crates/deriva-tensor/src/autograd.rs`, `crates/deriva-tensor/src/backward.rs`, and `crates/deriva-cpu/src/matmul.rs`. The Part V replacement adds opt-in method observation for testing the dispatch choice.

The model format stores a versioned architecture description and `f64` parameters. It loads a model for inference or for training with a fresh optimizer. Saving and restoring optimizer state is a practice exercise. A fresh optimizer can change the subsequent trajectory even when the loaded weights exactly match a previous training step.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| One backend interface for forward and backward | GPU training would require agreement on saved tensors, device placement and the semantics and numerical validation of `f32` gradients. It also brings transfer and lifetime costs into the backward pass. Defer this work. |
| Pass a backend argument through all layer and operator calls | Makes the choice explicit at every call but changes APIs far beyond the three products in a matmul node. A scoped training entry point keeps the current layer interfaces. |
| Read the active CPU kernel again during backward | Keeps nodes smaller but the forward selection may have ended or been shadowed. Storing the function on the node preserves the selection. |
| Serialize complete training state with the model | Supports restart equivalence but must represent optimizer counters and moments, random state and training position. The learner format instead focuses on portable model data. |

### Consequences

The two paths can share CPU kernel code and compare outputs while exposing different contracts. The forward graph does not acquire autograd history. Training observes the existing tensor and optimizer semantics, including error propagation. Metal remains opt-in and forward-only. Model bytes are versioned and validated on load. Part VII adds no registry dependencies.
