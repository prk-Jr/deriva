## 0021: Attention and transformers from existing operations (Part X)

- **Status:** Accepted
- **Date:** 2026-12-26

### Context

Part X adds attention, transformer blocks and a character language model. Part III's `Var` offers element-wise operations with broadcasting, a 2-D matrix product, `exp`, `ln`, `tanh`, `relu`, sums, reshape and transpose. It has no gather, no slicing, no concatenation, no square root and no 3-D product. The brief forbids changing earlier crates or lessons, and Part X must not depend on Part IX.

### Decision

A new crate `crates/deriva-attention` (depends on `deriva-tensor`, `deriva-nn`; dev-depends on `deriva-core`). No new differentiable operation:

- **Embeddings and row selection** are a constant one-hot matrix times the table (`select_rows`), reusing `deriva_nn::loss::one_hot`. The same function selects the scored positions of the logits.
- **Positions** are fixed sinusoidal codes added as a constant (`TransformerConfig::positions` switches them off for experiments). Learned position tables are an experiment built from public pieces.
- **Masked softmax** takes the row maximum over allowed entries from the values as a constant, multiplies the shifted scores by the mask before `exp` and the exponentials after it, and divides by row sums (`sum_axis` with `keep_dim`). No infinities, no magic constant; masked weights and gradients are exactly 0; NaN, $+\infty$, or any masked infinity in a row makes the row NaN (an allowed $-\infty$ gets weight 0 while another allowed score is finite); a row with nothing allowed, a non-binary mask, a wrong shape and zero columns are errors.
- **Layer normalization** computes $1/\sqrt{v+\varepsilon}$ as $\exp(-\tfrac12\ln(v+\varepsilon))$.
- **Multi-head attention** stores one $[d/h, d]$ output matrix per head and adds the projected heads, equal to concatenation followed by one projection.
- **Pre-norm block**, MLP from `deriva_nn::Linear` unchanged.
- **Batches** are processed one sequence at a time; each loss is scaled by $1/B$ and backpropagated, so gradients accumulate to the batch mean; one optimizer step.
- Errors reuse `NnError` (so attention, norm and block implement `Layer`); the vocabulary has its own `UnknownCharacter`.

### Alternatives considered

| Alternative | Why not now |
| --- | --- |
| Gather/scatter-add, `sqrt`, concat or 3-D matmul ops in `deriva-tensor` | Would change an earlier crate and lesson and add backward rules to verify; the compositions are exact and gradient-checked. Candidates for a later performance milestone, with the compositions as references. |
| Additive $-\infty$ / $-10^9$ masks, masking only after `exp` | Each fails on a concrete input (theory 4 §5). |
| Learned position embeddings in the model | Need a maximum length and parameters; sinusoidal codes have exact testable properties. Kept as an experiment. |
| Post-norm | Harder to train without warm-up; pre-norm keeps the residual path a plain sum. |
| Reusing `deriva_nn::fit` | It shuffles rows of one matrix; a sequence example is a whole sequence with only some positions scored. |

### Consequences

- `deriva-tensor` and `deriva-nn` are unchanged; Part X verifies with Parts I–IV alone and with the full course.
- Costs: $TVd$ multiply-adds for embeddings (61,440 per sequence in the language model, against 327,680 for its one block), two transcendental functions per row in layer norm, more graph nodes, per-sequence graphs.
- Trained outputs depend on the last bits of `exp`, `ln`, `sin`, `cos`, `powf`; they are recorded as `Output of (macOS)`. Small hand-checkable outputs are untagged.
- The language-model example runs with `cargo run --release` (≈12 s on Apple M3 versus ≈6 min debug, identical output) — the first lesson command to use `--release`.
