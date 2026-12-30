## 0025: Train better networks with a training crate, a shared mode handle and three new autograd operations

- **Status:** Accepted
- **Release:** Part XII
- **Date:** 2026-12-30

### Context

Through Part XI the engine trains with a fixed learning rate, with no gradient clipping, no dropout and no batch normalization. Part IV's theory says dropout is not implemented because the `Layer` interface has no training or evaluation mode.

The tensor autograd has no `sqrt`, no differentiable `max` and no `gather`. Earlier parts worked around this:

- Part IV's `log_softmax` treats the row maximum as a constant.
- Part IX selects patches with constant 0/1 matrices (decision 0022).
- Part X selects rows with one-hot products and computes $1/\sqrt{v+\varepsilon}$ as $\exp(-\tfrac12\ln(v+\varepsilon))$ (decision 0021).

Those constructions are exact, but each has a cost. A one-hot embedding lookup costs $O(TVd)$ forward. A NaN in one table row reaches every output row, through $0\cdot\text{NaN}$, in the columns where that row holds the NaN.

The design was constrained by four facts:

1. The autograd `Op` enum and `Var`'s constructor are private to the tensor crate.
2. Part IV's `Sgd` and `Adam` keep their learning rate private.
3. A gradient cannot be written from outside the crate.
4. `Sequential` hides its layers, and `train_epoch`, `evaluate` and `fit` take `&dyn Layer`.

Earlier lessons must not change, apart from one forward sentence in Part IV. The product is generated from the lessons.

### Decision

**1. Three tensor files are reprinted, as Part VII did.** Part XII's first lesson prints complete new versions of `deriva-tensor/src/ops.rs`, `autograd.rs` and `backward.rs`, starting from Part VII's versions. Every existing line and rule is kept. The additions are:

- **`Tensor` functions:** `sqrt`, `maximum`, `gather` and `scatter_add`.
- **`Var` methods:** `sqrt`, `maximum`, `max_axis`, `gather` and `set_grad`.
- **`Op` variants:** `Sqrt`, `Maximum`, `MaxAxis` and `Gather`.

The gradient conventions:

- **`sqrt`:** $g/(2|y|)$, so $-0.0$ behaves like $+0$. The slope at 0 is $+\infty$, and $g = 0$ there gives NaN.
- **`maximum`:** half to each side at a tie, and NaN to both when either side is NaN.
- **`max_axis`:** $k$ tied maxima share $g/k$. A NaN anywhere in a lane gives NaN to the whole lane.
- **`gather`:** `index_select` semantics, with a scatter-add backward pass in which repeated indices accumulate.

**2. A new crate, `crates/deriva-train`.** It depends on `deriva-tensor` and `deriva-nn`. `deriva-vision` and `deriva-attention` are dev-dependencies, used only by the measurement examples, so the crate does not compile `wgpu`. It contains:

- **`cross_entropy`:** Part IV's `log_softmax` (constant maximum), then a pick by `gather`. Gradients are bit-identical to Part IV's, and values agree within a few units in the last place.
- **`LrSchedule`:** an optional linear warmup, then a constant, step or cosine shape.
- **`clip_gradient_norm`:** a global norm, computed scaled by the largest magnitude. A non-finite element or norm is an error, and nothing is changed.
- **`Scheduled<O: RescalableRate>`:** an `Optimizer` wrapper. It clips, lets the inner optimizer step at its base rate, then moves each parameter to `before + f * (after - before)`. That is exact up to rounding for optimizers whose state does not contain the rate; on the course's test the worst difference (relative to the parameter's size when above 1, absolute below 1) was $3.8\times10^{-16}$, against a tolerance of $10^{-13}$. It also skips the rescale when $f = 1$. Because of Fast2Sum, the rescale by 1 would already return the inner step exactly whenever the step is no larger than the parameter. So the skip is a cheap guarantee by construction, not an observable fix. `RescalableRate` is a marker trait implemented for Part IV's `Sgd` and `Adam`.
- **The mode:** `Mode(Rc<Cell<Phase>>)`, shared by the layers of one network. It starts in evaluation, and its `training` and `evaluating` scopes restore the previous phase through a drop guard.
- **`Dropout`:** inverted, with its own seeded generator.
- **`fit_with_mode`:** a fixed number of epochs, each running Part IV's `train_epoch` in training mode and `evaluate` in evaluation mode. There is no early stopping.
- **`BatchNorm`:** feature and channel layouts.
  - Running statistics live in a `RunningStats` handle outside `parameters()`.
  - The momentum is 0.1, the weight of the new batch.
  - The batch variance divides by $N$, and the running variance by $N-1$.
  - A training batch with fewer than two values per channel is an error.

**3. The umbrella crate exports it.** Part XII reprints Part XI's `crates/deriva/Cargo.toml` and `src/lib.rs`, adding `pub use deriva_train as train;` and a few prelude names. `deriva_train::cross_entropy` is left out of the prelude, because the prelude already has Part IV's. The command-line program is unchanged.

**4. Measured experiments on data in the repository.** Each experiment first reproduces an earlier part's published numbers:

- dropout on Part IX's MLP, reproducing 0.0170 / 0.580 / 0.225;
- normalization in a deep spirals MLP;
- schedules on Part X's character model, reproducing 2.4545;
- clipping with SGD and with Adam.

**5. Tooling.** `ROMAN` gains `XII`, the unknown-part probe in `product.test.mjs` moves to `XIII`, and a Part XII checkpoint-bugs group is added.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| Keep composing operations (decisions 0021 and 0022) | No engine change, but the costs and the NaN spreading stay. |
| A public custom-operation hook (`Op::Custom(Box<dyn Backward>)`) | No more reprints. It adds dynamic dispatch and a public contract for every future operation, and the rules would no longer sit in one `match`. |
| Reprint `optimizer.rs`, `sgd.rs` and `adam.rs` with a rate setter | Bit-exact, but it reprints three Part IV files. The owner chose the wrapper. |
| Scale gradients instead of steps | Correct only for plain SGD, because Adam's normalization cancels the scale. |
| Clip by rescaling the step after the optimizer | Not equivalent for momentum or Adam, whose state would hold unclipped gradients. |
| A `set_training` method on layers | `Sequential` hides its layers, and downcasting `Box<dyn Layer>` needs `Any` (rejected in 0023). |
| A mode argument on `forward` | Every layer and loop would be duplicated. |
| A thread-local mode scope (like Part VII's matmul kernel) | Results would depend on state invisible at the call, and two networks on one thread could not be in different modes. |
| A separate inference network sharing parameters | Two constructions that can drift apart. |
| Running statistics as `Var` parameters | The optimizer's `step` would fail on their missing gradients. |
| `max_axis` ties to the first index, or $g$ to every tied entry | The first depends on element order. The second breaks the sum. |
| Gradient 0 for sqrt at 0 when $g = 0$ | Hides a real singularity, against the course's NaN rule. |

### Consequences

- Lessons from Part XII on see the new tensor files. Parts III to XI, their snapshots, their checkpoint groups (there is none for Part VII) and their practice pages keep the files they print. The final product only gains code.
- The listed Part VII–XI outputs were re-run on the Part XII snapshot and matched. `verify:code` does not do this by itself.
- Part X's `LayerNorm` and `select_rows` and Part IV's `cross_entropy` are unchanged. The new forms exist alongside them, and tests compare them.
- The measured results include outcomes against their predictions, and the single-seed experiments were repeated over ten seeds where one seed misled:
  - Dropout lowered validation loss without raising accuracy (ten seeds).
  - Warmup alone, or cosine alone, did as well as both (one seed).
  - At learning rate 0.3, batch normalization reached 62–74% on all ten seeds, while the unnormalized network always collapsed to one class.
  - Clipping prevented all four divergences of SGD at rate 1.0 and rescued three of ten seeds at 0.3, but no clipped run at 1.0 learned.
- Dropout and batch-normalization models cannot be saved by `deriva-io` or trained from the CLI. Running statistics are state that no file format stores yet.
- With the mode left in its default evaluation phase, Part IV's `fit` trains a dropout model silently without dropout. Tests and lessons document this, and `fit_with_mode` is the supported path.
- Trained outputs depend on the platform's `exp`, `ln` and `cos`, so they are recorded as `Output of (macOS)` and run in release mode.
