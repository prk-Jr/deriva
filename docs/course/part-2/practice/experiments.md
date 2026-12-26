---
title: Gradient Checking Experiments
---

# Gradient Checking Experiments

Each experiment asks a question. Predict, run, and record the result in your [research journal](/research-notes/).

**Before you start:** finish [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments). Put each experiment in a scratch file in `crates/deriva-autograd/examples/` and delete it afterwards. For network experiments, include the shared module with `#[path = "support/mlp.rs"] mod mlp;`.

**Reference results** were measured on Apple Silicon with Rust 1.99.1, in a debug build. Your last digits may differ.

## Experiment 1 — Which step makes the best referee?

**Question.** For $f(a, b) = \tanh(ab) + e^a$ at $a = 0.7$, $b = 1.3$, which $h$ agrees best with autograd?

**Predict** the best $h$ for forward and for central differences.

**Change and run.** Call `backward`, then compare `a.grad()` with both differences for $h = 10^{-1}$ to $10^{-12}$.

::: details Reference results
Autograd: `2.637711461239812`. Absolute disagreement:

| $h$ | Forward | Central |
| --- | --- | --- |
| `1e-1` | `4.77e-2` | `5.31e-3` |
| `1e-3` | `4.22e-4` | `5.32e-7` |
| `1e-5` | `4.22e-6` | `3.32e-11` |
| `1e-6` | `4.22e-7` | `1.10e-11` |
| `1e-8` | `1.02e-8` | `1.02e-8` |
| `1e-10` | `8.10e-7` | `8.10e-7` |
| `1e-12` | `1.78e-4` | `1.78e-4` |

The best central step was `1e-6` and the best forward step `1e-8`. The V shape is the **referee's** error. Autograd has no $h$.
:::

## Experiment 2 — What happens at a corner?

**Question.** Near relu's corner, how close can $x$ be before the check fails?

**Predict** with $h = 10^{-5}$.

**Change and run.** Compare autograd and central differences for $x$ from $10^{-3}$ down to $0$ and on to $-10^{-3}$.

::: details Reference results
| $x$ | Autograd | Central difference |
| --- | --- | --- |
| `1e-3` | `1` | `1.0000000000000024` |
| `1e-5` | `1` | `1` |
| `5e-6` | `1` | `0.75` |
| `0` | `0` | `0.5` |
| `-5e-6` | `0` | `0.25` |
| `-1e-5` | `0` | `0` |

Whenever $|x| < h$, the two samples fall on different sides of the corner and the estimate mixes both slopes. The autograd answer is right everywhere except at $0$, where no derivative exists.
:::

## Experiment 3 — Is "exact up to rounding" always accurate? {#experiment-3}

**Question.** How accurate is the $\tanh$ gradient far from zero?

**Predict** the gradient at $x = 20$. The true derivative is $1/\cosh^2 x$, where $\cosh x = (e^x + e^{-x})/2$.

**Change and run.** Compare `x.tanh()`'s gradient with that formula.

::: details Reference results
| $x$ | Autograd | $1/\cosh^2 x$ |
| --- | --- | --- |
| `18` | `8.881784e-16` | `9.278091e-16` |
| `20` | `0` | `1.699342e-17` |

At 18 the gradient is off by about 4%, and at 20 it is lost entirely. The formula $1 - \tanh^2 x$ subtracts nearly equal numbers: [catastrophic cancellation](/glossary/a-c#catastrophic-cancellation). AD has no truncation error, but it inherits the rounding error of each local formula. The central difference reported `0` at both points, so a gradient check would not notice.
:::

## Experiment 4 — How does the learning rate matter?

**Question.** Which learning rates train XOR (seed 7, 4 hidden neurons, 200 steps)?

**Predict** what 0.01 and 5 do.

**Change and run.** Vary the rate passed to `train_step`.

::: details Reference results
| Rate | Final loss |
| --- | --- |
| 0.01 | `0.747142` |
| 0.05 | `0.046048` |
| 0.1 | `0.014593` |
| 0.5 | `0.001886` |
| 1 | `0.000866` |
| 2 | `0.000811` |
| 5 | `1.999099` |

Too small learns slowly. Too large fails completely. One problem and one seed: do not generalise the numbers.
:::

## Experiment 5 — How many hidden neurons does XOR need?

**Question.** Out of seeds 1 to 10, how many networks get all four signs right after 200 steps at rate 0.5?

**Predict** for 1, 2, 3, 4 and 8 hidden neurons.

**Change and run.** Vary the middle size and the seed.

::: details Reference results
| Hidden neurons | Solved |
| --- | --- |
| 1 | 0 / 10 |
| 2 | 9 / 10 |
| 3 | 10 / 10 |
| 4 | 9 / 10 |
| 8 | 10 / 10 |

One neuron never works. More is not strictly better here: with 4, seed 10 failed with loss about 1. Ten seeds are too few to rank 2, 3, 4 and 8.
:::

## Experiment 6 — What does forgetting `zero_grad` do? {#experiment-6}

**Question.** Does training without `zero_grad` fail?

**Predict** for the neuron and for the XOR network.

**Change and run.** Save reference copies of `crates/deriva-autograd/examples/micrograd_neuron.rs`, `crates/deriva-autograd/examples/support/mlp.rs` and `crates/deriva-autograd/examples/micrograd_mlp.rs` before editing.

1. The XOR losses below go far below what `{loss:.6}` can show, and the table needs the largest parameter. In `micrograd_mlp.rs`, print the two loss lines with `{:.2e}` and add the largest absolute parameter at the end of `main` (code below). Run `cargo run --quiet --example micrograd_neuron` and `cargo run --quiet --example micrograd_mlp`: these are the runs **with** `zero_grad`.
2. Remove the `loss.zero_grad()` call in the neuron (`micrograd_neuron.rs`) and in the shared `train_step` (`support/mlp.rs`), keeping the printing changes. Run both commands again: these are the runs **without** `zero_grad`.
3. Restore all three files from your copies. The MLP tests and later experiments use the shared `train_step`.

```rust
// in the training loop
println!("{step:>4}  {loss:.2e}");
// after the loop
println!(" 200  {:.2e}", network.loss(&XOR).data());

// at the end of main, after the loop over XOR
let largest = network
    .parameters()
    .iter()
    .map(|parameter| parameter.data().abs())
    .fold(0.0, f64::max);
println!("largest |parameter| = {largest:.3}");
```

::: details Reference results
**Neuron:** stuck at output `-1.000000`, loss `0.250000`. With `zero_grad`: loss `0.000000`.

**XOR network (seed 7, rate 0.5):**

| Step | With | Without |
| --- | --- | --- |
| 0 | `1.32e0` | `1.32e0` |
| 25 | `3.19e-2` | `6.91e-6` |
| 50 | `1.05e-2` | `5.46e-22` |
| 200 | `1.89e-3` | `0.00e0` |
| Largest parameter | `2.296` | `94.861` |

The network's loss was **lower** without it, and over seeds 1 to 10 both versions solved 9. Accumulated gradients act like ever-growing steps, which pushed the outputs into the flat ends of $\tanh$. That suits targets of exactly $\pm 1$, and the neuron with target $-0.5$ shows the other side. A falling loss is not evidence that gradients are right.
:::

## Experiment 7 — Checking a whole network

**Question.** What is the largest disagreement between autograd and the central difference over all 17 parameters, for each $h$?

**Setup.** The untrained network of `micrograd_mlp`: `Mlp::new(&[2, 4, 1], 7)`, with the loss on `XOR`. Call `zero_grad` and `backward` on that loss once and keep each parameter's `grad()`. Then, for each parameter in turn, `set_data` it to $p + h$ and to $p - h$, compute `network.loss(&XOR).data()` each time, restore $p$, and compare the central difference with the saved gradient.

**Predict** the best $h$. If you keep the worst error with `f64::max`, also assert that every error is finite: `max` ignores NaN.

::: details Reference results
| $h$ | Worst disagreement |
| --- | --- |
| `1e-2` | `2.75e-5` |
| `1e-3` | `2.75e-7` |
| `1e-4` | `2.75e-9` |
| `1e-5` | `2.46e-11` |
| `1e-6` | `2.60e-10` |
| `1e-8` | `1.33e-8` |
| `1e-10` | `1.01e-6` |

`1e-5` is best. Above it the error falls 100-fold per decade, as expected of a second-order method. One check takes $2 \times 17 = 34$ evaluations of a 160-node graph, against one forward and one backward sweep. A `[2, 8, 8, 1]` network has 105 parameters (210 evaluations) and 904 nodes.
:::

## Experiment 8 — Identical weights

**Question.** What happens if every parameter starts at 0.5?

**Setup.** `Mlp::new(&[2, 4, 1], 7)` as in `micrograd_mlp`, then `set_data(0.5)` on every handle from `parameters()`. Train for 200 steps with `train_step(&network, &XOR, 0.5)`, then print the loss and every parameter.

::: details Reference results
After 200 steps the loss was `0.7885`. All four hidden neurons had exactly the same weights and bias (`1.2536`, `1.2536`, `2.0089`): identical neurons receive identical gradients and stay identical. In effect the network has one hidden neuron. A `[2, 2, 1]` network started the same way reaches `0.6774`, again with both hidden neurons identical.
:::

## Completion criteria

- [ ] I recorded a prediction before each run.
- [ ] I can explain Experiments 2, 3 and 6 without the page.

## Next {#next}

Continue to [Part II Checkpoint](/course/part-2/practice/checkpoint).
