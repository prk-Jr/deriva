---
track: implementation
lesson: Part IV · Implementation lesson 3
status: available
prerequisites:
  - text: "Layers and Networks"
    link: /course/part-4/theory/04-layers-and-networks
  - text: "Weight Initialization"
    link: /course/part-4/theory/09-weight-initialization
companions:
  - text: "Layers and Networks"
    link: /course/part-4/theory/04-layers-and-networks
---

# Multilayer Perceptron

<LessonMeta />

Compose layers into an MLP and inspect every intermediate batch shape before training. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Compose layers into an MLP and inspect every intermediate batch shape before training.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Layers and Networks](/course/part-4/theory/04-layers-and-networks) | Use trait objects and follow intermediate shapes through composition. |
| [Weight Initialization](/course/part-4/theory/09-weight-initialization) | Sample reproducible weights at a justified scale with checked dimensions. |

Complete [Activation Functions](/course/part-4/implementation/02-activation-functions) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  src/sequential.rs
  tests/sequential.rs
  examples/nn_mlp.rs
```

**Overview only:** `Sequential::new`, `Sequential::mlp`, `Sequential::forward_all`.

## Step 1 — Expose this stage

Add the sequential module to the crate root so callers can compose the earlier layers into a network.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Expose `sequential` as a module for network composition. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Let callers import `Sequential`, `Linear`, `Activation` and `Layer` from one namespace. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `//!` and the Rust documentation test | Check from the documented import path that a batch of four rows entering a two-input layer returns shape `[4, 3]`. | [Documentation tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

**Alternatives.** Defining `Sequential` in the trait module would mix the shared layer interface with one implementation that owns other layers. Using only module-qualified imports would require callers to look up separate module paths when composing a network.

After copying this lesson’s files, run `cargo test -p deriva-nn --doc`. The documentation test asserts the shape `[4, 3]` and prints no model values.

::: code-group

```rust [crates/deriva-nn/src/lib.rs]
//! Neural networks on the tensor engine.
//!
//! ```
//! use deriva_nn::{Layer, Linear};
//! use deriva_tensor::{Tensor, Var};
//! let model = Linear::from_tensors(Tensor::zeros(&[2, 3])?, Tensor::zeros(&[3])?)?;
//! assert_eq!(model.forward(&Var::constant(Tensor::zeros(&[4, 2])?))?.shape(), [4, 3]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod activation;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod random;
pub mod sequential;

pub use activation::Activation;
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use random::Random;
pub use sequential::Sequential;
```

:::

## Step 2 — src/sequential.rs

Own heterogeneous layers in order and expose one forward call and one parameter list.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Vec<Box<dyn Layer>>` | Own layers of different concrete types in one ordered sequence. | [Explanation](/course/part-4/theory/04-layers-and-networks#rust-layers) |
| `windows(2)` | Turn adjacent widths into consecutive linear layer dimensions. | [Explanation](/course/part-4/theory/07-training-and-evaluation#rust-data) |
| `try_fold` and `?` | Feed each result to the next layer and stop on the first error. | [Explanation](/course/part-4/theory/04-layers-and-networks#composition) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [Checked tensor shape fold](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize) |
| `flat_map` and cloned `Var` handles | Flatten the per-layer parameter vectors in stage order into one optimizer input whose handles share the model’s trainable leaves. | [Explanation](/course/part-4/theory/04-layers-and-networks#ownership) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [Checked tensor shape fold](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize) |
| `forward_all` and `Vec<Var>` | Expose intermediate activations for inspection while retaining their graph history. | [Explanation](/course/part-4/theory/04-layers-and-networks#inspection) |

**Alternatives and limits.** A concrete tuple of generics can remove dynamic dispatch but complicates variable-depth networks. A closure alone would hide parameters. Cloning parameter handles does not create independent weights. Do not insert the same trainable layer twice: tied parameters and deduplication are outside this interface.

::: code-group

```rust [crates/deriva-nn/src/sequential.rs]
//! Layers applied one after another.

use deriva_tensor::Var;

use crate::{Activation, Init, Layer, Linear, NnError, Random};

/// A network whose layers feed each other in order.
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    /// A network of the given layers.
    pub fn new(layers: Vec<Box<dyn Layer>>) -> Self {
        Self { layers }
    }

    /// A multilayer perceptron. `sizes` lists the inputs, then the outputs of
    /// every linear layer. The activation follows every layer but the last.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] if there are no layers or a size is 0, and errors
    /// from [`Init::sample`].
    pub fn mlp(
        sizes: &[usize],
        activation: Activation,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if sizes.len() < 2 {
            return Err(NnError::Zero { what: "layers" });
        }
        let mut layers: Vec<Box<dyn Layer>> = Vec::new();
        for pair in sizes.windows(2) {
            if !layers.is_empty() {
                layers.push(Box::new(activation));
            }
            layers.push(Box::new(Linear::new(pair[0], pair[1], init, random)?));
        }
        Ok(Self::new(layers))
    }

    /// The output of every layer, in order.
    ///
    /// # Errors
    ///
    /// The first error a layer reports.
    pub fn forward_all(&self, input: &Var) -> Result<Vec<Var>, NnError> {
        let mut outputs = Vec::new();
        let mut signal = input.clone();
        for layer in &self.layers {
            signal = layer.forward(&signal)?;
            outputs.push(signal.clone());
        }
        Ok(outputs)
    }
}

impl Layer for Sequential {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.layers
            .iter()
            .try_fold(input.clone(), |signal, layer| layer.forward(&signal))
    }

    fn parameters(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn describe(&self) -> String {
        let parts: Vec<String> = self.layers.iter().map(|l| l.describe()).collect();
        parts.join(", ")
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_mlp` for the exact stdout shown below.

## Step 3 — tests/sequential.rs

Check layer order, final-logit behavior, intermediate shapes, parameter counting, gradients for a deep MLP, affine collapse and identical hidden-unit gradients.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Concrete `Linear` fixtures and `Box<dyn Layer>` | Construct cases where changing layer order changes the answer. | [Explanation](/course/part-4/theory/04-layers-and-networks#rust-layers) |
| `forward_all` and count assertions | Check each stage’s shape and count both parameter tensors and adjustable scalars. | [Explanation](/course/part-4/theory/04-layers-and-networks#shape-trace) |
| Finite differences and explicit collapsed affine layer | Validate composition independently of a successful optimizer run. | [Explanation](/course/part-4/theory/04-layers-and-networks#composition) |
| `Tensor::full`, `backward` and equality assertions | Give the hidden units equal nonzero weights and compare their incoming weight gradients on one backward pass. Check that a gradient is nonzero so equal zeros alone cannot pass the test. | [Hidden-unit symmetry](/course/part-4/theory/09-weight-initialization#symmetry) |

**Alternatives and limits.** Two affine stages alone can make an order test ambiguous if the chosen transforms commute. The explicit ReLU and affine fixture yields zero in one order and −4 in the other. Checking only the parameter count and final output shape would miss an extra shape-preserving activation after the logits, so the tests also check the complete layer description and shape trace. An all-zero fixture can give equal zero gradients across every unit. The symmetric nonzero fixture demonstrates equality while gradients still flow. It checks one backward pass.

::: code-group

```rust [crates/deriva-nn/tests/sequential.rs]
//! Networks: order of layers, shapes, parameters and gradients.

mod support;

use deriva_nn::{Activation, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

fn mlp(sizes: &[usize], activation: Activation) -> Sequential {
    Sequential::mlp(sizes, activation, Init::Xavier, &mut Random::new(7)).unwrap()
}

#[test]
fn layers_are_applied_in_order() {
    let w = Tensor::from_vec(vec![2.0], &[1, 1]).unwrap();
    let double = || Linear::from_tensors(w.clone(), Tensor::vector(&[-6.0])).unwrap();
    let x = Var::constant(Tensor::from_vec(vec![1.0], &[1, 1]).unwrap());
    // relu(2x - 6) and 2 relu(x) - 6 differ at x = 1.
    let before = Sequential::new(vec![Box::new(double()), Box::new(Activation::Relu)]);
    let after = Sequential::new(vec![Box::new(Activation::Relu), Box::new(double())]);
    assert_eq!(before.forward(&x).unwrap().value().item(), Some(0.0));
    assert_eq!(after.forward(&x).unwrap().value().item(), Some(-4.0));
}

#[test]
fn an_mlp_has_activations_only_between_linear_layers() {
    let network = mlp(&[2, 8, 4, 3], Activation::Tanh);
    assert_eq!(
        network.describe(),
        "Linear 2 -> 8, Tanh, Linear 8 -> 4, Tanh, Linear 4 -> 3"
    );
    // (2*8 + 8) + (8*4 + 4) + (4*3 + 3)
    assert_eq!(network.parameter_count(), 75);
    assert_eq!(network.parameters().len(), 6);
}

#[test]
fn forward_all_ends_with_forward() {
    let network = mlp(&[2, 4, 3], Activation::Sigmoid);
    let x = Var::constant(mixed(&[5, 2]));
    let all = network.forward_all(&x).unwrap();
    let shapes: Vec<_> = all.iter().map(Var::shape).collect();
    assert_eq!(shapes, [[5, 4], [5, 4], [5, 3]]);
    assert_eq!(all[2].value(), network.forward(&x).unwrap().value());
}

#[test]
fn gradients_match_finite_differences_for_every_activation() {
    for activation in [
        Activation::Identity,
        Activation::Relu,
        Activation::LeakyRelu(0.2),
        Activation::Tanh,
        Activation::Sigmoid,
    ] {
        let network = mlp(&[3, 4, 4, 2], activation);
        let x = Var::new(mixed(&[2, 3]));
        let mut variables = network.parameters();
        variables.push(x.clone());
        check_gradients(&network.describe(), &variables, || {
            weighted_sum(&network.forward(&x)?)
        });
    }
}

#[test]
fn without_activations_depth_adds_nothing() {
    let network = mlp(&[2, 5, 3], Activation::Identity);
    let p: Vec<Tensor> = network.parameters().iter().map(Var::value).collect();
    let w = p[0].matmul(&p[2]).unwrap();
    let b = p[1].reshape(&[1, 5]).unwrap().matmul(&p[2]).unwrap();
    let b = b.reshape(&[3]).unwrap().try_add(&p[3]).unwrap();
    let single = Linear::from_tensors(w, b).unwrap();
    let x = Var::constant(mixed(&[4, 2]));
    let deep = network.forward(&x).unwrap().value().to_vec();
    let flat = single.forward(&x).unwrap().value().to_vec();
    assert!(deep.iter().zip(&flat).all(|(a, b)| (a - b).abs() < 1e-12));
}

#[test]
fn equal_hidden_weights_receive_equal_gradients_in_one_pass() {
    let w = |n, m| Tensor::full(&[n, m], 0.5).unwrap();
    let zeros = |n| Tensor::zeros(&[n]).unwrap();
    let hidden = Linear::from_tensors(w(2, 3), zeros(3)).unwrap();
    let hidden_weight = hidden.weight().clone();
    let output = Linear::from_tensors(w(3, 1), zeros(1)).unwrap();
    let network = Sequential::new(vec![
        Box::new(hidden),
        Box::new(Activation::Tanh),
        Box::new(output),
    ]);
    let y = network.forward(&Var::constant(mixed(&[4, 2]))).unwrap();
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    let grad = hidden_weight.grad().unwrap().to_vec();
    for input in 0..2 {
        assert_eq!(grad[3 * input], grad[3 * input + 1]);
        assert_eq!(grad[3 * input], grad[3 * input + 2]);
    }
    assert_ne!(grad[0], 0.0);
}

#[test]
fn impossible_sizes_are_reported() {
    let make = |sizes: &[usize]| {
        Sequential::mlp(sizes, Activation::Relu, Init::He, &mut Random::new(1)).err()
    };
    assert_eq!(make(&[]), Some(NnError::Zero { what: "layers" }));
    assert_eq!(make(&[3]), Some(NnError::Zero { what: "layers" }));
    assert_eq!(make(&[3, 0]), Some(NnError::Zero { what: "outputs" }));
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_mlp` for the exact stdout shown below.

## Step 4 — Run and inspect

Check the count (2×4+4)+(4×3+3)=27. The final layer returns raw scores, with no automatic activation. Two affine layers without a nonlinear activation collapse into one affine layer; the integration test constructs that equivalent single layer.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Sequential::mlp`, `Activation::Tanh` and `Init::Xavier` | Build the two affine layers from widths and use a width-dependent weight spread suited to tanh. | [Xavier and He initialization](/course/part-4/theory/09-weight-initialization#xavier-he) |
| `&mut Random::new(7)` | Give both affine layers successive draws from one repeatable stream so later value experiments can keep initialization fixed. | [Explicit randomness](/course/part-4/theory/09-weight-initialization#randomness) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Var::constant` and `Tensor::zeros(&[5, 2])` | Feed a fixed, zero-valued batch of five examples with two features each. The example traces dimensions and treats those inputs as constants. | [Shape trace](/course/part-4/theory/04-layers-and-networks#shape-trace) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `forward_all()?.iter().enumerate()` and `output.shape()` | Number each actual forward result for comparison with the architecture description, including the tanh stage and both affine stages. | [Hidden representations](/course/part-4/theory/04-layers-and-networks#inspection) |
| `describe()` and `parameter_count()` | Print layer order and the number of adjustable scalars alongside the observed shapes. | [Shape trace](/course/part-4/theory/04-layers-and-networks#shape-trace) |

**Alternatives.** Printing only `forward` would show a final shape of `[5, 3]` even if a consistently misconfigured hidden layer used the wrong width. Printing only the architecture description would show layer names without exercising their forward implementations. The trace makes the intermediate shapes visible, though a wrong operation that preserves its shape still needs a value test.

::: code-group

```rust [crates/deriva-nn/examples/nn_mlp.rs]
//! Inspect layer shapes before training.
use deriva_nn::{Activation, Init, Layer, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let model = Sequential::mlp(
        &[2, 4, 3],
        Activation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )?;
    println!("{}", model.describe());
    println!("parameters: {}", model.parameter_count());
    let input = Var::constant(Tensor::zeros(&[5, 2])?);
    for (index, output) in model.forward_all(&input)?.iter().enumerate() {
        println!("layer {}: {:?}", index + 1, output.shape());
    }
    Ok(())
}
```

:::

Run from the learner workspace root:

```bash
cargo test -p deriva-nn
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run --quiet --example nn_mlp
```

::: code-group

```text [Output of: cargo run --quiet --example nn_mlp]
Linear 2 -> 4, Tanh, Linear 4 -> 3
parameters: 27
layer 1: [5, 4]
layer 2: [5, 4]
layer 3: [5, 3]
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Change sizes to [2,8,4,3]. Calculate the parameter count by hand before running. Set activation to Identity and compare with the integration test that collapses affine layers.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

**Input width disagrees with the first layer.** Change `[2, 4, 3]` to `[3, 4, 3]` in `nn_mlp.rs` and leave the example input unchanged. Run `cargo run --quiet --example nn_mlp` to see:

> `Error: Tensor(ShapeMismatch { op: "matmul", left: [5, 2], right: [3, 4] })`

The batch has two features per row while the first weight matrix expects three. Restore the declared input width of two. Read the intermediate widths from the shape trace before trying a different optimizer.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [Loss Functions](/course/part-4/implementation/04-loss-functions).
