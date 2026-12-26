---
track: implementation
lesson: Part IV · Implementation lesson 2
status: available
prerequisites:
  - text: "Activation Functions"
    link: /course/part-4/theory/03-activation-functions
  - text: "Layers and Networks"
    link: /course/part-4/theory/04-layers-and-networks
companions:
  - text: "Activation Functions"
    link: /course/part-4/theory/03-activation-functions
---

# Activation Functions

<LessonMeta />

Add ReLU, leaky ReLU, tanh and sigmoid, and inspect their values and local slopes through tensor autograd. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Add ReLU, leaky ReLU, tanh and sigmoid, and inspect their values and local slopes through tensor autograd.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Activation Functions](/course/part-4/theory/03-activation-functions) | Apply local nonlinear rules and preserve invalid numerical states. |
| [Layers and Networks](/course/part-4/theory/04-layers-and-networks) | Use trait objects and follow intermediate shapes through composition. |

Complete [Linear Layer](/course/part-4/implementation/01-linear-layer) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  src/activation.rs
  tests/activation.rs
  examples/nn_activations.rs
```

**Overview only:** `Activation::apply` and the `Layer` implementation for each activation.

## Step 1 — Expose this stage

Add the activation module to the crate root so learners can import fixed activations alongside the existing linear layer.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Expose the new `activation` module where its implementation lives. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Make `Activation` available alongside `Linear` and `Layer` in crate-root imports. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `//!` and the Rust documentation test | Check from the documented import path that a batch of four rows entering a two-input layer returns shape `[4, 3]`. | [Documentation tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

**Alternatives.** Putting activation rules in `linear.rs` would tie element-wise functions to an affine layer even though they also run on their own. Exposing only `deriva_nn::activation::Activation` would require callers to mix module-qualified and crate-root imports for layers that share the same interface.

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

pub use activation::Activation;
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use random::Random;
```

:::

## Step 2 — src/activation.rs

Apply nonlinear functions using recorded tensor operations so the tensor backward rules remain the source of gradients.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum Activation`, payload, `match` | Represent each function and a configurable leaky slope with one small value. | [Explanation](/course/part-4/theory/03-activation-functions#element-wise) |
| `Var::relu`, `negate`, `try_sub` | Compose leaky ReLU from existing graph operations rather than add derivative nodes. | [Explanation](/course/part-4/theory/03-activation-functions#relu) |
| `Var::tanh`, `mul_scalar`, `add_scalar` | Reuse the tanh derivative and scale its output into the sigmoid range. The backward path avoids multiplying a zero reciprocal slope by an infinite exponential slope. | [Explanation](/course/part-4/theory/03-activation-functions#stable-sigmoid) |
| `is_finite` and slope check | Reject nonsensical leaky settings before an inactive 0 times infinity creates NaN. | [Explanation](/course/part-4/theory/03-activation-functions#non-finite) |
| `Layer` with an empty parameter vector | Allow activation objects in Sequential without introducing trainable state. | [Explanation](/course/part-4/theory/04-layers-and-networks#rust-layers) |

**Alternatives and limits.** The direct expression `1 / (1 + exp(-z))` gives zero in the forward pass when the exponential overflows. In the composed backward pass, negative zero times the infinite exponential slope gives NaN. The tanh form avoids that product and can round away small probabilities. At `z = -40` it gives zero where the direct formula still gives about `4.25e-18`. A dedicated sigmoid node could use a sign-dependent exponential formula and a separate backward rule. That would preserve more of the tail but require a new tensor-autograd primitive. The two ReLU operations in leaky ReLU both use the engine’s zero-slope convention at zero.

::: code-group

```rust [crates/deriva-nn/src/activation.rs]
//! Element-wise functions that make networks more than one straight line.

use deriva_tensor::Var;

use crate::{Layer, NnError};

/// A function applied to every element of a batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `z` itself: no activation.
    Identity,
    /// `max(0, z)`.
    Relu,
    /// `z` if positive, otherwise `slope * z`.
    LeakyRelu(f64),
    /// The hyperbolic tangent, from -1 to 1.
    Tanh,
    /// `1 / (1 + e^-z)`, from 0 to 1.
    Sigmoid,
}

impl Activation {
    /// Applies the function to every element.
    ///
    /// # Errors
    ///
    /// If a leaky slope is negative or nonfinite, or a tensor operation fails.
    pub fn apply(self, z: &Var) -> Result<Var, NnError> {
        Ok(match self {
            Self::Identity => z.clone(),
            Self::Relu => z.relu(),
            Self::LeakyRelu(slope) => {
                if !(slope.is_finite() && slope >= 0.0) {
                    return Err(NnError::InvalidSetting {
                        name: "leaky slope",
                        value: slope,
                    });
                }
                let negative_part = z.negate().relu(); // max(0, -z)
                z.relu().try_sub(&negative_part.mul_scalar(slope))?
            }
            Self::Tanh => z.tanh(),
            // The tanh path avoids a zero-times-infinity gradient when exp(-z) overflows.
            // In the negative tail, rounding tanh to -1 also rounds the probability to zero.
            Self::Sigmoid => z.mul_scalar(0.5).tanh().mul_scalar(0.5).add_scalar(0.5),
        })
    }
}

impl Layer for Activation {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.apply(input)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        format!("{self:?}")
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_activations` for the exact stdout shown below.

## Step 3 — tests/activation.rs

Check every activation’s values and slopes away from kinks, the chosen zero slopes, saturation, invalid settings, and nonlinear NaN/negative-infinite/positive-infinite gradient paths.

The test helper `at(f, z)` returns the output value, and `slope(f, z)` returns the scalar input gradient after backpropagation. At a kink that gradient follows the engine’s chosen backward rule.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Arrays of activation variants | Run the same mathematical checks through each Layer implementation. | [Explanation](/course/part-4/theory/03-activation-functions#element-wise) |
| Finite differences away from zero | Compare differentiable points without pretending a kink has a unique slope. | [Explanation](/course/part-4/theory/03-activation-functions#relu) |
| `is_nan` and explicit upstream nonfinite values | Catch hidden failures through inactive ReLU branches. | [Explanation](/course/part-4/theory/03-activation-functions#non-finite) |

**Alternatives and limits.** Forward values alone could match even if the local backward rules were wrong. A centered finite difference at the ReLU kink samples both sides, so a separate exact check at zero tests the engine’s chosen derivative there. Testing NaN propagation only through tanh also leaves the inactive ReLU branch unchecked, where an unconditional zero gradient could hide a nonfinite upstream value.

::: code-group

```rust [crates/deriva-nn/tests/activation.rs]
//! Activation functions: values, gradients, extremes and NaN.

mod support;

use deriva_nn::{Activation, Layer};
use deriva_tensor::{Tensor, Var};
use support::{check_gradients, mixed, weighted_sum};

const ALL: [Activation; 5] = [
    Activation::Identity,
    Activation::Relu,
    Activation::LeakyRelu(0.1),
    Activation::Tanh,
    Activation::Sigmoid,
];

fn at(f: Activation, z: f64) -> f64 {
    let y = f.forward(&Var::constant(Tensor::scalar(z))).unwrap();
    y.value().item().unwrap()
}

/// The input gradient (local slope) at one point, after backpropagation.
fn slope(f: Activation, z: f64) -> f64 {
    let z = Var::new(Tensor::scalar(z));
    f.apply(&z).unwrap().backward().unwrap();
    z.grad().unwrap().item().unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn values_match_the_definitions() {
    for z in [-3.0, -0.5, 0.0, 0.25, 2.0] {
        assert_eq!(at(Activation::Identity, z), z);
        assert_eq!(at(Activation::Relu, z), if z > 0.0 { z } else { 0.0 });
        let leaky = if z > 0.0 { z } else { 0.1 * z };
        assert!(close(at(Activation::LeakyRelu(0.1), z), leaky));
        assert_eq!(at(Activation::Tanh, z), z.tanh());
        let sigmoid = 1.0 / (1.0 + (-z).exp());
        assert!(close(at(Activation::Sigmoid, z), sigmoid));
    }
}

#[test]
fn gradients_match_finite_differences() {
    for f in ALL {
        let z = Var::new(mixed(&[2, 3]));
        let variables = [z.clone()];
        check_gradients(&f.describe(), &variables, || weighted_sum(&f.forward(&z)?));
    }
}

#[test]
fn slopes_at_zero() {
    let expected = [1.0, 0.0, 0.0, 1.0, 0.25];
    for (f, expected) in ALL.into_iter().zip(expected) {
        assert_eq!(slope(f, 0.0), expected, "{f:?}");
    }
}

#[test]
fn extreme_inputs_stay_finite_and_saturate() {
    assert_eq!(at(Activation::Sigmoid, 1000.0), 1.0);
    assert_eq!(at(Activation::Sigmoid, -1000.0), 0.0);
    assert_eq!(slope(Activation::Sigmoid, 1000.0), 0.0);
    assert_eq!(slope(Activation::Tanh, -1000.0), 0.0);
    assert_eq!(slope(Activation::Relu, -1000.0), 0.0);
    assert_eq!(slope(Activation::LeakyRelu(0.1), -1000.0), 0.1);
}

#[test]
fn nan_stays_visible() {
    for f in ALL {
        assert!(at(f, f64::NAN).is_nan(), "{f:?}");
    }
    for f in [Activation::Tanh, Activation::Sigmoid] {
        assert!(slope(f, f64::NAN).is_nan(), "{f:?}");
    }
}

#[test]
fn activations_have_no_parameters() {
    assert!(ALL.iter().all(|f| f.parameters().is_empty()));
    assert_eq!(Activation::Relu.describe(), "Relu");
}

#[test]
fn invalid_leaky_slopes_are_reported() {
    let z = Var::new(Tensor::scalar(2.0));
    for slope in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -0.1] {
        assert!(Activation::LeakyRelu(slope).apply(&z).is_err());
    }
}

#[test]
fn relu_family_preserves_nonfinite_gradient_failures() {
    for activation in [Activation::Relu, Activation::LeakyRelu(0.1)] {
        assert!(slope(activation, f64::NAN).is_nan());
        for upstream in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let x = Var::new(Tensor::scalar(-2.0));
            activation
                .apply(&x)
                .unwrap()
                .mul_scalar(upstream)
                .backward()
                .unwrap();
            assert!(
                x.grad().unwrap().item().unwrap().is_nan(),
                "{activation:?} {upstream}"
            );
        }
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_activations` for the exact stdout shown below.

## Step 4 — Run and inspect

The output at zero is continuous, but ReLU and leaky ReLU have a kink. Our implementation chooses slope zero there. A central difference across a kink is not a valid check of that convention; the gradient tests use inputs away from zero.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Array of `Activation` variants and fixed input `[-2.0, 0.0, 2.0]` | Compare all four functions at a negative value, at the ReLU kink and at a positive value. A fresh input leaf in each iteration isolates its gradient. | [Piecewise activations](/course/part-4/theory/03-activation-functions#relu) |
| `y.sum().backward()?` and `x.grad().unwrap()` | Seed each output with one. Each output depends on only its matching input, so the input gradient holds the local slopes in input order. | [Element-wise operations](/course/part-4/theory/03-activation-functions#element-wise) |
| `iter`, `map` with `format!`, `collect` and `join` | Read tensor elements in order, collect one four-decimal string per value or slope, and join the strings into aligned lists for each activation. | [Rust iterators](/course/part-3/theory/06-element-wise-operations#iterators) |

**Alternatives.** Separate runs would give each activation its own output but require repeating the input fixture and comparing across runs. A forward-only table would show that both ReLU variants return zero at the kink while hiding the particular slope the engine uses there.

::: code-group

```rust [crates/deriva-nn/examples/nn_activations.rs]
//! Inspect activation outputs and local slopes.
use deriva_nn::{Activation, NnError};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    for activation in [
        Activation::Relu,
        Activation::LeakyRelu(0.1),
        Activation::Tanh,
        Activation::Sigmoid,
    ] {
        let x = Var::new(Tensor::vector(&[-2.0, 0.0, 2.0]));
        let y = activation.apply(&x)?;
        y.sum().backward()?;
        let values: Vec<_> = y.value().iter().map(|v| format!("{v:.4}")).collect();
        let slopes: Vec<_> = x
            .grad()
            .unwrap()
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect();
        println!(
            "{activation:?}: {} ; slopes {}",
            values.join(", "),
            slopes.join(", ")
        );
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
cargo run --quiet --example nn_activations
```

::: code-group

```text [Output of: cargo run --quiet --example nn_activations]
Relu: 0.0000, 0.0000, 2.0000 ; slopes 0.0000, 0.0000, 1.0000
LeakyRelu(0.1): -0.2000, 0.0000, 2.0000 ; slopes 0.1000, 0.0000, 1.0000
Tanh: -0.9640, 0.0000, 0.9640 ; slopes 0.0707, 1.0000, 0.0707
Sigmoid: 0.1192, 0.5000, 0.8808 ; slopes 0.1050, 0.2500, 0.1050
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Change the activation input to [-1000,0,1000]. Predict which functions saturate and which slopes vanish before running. Then try NaN: ReLU, tanh, sigmoid and leaky ReLU must leave NaN visible rather than quietly turning it into an inactive unit.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

**Leaky slope rejected.** Change `Activation::LeakyRelu(0.1)` in `nn_activations.rs` to `Activation::LeakyRelu(-0.1)` and run `cargo run --quiet --example nn_activations`. The run stops with:

> `Error: InvalidSetting { name: "leaky slope", value: -0.1 }`

Restore a nonnegative finite slope. For gradient checks near zero, remember that the lesson checks the engine's chosen slope at the kink directly. A central difference straddling the kink averages behavior from both sides.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [Multilayer Perceptron](/course/part-4/implementation/03-multilayer-perceptron).
