---
track: implementation
lesson: Part IV · Implementation lesson 1
status: available
prerequisites:
  - text: "What Is a Neuron?"
    link: /course/part-4/theory/01-what-is-a-neuron
  - text: "Weights and Biases"
    link: /course/part-4/theory/02-weights-and-biases
  - text: "Layers and Networks"
    link: /course/part-4/theory/04-layers-and-networks
  - text: "Weight Initialization"
    link: /course/part-4/theory/09-weight-initialization
companions:
  - text: "What Is a Neuron?"
    link: /course/part-4/theory/01-what-is-a-neuron
---

# Linear Layer

<LessonMeta />

Build a batch linear layer whose bias receives one gradient contribution per example, with deterministic initialization and recoverable errors. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Build a batch linear layer whose bias receives one gradient contribution per example, with deterministic initialization and recoverable errors.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [What Is a Neuron?](/course/part-4/theory/01-what-is-a-neuron) | Relate each weighted sum to the batch matrix calculation. |
| [Weights and Biases](/course/part-4/theory/02-weights-and-biases) | Fix weight orientation, bias broadcast shape and shared parameter identity. |
| [Layers and Networks](/course/part-4/theory/04-layers-and-networks) | Use trait objects and follow intermediate shapes through composition. |
| [Weight Initialization](/course/part-4/theory/09-weight-initialization) | Sample reproducible weights at a justified scale with checked dimensions. |

Finish [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd) first. Keep its workspace manifest, toolchain and examples package unchanged. `crates/*` already discovers this new crate.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  Cargo.toml
  src/error.rs
  src/random.rs
  src/init.rs
  src/layer.rs
  src/linear.rs
  tests/support/mod.rs
  tests/linear.rs
  examples/nn_linear.rs
```

**Overview only:** `Linear::from_tensors`, `Linear::new`, `Layer::forward`, `Layer::parameters`, `Init::sample`, `Random::new`.

## Step 1 — Expose this stage

Start the crate by exposing the modules for errors, initialization, layers and random sampling.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Declare the modules so callers can reach their public items through the module paths. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Expose `Linear`, its `Layer` trait, `Init`, `Random` and `NnError` directly at the crate root. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `//!` and the Rust documentation test | Check from the documented import path that a batch of four rows entering a two-input layer returns shape `[4, 3]`. | [Documentation tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

**Alternatives.** A single source file would avoid module declarations but would put sampling, error formatting and layer arithmetic together. Module-qualified imports alone would require callers to know which files define the layer and its trait.

The crate root grows with the lesson. Start with a version that declares only the error module, so that you can build and test the crate after step 3; its documentation test checks one error message. Save it as `crates/deriva-nn/src/lib.rs` (the `(milestone 1)` in the tab title only marks it as an intermediate version). The complete crate root, with the table above, comes at the end of step 7 and replaces this file.

::: code-group

```rust [crates/deriva-nn/src/lib.rs (milestone 1)]
//! Neural networks on the tensor engine.
//!
//! ```
//! use deriva_nn::NnError;
//! let error = NnError::Zero { what: "inputs" };
//! assert_eq!(error.to_string(), "the number of inputs must be at least 1");
//! ```

pub mod error;

pub use error::NnError;
```

:::

## Step 2 — Cargo.toml

A separate neural-network crate keeps model composition independent from tensor storage. Cargo discovers it through the existing crates/* workspace member pattern; do not replace the root manifest.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `[dependencies]` with `path` | Reuse deriva-tensor from the same learner workspace rather than duplicating its operations. | [Explanation](/course/part-4/theory/04-layers-and-networks#ownership) |
| `[dev-dependencies]` | Use deriva-core finite differences only in tests; the library does not need this dependency. | [`[dev-dependencies]`](/course/part-2/implementation/05-implementing-backward-propagation) |
| `version.workspace`, `edition.workspace`, `rust-version.workspace`, `[lints]` | Use the workspace’s package version, Rust edition, minimum compiler version and lint policy from a single source. | [Explanation](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code) |

**Alternatives and limits.** A second tensor library would require adapting its tensors to the `Var` graph built in Part III. Listing `deriva-core` under ordinary dependencies would bring the finite-difference tools into normal library builds even though only tests call them. Duplicating workspace policy in each manifest would let the edition, compiler floor or lints drift between crates.

::: code-group

```toml [crates/deriva-nn/Cargo.toml]
[package]
name = "deriva-nn"
description = "Neural-network layers, losses, optimizers and training for Deriva."
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
deriva-tensor = { path = "../deriva-tensor" }

# Tests compare gradients with the finite differences from Part I.
[dev-dependencies]
deriva-core = { path = "../deriva-core" }

[lints]
workspace = true
```

:::

You run this manifest for the first time at the end of step 3.

## Step 3 — src/error.rs

One error type lets callers use the question-mark operator across tensor operations, invalid model settings and unusable data.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum` with named fields | Distinguish a shape error, bad setting, missing gradient and tensor error while retaining useful context. | [Explanation](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `Result` and `?` | Return recoverable errors and forward failures to the caller. | [Explanation](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `From<TensorError>` | Let `?` wrap existing tensor errors without manually mapping every operation. | [Conversion traits](/course/part-2/theory/03-computational-graphs#operators) |
| `Display` and `fmt::Formatter` | Format readable error messages independently of structured variants. | [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `std::error::Error::source` | Preserve the underlying tensor failure for callers that inspect error chains. | [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |

**Alternatives and limits.** Panicking on a bad shape would force the caller to unwind or terminate over input it could correct. Returning only a string would make a caller parse wording to distinguish a shape mismatch from an invalid setting. The `Tensor` variant keeps the original cause available through the error chain.

::: code-group

```rust [crates/deriva-nn/src/error.rs]
//! The errors the neural-network crate can report.

use std::fmt;

use deriva_tensor::TensorError;

/// Why a neural-network operation could not be carried out.
#[derive(Debug, Clone, PartialEq)]
pub enum NnError {
    /// A tensor operation failed.
    Tensor(TensorError),
    /// A count that must be at least 1 was 0.
    Zero {
        /// What was counted.
        what: &'static str,
    },
    /// A setting is outside its allowed range.
    InvalidSetting {
        /// The setting's name.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// Data does not have the shape an operation needs.
    Shape {
        /// The operation's name.
        op: &'static str,
        /// The shape needed.
        expected: Vec<usize>,
        /// The shape given.
        actual: Vec<usize>,
    },
    /// The number of labels differs from the number of examples.
    LabelCount {
        /// Number of examples.
        examples: usize,
        /// Number of labels.
        labels: usize,
    },
    /// A label names a class that does not exist.
    LabelOutOfRange {
        /// The rejected label.
        label: usize,
        /// The number of classes.
        classes: usize,
    },
    /// More examples were requested than exist.
    NotEnoughExamples {
        /// Examples requested.
        requested: usize,
        /// Examples available.
        available: usize,
    },
    /// A number that must be finite was infinite or NaN.
    NotFinite {
        /// What the number was.
        what: &'static str,
    },
    /// The optimizer was asked to update a parameter that has no gradient.
    MissingGradient {
        /// The parameter's position in the optimizer's list.
        parameter: usize,
    },
}

impl fmt::Display for NnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Zero { what } => write!(f, "the number of {what} must be at least 1"),
            Self::InvalidSetting { name, value } => write!(f, "{name} cannot be {value}"),
            Self::Shape {
                op,
                expected,
                actual,
            } => write!(f, "{op}: expected shape {expected:?}, got {actual:?}"),
            Self::LabelCount { examples, labels } => {
                write!(f, "{examples} examples but {labels} labels")
            }
            Self::LabelOutOfRange { label, classes } => {
                write!(f, "label {label} does not exist among {classes} classes")
            }
            Self::NotEnoughExamples {
                requested,
                available,
            } => write!(f, "{requested} examples requested, {available} available"),
            Self::NotFinite { what } => write!(f, "{what} is not a finite number"),
            Self::MissingGradient { parameter } => {
                write!(f, "parameter {parameter} has no gradient")
            }
        }
    }
}

impl std::error::Error for NnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for NnError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}
```

:::

### Milestone 1: build and test the new crate {#milestone-nn-error}

The crate now has a manifest, a root and one module. Run its tests: there are no unit tests yet, and the documentation test in `lib.rs` checks the message of one error. The `test` lines and timings may differ:

```bash
cargo test -p deriva-nn
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-nn]

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test crates/deriva-nn/src/lib.rs - (line 3) ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

all doctests ran in 0.75s; merged doctests compilation took 0.35s
```

:::

## Step 4 — src/random.rs

A private integer state makes weight initialization and data order repeatable without a random-number dependency.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `u64`, `wrapping_add`, `wrapping_mul` | Advance fixed-width PRNG state modulo 2^64 consistently in debug and release. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) |
| `^`, `>>`, hexadecimal literals | Mix and select bits using the explicitly documented generator constants. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) |
| `u128` and `as` | Keep the full product for bounded integer sampling; convert a 53-bit value exactly into f64. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) |
| `ln`, `sqrt`, `cos`, `TAU` | Transform two uniform-grid samples into a normal sample without another library. | [Explanation](/course/part-4/theory/09-weight-initialization#randomness) |
| `shuffle<T>`, `&mut [T]`, `swap`, `rev` | Rearrange arbitrary items in place while advancing one caller-owned random stream. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

**Alternatives and limits.** Seeding from system entropy on each run would make the reference sequence and the initial weights change from run to run. A seeded library generator could also provide repeatability, but would move state updates and sampling out of the learner’s code. Rejection sampling could remove the small bias in multiply-high integer selection, at the cost of more logic and a variable number of draws. The floating-point Box–Muller transform uses `ln`, `sqrt` and `cos`, so last bits can vary with the platform math library.

::: code-group

```rust [crates/deriva-nn/src/random.rs]
//! A small seeded random number generator: the same seed, the same numbers.

/// A SplitMix64 generator. Good enough for initial weights and shuffling; not
/// for cryptography.
#[derive(Debug, Clone)]
pub struct Random {
    state: u64,
}

impl Random {
    /// Starts a sequence that the seed determines completely.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 (included) to 1 (excluded), using a 53-bit grid.
    pub fn uniform(&mut self) -> f64 {
        // 53 bits are as many as an f64 holds exactly.
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A number from the standard normal distribution: mean 0, variance 1.
    pub fn normal(&mut self) -> f64 {
        // Box-Muller. `1 - uniform` is never 0, so the logarithm is finite.
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        radius * angle.cos()
    }

    /// A whole number from 0 (included) to `n` (excluded).
    ///
    /// # Panics
    ///
    /// If `n` is 0.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "there is no whole number below 0");
        // Keep the high 64 bits of a 128-bit product: a scaled fraction.
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }

    /// Puts the items in a random order (Fisher-Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_fixed_seed_sequence() {
        let mut random = Random::new(1_234_567);
        let expected = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
        ];
        for value in expected {
            assert_eq!(random.next_u64(), value);
        }
    }

    #[test]
    fn uniform_numbers_have_the_right_range_mean_and_variance() {
        let mut random = Random::new(1);
        let n = 100_000;
        let xs: Vec<f64> = (0..n).map(|_| random.uniform()).collect();
        assert!(xs.iter().all(|x| (0.0..1.0).contains(x)));
        let mean = xs.iter().sum::<f64>() / f64::from(n);
        let variance = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!((mean - 0.5).abs() < 0.005, "mean {mean}");
        assert!((variance - 1.0 / 12.0).abs() < 0.002, "variance {variance}");
    }

    #[test]
    fn normal_numbers_have_mean_0_variance_1_and_two_tails() {
        let mut random = Random::new(2);
        let n = 100_000;
        let xs: Vec<f64> = (0..n).map(|_| random.normal()).collect();
        let mean = xs.iter().sum::<f64>() / f64::from(n);
        let variance = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(n);
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((variance - 1.0).abs() < 0.02, "variance {variance}");
        // About 2.3% of a normal distribution lies beyond 2 on each side.
        let above = xs.iter().filter(|&&x| x > 2.0).count();
        let below = xs.iter().filter(|&&x| x < -2.0).count();
        assert!((2000..2600).contains(&above), "above {above}");
        assert!((2000..2600).contains(&below), "below {below}");
    }

    #[test]
    fn below_reaches_every_value_about_equally_often() {
        let mut random = Random::new(3);
        let mut counts = [0; 5];
        for _ in 0..10_000 {
            counts[random.below(5)] += 1;
        }
        assert!(
            counts.iter().all(|c| (1800..2200).contains(c)),
            "{counts:?}"
        );
    }

    #[test]
    fn every_order_of_three_items_is_about_equally_likely() {
        let mut random = Random::new(4);
        let mut counts = std::collections::HashMap::new();
        for _ in 0..6000 {
            let mut items = [0, 1, 2];
            random.shuffle(&mut items);
            *counts.entry(items).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 6);
        assert!(
            counts.values().all(|c| (850..1150).contains(c)),
            "{counts:?}"
        );
    }
}
```

:::

You run these tests at the end of step 5, together with the initialization tests.

## Step 5 — src/init.rs

Choose weight scale before sampling: dimensions determine the spread, not the eventual batch size.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `enum`, `Copy`, `match` | Name initialization choices and carry the requested normal standard deviation. | [Explanation](/course/part-4/theory/09-weight-initialization#xavier-he) |
| `shape::element_count` | Check dimension multiplication before iterating or allocating. | [Explanation](/course/part-4/theory/09-weight-initialization#rust-random) |
| `is_finite` and range tests | Reject invalid spreads rather than generating unexplained NaN values. | [Explanation](/course/part-4/theory/09-weight-initialization#checks) |
| `&mut Random`, iterator `map`, `collect` | Produce one sample per checked element while exposing generator state to the caller. | [Explanation](/course/part-4/theory/09-weight-initialization#randomness) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

**Alternatives and limits.** A hard-coded standard deviation ignores how many inputs contribute to each weighted sum, so changing layer width also changes the expected spread of its outputs. All-zero weights are useful as a symmetry experiment. In a hidden layer with identical units they can leave those units receiving identical gradients. Unchecked dimension multiplication could wrap to a smaller sample count in release builds, so the file validates the count before sampling.

::: code-group

```rust [crates/deriva-nn/src/init.rs]
//! Initial values for weights.

use deriva_tensor::Tensor;

use crate::{NnError, Random};

/// How the weights of a layer are chosen before training.
///
/// Every random choice draws from a normal distribution with mean 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    /// All zeros.
    Zeros,
    /// A fixed standard deviation.
    Normal(f64),
    /// Variance `2 / (inputs + outputs)`, derived for tanh-like activations.
    Xavier,
    /// Variance `2 / inputs`, derived for relu.
    He,
}

impl Init {
    /// The standard deviation for a layer of this size.
    pub fn std(self, inputs: usize, outputs: usize) -> f64 {
        match self {
            Self::Zeros => 0.0,
            Self::Normal(std) => std,
            Self::Xavier => (2.0 / (inputs as f64 + outputs as f64)).sqrt(),
            Self::He => (2.0 / inputs as f64).sqrt(),
        }
    }

    /// A weight matrix of shape `[inputs, outputs]`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for an empty layer, [`NnError::InvalidSetting`] if
    /// the standard deviation is negative or not finite.
    pub fn sample(
        self,
        inputs: usize,
        outputs: usize,
        random: &mut Random,
    ) -> Result<Tensor, NnError> {
        for (what, count) in [("inputs", inputs), ("outputs", outputs)] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        let count = deriva_tensor::shape::element_count(&[inputs, outputs])?;
        let std = self.std(inputs, outputs);
        if !(std.is_finite() && std >= 0.0) {
            let name = "the standard deviation";
            return Err(NnError::InvalidSetting { name, value: std });
        }
        let values = (0..count).map(|_| std * random.normal());
        Ok(Tensor::from_vec(values.collect(), &[inputs, outputs])?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_deviations_follow_the_formulas() {
        assert_eq!(Init::Zeros.std(8, 2), 0.0);
        assert_eq!(Init::Normal(0.3).std(8, 2), 0.3);
        assert_eq!(Init::He.std(8, 2), 0.5); // sqrt(2 / 8)
        assert_eq!(Init::Xavier.std(6, 2), 0.5); // sqrt(2 / (6 + 2))
    }

    #[test]
    fn samples_have_the_promised_shape_and_spread() {
        let w = Init::He.sample(50, 200, &mut Random::new(5)).unwrap();
        assert_eq!(w.shape(), [50, 200]);
        let variance = w.map(|x| x * x).mean().unwrap();
        assert!((variance - 0.04).abs() < 0.002, "variance {variance}");
    }

    #[test]
    fn bad_sizes_and_spreads_are_reported() {
        let mut random = Random::new(1);
        let no_inputs = Init::He.sample(0, 2, &mut random);
        assert_eq!(no_inputs, Err(NnError::Zero { what: "inputs" }));
        let no_outputs = Init::He.sample(2, 0, &mut random);
        assert_eq!(no_outputs, Err(NnError::Zero { what: "outputs" }));
        for std in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(Init::Normal(std).sample(2, 2, &mut random).is_err());
        }
    }
}
```

:::

### Milestone 2: run the sampling tests {#milestone-nn-sampling}

Replace `crates/deriva-nn/src/lib.rs` with this version, which also declares and re-exports `random` and `init`. It is still intermediate: the complete file at the end of step 7 replaces it.

::: code-group

```rust [crates/deriva-nn/src/lib.rs (milestone 2)]
//! Neural networks on the tensor engine.
//!
//! ```
//! use deriva_nn::NnError;
//! let error = NnError::Zero { what: "inputs" };
//! assert_eq!(error.to_string(), "the number of inputs must be at least 1");
//! ```

pub mod error;
pub mod init;
pub mod random;

pub use error::NnError;
pub use init::Init;
pub use random::Random;
```

:::

Run the unit tests of the library. Expect the five generator tests from step 4 and the three initialization tests from this step to pass (in any order):

```bash
cargo test -p deriva-nn --lib
```

::: code-group

```text [Output of (milestone 2): cargo test -p deriva-nn --lib]

running 8 tests
test init::tests::bad_sizes_and_spreads_are_reported ... ok
test init::tests::standard_deviations_follow_the_formulas ... ok
test random::tests::below_reaches_every_value_about_equally_often ... ok
test random::tests::matches_the_fixed_seed_sequence ... ok
test init::tests::samples_have_the_promised_shape_and_spread ... ok
test random::tests::every_order_of_three_items_is_about_equally_likely ... ok
test random::tests::uniform_numbers_have_the_right_range_mean_and_variance ... ok
test random::tests::normal_numbers_have_mean_0_variance_1_and_two_tails ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s

```

:::

## Step 6 — src/layer.rs

A small object-safe interface describes both trainable linear layers and parameter-free activations.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `trait Layer` | Give trainable layers and activations the same forward/parameters interface. | [Explanation](/course/part-4/theory/04-layers-and-networks#rust-layers) |
| `&self` and `&Var` | Borrow the layer and input without transferring ownership. | [Explanation](/course/part-4/theory/04-layers-and-networks#ownership) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Vec<Var>` | Return handles to existing parameter leaves rather than copied numbers. | [Explanation](/course/part-4/theory/02-weights-and-biases#parameter-handles) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| Default `parameter_count` method | Derive the scalar count from parameter shapes once for all implementors. | [Explanation](/course/part-4/theory/04-layers-and-networks#shape-trace) |

**Alternatives and limits.** A function pointer could transform inputs but cannot naturally expose parameters. An enum over every layer would require editing one central type whenever a layer is added. Dynamic dispatch has a small call cost and keeps this lesson readable.

::: code-group

```rust [crates/deriva-nn/src/layer.rs]
//! What every part of a network can do.

use deriva_tensor::Var;

use crate::NnError;

/// A step of a network: it turns a batch into another batch.
pub trait Layer {
    /// Computes the output for a batch of inputs, one example per row.
    ///
    /// # Errors
    ///
    /// If the input has a shape the layer cannot use.
    fn forward(&self, input: &Var) -> Result<Var, NnError>;

    /// Handles to the values training adjusts. Empty for most activations.
    fn parameters(&self) -> Vec<Var>;

    /// A short description for people.
    fn describe(&self) -> String;

    /// The total number of adjustable numbers.
    fn parameter_count(&self) -> usize {
        self.parameters().iter().map(|p| p.value().len()).sum()
    }
}
```

:::

`layer.rs` is not declared in `lib.rs` yet, so it is first compiled at the end of step 7.

## Step 7 — src/linear.rs

Store weight and bias leaves and compute a batch through XW+b; cloning a Var returns another handle to the same parameter.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `struct` with private fields | Keep weights, bias and dimensions together behind checked constructors. | [Explanation](/course/part-4/theory/02-weights-and-biases#parameters) |
| Slice pattern and `let ... else` | Require exactly two weight axes before indexing them. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `Var::new` and `Var::clone` | Create persistent trainable leaves and share their identities with optimizers. | [Explanation](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `matmul` and `try_add` | Compute XW and broadcast one bias per output across the batch. | [Explanation](/course/part-4/theory/02-weights-and-biases#shapes) |
| `Result` and dimension checks | Reject mismatched bias shapes and empty layer dimensions before forward execution. | [Explanation](/course/part-4/theory/04-layers-and-networks#shape-trace) |

**Alternatives and limits.** One neuron object per output is intuitive but repeats scalar loops and obscures matrix shapes. The tensor engine already provides the required gradients. A one-element broadcast bias would hide mistakes, so the constructor requires exactly [outputs]. Empty layer dimensions are rejected.

::: code-group

```rust [crates/deriva-nn/src/linear.rs]
//! The linear layer: weighted sums plus biases.

use deriva_tensor::{Tensor, TensorError, Var};

use crate::{Init, Layer, NnError, Random};

/// Computes `X W + b`: every output is a weighted sum of all inputs plus a
/// bias. `W` has shape `[inputs, outputs]` and `b` has shape `[outputs]`.
pub struct Linear {
    weight: Var,
    bias: Var,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    /// A layer with random weights and zero biases.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(
        inputs: usize,
        outputs: usize,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        let weight = init.sample(inputs, outputs, random)?;
        Self::from_tensors(weight, Tensor::zeros(&[outputs])?)
    }

    /// A layer with the given weights and biases.
    ///
    /// # Errors
    ///
    /// If the weight is not a matrix, or the bias does not have one number
    /// per output.
    pub fn from_tensors(weight: Tensor, bias: Tensor) -> Result<Self, NnError> {
        let &[inputs, outputs] = weight.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: weight.rank(),
            }));
        };
        for (what, count) in [("inputs", inputs), ("outputs", outputs)] {
            if count == 0 {
                return Err(NnError::Zero { what });
            }
        }
        if bias.shape() != [outputs] {
            return Err(NnError::Shape {
                op: "linear bias",
                expected: vec![outputs],
                actual: bias.shape().to_vec(),
            });
        }
        Ok(Self {
            weight: Var::new(weight),
            bias: Var::new(bias),
            inputs,
            outputs,
        })
    }

    /// A handle to the weights.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// A handle to the biases.
    pub fn bias(&self) -> &Var {
        &self.bias
    }
}

impl Layer for Linear {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        Ok(input.matmul(&self.weight)?.try_add(&self.bias)?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn describe(&self) -> String {
        format!("Linear {} -> {}", self.inputs, self.outputs)
    }
}
```

:::

### The complete crate root {#nn-crate-root}

Replace `crates/deriva-nn/src/lib.rs` with its complete version from step 1's table: every module is declared, and `Linear`, `Layer`, `Init`, `Random` and `NnError` are re-exported at the crate root. Its documentation test builds a layer and checks that a batch of four rows gives shape `[4, 3]`; run `cargo test -p deriva-nn --doc` to see it pass.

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

pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod random;

pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use random::Random;
```

:::

Run `cargo test -p deriva-nn` now to check these files in context; Step 10 gives the example and its exact output.

## Step 8 — tests/support/mod.rs

Build independent finite-difference estimates for every element of each selected variable. Rebuild the forward graph after each perturbation and restore the original parameter value. A mixed weighted scalar objective prevents position errors from cancelling.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `central_difference` from deriva-core | Check autograd against the finite-difference implementation from Part I. | [Numerical Derivatives](/course/implementation/01-numerical-derivatives) |
| `Fn` closure and shared `Var` handles | Rebuild the forward graph after each deliberate parameter perturbation. | [Explanation](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do) |
| Explicit step and tolerance | Use step 1e-5 and mixed tolerance 1e-7 for these moderate values; no universal accuracy promise. | [Explanation](/course/part-4/theory/09-weight-initialization#checks) |

**Alternatives and limits.** An expected value computed with the same backward formula could repeat the bug under investigation. Central differences estimate each derivative from forward values around the original entry. An unweighted sum is unchanged by a permutation of output elements. Giving the positions distinct weights makes such a permutation visible without computing an entire output-by-input derivative matrix.

::: code-group

```rust [crates/deriva-nn/tests/support/mod.rs]
//! Compares gradients with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_nn::NnError;
use deriva_tensor::{Tensor, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

/// Runs `loss` and checks every element of every variable's gradient.
pub fn check_gradients(name: &str, variables: &[Var], loss: impl Fn() -> Result<Var, NnError>) {
    for v in variables {
        v.zero_grad();
    }
    loss().unwrap().backward().unwrap();
    for (which, variable) in variables.iter().enumerate() {
        let grad = variable.grad().expect("every variable affects the loss");
        assert_eq!(grad.shape(), variable.shape(), "{name}: variable {which}");
        let original = variable.value();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let loss_at = |x: f64| {
                let mut values = original.to_vec();
                values[position] = x;
                let changed = Tensor::from_vec(values, original.shape()).unwrap();
                variable.set_value(changed).unwrap();
                loss().unwrap().value().item().unwrap()
            };
            let at = original.to_vec()[position];
            let estimate = central_difference(loss_at, at, H).unwrap();
            variable.set_value(original.clone()).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: variable {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// Reduces any output to one number, weighting each element differently so
/// that errors in position cannot cancel.
pub fn weighted_sum(output: &Var) -> Result<Var, NnError> {
    let weights = Tensor::arange(output.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&output.shape())?;
    Ok(output.try_mul(&Var::constant(weights))?.sum())
}

/// Values of both signs, away from 0.
pub fn mixed(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| {
        let size = 0.4 + (i * 7 % 11) as f64 * 0.17;
        if i % 2 == 0 { size } else { -size }
    });
    Tensor::from_vec(values.collect(), shape).unwrap()
}
```

:::

Nothing compiles this file yet: a file under `tests/support/` is not a test of its own, and no test declares `mod support;` until `tests/linear.rs` in Step 9. Run `cargo test -p deriva-nn` after that step.

## Step 9 — tests/linear.rs

Check forward values, bias shape checks, parameter-handle identity, initialization repeatability, NaN visibility and all input/weight/bias gradients on a nontrivial [2,3] by [3,4] product.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `assert_eq!` with hand-computed matrices | Test orientation and batch bias broadcasting independently of training. | [Explanation](/course/part-4/theory/02-weights-and-biases#worked-batch) |
| `check_gradients` and `weighted_sum` | Check every input and parameter element, not only one scalar direction. | [Explanation](/course/part-4/theory/02-weights-and-biases#batch-gradients) |
| `set_value` through `parameters()` | Update two returned handles, then call `forward` to check that the layer sees both changes. | [Parameter handles](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `is_nan` and error variants | Require visible numerical failure and structured shape errors. | [Explanation](/course/part-4/theory/03-activation-functions#non-finite) |

**Alternatives and limits.** A decreasing-loss test could pass with an incorrectly scaled bias gradient, so the fixture checks each gradient against finite differences. Checking only initial values from `parameters()` could pass with detached copies. The handle test changes the returned values and checks that the next forward pass reflects them.

::: code-group

```rust [crates/deriva-nn/tests/linear.rs]
//! The linear layer: values, shapes, gradients and errors.

mod support;

use deriva_nn::{Init, Layer, Linear, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};
use support::{check_gradients, mixed, weighted_sum};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn every_output_is_a_weighted_sum_plus_a_bias() {
    let w = matrix(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let layer = Linear::from_tensors(w, Tensor::vector(&[10.0, 20.0, 30.0])).unwrap();
    let x = Var::constant(matrix(&[1.0, 0.0, 2.0, -1.0], &[2, 2]));
    let y = layer.forward(&x).unwrap().value();
    let expected = matrix(&[11.0, 22.0, 33.0, 8.0, 19.0, 30.0], &[2, 3]);
    assert_eq!(y, expected);
}

#[test]
fn gradients_match_finite_differences() {
    let layer = Linear::from_tensors(mixed(&[3, 4]), mixed(&[4])).unwrap();
    let x = Var::new(mixed(&[2, 3]));
    let variables = [x.clone(), layer.weight().clone(), layer.bias().clone()];
    check_gradients("linear", &variables, || weighted_sum(&layer.forward(&x)?));
}

#[test]
fn parameters_are_handles_to_the_layer_itself() {
    let layer = Linear::from_tensors(mixed(&[1, 1]), mixed(&[1])).unwrap();
    layer.parameters()[0]
        .set_value(matrix(&[7.0], &[1, 1]))
        .unwrap();
    layer.parameters()[1]
        .set_value(Tensor::vector(&[1.0]))
        .unwrap();
    let x = Var::constant(matrix(&[2.0], &[1, 1]));
    assert_eq!(layer.forward(&x).unwrap().value().item(), Some(15.0));
}

#[test]
fn a_new_layer_is_reproducible_and_starts_with_zero_biases() {
    let make = |seed| Linear::new(3, 2, Init::Xavier, &mut Random::new(seed)).unwrap();
    let (a, b, c) = (make(1), make(1), make(2));
    assert_eq!(a.weight().value(), b.weight().value());
    assert_ne!(a.weight().value(), c.weight().value());
    assert_eq!(a.bias().value().to_vec(), [0.0, 0.0]);
    assert_eq!(a.parameter_count(), 8);
    assert_eq!(a.describe(), "Linear 3 -> 2");
}

#[test]
fn wrong_shapes_are_reported() {
    let rank = Linear::from_tensors(Tensor::vector(&[1.0]), Tensor::vector(&[1.0]));
    assert_eq!(
        rank.err(),
        Some(NnError::Tensor(TensorError::RankMismatch {
            expected: 2,
            actual: 1
        }))
    );
    // A bias of shape [1] would broadcast silently, so it is refused.
    let bias = Linear::from_tensors(mixed(&[2, 3]), Tensor::vector(&[0.0]));
    let expected = NnError::Shape {
        op: "linear bias",
        expected: vec![3],
        actual: vec![1],
    };
    assert_eq!(bias.err(), Some(expected));
    let layer = Linear::from_tensors(mixed(&[2, 3]), Tensor::zeros(&[3]).unwrap()).unwrap();
    let error = layer.forward(&Var::constant(mixed(&[4, 5]))).err();
    let error: &dyn std::error::Error = &error.unwrap();
    assert!(error.source().is_some());
    assert!(Linear::new(0, 2, Init::He, &mut Random::new(1)).is_err());
}

#[test]
fn nan_stays_visible_in_values_and_gradients() {
    let layer = Linear::from_tensors(mixed(&[2, 1]), mixed(&[1])).unwrap();
    let x = Var::new(matrix(&[f64::NAN, 1.0, 1.0, 1.0], &[2, 2]));
    let y = layer.forward(&x).unwrap();
    assert!(y.value().to_vec()[0].is_nan() && y.value().to_vec()[1].is_finite());
    y.try_mul(&y).unwrap().sum().backward().unwrap();
    for p in layer.parameters() {
        assert!(p.grad().unwrap().iter().all(f64::is_nan));
    }
}
```

:::

Run `cargo test -p deriva-nn` now to check this file in context; Step 10 gives the example and its exact output.

## Step 10 — Run and inspect

For the example weights and inputs, compute XW before running. The bias gradient is [2,2] because two rows contribute a unit seed to each output. Compare with the parameter-sharing accumulation in Part III.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Linear::from_tensors` and `Tensor::from_vec` | Supply known weights, biases and a two-row input so both forward values and gradients can be traced by hand. | [A batch by hand](/course/part-4/theory/02-weights-and-biases#worked-batch) |
| `Var::new` and `grad().unwrap()` | Track the input as well as the parameter leaves. Every leaf feeds this output, so an absent gradient after backward means the example’s graph is broken. | [Parameter handles](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `y.sum().backward()?` | Reduce the output to a scalar and send one unit of gradient to each output element. Each bias is used in two rows, so its two unit contributions add. | [Batch gradients](/course/part-4/theory/02-weights-and-biases#batch-gradients) |
| `shape()`, `to_vec()` and `parameter_count()` | Print dimensions beside flat values and distinguish four weight entries plus two biases from the size of this batch. | [Shape trace](/course/part-4/theory/04-layers-and-networks#shape-trace) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |

**Alternatives.** A mean would scale each of the four output gradients to `1/4`, giving each bias a gradient of `1/2` instead of the visible count of two uses. Seeding each output separately would expose its individual derivatives, but would require separate passes and handling accumulated leaf gradients. The summed objective shows the combined contributions in one backward pass.

::: code-group

```rust [crates/deriva-nn/examples/nn_linear.rs]
//! Inspect a two-example linear layer and its accumulated bias gradient.
use deriva_nn::{Layer, Linear, NnError};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    let layer = Linear::from_tensors(
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?,
        Tensor::vector(&[0.5, -0.5]),
    )?;
    let x = Var::new(Tensor::from_vec(vec![1.0, 2.0, -1.0, 0.0], &[2, 2])?);
    let y = layer.forward(&x)?;
    println!("shape: {:?}; values: {:?}", y.shape(), y.value().to_vec());
    y.sum().backward()?;
    println!(
        "weight gradient: {:?}",
        layer.weight().grad().unwrap().to_vec()
    );
    println!("bias gradient: {:?}", layer.bias().grad().unwrap().to_vec());
    println!("input gradient: {:?}", x.grad().unwrap().to_vec());
    println!("parameters: {}", layer.parameter_count());
    Ok(())
}
```

:::

Run from the learner workspace root:

```bash
cargo test -p deriva-nn
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run --quiet --example nn_linear
```

::: code-group

```text [Output of: cargo run --quiet --example nn_linear]
shape: [2, 2]; values: [7.5, 9.5, -0.5, -2.5]
weight gradient: [0.0, 0.0, 2.0, 2.0]
bias gradient: [2.0, 2.0]
input gradient: [3.0, 7.0, 3.0, 7.0]
parameters: 6
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Predict the new bias gradient if you duplicate both input rows, then duplicate the data in the example, reshape to [4,2], and run again. Under a sum objective the bias gradient doubles; under a mean objective it stays at 0.5 per bias, because the larger denominator cancels the extra rows.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

**Missing crate-root export.** With `pub use linear::Linear;` missing from `crates/deriva-nn/src/lib.rs`, `cargo check -p deriva-nn --example nn_linear` reports:

> `` error[E0432]: unresolved import `deriva_nn::Linear` ``

Restore the re-export. A module declaration makes `linear` available, while the re-export makes `Linear` available at the crate root.

**Bias width does not match.** With a single bias value (`Tensor::vector(&[0.5])`) in `nn_linear.rs`, `cargo run --quiet --example nn_linear` reports:

> `Error: Shape { op: "linear bias", expected: [2], actual: [1] }`

Restore two bias entries, one for each column of the weight matrix. Broadcasting repeats that vector down the batch's rows after the layer validates its width.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [Activation Functions](/course/part-4/implementation/02-activation-functions).
