---
track: implementation
lesson: Part IV · Implementation lesson 5
status: available
prerequisites:
  - text: "Optimizers"
    link: /course/part-4/theory/06-optimizers
  - text: "Overfitting and Regularization"
    link: /course/part-4/theory/08-overfitting-and-regularization
companions:
  - text: "Optimizers"
    link: /course/part-4/theory/06-optimizers
---

# Optimizers

<LessonMeta />

Update existing parameter leaves with SGD, momentum, coupled weight decay and Adam, keeping optimizer state out of the graph. Every titled file below is its complete replacement, not a fragment. Work in the learner workspace created in Part I, not this course repository.

## Learning objective

Update existing parameter leaves with SGD, momentum, coupled weight decay and Adam, keeping optimizer state out of the graph.

## Before you start

| Prerequisite | Use here |
| --- | --- |
| [Optimizers](/course/part-4/theory/06-optimizers) | Keep gradient buffers distinct from momentum and moment state. |
| [Overfitting and Regularization](/course/part-4/theory/08-overfitting-and-regularization) | Implement coupled weight decay here. [Training Loop](/course/part-4/implementation/06-training-loop) implements parameter-only early stopping. |

Complete [Loss Functions](/course/part-4/implementation/04-loss-functions) first; files accumulate across lessons.

Tools: the existing Rust toolchain and Cargo; no new installed tool or registry crate. These commands were executed with Rust 1.99.1 on Apple Silicon. Floating-point last bits may differ across math libraries; printed decimals are measured reference outputs.

## What you will build

```text
crates/deriva-nn/
  src/lib.rs
  src/optimizer.rs
  src/sgd.rs
  src/adam.rs
  tests/optimizer.rs
  examples/nn_optimizers.rs
```

**Overview only:** `Optimizer::{zero_grad,step}`, `Sgd::new`, `Adam::new`.

## Step 1 — Expose this stage

Expose the optimizer interface and both update rules from the crate root.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `pub mod` | Keep the shared interface, SGD and Adam in their own modules so each rule can be read and imported independently. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `pub use` | Expose `Optimizer`, `Adam`, `Sgd` and their settings together so callers can construct an optimizer and use its trait methods from one import path. | [Visibility and modules](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |
| `//!` and the Rust documentation test | Check from the documented import path that a batch of four rows entering a two-input layer returns shape `[4, 3]`. | [Documentation tests](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

**Alternatives.** Placing both algorithms in `optimizer.rs` would mix shared validation with the details of velocity and moment updates. Leaving the types in their modules alone would make callers import the shared trait and each algorithm from different paths.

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
pub mod adam;
pub mod error;
pub mod init;
pub mod layer;
pub mod linear;
pub mod loss;
pub mod optimizer;
pub mod random;
pub mod sequential;
pub mod sgd;

pub use activation::Activation;
pub use adam::{Adam, AdamSettings};
pub use error::NnError;
pub use init::Init;
pub use layer::Layer;
pub use linear::Linear;
pub use loss::{cross_entropy, log_softmax, mean_squared_error};
pub use optimizer::Optimizer;
pub use random::Random;
pub use sequential::Sequential;
pub use sgd::{Sgd, SgdSettings};
```

:::

## Step 2 — src/optimizer.rs

Make gradient clearing explicit and validate the whole gradient list before any parameter update.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `trait Optimizer` and `&[Var]` | Expose updates and gradient clearing without coupling the trainer to one algorithm. | [Explanation](/course/part-4/theory/06-optimizers#rust-state) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `enumerate`, `Option::ok_or` and `collect` into a `Result` | Report the index of the first missing gradient and gather the whole list before updating any parameter. | [Explanation](/course/part-4/theory/06-optimizers#validation) · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `is_leaf` and `Tensor::zeros` | Refuse computed parameters and allocate state in each persistent leaf’s shape. | [Explanation](/course/part-4/theory/06-optimizers#rust-state) |
| `is_finite` and explicit ranges | Keep NaN, infinity and invalid hyperparameters out of settings. | [Explanation](/course/part-4/theory/06-optimizers#validation) |

**Alternatives and limits.** Silently treating a missing gradient as zero would hide disconnected parameters. Fetching a gradient while updating each parameter in turn could leave earlier parameters changed when a later gradient is missing. The shared helper checks the whole list first. Construction rejects nonleaf parameters and expects distinct handles like those from an untied `Sequential` model.

::: code-group

```rust [crates/deriva-nn/src/optimizer.rs]
//! What every optimizer can do.

use deriva_tensor::{Tensor, Var};

use crate::NnError;

/// Adjusts parameters using the gradients the backward pass left on them.
pub trait Optimizer {
    /// The parameters being adjusted.
    fn parameters(&self) -> &[Var];

    /// Updates every parameter once. Does not clear gradients.
    ///
    /// # Errors
    ///
    /// [`NnError::MissingGradient`] if any parameter has no gradient; then
    /// nothing is updated.
    fn step(&mut self) -> Result<(), NnError>;

    /// Clears every parameter's gradient.
    fn zero_grad(&self) {
        for parameter in self.parameters() {
            parameter.zero_grad();
        }
    }
}

/// The gradients of all parameters, or an error if one is missing.
pub(crate) fn gradients(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .enumerate()
        .map(|(parameter, p)| p.grad().ok_or(NnError::MissingGradient { parameter }))
        .collect()
}

/// One zero tensor per parameter, in the parameter's shape.
pub(crate) fn zeros_like(parameters: &[Var]) -> Result<Vec<Tensor>, NnError> {
    parameters
        .iter()
        .map(|p| {
            if !p.is_leaf() {
                return Err(NnError::Tensor(deriva_tensor::TensorError::NotALeaf));
            }
            Ok(Tensor::zeros(&p.shape())?)
        })
        .collect()
}

/// Reports a setting that is not finite or outside its range.
pub(crate) fn require(name: &'static str, value: f64, in_range: bool) -> Result<(), NnError> {
    if value.is_finite() && in_range {
        Ok(())
    } else {
        Err(NnError::InvalidSetting { name, value })
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_optimizers` for the exact stdout shown below.

## Step 3 — src/sgd.rs

Keep one velocity tensor per parameter for SGD with momentum and coupled L2 decay.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Settings `struct` and `Default` | Group rate, momentum and decay while providing a visible baseline. | [Explanation](/course/part-4/theory/06-optimizers#sgd) |
| `Vec<Tensor>` velocity | Retain the previous direction without retaining previous computation graphs. | [Explanation](/course/part-4/theory/06-optimizers#momentum) |
| `zip` and tensor arithmetic | Pair parameters, gradients and velocity in a stable parameter order. | [Explanation](/course/part-4/theory/06-optimizers#rust-state) |
| `rank() >= 2` | Apply this course’s decay convention to matrix weights, leaving vector biases alone. | [Explanation](/course/part-4/theory/08-overfitting-and-regularization#weight-decay) |
| `Var::set_value` | Change existing parameter values while preserving shared leaf identity. | [Explanation](/course/part-4/theory/02-weights-and-biases#parameter-handles) |

**Alternatives and limits.** Replacing a parameter handle in the optimizer would leave the model reading the old leaf. `set_value` updates the leaf already shared by both. An explicit decay flag per parameter would let callers exempt any tensor but would require a matching flag list or parameter groups. The rank rule captures the matrix weights and vector biases in this course’s linear layers.

::: code-group

```rust [crates/deriva-nn/src/sgd.rs]
//! Stochastic gradient descent, with momentum and weight decay.

use deriva_tensor::{Tensor, Var};

use crate::optimizer::{gradients, require, zeros_like};
use crate::{NnError, Optimizer};

/// Settings of [`Sgd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdSettings {
    /// How far to step along the direction of descent.
    pub learning_rate: f64,
    /// The fraction of the previous step direction that is kept; 0 for none.
    pub momentum: f64,
    /// Pulls weights toward zero; 0 for none. Biases are left alone.
    pub weight_decay: f64,
}

impl Default for SgdSettings {
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }
}

/// Stochastic gradient descent.
///
/// For each parameter `p` with gradient `g` and velocity `v` (starting at 0):
/// `v = momentum * v + g + weight_decay * p`, then `p = p - learning_rate * v`.
pub struct Sgd {
    parameters: Vec<Var>,
    settings: SgdSettings,
    velocity: Vec<Tensor>,
}

impl Sgd {
    /// An optimizer for these parameters.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless the learning rate is positive, the
    /// momentum at least 0 and below 1, and the weight decay at least 0.
    pub fn new(parameters: Vec<Var>, settings: SgdSettings) -> Result<Self, NnError> {
        let rate = settings.learning_rate;
        require("the learning rate", rate, rate > 0.0)?;
        let momentum = settings.momentum;
        require("momentum", momentum, (0.0..1.0).contains(&momentum))?;
        let decay = settings.weight_decay;
        require("weight decay", decay, decay >= 0.0)?;
        Ok(Self {
            velocity: zeros_like(&parameters)?,
            parameters,
            settings,
        })
    }
}

impl Optimizer for Sgd {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let SgdSettings {
            learning_rate,
            momentum,
            weight_decay,
        } = self.settings;
        let grads = gradients(&self.parameters)?;
        for ((p, g), v) in self.parameters.iter().zip(grads).zip(&mut self.velocity) {
            let value = p.value();
            // Weights are matrices; biases are vectors.
            let decay = if value.rank() >= 2 { weight_decay } else { 0.0 };
            let direction = g.try_add(&value.mul_scalar(decay))?;
            *v = v.mul_scalar(momentum).try_add(&direction)?;
            p.set_value(value.try_sub(&v.mul_scalar(learning_rate))?)?;
        }
        Ok(())
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_optimizers` for the exact stdout shown below.

## Step 4 — src/adam.rs

Keep first and second moment estimates outside the graph, including powers of the two decay constants for bias correction.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Two `Vec<Tensor>` buffers | Store exponential averages of gradients and squared gradients outside autograd. | [Explanation](/course/part-4/theory/06-optimizers#adam) |
| A pair of beta powers | Start each power at one and multiply by its beta once per step to form the two bias-correction denominators. | [Explanation](/course/part-4/theory/06-optimizers#adam) |
| `blend` helper and `zip` | Apply one consistent moving-average formula to every parameter element. | [Explanation](/course/part-4/theory/06-optimizers#rust-state) |
| `sqrt` and positive epsilon | Normalize each coordinate and avoid a zero denominator for zero moments. | [Explanation](/course/part-4/theory/06-optimizers#adam) |
| `Var::set_value` | Update the model’s current leaves instead of replacing optimizer handles. | [Explanation](/course/part-4/theory/02-weights-and-biases#parameter-handles) |

**Alternatives and limits.** A step counter and exponentiation could reconstruct the beta powers each time. Carrying the powers lets each update advance them with two multiplications. Omitting bias correction would simplify the denominator calculations but would leave both moment estimates biased toward their zero initialization, especially early in training. Resuming the optimizer’s trajectory requires restoring its moments and powers along with model weights.

::: code-group

```rust [crates/deriva-nn/src/adam.rs]
//! The Adam optimizer.

use deriva_tensor::{Tensor, Var};

use crate::optimizer::{gradients, require, zeros_like};
use crate::{NnError, Optimizer};

/// Settings of [`Adam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamSettings {
    /// Roughly the size of one step, for each number.
    pub learning_rate: f64,
    /// How slowly the average gradient forgets.
    pub beta1: f64,
    /// How slowly the average squared gradient forgets.
    pub beta2: f64,
    /// Keeps the division finite when gradients are zero.
    pub epsilon: f64,
}

impl Default for AdamSettings {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }
    }
}

/// Adam: momentum, with a step size adapted to each number separately.
pub struct Adam {
    parameters: Vec<Var>,
    settings: AdamSettings,
    mean: Vec<Tensor>,
    square: Vec<Tensor>,
    /// `beta1` and `beta2` to the power of the number of steps taken.
    powers: (f64, f64),
}

impl Adam {
    /// An optimizer for these parameters.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless the learning rate and epsilon are
    /// positive and both betas at least 0 and below 1.
    pub fn new(parameters: Vec<Var>, settings: AdamSettings) -> Result<Self, NnError> {
        let rate = settings.learning_rate;
        require("the learning rate", rate, rate > 0.0)?;
        for (name, beta) in [("beta1", settings.beta1), ("beta2", settings.beta2)] {
            require(name, beta, (0.0..1.0).contains(&beta))?;
        }
        require("epsilon", settings.epsilon, settings.epsilon > 0.0)?;
        Ok(Self {
            mean: zeros_like(&parameters)?,
            square: zeros_like(&parameters)?,
            parameters,
            settings,
            powers: (1.0, 1.0),
        })
    }
}

/// `beta * old + (1 - beta) * new`, element by element.
fn blend(old: &Tensor, new: &Tensor, beta: f64) -> Result<Tensor, NnError> {
    Ok(old.mul_scalar(beta).try_add(&new.mul_scalar(1.0 - beta))?)
}

impl Optimizer for Adam {
    fn parameters(&self) -> &[Var] {
        &self.parameters
    }

    fn step(&mut self) -> Result<(), NnError> {
        let AdamSettings {
            learning_rate,
            beta1,
            beta2,
            epsilon,
        } = self.settings;
        let grads = gradients(&self.parameters)?;
        self.powers = (self.powers.0 * beta1, self.powers.1 * beta2);
        let (mean_scale, square_scale) = (1.0 - self.powers.0, 1.0 - self.powers.1);
        let averages = self.mean.iter_mut().zip(&mut self.square);
        for ((p, g), (mean, square)) in self.parameters.iter().zip(grads).zip(averages) {
            *mean = blend(mean, &g, beta1)?;
            *square = blend(square, &g.try_mul(&g)?, beta2)?;
            let change = mean.zip_with(square, "adam", |m, s| {
                learning_rate * (m / mean_scale) / ((s / square_scale).sqrt() + epsilon)
            })?;
            p.set_value(p.value().try_sub(&change)?)?;
        }
        Ok(())
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_optimizers` for the exact stdout shown below.

## Step 5 — tests/optimizer.rs

Check exact SGD/momentum/Adam steps, coupled weight decay, convergence on a quadratic, missing gradients, retained gradients, NaN propagation and invalid settings.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Scalar and matrix parameter fixtures | Separate update arithmetic from model forward/backward calculations. | [Explanation](/course/part-4/theory/06-optimizers#sgd) |
| Explicit gradient-setting helper | Supply known gradients by differentiating a scaled parameter. | [Explanation](/course/part-4/theory/06-optimizers#rust-state) |
| Hand-computed moment corrections | Check two Adam steps rather than only the easily matched first step. | [Explanation](/course/part-4/theory/06-optimizers#adam) |
| `assert_eq!` on the missing-gradient error and both values | Check that the reported index points to the unused leaf and that the already-visited leaf stays unchanged. | [Validation](/course/part-4/theory/06-optimizers#validation) |

**Alternatives and limits.** A convergence test could pass despite a wrong moment formula. Checking two calculated Adam updates, with a changed gradient on step two, exercises both stored moments and their bias correction. A zero-gradient scalar alone would say nothing about the decay applied to matrix weights or vector biases. The test uses both shapes with the same initial value and a zero data gradient, so any change comes from decay.

::: code-group

```rust [crates/deriva-nn/tests/optimizer.rs]
//! Optimizers: single steps checked by hand, convergence and errors.

use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn number(v: &Var) -> f64 {
    v.value().item().unwrap()
}

/// Leaves the gradient `g` on a one-element parameter.
fn set_gradient(p: &Var, g: f64) {
    p.zero_grad();
    p.mul_scalar(g).sum().backward().unwrap();
}

fn sgd(p: &Var, learning_rate: f64, momentum: f64, weight_decay: f64) -> Sgd {
    let settings = SgdSettings {
        learning_rate,
        momentum,
        weight_decay,
    };
    Sgd::new(vec![p.clone()], settings).unwrap()
}

#[test]
fn plain_sgd_subtracts_the_scaled_gradient() {
    let p = Var::new(Tensor::scalar(1.0));
    let mut optimizer = sgd(&p, 0.1, 0.0, 0.0);
    for expected in [0.8, 0.6] {
        set_gradient(&p, 2.0);
        optimizer.step().unwrap();
        assert!(close(number(&p), expected));
    }
}

#[test]
fn momentum_remembers_earlier_gradients() {
    let p = Var::new(Tensor::scalar(0.0));
    let mut optimizer = sgd(&p, 0.1, 0.5, 0.0);
    // Velocities: 1, then 0.5 + 1 = 1.5, then 0.75 + 0 = 0.75.
    for (g, expected) in [(1.0, -0.1), (1.0, -0.25), (0.0, -0.325)] {
        set_gradient(&p, g);
        optimizer.step().unwrap();
        assert!(close(number(&p), expected), "{}", number(&p));
    }
}

#[test]
fn weight_decay_shrinks_weights_but_not_biases() {
    let weight = Var::new(Tensor::from_vec(vec![10.0], &[1, 1]).unwrap());
    let bias = Var::new(Tensor::vector(&[10.0]));
    for (p, expected) in [(&weight, 9.5), (&bias, 10.0)] {
        let mut optimizer = sgd(p, 0.1, 0.0, 0.5);
        set_gradient(p, 0.0);
        optimizer.step().unwrap();
        assert!(close(number(p), expected));
    }
}

#[test]
fn adam_takes_its_first_steps_as_the_formulas_say() {
    let p = Var::new(Tensor::scalar(0.0));
    let settings = AdamSettings {
        learning_rate: 0.1,
        beta1: 0.5,
        beta2: 0.75,
        epsilon: 1e-12,
    };
    let mut optimizer = Adam::new(vec![p.clone()], settings).unwrap();
    // Step 1: corrected mean 4, corrected square 16: 0.1 * 4 / 4 = 0.1.
    set_gradient(&p, 4.0);
    optimizer.step().unwrap();
    assert!(close(number(&p), -0.1));
    // Step 2, gradient -1: mean = (0.5*2 - 0.5) / 0.75 = 2/3 and
    // square = (0.75*4 + 0.25) / 0.4375 = 52/7.
    set_gradient(&p, -1.0);
    optimizer.step().unwrap();
    let expected = -0.1 - 0.1 * (2.0 / 3.0) / (52.0_f64 / 7.0).sqrt();
    assert!(close(number(&p), expected));
}

#[test]
fn adams_first_step_does_not_depend_on_the_gradients_size() {
    let first_step = |g: f64| {
        let p = Var::new(Tensor::scalar(0.0));
        let mut optimizer = Adam::new(vec![p.clone()], AdamSettings::default()).unwrap();
        set_gradient(&p, g);
        optimizer.step().unwrap();
        number(&p)
    };
    assert!(close(first_step(1000.0), -0.001));
    assert!(close(first_step(0.01), -0.001));
    assert_eq!(first_step(0.0), 0.0); // epsilon prevents 0 / 0
}

#[test]
fn every_optimizer_finds_the_minimum_of_a_narrow_valley() {
    // L = (x - 1)^2 + 10 (y + 2)^2
    let target = Var::constant(Tensor::vector(&[1.0, -2.0]));
    let scale = Var::constant(Tensor::vector(&[1.0, 10.0]));
    let minimize = |make: &dyn Fn(Var) -> Box<dyn Optimizer>| {
        let p = Var::new(Tensor::vector(&[5.0, 5.0]));
        let mut optimizer = make(p.clone());
        for _ in 0..1000 {
            optimizer.zero_grad();
            let e = p.try_sub(&target).unwrap();
            let loss = e.try_mul(&e).unwrap().try_mul(&scale).unwrap().sum();
            loss.backward().unwrap();
            optimizer.step().unwrap();
        }
        let found = p.value().to_vec();
        assert!((found[0] - 1.0).abs() < 1e-3 && (found[1] + 2.0).abs() < 1e-3);
    };
    minimize(&|p| Box::new(sgd(&p, 0.05, 0.0, 0.0)));
    minimize(&|p| Box::new(sgd(&p, 0.02, 0.9, 0.0)));
    minimize(&|p| {
        let settings = AdamSettings {
            learning_rate: 0.05,
            ..AdamSettings::default()
        };
        Box::new(Adam::new(vec![p], settings).unwrap())
    });
}

#[test]
fn a_missing_gradient_is_an_error_and_changes_nothing() {
    let used = Var::new(Tensor::scalar(1.0));
    let unused = Var::new(Tensor::scalar(1.0));
    let both = vec![used.clone(), unused.clone()];
    let optimizers: [Box<dyn Optimizer>; 2] = [
        Box::new(Sgd::new(both.clone(), SgdSettings::default()).unwrap()),
        Box::new(Adam::new(both, AdamSettings::default()).unwrap()),
    ];
    for mut optimizer in optimizers {
        set_gradient(&used, 1.0);
        let missing = NnError::MissingGradient { parameter: 1 };
        assert_eq!(optimizer.step(), Err(missing));
        assert_eq!((number(&used), number(&unused)), (1.0, 1.0));
    }
}

#[test]
fn stepping_keeps_gradients_and_zero_grad_clears_all() {
    let (a, b) = (Var::new(Tensor::scalar(1.0)), Var::new(Tensor::scalar(1.0)));
    let mut optimizer = Sgd::new(vec![a.clone(), b.clone()], SgdSettings::default()).unwrap();
    set_gradient(&a, 3.0);
    set_gradient(&b, 4.0);
    optimizer.step().unwrap();
    assert!(a.grad().is_some() && b.grad().is_some());
    optimizer.zero_grad();
    assert!(a.grad().is_none() && b.grad().is_none());
}

#[test]
fn a_nan_gradient_gives_a_nan_parameter() {
    let parameters = [0.0, 0.0].map(|x| Var::new(Tensor::scalar(x)));
    let [p, q] = &parameters;
    let adam = Adam::new(vec![q.clone()], AdamSettings::default()).unwrap();
    let optimizers: [(&Var, Box<dyn Optimizer>); 2] =
        [(p, Box::new(sgd(p, 0.1, 0.0, 0.0))), (q, Box::new(adam))];
    for (parameter, mut optimizer) in optimizers {
        set_gradient(parameter, f64::NAN);
        optimizer.step().unwrap();
        assert!(number(parameter).is_nan());
    }
}

#[test]
fn settings_outside_their_range_are_refused() {
    let nan = f64::NAN;
    for (learning_rate, momentum, weight_decay) in [
        (0.0, 0.0, 0.0),
        (-0.1, 0.0, 0.0),
        (nan, 0.0, 0.0),
        (f64::INFINITY, 0.0, 0.0),
        (0.1, -0.1, 0.0),
        (0.1, 1.0, 0.0),
        (0.1, nan, 0.0),
        (0.1, 0.0, -0.1),
        (0.1, 0.0, nan),
    ] {
        let settings = SgdSettings {
            learning_rate,
            momentum,
            weight_decay,
        };
        assert!(Sgd::new(vec![], settings).is_err(), "{settings:?}");
    }
    let good = AdamSettings::default();
    for settings in [
        AdamSettings {
            learning_rate: 0.0,
            ..good
        },
        AdamSettings { beta1: 1.0, ..good },
        AdamSettings { beta2: 1.0, ..good },
        AdamSettings {
            beta2: -0.1,
            ..good
        },
        AdamSettings {
            epsilon: 0.0,
            ..good
        },
        AdamSettings {
            epsilon: nan,
            ..good
        },
    ] {
        assert!(Adam::new(vec![], settings).is_err(), "{settings:?}");
    }
}
```

:::

After copying the remaining files in this lesson, run `cargo test -p deriva-nn` to check this file in context, then `cargo run --quiet --example nn_optimizers` for the exact stdout shown below.

## Step 6 — Run and inspect

Each printed step uses a deliberately supplied gradient. This isolates the update rule from learning dynamics. step keeps gradients; zero_grad is a separate call. The complete parameter list is checked for missing gradients before any update. NaN gradients remain visible in parameter values.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Fresh `Var::new(Tensor::scalar(1.0))` and `p.clone()` | Give both optimizers the same starting value on independent leaves. Within each run the clone shares the leaf, so backward, optimizer updates and printed values all address the same parameter. | [Parameter handles](/course/part-4/theory/02-weights-and-biases#parameter-handles) |
| `Box<dyn Optimizer>` with a shared loop | Call the same gradient-clearing, update and print steps on either concrete type. | [Optimizer state](/course/part-4/theory/06-optimizers#rust-state) |
| `SgdSettings` and `..AdamSettings::default()` | Use a common learning rate of 0.1, choose observable SGD momentum with no decay, and keep Adam’s default betas and epsilon so the example uses the implementation’s baseline moment behavior. | [Controlled comparisons](/course/part-4/theory/06-optimizers#comparison) |
| `zero_grad()` and `p.mul_scalar(gradient).backward()?` | Clear the previous gradient and differentiate a scalar multiple of the parameter. The derivative of `g * p` with respect to `p` is `g`, which supplies 2 and then −1 regardless of the updated parameter value. | [The gradient step](/course/part-4/theory/06-optimizers#sgd) |
| `step()?` and `p.value().item().unwrap()` | Apply the update and read the scalar back from the shared leaf after each step. | [Parameter updates](/course/part-4/theory/06-optimizers#rust-state) |

**Alternatives.** Separate concrete loops would avoid boxing and dynamic dispatch but duplicate the gradient fixture and reporting, making it easier for the two runs to drift apart. A quadratic loss would make step two depend on where each optimizer landed after step one. The controlled sequence lets you compare their update rules with the same gradient history. Using both optimizers’ default learning rates would also change the rate as well as the rule.

::: code-group

```rust [crates/deriva-nn/examples/nn_optimizers.rs]
//! Inspect two steps with deliberately changing gradients.
use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
fn main() -> Result<(), NnError> {
    for kind in ["SGD", "Adam"] {
        let p = Var::new(Tensor::scalar(1.0));
        let mut optimizer: Box<dyn Optimizer> = if kind == "SGD" {
            Box::new(Sgd::new(
                vec![p.clone()],
                SgdSettings {
                    learning_rate: 0.1,
                    momentum: 0.5,
                    weight_decay: 0.0,
                },
            )?)
        } else {
            Box::new(Adam::new(
                vec![p.clone()],
                AdamSettings {
                    learning_rate: 0.1,
                    ..AdamSettings::default()
                },
            )?)
        };
        for (index, gradient) in [2.0, -1.0].into_iter().enumerate() {
            optimizer.zero_grad();
            p.mul_scalar(gradient).backward()?;
            optimizer.step()?;
            println!(
                "{kind} step {}: {:.6}",
                index + 1,
                p.value().item().unwrap()
            );
        }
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
cargo run --quiet --example nn_optimizers
```

::: code-group

```text [Output of: cargo run --quiet --example nn_optimizers]
SGD step 1: 0.800000
SGD step 2: 0.800000
Adam step 1: 0.900000
Adam step 2: 0.873366
```

:::

Expect these summaries from `cargo test -p deriva-nn`.

| Test binary | Expected summary |
| --- | --- |
| `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `tests/loss.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `tests/optimizer.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Experiments

Set momentum to zero and predict the two SGD outputs by hand. Change the second supplied gradient to zero to reveal momentum. Compare Adam with SGD without treating the step magnitudes as a performance benchmark.

Record the question, prediction, exact edit, command, observed values and interpretation in your experiment journal. Keep an unchanged reference copy before editing.

## Common mistakes and debugging

Call backward before step; clear gradients before the next backward pass. Do not give the optimizer computed expressions, repeated handles, or a different model’s parameter list. Constructors reject nonleaves; duplicate handles remain a caller constraint.

To reproduce a lost update, temporarily change the SGD parameter iteration in `src/sgd.rs` from `self.parameters.iter()` to `self.parameters.iter_mut()` and replace `p.set_value(value.try_sub(&v.mul_scalar(learning_rate))?)?;` with `*p = Var::new(value.try_sub(&v.mul_scalar(learning_rate))?);`. Run `cargo test -p deriva-nn --test optimizer plain_sgd_subtracts_the_scaled_gradient -- --exact`. The test reports:

> `assertion failed: close(number(&p), expected)`

The assignment replaces the optimizer's handle while the model keeps the original shared leaf. Restore `iter` and `set_value` so both handles see the updated value, then rerun the test.

## Completion criteria

- [ ] Explain every new file and its alternative before copying.
- [ ] Run the tests, formatting and Clippy commands successfully.
- [ ] Reproduce the example output with the stated seed and settings.
- [ ] Predict and run one experiment, recording what changed.

## Next

Continue to [Training Loop](/course/part-4/implementation/06-training-loop).
