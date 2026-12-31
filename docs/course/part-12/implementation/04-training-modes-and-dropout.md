---
track: implementation
lesson: Part XII · Implementation lesson 4
status: available
prerequisites:
  - text: Dropout and Training Modes
    link: /course/part-12/theory/04-dropout-and-training-modes
  - text: Training Loop
    link: /course/part-4/implementation/06-training-loop
companions:
  - text: Dropout and Training Modes
    link: /course/part-12/theory/04-dropout-and-training-modes
---

# Training Modes and Dropout

<LessonMeta />

Add a **mode** that a network's layers share, inverted **dropout** that follows it, and a training run that switches the mode correctly. Part IV's `Layer` interface has no notion of training or evaluation. This lesson adds one without changing that interface: the mode reaches layers buried inside a `Sequential` through a handle each layer receives when it is built. Continue in the workspace of [Schedules and Clipping](/course/part-12/implementation/03-schedules-and-clipping).

## Learning objective {#l4-objective}

Build `Mode`, `Dropout` and `fit_with_mode`. Show by tests that dropout keeps each element's expected value in training and is the identity in evaluation. Show that the mode is restored on every way out of a scope. Show that Part IV's `fit` gets dropout wrong in both possible ways, with no error.

## Before you start {#l4-before}

| Theory | Used for |
| --- | --- |
| [Inverted dropout](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted) | The mask and the scale $1/(1-p)$. |
| [Why a mode](/course/part-12/theory/04-dropout-and-training-modes#t4-mode) | `Phase`, and evaluation as the default. |
| [How the mode reaches the layers](/course/part-12/theory/04-dropout-and-training-modes#t4-design) | The shared handle, and the alternatives. |
| [Rust: `Rc<Cell<_>>`, `RefCell` and a drop guard](/course/part-12/theory/04-dropout-and-training-modes#t4-rust) | `Mode`, `Restore` and the dropout generator. |

## What you will build {#l4-build}

```text
crates/deriva-train/
  src/mode.rs                 Phase, Mode
  src/dropout.rs              Dropout
  src/fit.rs                  RunSettings, fit_with_mode
  src/lib.rs                  (replaced)
  tests/dropout.rs, tests/fit.rs
  examples/train_dropout.rs
```

**Overview only:**

```rust
pub enum Phase { Train, Eval }
impl Mode {
    pub fn new() -> Self;                                   // starts in Eval
    pub fn phase(&self) -> Phase;
    pub fn set(&self, phase: Phase);
    pub fn training<R>(&self, run: impl FnOnce() -> R) -> R;
    pub fn evaluating<R>(&self, run: impl FnOnce() -> R) -> R;
}
impl Dropout { pub fn new(rate: f64, mode: &Mode, seed: u64) -> Result<Self, NnError>; }
impl Layer for Dropout { /* … */ }
pub fn fit_with_mode(model: &dyn Layer, optimizer: &mut dyn Optimizer, mode: &Mode,
    train: &Dataset, validation: &Dataset, settings: RunSettings, random: &mut Random)
    -> Result<Vec<EpochRecord>, NnError>;
```

## Step 1 — src/mode.rs {#l4-mode}

A `Mode` is a reference-counted cell holding a `Phase`. Cloning the handle shares the cell, so one `set` switches every layer built with a clone. The two scope methods set a phase, run a closure and put the previous phase back. The putting back happens in `Drop`, so it also runs when the closure returns early or panics.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Rc<Cell<Phase>>` | Several layers need the same mutable value, and `Phase` is `Copy`, so a `Cell` (get and set, no borrows) is enough. `Rc` lets them share it. | [Rust: shared mutable state](/course/part-12/theory/04-dropout-and-training-modes#t4-rust) |
| `Cell::replace` | Sets the new phase and returns the old one in one call. | [Interior mutability](/glossary/g-m#interior-mutability) |
| `struct Restore` with `impl Drop` | A **drop guard**. Its destructor restores the phase on every way out of `during`. Part VII's `RestoreKernel` does the same for the matmul kernel. | [Kernel scope](/course/part-7/theory/01-execution-engines#kernel-scope) |
| `impl FnOnce() -> R` | Any closure, called once, returning anything, including a `Result` whose `?` exits early. | [Closures](/course/theory/08-rust-building-blocks) |
| `impl Default` | Clippy asks for it next to a `new()` without arguments, and it lets `Mode` be built with `Default::default()`. | — |

::: code-group

```rust [crates/deriva-train/src/mode.rs]
//! Whether a network is training or being evaluated, shared by its layers.

use std::cell::Cell;
use std::rc::Rc;

/// The two phases a mode can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Training: dropout drops, batch normalization uses and updates the
    /// statistics of each batch.
    Train,
    /// Evaluation: dropout passes values through, batch normalization uses
    /// its running statistics and changes nothing.
    Eval,
}

/// A handle to one phase, shared by every layer built with it.
///
/// Cloning gives another handle to the *same* phase, so switching it once
/// switches every layer of a network. A new mode starts in
/// [`Phase::Eval`]: a model that is built and called predicts the same
/// way every time, and training must ask for [`Phase::Train`].
#[derive(Debug, Clone)]
pub struct Mode {
    phase: Rc<Cell<Phase>>,
}

impl Default for Mode {
    fn default() -> Self {
        Self::new()
    }
}

impl Mode {
    /// A new mode in [`Phase::Eval`].
    pub fn new() -> Self {
        Self {
            phase: Rc::new(Cell::new(Phase::Eval)),
        }
    }

    /// The current phase.
    pub fn phase(&self) -> Phase {
        self.phase.get()
    }

    /// Switches every layer sharing this mode.
    pub fn set(&self, phase: Phase) {
        self.phase.set(phase);
    }

    /// Runs `run` in [`Phase::Train`], then restores the previous phase,
    /// also if `run` returns early or panics.
    pub fn training<R>(&self, run: impl FnOnce() -> R) -> R {
        self.during(Phase::Train, run)
    }

    /// Runs `run` in [`Phase::Eval`], then restores the previous phase,
    /// also if `run` returns early or panics.
    pub fn evaluating<R>(&self, run: impl FnOnce() -> R) -> R {
        self.during(Phase::Eval, run)
    }

    fn during<R>(&self, phase: Phase, run: impl FnOnce() -> R) -> R {
        let _restore = Restore {
            phase: Rc::clone(&self.phase),
            previous: self.phase.replace(phase),
        };
        run()
    }
}

/// Puts the previous phase back when dropped, which happens on every way
/// out of [`Mode::training`] and [`Mode::evaluating`].
struct Restore {
    phase: Rc<Cell<Phase>>,
    previous: Phase,
}

impl Drop for Restore {
    fn drop(&mut self) {
        self.phase.set(self.previous);
    }
}
```

:::

## Step 2 — src/dropout.rs {#l4-dropout}

In training, each element is kept with probability $1-p$ and multiplied by $1/(1-p)$, or set to 0. In evaluation, or with $p = 0$, the input node itself is returned: there is no multiplication by ones and no new graph node. The mask is a constant, so the gradient is $g$ times the mask, exactly 0 where an element was dropped.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `RefCell<Random>` | `forward` takes `&self`, but drawing a mask advances the generator. `RefCell` moves the borrow check to run time. | [Rust: `RefCell` in a layer](/course/part-12/theory/04-dropout-and-training-modes#t4-rust) |
| Its own `Random::new(seed)` | Adding a dropout layer draws nothing from the generator that initializes the weights and orders the batches. A network with `Dropout(0.0)` is therefore the same network, number for number. | [Randomness as an explicit input](/course/part-4/theory/09-weight-initialization#randomness) |
| `random.uniform() < keep` | A uniform number in $[0, 1)$ falls below $1-p$ with probability $1-p$. | [Inverted dropout](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted) |
| `Var::constant(mask)` and `try_mul` | The mask is data, not a parameter. Part III's product rule already gives the gradient. | [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd) |
| `(0.0..1.0).contains(&rate)` | Accepts $0 \le p < 1$. It rejects 1, where $1/(1-p)$ divides by zero, and rejects NaN, which is in no range. | [Errors are part of the contract](/course/part-4/theory/06-optimizers#validation) |

**Alternatives not chosen.**

- *Scaling by $1-p$ at evaluation instead* (the original form of dropout). Evaluation would then need dropout's rate. With inverted dropout it needs nothing ([why](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted)).
- *Sharing the model's generator.* Every arm of an experiment would then get different weights and batches, and E1's anchor could not reproduce Part IX.

::: code-group

```rust [crates/deriva-train/src/dropout.rs]
//! Inverted dropout: random zeros in training, the identity in evaluation.

use std::cell::RefCell;

use deriva_nn::{Layer, NnError, Random};
use deriva_tensor::{Tensor, Var};

use crate::mode::{Mode, Phase};

/// In [`Phase::Train`], sets each element to 0 with probability `rate` and
/// multiplies the others by `1 / (1 - rate)`, so every element keeps its
/// expected value. In [`Phase::Eval`], returns its input unchanged.
pub struct Dropout {
    rate: f64,
    mode: Mode,
    random: RefCell<Random>,
}

impl Dropout {
    /// Dropout following `mode`, with its own random numbers from `seed`, so
    /// adding it changes neither the initialization nor the batch order.
    ///
    /// # Errors
    ///
    /// [`NnError::InvalidSetting`] unless `rate` is at least 0 and below 1.
    pub fn new(rate: f64, mode: &Mode, seed: u64) -> Result<Self, NnError> {
        if !(0.0..1.0).contains(&rate) {
            let name = "the dropout rate";
            return Err(NnError::InvalidSetting { name, value: rate });
        }
        Ok(Self {
            rate,
            mode: mode.clone(),
            random: RefCell::new(Random::new(seed)),
        })
    }

    /// The probability of dropping an element.
    pub fn rate(&self) -> f64 {
        self.rate
    }
}

impl Layer for Dropout {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        if self.rate == 0.0 || self.mode.phase() == Phase::Eval {
            return Ok(input.clone());
        }
        let keep = 1.0 - self.rate;
        let scale = 1.0 / keep;
        let mut random = self.random.borrow_mut();
        let mask: Vec<f64> = (0..input.value().len())
            .map(|_| if random.uniform() < keep { scale } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask, &input.shape())?;
        Ok(input.try_mul(&Var::constant(mask))?)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        format!("Dropout {}", self.rate)
    }
}
```

:::

## Step 3 — src/lib.rs and a first example {#l4-lib-m1}

::: code-group

```rust [crates/deriva-train/src/lib.rs (milestone 1)]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod clip;
pub mod dropout;
pub mod loss;
pub mod mode;
pub mod schedule;
pub mod scheduled;

pub use clip::{clip_gradient_norm, gradient_norm};
pub use dropout::Dropout;
pub use loss::cross_entropy;
pub use mode::{Mode, Phase};
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};
```

:::

Save this as `crates/deriva-train/examples/train_dropout.rs`. Step 7 replaces it.

::: code-group

```rust [crates/deriva-train/examples/train_dropout.rs (milestone 1)]
//! Dropout in training and evaluation.
use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{Dropout, Mode};

fn print_rows(title: &str, t: &Tensor) {
    println!("{title}");
    for row in t.to_vec().chunks(t.shape()[1]) {
        let cells: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        println!("  {}", cells.join(" "));
    }
}

fn main() -> Result<(), NnError> {
    let mode = Mode::new();
    let dropout = Dropout::new(0.5, &mode, 3)?;
    let ones = Var::constant(Tensor::ones(&[4, 6])?);
    let trained = mode.training(|| dropout.forward(&ones))?;
    print_rows(
        "training, rate 0.5 (survivors scaled by 2):",
        &trained.value(),
    );
    print_rows("evaluation:", &dropout.forward(&ones)?.value());

    Ok(())
}
```

:::

### Milestone 1: a mask you can count {#l4-milestone}

```bash
cargo run --quiet --example train_dropout
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example train_dropout]
training, rate 0.5 (survivors scaled by 2):
  2 0 0 2 2 0
  2 0 2 0 0 0
  2 2 0 0 2 2
  2 0 0 0 0 2
evaluation:
  1 1 1 1 1 1
  1 1 1 1 1 1
  1 1 1 1 1 1
  1 1 1 1 1 1
```

:::

Count the survivors: 11 of the 24 elements are 2. The expected count is 12, and 11 is an ordinary outcome of 24 draws with probability ½. The mean of this output is $22/24 \approx 0.92$, not 1. "Expected value preserved" is a statement about the average over many masks, which a test in Step 5 checks.

## Step 4 — src/fit.rs {#l4-fit}

Part IV's `fit` cannot switch a mode, because it knows nothing about one. `fit_with_mode` runs Part IV's `train_epoch` inside `mode.training` and `evaluate` inside `mode.evaluating`, once per epoch.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `mode.training(\|\| train_epoch(...))?` | The `?` sits outside the closure, so the phase is restored before the error leaves. | [Rust: a drop guard](/course/part-12/theory/04-dropout-and-training-modes#t4-rust) |
| `deriva_nn::EpochRecord` | The same record Part IV's `fit` returns, so earlier code that reads records works. | [Training Loop](/course/part-4/implementation/06-training-loop) |
| `Vec::new()`, not `Vec::with_capacity(epochs)` | Reserving room for `usize::MAX` records would panic with "capacity overflow" before the first epoch. A test passes `usize::MAX`. | — |

There is no early stopping. Restoring the best epoch would need the batch-normalization statistics of lesson 5 as well as the parameters, and `Sequential` hides the layers that own them. `fit_with_mode` also returns an error at the first loss that is not finite, and the earlier records are lost. Lesson 6's experiments need to know where a run failed, so they write their own loops.

::: code-group

```rust [crates/deriva-train/src/fit.rs]
//! A training run that switches its network between training and evaluation.

use deriva_nn::{Dataset, EpochRecord, Layer, NnError, Optimizer, Random, evaluate, train_epoch};

use crate::mode::Mode;

/// How long to train.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSettings {
    /// Passes over the training set.
    pub epochs: usize,
    /// Examples per update.
    pub batch_size: usize,
}

/// Trains for a fixed number of epochs. Each epoch runs Part IV's
/// [`train_epoch`] in training mode, then [`evaluate`] on the validation set
/// in evaluation mode. The mode is back in its previous phase afterwards,
/// also after an error. There is no early stopping.
///
/// # Errors
///
/// As [`train_epoch`] and [`evaluate`]; the records of earlier epochs are
/// then lost, so a run that must report where it failed writes its own loop.
pub fn fit_with_mode(
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    mode: &Mode,
    train: &Dataset,
    validation: &Dataset,
    settings: RunSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    let mut records = Vec::new(); // not with_capacity: epochs may be huge
    for epoch in 1..=settings.epochs {
        let train_loss =
            mode.training(|| train_epoch(model, optimizer, train, settings.batch_size, random))?;
        let validation = mode.evaluating(|| evaluate(model, validation))?;
        records.push(EpochRecord {
            epoch,
            train_loss,
            validation,
        });
    }
    Ok(records)
}
```

:::

## Step 5 — Tests {#l4-tests}

`tests/dropout.rs` checks the mode and the layer. Two of its tests:

- **Restoring the phase after a panic.** It uses `std::panic::catch_unwind` around a closure that panics inside `mode.training`, then asserts the phase is back to `Eval`.
- **Preserving the mean.** It drops from 20,000 ones with $p = 0.3$ and checks the mean is within 0.02 of 1. That is more than four standard errors, about $0.0046$, so with a fixed seed the test is deterministic and not fragile.

::: code-group

```rust [crates/deriva-train/tests/dropout.rs]
//! Modes and inverted dropout.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};
use deriva_train::{Dropout, Mode, Phase};

fn ones(rows: usize, columns: usize) -> Var {
    Var::new(Tensor::ones(&[rows, columns]).unwrap())
}

#[test]
fn a_new_mode_evaluates_and_scopes_restore_the_previous_phase() {
    let mode = Mode::new();
    assert_eq!(mode.phase(), Phase::Eval);
    let seen = mode.training(|| mode.phase());
    assert_eq!((seen, mode.phase()), (Phase::Train, Phase::Eval));
    mode.set(Phase::Train);
    let inner = mode.evaluating(|| mode.training(|| mode.phase()));
    assert_eq!((inner, mode.phase()), (Phase::Train, Phase::Train));
}

#[test]
fn the_phase_is_restored_after_an_error_and_after_a_panic() {
    let mode = Mode::new();
    let result: Result<(), &str> = mode.training(|| Err("stopped early"));
    assert!(result.is_err());
    assert_eq!(mode.phase(), Phase::Eval);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        mode.training(|| panic!("inside training"))
    }));
    assert!(panicked.is_err());
    assert_eq!(mode.phase(), Phase::Eval);
}

#[test]
fn clones_share_one_phase() {
    let mode = Mode::new();
    let layer_copy = mode.clone();
    mode.set(Phase::Train);
    assert_eq!(layer_copy.phase(), Phase::Train);
}

#[test]
fn evaluation_and_rate_zero_return_the_input_node_itself() {
    let mode = Mode::new();
    let x = ones(2, 3);
    let dropout = Dropout::new(0.5, &mode, 1).unwrap();
    let y = dropout.forward(&x).unwrap();
    assert!(y.is_leaf() && y.value() == x.value());
    let none = Dropout::new(0.0, &mode, 1).unwrap();
    mode.set(Phase::Train);
    assert_eq!(none.forward(&x).unwrap().value(), x.value());
}

#[test]
fn training_keeps_scaled_survivors_and_zeros_and_the_gradient_follows_the_mask() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.5, &mode, 3).unwrap();
    let x = ones(4, 6);
    let y = dropout.forward(&x).unwrap();
    let values = y.value().to_vec();
    assert!(values.iter().all(|&v| v == 0.0 || v == 2.0));
    assert!(values.contains(&0.0) && values.contains(&2.0));
    y.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), values, "d(x * mask)/dx = mask");
}

#[test]
fn the_mean_is_preserved_on_average() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.3, &mode, 7).unwrap();
    let y = dropout.forward(&ones(200, 100)).unwrap();
    let mean = y.value().mean().unwrap();
    // 20,000 elements of variance 0.3 / 0.7: standard error about 0.0046.
    assert!((mean - 1.0).abs() < 0.02, "mean {mean}");
}

#[test]
fn the_same_seed_gives_the_same_masks_and_calls_give_new_ones() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let (a, b) = (
        Dropout::new(0.5, &mode, 9).unwrap(),
        Dropout::new(0.5, &mode, 9).unwrap(),
    );
    let x = ones(3, 5);
    let first = a.forward(&x).unwrap().value();
    assert_eq!(first, b.forward(&x).unwrap().value());
    assert_ne!(first, a.forward(&x).unwrap().value());
}

#[test]
fn nan_stays_visible_whether_kept_or_dropped() {
    let mode = Mode::new();
    mode.set(Phase::Train);
    let dropout = Dropout::new(0.5, &mode, 3).unwrap();
    let x = Var::new(Tensor::full(&[4, 6], f64::NAN).unwrap());
    assert!(dropout.forward(&x).unwrap().value().iter().all(f64::is_nan));
}

#[test]
fn invalid_rates_are_rejected_and_dropout_has_no_parameters() {
    let mode = Mode::new();
    for rate in [1.0, -0.1, f64::NAN] {
        assert!(matches!(
            Dropout::new(rate, &mode, 1),
            Err(NnError::InvalidSetting { .. })
        ));
    }
    let dropout = Dropout::new(0.25, &mode, 1).unwrap();
    assert!(dropout.parameters().is_empty());
    assert_eq!(dropout.describe(), "Dropout 0.25");
}
```

:::

`tests/fit.rs` turns the warning about Part IV's `fit` into evidence, in both directions:

- **With the handle in its default `Eval`,** `fit` trains a network with `Dropout(0.5)` and returns records *identical* to those of the same network without dropout. The dropout layer never dropped anything, and nothing said so.
- **With the handle set to `Train`,** two evaluations after training give different results, because each draws new masks.

Then `fit_with_mode` gets both right: its last record equals a fresh evaluation, so the record was measured in evaluation mode. It leaves the phase as it found it, even after an error, and it does not reserve memory for an enormous epoch count.

::: code-group

```rust [crates/deriva-train/tests/fit.rs]
//! Why a training loop must switch the mode, and `fit_with_mode`.

use deriva_nn::{
    Activation, Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Linear, Random, Sequential,
    fit,
};
use deriva_train::{Dropout, Mode, Phase, RunSettings, fit_with_mode};

fn data() -> Dataset {
    deriva_nn::synthetic::spirals(20, 3, 0.1, &mut Random::new(1)).unwrap()
}

/// A small MLP, optionally with dropout after its hidden layer.
fn model(mode: &Mode, rate: Option<f64>) -> Sequential {
    let mut random = Random::new(5);
    let mut layers: Vec<Box<dyn Layer>> = vec![
        Box::new(Linear::new(2, 16, Init::He, &mut random).unwrap()),
        Box::new(Activation::Relu),
    ];
    if let Some(rate) = rate {
        layers.push(Box::new(Dropout::new(rate, mode, 11).unwrap()));
    }
    layers.push(Box::new(Linear::new(16, 3, Init::He, &mut random).unwrap()));
    Sequential::new(layers)
}

fn adam(model: &Sequential) -> Adam {
    Adam::new(model.parameters(), AdamSettings::default()).unwrap()
}

const SETTINGS: FitSettings = FitSettings {
    epochs: 3,
    batch_size: 10,
    patience: None,
};

#[test]
fn part_iv_fit_with_the_default_mode_silently_trains_without_dropout() {
    let data = data();
    let mode = Mode::new();
    let (with, without) = (model(&mode, Some(0.5)), model(&mode, None));
    let a = fit(
        &with,
        &mut adam(&with),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    let b = fit(
        &without,
        &mut adam(&without),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    // The dropout layer never dropped anything: identical runs, no error.
    assert_eq!(a, b);
}

#[test]
fn part_iv_fit_with_the_mode_set_to_train_also_evaluates_with_dropout() {
    let data = data();
    let mode = Mode::new();
    mode.set(Phase::Train);
    let net = model(&mode, Some(0.5));
    fit(
        &net,
        &mut adam(&net),
        &data,
        &data,
        SETTINGS,
        &mut Random::new(2),
    )
    .unwrap();
    let first = deriva_nn::evaluate(&net, &data).unwrap();
    let second = deriva_nn::evaluate(&net, &data).unwrap();
    assert_ne!(first, second, "every evaluation draws new masks");
}

#[test]
fn fit_with_mode_trains_with_dropout_and_evaluates_without() {
    let data = data();
    let mode = Mode::new();
    let (with, without) = (model(&mode, Some(0.5)), model(&mode, None));
    let settings = RunSettings {
        epochs: 3,
        batch_size: 10,
    };
    let a = fit_with_mode(
        &with,
        &mut adam(&with),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    )
    .unwrap();
    let b = fit_with_mode(
        &without,
        &mut adam(&without),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    )
    .unwrap();
    assert_eq!(a.len(), 3);
    assert_ne!(
        a[0].train_loss, b[0].train_loss,
        "dropout acted in training"
    );
    assert_eq!(mode.phase(), Phase::Eval);
    // Evaluation after training is deterministic, and it is what the last
    // record reports: the record was measured in evaluation mode too.
    let once = deriva_nn::evaluate(&with, &data).unwrap();
    assert_eq!(once, deriva_nn::evaluate(&with, &data).unwrap());
    assert_eq!(a[2].validation, once);
}

#[test]
fn an_enormous_epoch_count_is_not_allocated_up_front() {
    let data = data();
    let mode = Mode::new();
    let net = model(&mode, None);
    // Batch size 0 stops the first epoch; usize::MAX epochs must not panic
    // by reserving room for that many records first.
    let settings = RunSettings {
        epochs: usize::MAX,
        batch_size: 0,
    };
    let result = fit_with_mode(
        &net,
        &mut adam(&net),
        &mode,
        &data,
        &data,
        settings,
        &mut Random::new(2),
    );
    assert!(matches!(result, Err(deriva_nn::NnError::Zero { .. })));
}

#[test]
fn fit_with_mode_restores_the_phase_after_an_error() {
    let data = data();
    let mode = Mode::new();
    let net = model(&mode, Some(0.5));
    let settings = RunSettings {
        epochs: 1,
        batch_size: 0,
    };
    assert!(
        fit_with_mode(
            &net,
            &mut adam(&net),
            &mode,
            &data,
            &data,
            settings,
            &mut Random::new(2)
        )
        .is_err()
    );
    assert_eq!(mode.phase(), Phase::Eval);
}
```

:::

## Step 6 — src/lib.rs {#l4-lib}

::: code-group

```rust [crates/deriva-train/src/lib.rs]
//! Training techniques for Deriva networks: a gather-based cross-entropy,
//! learning-rate schedules, gradient clipping, training and evaluation
//! modes, dropout and batch normalization.

pub mod clip;
pub mod dropout;
pub mod fit;
pub mod loss;
pub mod mode;
pub mod schedule;
pub mod scheduled;

pub use clip::{clip_gradient_norm, gradient_norm};
pub use dropout::Dropout;
pub use fit::{RunSettings, fit_with_mode};
pub use loss::cross_entropy;
pub use mode::{Mode, Phase};
pub use schedule::{LrSchedule, Schedule};
pub use scheduled::{RescalableRate, Scheduled};
```

:::

```bash
cargo test -p deriva-train --test dropout --test fit
```

The two files report 9 and 5 passing tests.

## Step 7 — The complete example {#l4-example}

The mask again, then a 2-32-3 MLP trained for 200 epochs on 90 spiral points, without and with `Dropout(0.5)` after its hidden layer.

::: code-group

```rust [crates/deriva-train/examples/train_dropout.rs]
//! Dropout in training and evaluation, then a short training run with and
//! without it.
use deriva_nn::{Activation, Adam, AdamSettings, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_train::{Dropout, Mode, RunSettings, fit_with_mode};

fn print_rows(title: &str, t: &Tensor) {
    println!("{title}");
    for row in t.to_vec().chunks(t.shape()[1]) {
        let cells: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        println!("  {}", cells.join(" "));
    }
}

/// A 2-32-3 MLP with dropout after the hidden layer when `rate` is above 0.
fn mlp(mode: &Mode, rate: f64) -> Result<Sequential, NnError> {
    let mut random = Random::new(7);
    Ok(Sequential::new(vec![
        Box::new(Linear::new(2, 32, Init::He, &mut random)?),
        Box::new(Activation::Relu),
        Box::new(Dropout::new(rate, mode, 11)?),
        Box::new(Linear::new(32, 3, Init::He, &mut random)?),
    ]))
}

fn main() -> Result<(), NnError> {
    let mode = Mode::new();
    let dropout = Dropout::new(0.5, &mode, 3)?;
    let ones = Var::constant(Tensor::ones(&[4, 6])?);
    let trained = mode.training(|| dropout.forward(&ones))?;
    print_rows(
        "training, rate 0.5 (survivors scaled by 2):",
        &trained.value(),
    );
    print_rows("evaluation:", &dropout.forward(&ones)?.value());

    let train = deriva_nn::synthetic::spirals(30, 3, 0.2, &mut Random::new(1))?;
    let validation = deriva_nn::synthetic::spirals(100, 3, 0.2, &mut Random::new(2))?;
    let settings = RunSettings {
        epochs: 200,
        batch_size: 30,
    };
    println!(
        "spirals: train {}, validation {}",
        train.examples(),
        validation.examples()
    );
    for rate in [0.0, 0.5] {
        let model = mlp(&mode, rate)?;
        let adam_settings = AdamSettings {
            learning_rate: 0.01,
            ..AdamSettings::default()
        };
        let mut adam = Adam::new(model.parameters(), adam_settings)?;
        let records = fit_with_mode(
            &model,
            &mut adam,
            &mode,
            &train,
            &validation,
            settings,
            &mut Random::new(3),
        )?;
        let last = records.last().unwrap();
        println!(
            "rate {rate}: epoch {}, train loss {:.4}, validation loss {:.4}, accuracy {:.3}",
            last.epoch, last.train_loss, last.validation.loss, last.validation.accuracy
        );
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet --example train_dropout
```

::: code-group

```text [Output of (macOS): cargo run --quiet --example train_dropout]
training, rate 0.5 (survivors scaled by 2):
  2 0 0 2 2 0
  2 0 2 0 0 0
  2 2 0 0 2 2
  2 0 0 0 0 2
evaluation:
  1 1 1 1 1 1
  1 1 1 1 1 1
  1 1 1 1 1 1
  1 1 1 1 1 1
spirals: train 90, validation 300
rate 0: epoch 200, train loss 0.4146, validation loss 0.6892, accuracy 0.760
rate 0.5: epoch 200, train loss 0.5978, validation loss 0.7825, accuracy 0.697
```

:::

The training digits depend on the platform's `exp` and `ln`, so this output is compared on macOS only. On this small run, dropout **raised** the validation loss and lowered the accuracy. That is a single run with one setting, not a verdict on dropout. [Measuring the Techniques](/course/part-12/implementation/06-measuring-the-techniques) asks the question properly, on a network that overfits.

## Experiments {#l4-experiments}

- **Forget the switch.** Replace `fit_with_mode` with Part IV's `fit` in the example. It takes no mode and its settings are `FitSettings { epochs: 200, batch_size: 30, patience: None }`. Leave the `Mode` in its default phase. Predict both lines before you run it.
- **A rate close to 1.** Try `Dropout::new(0.95, …)`. What happens to the training loss, and why does the scale $1/(1-p) = 20$ matter?
- **Two models, one mode.** Build two networks with the same `Mode`. Switch it inside one training loop and watch the other.

## Common mistakes and debugging {#l4-mistakes}

**Forgetting the scale.** If the mask uses `1.0` instead of `scale` for survivors, training outputs are smaller on average than evaluation outputs. `training_keeps_scaled_survivors_and_zeros_and_the_gradient_follows_the_mask` fails, because survivors are 1, not 2. `the_mean_is_preserved_on_average` also fails, with a mean near 0.7.

**Restoring the phase after `run()` instead of in `Drop`.** `let out = run(); self.phase.set(previous); out` works until the closure panics. Then `the_phase_is_restored_after_an_error_and_after_a_panic` finds the mode stuck in `Train`.

## Completion criteria {#l4-completion}

- [ ] `cargo test -p deriva-train` passes, including 9 dropout and 5 fit tests.
- [ ] My milestone output matches the one above.
- [ ] I can explain the two ways Part IV's `fit` gets dropout wrong.
- [ ] I can explain why evaluation is the default phase.

## Next {#l4-next}

[Batch Normalization in Code](/course/part-12/implementation/05-batch-normalization) adds a layer whose training mode also *changes state*.
