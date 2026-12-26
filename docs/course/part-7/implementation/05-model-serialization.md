---
track: implementation
lesson: Part VII · Implementation lesson 5
status: available
prerequisites:
  - text: Serialization
    link: /course/part-7/theory/08-serialization
  - text: Multilayer Perceptron
    link: /course/part-4/implementation/03-multilayer-perceptron
companions:
  - text: Memory Optimization
    link: /course/part-7/implementation/04-memory-optimization
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
---

# Model Serialization

<LessonMeta />

A saved model needs enough information to rebuild its computation and recover its trained numbers. This lesson saves a bounded sequence of dense layers with the same activation between every pair of layers. It reuses the Part IV `Sequential` model for evaluation and training.

Start a savable network with `Model::new`, which keeps the layer widths and activation alongside the parameters. `Model::to_bytes` is available on these models and on models reconstructed by `Model::from_bytes`. An arbitrary Part IV `Sequential` has no archive method or conversion to this format.

## Learning objective {#learning-objective}

Predict a model's storage layout from its widths, then load it and show that it evaluates the same input to the same logits. Reject a malformed file before exposing any reconstructed model.

## Before you start {#before-you-start}

| Prerequisite | What you use |
| --- | --- |
| [Model-only archives](/course/part-7/theory/08-serialization#model-only) | Which values suffice for inference and what a fresh optimizer starts with. |
| [Format validation](/course/part-7/theory/08-serialization#format-validation) | Check the version, dimensions and payload size before building layers. |
| [Rust byte encoding](/course/part-7/theory/08-serialization#rust-encoding) | Fixed-width integer and floating-point words in little-endian order. |
| [Multilayer Perceptron](/course/part-4/implementation/03-multilayer-perceptron) | Ordered layers, `Linear::from_tensors` and shared parameter handles. |

Start with the learner workspace from [Memory Optimization](/course/part-7/implementation/04-memory-optimization).

## Version 1 layout {#model-layout}

A **magic value** is a byte pattern that identifies the file family. A **version** selects its interpretation. Here the format covers dense layers with positive widths and one hidden activation choice. The last layer emits raw logits.

| Contents | Encoding and position |
| --- | --- |
| Magic | Eight bytes at offsets 0–7, `b"DRVAMDL\0"`. |
| Version | Byte 8 equals 1. |
| Hidden activation | Byte 9, with 0 = Identity, 1 = ReLU, 2 = tanh and 3 = sigmoid. |
| Width count | Byte 10 holds the number of widths, including the input and output widths. |
| Widths | Starting at offset 11, four bytes per width as little-endian `u32`. |
| Parameters | For each adjacent pair of widths, the weight matrix in logical row-major order followed by the bias vector. Each scalar occupies eight little-endian bytes. |

For widths $a,b,c$, the first layer uses $ab$ weights and $b$ biases. The second uses $bc$ weights and $c$ biases. Therefore the payload has $ab+b+bc+c$ numbers. The parser accepts 2–17 widths and at most $2^{20}$ parameter scalars. It rejects trailing bytes, truncation, unsupported tags and non-finite parameters. A finite `f64` round-trips bit for bit, including negative zero. In-memory arithmetic retains its earlier behavior. Archive validation rejects a model whose weights have become non-finite rather than silently saving a different value.

## Step 1 — Wire the existing neural network crate {#cargo-model}

The engine already has tensor and forward backends. This complete package manifest adds the learner's Part IV neural network package for model construction.

| Primitive or library | Why here |
| --- | --- |
| Path dependency `deriva-nn` | Reuse the exact learner-built `Sequential` and `Linear` types. The loader and optimizer share the Part IV parameter interface. |
| Path dependencies `deriva-tensor`, `deriva-cpu` and `deriva-gpu` | Keep shape-checked tensors and the current forward backends available to the engine. The model file uses the tensor and neural network APIs. |
| Workspace version, edition, licence and lints | Keep package metadata and checking rules aligned across the learner workspace. |
| Explicit Rust 1.87 floor | Keep the compiler requirement of the GPU dependency at the engine boundary. |

A separate serialization crate would keep the format independent, but would add a workspace package and split an example that uses the loader and trainer together. A new registry library for layers would duplicate the model's parameter and forward contract. The path dependency lets ordinary Part IV code evaluate the restored model. [Cargo organization](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code)

::: code-group

```toml [crates/deriva-engine/Cargo.toml]
[package]
name = "deriva-engine"
description = "Explicit forward graph execution and training integration for the Deriva course."
version.workspace = true
edition.workspace = true
rust-version = "1.87"
license.workspace = true

[dependencies]
deriva-nn = { path = "../deriva-nn" }
deriva-tensor = { path = "../deriva-tensor" }
deriva-cpu = { path = "../deriva-cpu" }
deriva-gpu = { path = "../deriva-gpu" }

[lints]
workspace = true
```

:::

## Step 2 — Expose the model module {#model-module}

| Primitive or library | Why here |
| --- | --- |
| `pub mod model` | Let examples and integration tests name the distinct archive API without mixing its errors with GPU initialization errors. |
| Existing module declarations and `pub use backend::CpuBackend` | Preserve the paths from the preceding lessons as the learner replaces this crate root. |

Inlining the implementation in `lib.rs` would put the byte parser alongside crate module declarations and make the parser harder to find. Re-exporting each model type on the root would shorten import paths at the cost of obscuring which types belong to the archive boundary. [Modules and visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;
pub mod fusion;
pub mod graph;
pub mod memory;
pub mod model;

pub use backend::CpuBackend;
```

:::

## Step 3 — Validate and rebuild the model {#model-parser}

| Primitive or library | Why here |
| --- | --- |
| Private widths, hidden activation enum and `Sequential` | Keep the description and actual network paired from construction. Numeric enum codes give this version four explicit on-disk choices. |
| `split_at_checked`, `chunks_exact`, array conversion and endian helpers | Verify section boundaries before reading bytes. Read widths and parameters portably, and use `expect` for array lengths proved by each chunk size. |
| `usize::try_from`, `checked_mul`, `checked_add` and `try_fold` | Convert widths without truncation and reject shape or total-count overflow. Check exact payload size before allocating parameter tensors. · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `Vec::with_capacity`, `extend_from_slice`, `take` and `collect` | Reserve space for the calculated archive size once. Consume precisely the next matrix or vector from the same borrowed word stream and give `Tensor::from_vec` an owned buffer. · [Collections and options](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `is_finite` and `Result` | Reject NaN and infinities on both archive boundaries. Preserve an explicit failure for the caller. |
| `Linear::from_tensors`, `Vec<Box<dyn Layer>>` and `Sequential::new` | Rebuild alternating affine layers and activations. This reuses checked shapes and keeps the final layer affine. |
| `impl Layer`, `fmt::Display`, `Error::source` and `From` | Expose forward and the original parameter handles. Make both archive and constructor errors usable in callers that propagate errors with `?`. · [Formatting and errors](/course/theory/08-rust-building-blocks#rust-error-formatting) |

A native-memory dump would depend on layout, representation and platform byte order. It could also encode addresses and per-process state that a loader cannot reconstruct. A text format would be easier to inspect by hand, but would need a numeric grammar, rounding rules and bounded parsing. The binary layout uses standard byte conversions and lets the learner predict exact offsets. [Format validation](/course/part-7/theory/08-serialization#format-validation)

A redundant shape tag or length on every weight would let a reader skip ahead, but every such tag would need to agree with the declared layer sizes. The width list gives each matrix and bias a unique expected shape here. There is no checksum. A changed byte that still encodes a finite parameter can change predictions while passing validation. Use these bytes only with the model description and trust assumptions you intend. [Rust byte encoding](/course/part-7/theory/08-serialization#rust-encoding)

::: code-group

```rust [crates/deriva-engine/src/model.rs]
//! Portable, model-only MLP snapshots.

use std::error::Error;
use std::fmt;

use deriva_nn::{Activation, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, TensorError, Var};

const MAGIC: &[u8; 8] = b"DRVAMDL\0";
const VERSION: u8 = 1;
const HEADER: usize = 11;
const MAX_WIDTHS: usize = 17;
const MAX_PARAMETERS: usize = 1 << 20;

/// Hidden-layer activation for the supported sequence of dense layers.
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub enum HiddenActivation {
    /// Keep each hidden output unchanged.
    Identity = 0,
    /// Apply the existing ReLU rule.
    Relu = 1,
    /// Apply the existing hyperbolic tangent.
    Tanh = 2,
    /// Apply the existing sigmoid.
    Sigmoid = 3,
}

impl HiddenActivation {
    fn decode(value: u8) -> Result<Self, ModelError> {
        match value {
            0 => Ok(Self::Identity),
            1 => Ok(Self::Relu),
            2 => Ok(Self::Tanh),
            3 => Ok(Self::Sigmoid),
            _ => Err(ModelError::InvalidArchitecture),
        }
    }

    fn layer(self) -> Activation {
        match self {
            Self::Identity => Activation::Identity,
            Self::Relu => Activation::Relu,
            Self::Tanh => Activation::Tanh,
            Self::Sigmoid => Activation::Sigmoid,
        }
    }
}

/// An unsupported model, malformed payload or underlying model error.
#[derive(Debug)]
pub enum ModelError {
    /// The fixed header is absent or its magic does not match.
    BadHeader,
    /// A reader must support the recorded version explicitly.
    UnsupportedVersion(u8),
    /// A width, parameter count or activation lies outside the format.
    InvalidArchitecture,
    /// The archive contains missing or unexpected bytes.
    Length,
    /// A stored parameter contains an infinity or NaN.
    NonFinite,
    /// A checked tensor or layer constructor failed.
    Network(NnError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadHeader => f.write_str("invalid model header"),
            Self::UnsupportedVersion(version) => write!(f, "unsupported model version {version}"),
            Self::InvalidArchitecture => f.write_str("unsupported model architecture"),
            Self::Length => f.write_str("invalid model length"),
            Self::NonFinite => f.write_str("non-finite model parameter"),
            Self::Network(error) => write!(f, "{error}"),
        }
    }
}

impl Error for ModelError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Network(error) => Some(error),
            _ => None,
        }
    }
}

impl From<NnError> for ModelError {
    fn from(error: NnError) -> Self {
        Self::Network(error)
    }
}

impl From<TensorError> for ModelError {
    fn from(error: TensorError) -> Self {
        Self::Network(error.into())
    }
}

/// A supported MLP and its version-1 architecture description.
pub struct Model {
    widths: Vec<usize>,
    activation: HiddenActivation,
    network: Sequential,
}

impl Model {
    /// Initializes dense layers of the requested widths.
    ///
    /// # Errors
    ///
    /// On unsupported sizes or an initialization error.
    pub fn new(
        widths: &[usize],
        activation: HiddenActivation,
        init: Init,
        rng: &mut Random,
    ) -> Result<Self, ModelError> {
        parameter_count(widths)?;
        Ok(Self {
            widths: widths.to_vec(),
            activation,
            network: Sequential::mlp(widths, activation.layer(), init, rng)?,
        })
    }

    /// Encodes a model in fixed little-endian order without optimizer state.
    ///
    /// # Errors
    ///
    /// If a current parameter contains a non-finite value.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ModelError> {
        let scalars = parameter_count(&self.widths)?;
        let mut bytes = Vec::with_capacity(HEADER + 4 * self.widths.len() + 8 * scalars);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&[
            VERSION,
            self.activation as u8,
            u8::try_from(self.widths.len()).expect("validated width count"),
        ]);
        for &width in &self.widths {
            let width = u32::try_from(width).expect("validated parameter cap bounds every width");
            bytes.extend_from_slice(&width.to_le_bytes());
        }
        for parameter in self.network.parameters() {
            for value in parameter.value().iter() {
                if !value.is_finite() {
                    return Err(ModelError::NonFinite);
                }
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    /// Validates and reconstructs a model from one complete version-1 payload.
    ///
    /// # Errors
    ///
    /// On malformed bytes, unsupported architecture or non-finite parameters.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let (header, body) = bytes
            .split_at_checked(HEADER)
            .ok_or(ModelError::BadHeader)?;
        if !header.starts_with(MAGIC) {
            return Err(ModelError::BadHeader);
        }
        if header[8] != VERSION {
            return Err(ModelError::UnsupportedVersion(header[8]));
        }
        let activation = HiddenActivation::decode(header[9])?;
        let count = usize::from(header[10]);
        if !(2..=MAX_WIDTHS).contains(&count) {
            return Err(ModelError::InvalidArchitecture);
        }
        let (width_data, values) = body.split_at_checked(4 * count).ok_or(ModelError::Length)?;
        let widths = width_data
            .chunks_exact(4)
            .map(|word| {
                let width = u32::from_le_bytes(word.try_into().expect("four-byte width"));
                usize::try_from(width).map_err(|_| ModelError::InvalidArchitecture)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if values.len() != 8 * parameter_count(&widths)? {
            return Err(ModelError::Length);
        }

        let mut words = values.chunks_exact(8);
        let mut layers: Vec<Box<dyn Layer>> = Vec::new();
        for pair in widths.windows(2) {
            let (inputs, outputs) = (pair[0], pair[1]);
            let weight = read_tensor(&mut words, inputs * outputs, pair)?;
            let bias = read_tensor(&mut words, outputs, &[outputs])?;
            if !layers.is_empty() {
                layers.push(Box::new(activation.layer()));
            }
            layers.push(Box::new(Linear::from_tensors(weight, bias)?));
        }
        Ok(Self {
            widths,
            activation,
            network: Sequential::new(layers),
        })
    }
}

impl Layer for Model {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        self.network.forward(input)
    }

    fn parameters(&self) -> Vec<Var> {
        self.network.parameters()
    }

    fn describe(&self) -> String {
        self.network.describe()
    }
}

fn parameter_count(widths: &[usize]) -> Result<usize, ModelError> {
    if !(2..=MAX_WIDTHS).contains(&widths.len()) || widths.contains(&0) {
        return Err(ModelError::InvalidArchitecture);
    }
    let count = widths.windows(2).try_fold(0_usize, |total, widths| {
        let weights = widths[0].checked_mul(widths[1])?;
        total.checked_add(weights)?.checked_add(widths[1])
    });
    count
        .filter(|&n| n <= MAX_PARAMETERS)
        .ok_or(ModelError::InvalidArchitecture)
}

fn read_tensor<'a>(
    words: &mut impl Iterator<Item = &'a [u8]>,
    count: usize,
    shape: &[usize],
) -> Result<Tensor, ModelError> {
    let values = words
        .take(count)
        .map(|word| {
            let value = f64::from_le_bytes(word.try_into().expect("eight-byte number"));
            if value.is_finite() {
                Ok(value)
            } else {
                Err(ModelError::NonFinite)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Tensor::from_vec(values, shape)?)
}
```

:::

## Step 4 — Check the actual bytes and model {#model-tests}

| Primitive or library | Why here |
| --- | --- |
| Fixed seed, nonzero fixture and `Layer::parameters` | Rebuild repeatable fixtures and inspect the same weight leaves the loader restores. |
| `f64::to_bits` and a deliberate negative zero | Detect a changed sign bit even though ordinary float equality treats both zeros alike. |
| Literal header and weight bytes | Check the writer against the format specification independently of the reader. |
| Truncation loop, single-byte corruptions and `matches!` | Exercise rejection at every short prefix and identify the expected error for distinct format violations. |
| `Tensor::full` and substitutions in the payload | Check both the writer and reader for NaN and both infinities. |

An encode–decode round-trip can pass when both sides share the same byte-order bug. The literal fixture catches that mistake. Using a single invalid archive would miss a parser that rejects the wrong reason or accepts a different malformed prefix. [Format validation](/course/part-7/theory/08-serialization#format-validation)

::: code-group

```rust [crates/deriva-engine/tests/model.rs]
//! Public model format and inference tests.

use deriva_engine::model::{HiddenActivation, Model, ModelError};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};

fn fixture() -> Model {
    Model::new(
        &[2, 3, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(7),
    )
    .unwrap()
}

fn bits(model: &Model) -> Vec<Vec<u64>> {
    model
        .parameters()
        .iter()
        .map(|p| p.value().iter().map(f64::to_bits).collect())
        .collect()
}

#[test]
fn round_trip_keeps_bits_and_outputs() {
    let model = fixture();
    let weight = &model.parameters()[0];
    let mut data = weight.value().to_vec();
    data[0] = -0.0;
    weight
        .set_value(Tensor::from_vec(data, &[2, 3]).unwrap())
        .unwrap();
    let encoded = model.to_bytes().unwrap();
    let decoded = Model::from_bytes(&encoded).unwrap();
    assert_eq!(bits(&model), bits(&decoded));
    assert_eq!(decoded.to_bytes().unwrap(), encoded);
    let input = Var::constant(Tensor::from_vec(vec![0.1, 0.2, 0.3, -0.4], &[2, 2]).unwrap());
    let expected = model.forward(&input).unwrap().value();
    let actual = decoded.forward(&input).unwrap().value();
    assert_eq!(actual.shape(), &[2, 2]);
    assert_eq!(actual.to_vec(), expected.to_vec());
}

#[test]
fn v1_header_and_first_weight_have_defined_offsets() {
    let model = fixture();
    let weight = &model.parameters()[0];
    let mut values = weight.value().to_vec();
    values[0] = 1.5;
    weight
        .set_value(Tensor::from_vec(values, &[2, 3]).unwrap())
        .unwrap();
    let bytes = model.to_bytes().unwrap();
    assert_eq!(&bytes[..11], b"DRVAMDL\0\x01\x02\x03");
    assert_eq!(&bytes[11..23], &[2, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(&bytes[23..31], &[0, 0, 0, 0, 0, 0, 248, 63]);
}

#[test]
fn every_activation_round_trips() {
    for activation in [
        HiddenActivation::Identity,
        HiddenActivation::Relu,
        HiddenActivation::Tanh,
        HiddenActivation::Sigmoid,
    ] {
        let model = Model::new(&[1, 2, 2], activation, Init::Xavier, &mut Random::new(8)).unwrap();
        let input = Var::constant(Tensor::from_vec(vec![0.25], &[1, 1]).unwrap());
        let restored = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
        assert_eq!(
            model.forward(&input).unwrap().value(),
            restored.forward(&input).unwrap().value()
        );
    }
}

#[test]
fn invalid_header_version_and_activation_fail_closed() {
    let bytes = fixture().to_bytes().unwrap();
    let mut corrupt = bytes.clone();
    corrupt[0] = b'X';
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::BadHeader)
    ));
    // The magic's last byte counts too.
    corrupt = bytes.clone();
    corrupt[7] = b'X';
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::BadHeader)
    ));
    corrupt = bytes.clone();
    corrupt[8] = 2;
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::UnsupportedVersion(2))
    ));
    corrupt = bytes;
    corrupt[9] = 255;
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::InvalidArchitecture)
    ));
}

#[test]
fn malformed_lengths_and_widths_are_rejected() {
    let bytes = fixture().to_bytes().unwrap();
    for end in 0..bytes.len() {
        assert!(
            Model::from_bytes(&bytes[..end]).is_err(),
            "accepted truncated input at {end}"
        );
    }
    let mut corrupt = bytes.clone();
    corrupt.push(0);
    assert!(matches!(
        Model::from_bytes(&corrupt),
        Err(ModelError::Length)
    ));
    for width in [0, u32::MAX, 1 << 20] {
        corrupt = bytes.clone();
        corrupt[11..15].copy_from_slice(&width.to_le_bytes());
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    for count in [1, 18, 255] {
        corrupt = bytes.clone();
        corrupt[10] = count;
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    for width in [usize::MAX, 1 << (usize::BITS - 1)] {
        assert!(matches!(
            Model::new(
                &[width, 2],
                HiddenActivation::Identity,
                Init::Zeros,
                &mut Random::new(0)
            ),
            Err(ModelError::InvalidArchitecture)
        ));
    }
    // The limits themselves are allowed: 17 widths, and exactly 2^20
    // parameters (2^19 weights and 2^19 biases); one more output is not.
    let build = |widths: &[usize]| {
        Model::new(
            widths,
            HiddenActivation::Identity,
            Init::Zeros,
            &mut Random::new(0),
        )
    };
    assert!(build(&[1; 17]).is_ok());
    assert!(build(&[1, 1 << 19]).is_ok());
    assert!(matches!(
        build(&[1, (1 << 19) + 1]),
        Err(ModelError::InvalidArchitecture)
    ));
}

#[test]
fn nonfinite_weights_are_rejected_on_both_sides() {
    let model = fixture();
    let clean = model.to_bytes().unwrap();
    let weight = &model.parameters()[0];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut corrupt = clean.clone();
        corrupt[23..31].copy_from_slice(&value.to_le_bytes());
        assert!(matches!(
            Model::from_bytes(&corrupt),
            Err(ModelError::NonFinite)
        ));
        weight
            .set_value(Tensor::full(&[2, 3], value).unwrap())
            .unwrap();
        assert!(matches!(model.to_bytes(), Err(ModelError::NonFinite)));
    }
}
```

:::

Run `cargo test -p deriva-engine --test model`. Expect `test result: ok. 6 passed; 0 failed; 0 ignored` from `tests/model.rs`.

## Step 5 — Run the loaded model {#model-example}

| Primitive or library | Why here |
| --- | --- |
| `Random::new` and `Init::Xavier` | Generate a repeatable nontrivial model whose parameter order matters. |
| `to_bytes` and `from_bytes` | Exercise the full format without depending on a file path or the current directory. |
| `Var::constant` and `Layer::forward` | Treat the example input as data and reuse the deserialized layers. The trainable parameters still permit a temporary graph. The output is read without calling backward. |
| `Result<(), Box<dyn Error>>` and `?` | Show an error rather than printing a successful shape when encoding, loading or prediction has failed. |

Serializing only final logits would preserve this output for this input and could not evaluate another input. Invoking the original model twice would hide whether a load actually reconstructed the hidden layer and its biases. Persist the returned bytes with `std::fs::write` if a file is needed. An application that reads untrusted files should limit how many bytes it reads before handing them to this decoder. [Model-only archives](/course/part-7/theory/08-serialization#model-only)

::: code-group

```rust [crates/deriva-engine/examples/engine_model.rs]
//! Saves and reloads a model, then runs its forward method.

use std::error::Error;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = Random::new(7);
    let model = Model::new(&[2, 3, 2], HiddenActivation::Tanh, Init::Xavier, &mut rng)?;
    let bytes = model.to_bytes()?;
    let restored = Model::from_bytes(&bytes)?;
    let input = Var::constant(Tensor::from_vec(vec![0.25, -0.5], &[1, 2])?);
    let original_logits = model.forward(&input)?.value();
    let restored_logits = restored.forward(&input)?.value();
    println!("archive bytes: {}", bytes.len());
    println!("loaded model: {}", restored.describe());
    println!("logit shape: {:?}", restored_logits.shape());
    println!("same logits: {}", original_logits == restored_logits);
    Ok(())
}
```

:::

Run `cargo run --quiet -p deriva-engine --example engine_model`. The 159 bytes are 11 header bytes, 12 width bytes and 136 parameter bytes.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example engine_model]
archive bytes: 159
loaded model: Linear 2 -> 3, Tanh, Linear 3 -> 2
logit shape: [1, 2]
same logits: true
```

:::

## Investigate {#model-experiment}

Change the version byte to 2 before loading. Predict the first error and name the rule that prevents interpreting a version-2 payload as version 1. Restore it and try truncating one byte from the bias vector.

## Completion criteria {#model-completion}

- [ ] Point to the format bytes that identify the widths and the first weight.
- [ ] Explain why an ordinary equality test would miss one class of float changes.
- [ ] State which details cannot be recovered from a loaded model before starting a fresh optimizer.

## Next {#model-next}

[Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine) compares the existing trainer across CPU kernels and shows exactly where a reload with fresh optimizer state starts to diverge.
