---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: Quantization
    link: /course/part-8/advanced-theory/quantization
  - text: Evaluating on Held-Out Data
    link: /course/part-8/research-foundations/held-out-evaluation
  - text: 'Capstone: Iris Classifier'
    link: /course/part-8/implementation-experiments/iris-capstone
companions:
  - text: Quantization
    link: /course/part-8/advanced-theory/quantization
  - text: 'Capstone: Iris Classifier'
    link: /course/part-8/implementation-experiments/iris-capstone
---

# Int8 Quantization of the Iris Model

<LessonMeta />

[Quantization](/course/part-8/advanced-theory/quantization) explained how a scale maps real values to integer codes, and what rounding, saturation and accumulator width cost. This experiment applies it to the model you trained in the [capstone](/course/part-8/implementation-experiments/iris-capstone): it retrains the same model with the same settings, quantizes its weights to signed 8-bit codes, runs inference in plain Rust, and measures the change in logits, loss and accuracy on the 30 held-out flowers.

The experiment reuses the capstone's parser and split unchanged, by including `examples/support/iris.rs` exactly as the capstone does. It adds no dependency and changes no existing file: one shared module, one example and one integration test in `crates/deriva-engine`.

## Learning objective {#int8-objective}

Quantize a trained model's weights to int8 with one scale per tensor and one per output column, run integer-weight inference with an i32 accumulator, and report what changed on held-out data, separating storage, numerical error and task quality.

## Question and prediction {#int8-question}

**Question.** If the capstone's weights are stored as int8 codes, how much do the validation logits move, and does any held-out prediction change? Does quantizing the activations as well, with integer sums, change the answer?

The four variants compared:

| Variant | Weights | Activations and arithmetic |
| --- | --- | --- |
| f64 | the trained values | f64, through the engine (`Model::forward`) |
| int8 per tensor | one scale per weight matrix | f64: $y_j = b_j + s \sum_i x_i q_{ij}$ |
| int8 per column | one scale per output column | f64 |
| int8 per column + int8 activations | one scale per output column | inputs and hidden values quantized; $\sum_i q_{x,i} q_{ij}$ summed in `i32` |

**Prediction.** Work these out from the theory before you run the example; the recorded run below checks them.

- *Weight error.* The largest weights are about 1 to 3 in size, so per-tensor scales are about $2/127 \approx 0.016$ and every weight moves by at most half of that ([rounding without saturation](/course/part-8/advanced-theory/quantization#quantization-example)). Per-column scales can only be smaller or equal, so the per-column error should be smaller.
- *Logit error.* A logit sums 8 hidden values (each at most 1 in size) times weight errors of at most 0.01, plus the effect of the first layer's errors: a few hundredths. Integer activations add input rounding of up to half an input step, so their error should be the largest.
- *Accuracy.* The f64 model gets 27 of 30. Most validation rows have logit margins much larger than a few hundredths, so no prediction should change; a row close to the boundary could.
- *Accumulator.* Each product of two codes is at most $127^2 = 16{,}129$, and a sum of 8 such products can reach $129{,}032$, more than `i16` holds ($32{,}767$). An `i32` cannot overflow for up to $133{,}144$ inputs ([accumulator width](/course/part-8/advanced-theory/quantization#quantized-arithmetic)).

## Method {#int8-method}

Fixed in the code, and not tuned after looking at the results:

1. Train with the capstone's settings, repeated in the example: split seed 1936 (120 training rows, 30 validation), scaler fitted on the training rows, model seed 7, widths 4, 8, 3 with tanh, Adam 0.01, batches of 16, 60 epochs, Part V packed kernel. The f64 validation loss must be the capstone's 0.1399 and 27 of 30; otherwise the comparison is not about the capstone's model.
2. **Symmetric** int8 weights: zero point 0, scale $s = \max|w| / 127$ per tensor or per output column, codes $q = \operatorname{sat}(\operatorname{round}_{\text{even}}(w/s))$ in $-127..=127$. With this scale no weight saturates. Biases stay `f64`.
3. For the integer variant, the input scale is calibrated on the **120 training rows only** (largest absolute standardized feature divided by 127), and hidden values, which `tanh` keeps within $[-1, 1]$, use the fixed scale $1/127$. Validation rows outside the calibrated range saturate, and the program counts them.
4. Measure on the validation rows: largest absolute logit difference from the f64 model, cross-entropy loss, correct count, and how many predictions agree with the f64 model. Also report training-row accuracy and stored bytes. No setting is chosen after looking at validation results.

The weights depend only on the training rows, and the activation scales depend on the training rows and on the fixed range of `tanh`, so the 30 validation rows remain held out. [What a held-out score estimates](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate)

## What you will build {#int8-build}

```text
crates/deriva-engine/
  examples/support/quantize.rs   scales, codes, quantized layers and inference (shared)
  examples/iris_int8.rs          train, quantize, compare
  tests/quantize.rs              encoding rules, layout checks, inference
```

**Overview only:**

```rust
pub fn symmetric_scale(values: &[f64]) -> Result<f64, QuantError>;
pub fn quantize(value: f64, scale: f64) -> Result<(i8, bool), QuantError>;
pub enum Granularity { PerTensor, PerColumn }
pub enum Activations { F64, Int8 { input_scale: f64 } }
impl QuantMlp {
    pub fn new(parameters: &[Tensor], granularity: Granularity) -> Result<QuantMlp, QuantError>;
    pub fn logits(&self, features: &Tensor, activations: Activations) -> Result<Output, QuantError>;
    pub fn bytes(&self) -> usize;
}
```

## Step 1 — Quantized layers {#int8-support}

The module has three levels. `symmetric_scale` and `quantize` are the encoding of the theory page with zero point 0. `QuantLinear` stores one layer's codes, scales and `f64` biases, and computes its outputs either in `f64` or with integer sums. `QuantMlp` chains layers with `tanh` between them, matching the capstone's `HiddenActivation::Tanh`.

**Why "per column".** Part IV's `Linear` stores $W$ with shape `[inputs, outputs]` and computes $xW + b$. Output $j$ is the dot product of $x$ with column $j$, so one scale per *column* is constant along each reduction and factors out of the sum, exactly as the theory page's dot-product formula requires. Libraries that store weights as `[outputs, inputs]` call the same thing per row, or per output channel. A scale per *row* of this layout would vary along the reduction, and the single-scale factoring would no longer apply.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `f64::round_ties_even` | Round half to even, the rule the theory page specifies. `f64::round` would round halves away from zero and give a different code for, say, 2.5. | [Define the encoding](/course/part-8/advanced-theory/quantization#affine-encoding) |
| `clamp(-127.0, 127.0)` then `as i8` | Saturation, then a cast that is exact because the value is a whole number in range. Checking `is_finite` first matters: `f64::NAN as i8` is `0` in Rust, an ordinary code. | [Define the encoding](/course/part-8/advanced-theory/quantization#affine-encoding) |
| A finiteness check before `fold(…, f64::max)` | `f64::max` ignores a NaN argument, so a NaN weight would otherwise vanish from the scale. | [NaN](/glossary/n-r#nan) |
| `i32::from(i8)` products summed as `i32` | The integer accumulator. `MAX_INPUTS = i32::MAX / 127²` bounds every sum, and `QuantLinear::new` rejects wider layers. | [Accumulator](/glossary/a-c#accumulator) |
| `Layer::parameters` and `Var::value` | Read the trained weights in the order weight, bias, weight, bias without changing `Model`, whose network is private. | [Model Serialization](/course/part-7/implementation/05-model-serialization) |
| `unsigned_abs` | The largest $\lvert\text{sum}\rvert$ observed, reported to compare with the `i16` limit. | [Overflow](/glossary/n-r#overflow) |

**Alternatives not chosen.**

- *Affine (asymmetric) quantization with a zero point.* Trained weights are roughly centred on zero, so a zero point buys little and adds a correction term to every dot product. Symmetric codes keep the integer sum a plain dot product.
- *Using code −128.* It would give one more negative code than positive ones, so $q$ and $-q$ would not always both exist. Symmetric schemes commonly leave it unused.
- *Quantizing the biases.* Integer libraries often store biases as `i32` with scale $s_x s_w$. There are only 11 biases here; keeping them `f64` keeps the comparison about the weights and activations.
- *Dynamic activation scales per row.* Computing a scale from each input row avoids calibration, but costs a reduction per row at inference. Calibrating on training rows is the more common static scheme, and shows saturation as a measurable risk.
- *A new integer backend in `deriva-engine`.* The theory page notes it would need a new backend contract. A shared example module measures the numbers first.

::: code-group

```rust [crates/deriva-engine/examples/support/quantize.rs]
//! Symmetric int8 quantization of a trained tanh MLP, and inference with the
//! quantized weights in plain Rust.
//!
//! Shared by the `iris_int8` example and `tests/quantize.rs`.

use std::error::Error;
use std::fmt;

use deriva_tensor::Tensor;

/// The largest code used. Symmetric quantization uses -127..=127 and leaves
/// -128 unused, so that `q` and `-q` always reconstruct `x` and `-x`.
pub const MAX_CODE: i32 = 127;

/// The fixed scale for hidden activations: tanh outputs lie in [-1, 1].
pub const HIDDEN_SCALE: f64 = 1.0 / MAX_CODE as f64;

/// The widest reduction whose i32 sum of `±127 × ±127` products cannot
/// overflow: `i32::MAX / 127²`.
pub const MAX_INPUTS: usize = (i32::MAX / (MAX_CODE * MAX_CODE)) as usize;

/// Why a model could not be quantized or run.
#[derive(Debug, PartialEq)]
pub enum QuantError {
    /// A weight, bias or input is NaN or infinite.
    NotFinite,
    /// A scale is not finite and positive.
    Scale(f64),
    /// The parameters are not weight–bias pairs of matching shapes.
    Layout,
    /// A layer has more inputs than an i32 accumulator can sum safely.
    TooWide(usize),
    /// The input has the wrong number of columns.
    Width {
        /// Columns the first layer expects.
        expected: usize,
        /// Columns found.
        found: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFinite => f.write_str("a value is not finite"),
            Self::Scale(s) => write!(f, "scale {s} is not finite and positive"),
            Self::Layout => f.write_str("parameters are not weight-bias pairs"),
            Self::TooWide(n) => write!(f, "{n} inputs exceed the i32 accumulator bound"),
            Self::Width { expected, found } => {
                write!(f, "expected {expected} input columns, found {found}")
            }
        }
    }
}

impl Error for QuantError {}

/// The symmetric scale `max |x| / 127` of some values; 1 when all are zero
/// (any positive scale reconstructs zeros exactly).
///
/// # Errors
///
/// [`QuantError::NotFinite`] if any value is NaN or infinite. The check comes
/// first because `f64::max` would ignore a NaN.
pub fn symmetric_scale(values: &[f64]) -> Result<f64, QuantError> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err(QuantError::NotFinite);
    }
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(if largest == 0.0 {
        1.0
    } else {
        largest / f64::from(MAX_CODE)
    })
}

/// The code of `value` on the grid `scale`: round half to even, then saturate
/// to -127..=127. Also returns whether saturation changed the code.
///
/// # Errors
///
/// If `value` is not finite or `scale` is not finite and positive.
pub fn quantize(value: f64, scale: f64) -> Result<(i8, bool), QuantError> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(QuantError::Scale(scale));
    }
    let rounded = (value / scale).round_ties_even();
    if !rounded.is_finite() {
        return Err(QuantError::NotFinite);
    }
    let limit = f64::from(MAX_CODE);
    let code = rounded.clamp(-limit, limit);
    // In range by the clamp, so the cast is exact.
    Ok((code as i8, code != rounded))
}

/// One scale for a whole weight matrix, or one per output column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Granularity {
    /// One scale shared by every weight of the layer.
    PerTensor,
    /// One scale per output: per column of the `[inputs, outputs]` weight.
    PerColumn,
}

/// A linear layer `x W + b` with int8 weight codes and f64 biases.
#[derive(Debug, Clone)]
pub struct QuantLinear {
    inputs: usize,
    outputs: usize,
    /// Row-major `[inputs, outputs]`, like the f64 weight.
    codes: Vec<i8>,
    /// One scale, or one per output column.
    scales: Vec<f64>,
    bias: Vec<f64>,
}

impl QuantLinear {
    /// Quantizes an `[inputs, outputs]` weight; the bias stays f64.
    ///
    /// # Errors
    ///
    /// On shapes that do not match, non-finite values, or too many inputs.
    pub fn new(
        weight: &Tensor,
        bias: &Tensor,
        granularity: Granularity,
    ) -> Result<Self, QuantError> {
        let &[inputs, outputs] = weight.shape() else {
            return Err(QuantError::Layout);
        };
        if bias.shape() != [outputs] || inputs == 0 || outputs == 0 {
            return Err(QuantError::Layout);
        }
        if inputs > MAX_INPUTS {
            return Err(QuantError::TooWide(inputs));
        }
        let w = weight.to_vec();
        let bias = bias.to_vec();
        if !bias.iter().all(|b| b.is_finite()) {
            return Err(QuantError::NotFinite);
        }
        let scales = match granularity {
            Granularity::PerTensor => vec![symmetric_scale(&w)?],
            Granularity::PerColumn => (0..outputs)
                .map(|j| {
                    let column: Vec<f64> = (0..inputs).map(|i| w[i * outputs + j]).collect();
                    symmetric_scale(&column)
                })
                .collect::<Result<_, _>>()?,
        };
        let mut layer = Self {
            inputs,
            outputs,
            codes: Vec::with_capacity(w.len()),
            scales,
            bias,
        };
        for (index, &value) in w.iter().enumerate() {
            let (code, _) = quantize(value, layer.scale(index % outputs))?;
            layer.codes.push(code);
        }
        Ok(layer)
    }

    /// The scale of output column `j`.
    fn scale(&self, j: usize) -> f64 {
        if self.scales.len() == 1 {
            self.scales[0]
        } else {
            self.scales[j]
        }
    }

    /// The reconstructed weights `s q`, row-major `[inputs, outputs]`.
    pub fn dequantized(&self) -> Vec<f64> {
        let outputs = self.outputs;
        let codes = self.codes.iter().enumerate();
        codes
            .map(|(index, &q)| self.scale(index % outputs) * f64::from(q))
            .collect()
    }

    /// The scales: one, or one per output column.
    pub fn scales(&self) -> &[f64] {
        &self.scales
    }

    /// Bytes stored: one per code, eight per scale and per bias.
    pub fn bytes(&self) -> usize {
        self.codes.len() + 8 * (self.scales.len() + self.bias.len())
    }

    /// `y_j = b_j + s_j Σ_i x_i q_ij` with f64 inputs: int8 storage, f64 maths.
    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        (0..self.outputs)
            .map(|j| {
                let sum: f64 = (0..self.inputs)
                    .map(|i| x[i] * f64::from(self.codes[i * self.outputs + j]))
                    .sum();
                self.bias[j] + self.scale(j) * sum
            })
            .collect()
    }

    /// `y_j = b_j + s_x s_j Σ_i q_x,i q_ij` with the sum in i32. Also returns
    /// the largest `|Σ_i q_x,i q_ij|` of the call.
    fn forward_int(&self, x: &[i8], input_scale: f64) -> (Vec<f64>, u32) {
        let mut largest = 0;
        let values = (0..self.outputs)
            .map(|j| {
                // |sum| ≤ inputs × 127² ≤ i32::MAX, checked in `new`.
                let sum: i32 = (0..self.inputs)
                    .map(|i| i32::from(x[i]) * i32::from(self.codes[i * self.outputs + j]))
                    .sum();
                largest = largest.max(sum.unsigned_abs());
                self.bias[j] + input_scale * self.scale(j) * f64::from(sum)
            })
            .collect();
        (values, largest)
    }
}

/// How activations enter each quantized layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activations {
    /// Keep inputs and hidden values in f64.
    F64,
    /// Quantize the network input with `input_scale` and hidden values with
    /// [`HIDDEN_SCALE`]; sum products of codes in i32.
    Int8 {
        /// The input grid, calibrated on training rows.
        input_scale: f64,
    },
}

/// Logits of a batch and how many input codes were saturated.
#[derive(Debug)]
pub struct Output {
    /// `[rows, classes]` scores.
    pub logits: Tensor,
    /// Codes clamped to ±127 (always 0 for [`Activations::F64`]). Only
    /// network inputs can clamp: tanh outputs lie within the hidden grid.
    pub saturated: usize,
    /// The largest `|Σ q_x q_w|` of any layer (always 0 for
    /// [`Activations::F64`]).
    pub largest_sum: u32,
}

/// An MLP of quantized linear layers with tanh between them.
#[derive(Debug, Clone)]
pub struct QuantMlp {
    layers: Vec<QuantLinear>,
}

impl QuantMlp {
    /// Quantizes `[weight, bias, weight, bias, …]`, the order of
    /// `Layer::parameters` for the Part VII `Model`.
    ///
    /// # Errors
    ///
    /// If the list is not weight–bias pairs whose widths chain, or a layer
    /// cannot be quantized.
    pub fn new(parameters: &[Tensor], granularity: Granularity) -> Result<Self, QuantError> {
        if parameters.is_empty() || !parameters.len().is_multiple_of(2) {
            return Err(QuantError::Layout);
        }
        let layers = parameters
            .chunks_exact(2)
            .map(|pair| QuantLinear::new(&pair[0], &pair[1], granularity))
            .collect::<Result<Vec<_>, _>>()?;
        if layers
            .windows(2)
            .any(|pair| pair[0].outputs != pair[1].inputs)
        {
            return Err(QuantError::Layout);
        }
        Ok(Self { layers })
    }

    /// The layers, first to last.
    pub fn layers(&self) -> &[QuantLinear] {
        &self.layers
    }

    /// Bytes stored by all layers.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(QuantLinear::bytes).sum()
    }

    /// Runs every row of `features` through the network.
    ///
    /// # Errors
    ///
    /// On a wrong width, a non-finite input or an invalid input scale.
    pub fn logits(
        &self,
        features: &Tensor,
        activations: Activations,
    ) -> Result<Output, QuantError> {
        let width = self.layers[0].inputs;
        let found = features.shape().get(1).copied().unwrap_or(0);
        if features.rank() != 2 || found != width {
            return Err(QuantError::Width {
                expected: width,
                found,
            });
        }
        let data = features.to_vec();
        let rows = data.len() / width;
        let classes = self.layers[self.layers.len() - 1].outputs;
        let mut logits = Vec::with_capacity(rows * classes);
        let mut saturated = 0;
        let mut largest_sum = 0;
        for row in data.chunks_exact(width) {
            let mut values = row.to_vec();
            for (index, layer) in self.layers.iter().enumerate() {
                if index > 0 {
                    values.iter_mut().for_each(|v| *v = v.tanh());
                }
                values = match activations {
                    Activations::F64 => {
                        if !values.iter().all(|v| v.is_finite()) {
                            return Err(QuantError::NotFinite);
                        }
                        layer.forward_f64(&values)
                    }
                    Activations::Int8 { input_scale } => {
                        let scale = if index == 0 {
                            input_scale
                        } else {
                            HIDDEN_SCALE
                        };
                        let mut codes = Vec::with_capacity(values.len());
                        for &value in &values {
                            let (code, clipped) = quantize(value, scale)?;
                            saturated += usize::from(clipped);
                            codes.push(code);
                        }
                        let (out, largest) = layer.forward_int(&codes, scale);
                        largest_sum = largest_sum.max(largest);
                        out
                    }
                };
            }
            logits.extend(values);
        }
        let logits = Tensor::from_vec(logits, &[rows, classes]).expect("rows × classes values");
        Ok(Output {
            logits,
            saturated,
            largest_sum,
        })
    }
}

/// The largest absolute difference between two tensors of the same shape.
///
/// # Panics
///
/// If the shapes differ.
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f64 {
    assert_eq!(a.shape(), b.shape(), "tensors of different shapes");
    a.iter().zip(b.iter()).fold(0.0, |worst, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() || worst.is_nan() {
            f64::NAN
        } else {
            worst.max(d)
        }
    })
}
```

:::

## Step 2 — Test the encoding and the layers {#int8-tests}

- **Encoding.** $0.375 / 0.25 = 1.5$ and $0.625 / 0.25 = 2.5$ both give code 2 (half to even); 40 saturates to 127 with the flag set; −32 gives −127, never −128; NaN, infinities, bad scales and a quotient that overflows are errors; the scale maps the largest magnitude to 127 and is 1 for all zeros.
- **Granularity.** A 2 × 2 weight whose second column is 100 times smaller than its first gets codes 0 and −1 for that column with one shared scale, and its own scale with per-column codes. Reconstruction error stays within half a step for every weight of a random matrix.
- **Layers.** Layout and width errors, NaN weights, biases and inputs, the accumulator bound, saturation counting, the input scale, `tanh` between layers, exact results when weights and inputs lie on the grid, the largest-sum report for a negative sum, and the byte count.

::: code-group

```rust [crates/deriva-engine/tests/quantize.rs]
//! Int8 quantization: the encoding rules, the layer layout and inference.

#[path = "../examples/support/quantize.rs"]
mod quantize;

use deriva_engine::model::{HiddenActivation, Model};
use deriva_nn::{Init, Layer, Random};
use deriva_tensor::{Tensor, Var};
use quantize::{Activations, Granularity, QuantError, QuantLinear, QuantMlp};

fn matrix(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape).unwrap()
}

#[test]
fn rounds_half_to_even_and_saturates() {
    assert_eq!(quantize::quantize(0.375, 0.25).unwrap(), (2, false)); // 1.5 → 2
    assert_eq!(quantize::quantize(0.625, 0.25).unwrap(), (2, false)); // 2.5 → 2
    assert_eq!(quantize::quantize(-0.625, 0.25).unwrap(), (-2, false));
    assert_eq!(quantize::quantize(0.3, 0.25).unwrap(), (1, false));
    assert_eq!(quantize::quantize(31.75, 0.25).unwrap(), (127, false));
    assert_eq!(quantize::quantize(40.0, 0.25).unwrap(), (127, true));
    assert_eq!(quantize::quantize(-40.0, 0.25).unwrap(), (-127, true));
    // -128 is never produced: symmetric codes stop at -127.
    assert_eq!(quantize::quantize(-32.0, 0.25).unwrap(), (-127, true));
}

#[test]
fn rejects_non_finite_values_and_bad_scales() {
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(quantize::quantize(bad, 0.25), Err(QuantError::NotFinite));
        assert_eq!(
            quantize::symmetric_scale(&[1.0, bad]),
            Err(QuantError::NotFinite)
        );
        assert_eq!(
            quantize::symmetric_scale(&[bad, 1.0]),
            Err(QuantError::NotFinite)
        );
    }
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            quantize::quantize(1.0, scale),
            Err(QuantError::Scale(_))
        ));
    }
    // A finite value can still overflow when divided by a tiny scale.
    assert_eq!(
        quantize::quantize(1e300, 1e-300),
        Err(QuantError::NotFinite)
    );
}

#[test]
fn the_symmetric_scale_maps_the_largest_magnitude_to_127() {
    assert_eq!(
        quantize::symmetric_scale(&[0.5, -2.54, 1.0]).unwrap(),
        2.54 / 127.0
    );
    assert_eq!(quantize::symmetric_scale(&[0.0, -0.0]).unwrap(), 1.0);
    assert_eq!(quantize::symmetric_scale(&[]).unwrap(), 1.0);
    let s = quantize::symmetric_scale(&[-3.0, 2.0]).unwrap();
    assert_eq!(quantize::quantize(-3.0, s).unwrap(), (-127, false));
}

#[test]
fn per_column_scales_follow_each_output() {
    // Column 0 holds large weights, column 1 small ones.
    let w = matrix(&[2.54, 0.01, -1.27, -0.0254], &[2, 2]);
    let b = matrix(&[0.5, -0.5], &[2]);
    let tensor = QuantLinear::new(&w, &b, Granularity::PerTensor).unwrap();
    let column = QuantLinear::new(&w, &b, Granularity::PerColumn).unwrap();
    assert_eq!(tensor.scales(), [2.54 / 127.0]);
    assert_eq!(column.scales(), [2.54 / 127.0, 0.0254 / 127.0]);
    // One shared grid squeezes column 1 into the codes 0 and -1 (0.01 / 0.02
    // rounds to 0); its own grid gives it 50 and -127.
    let shared = tensor.dequantized();
    assert_eq!([shared[1], shared[3]], [0.0, -tensor.scales()[0]]);
    let own = column.dequantized();
    assert!((own[1] - 0.01).abs() < 1e-12 && (own[3] + 0.0254).abs() < 1e-12);
    assert_eq!(tensor.bytes(), 4 + 8 * (1 + 2));
    assert_eq!(column.bytes(), 4 + 8 * (2 + 2));
}

#[test]
fn reconstruction_error_is_at_most_half_a_step() {
    let mut random = Random::new(3);
    let w: Vec<f64> = (0..60).map(|_| random.uniform() * 4.0 - 2.0).collect();
    let w = matrix(&w, &[12, 5]);
    let b = Tensor::zeros(&[5]).unwrap();
    for granularity in [Granularity::PerTensor, Granularity::PerColumn] {
        let layer = QuantLinear::new(&w, &b, granularity).unwrap();
        let scales = layer.scales();
        for (index, (original, rebuilt)) in w.iter().zip(layer.dequantized()).enumerate() {
            let s = if scales.len() == 1 {
                scales[0]
            } else {
                scales[index % 5]
            };
            assert!((original - rebuilt).abs() <= s / 2.0 * (1.0 + 1e-12));
        }
    }
}

#[test]
fn rejects_bad_layouts_and_values() {
    let w = Tensor::zeros(&[2, 3]).unwrap();
    let b = Tensor::zeros(&[3]).unwrap();
    let wrong_bias = Tensor::zeros(&[2]).unwrap();
    let g = Granularity::PerTensor;
    assert_eq!(
        QuantLinear::new(&w, &wrong_bias, g).unwrap_err(),
        QuantError::Layout
    );
    assert_eq!(QuantLinear::new(&b, &b, g).unwrap_err(), QuantError::Layout);
    let nan_bias = matrix(&[0.0, f64::NAN, 0.0], &[3]);
    assert_eq!(
        QuantLinear::new(&w, &nan_bias, g).unwrap_err(),
        QuantError::NotFinite
    );
    let nan_weight = matrix(&[0.0, 0.0, 0.0, 0.0, f64::NAN, 0.0], &[2, 3]);
    let error = QuantLinear::new(&nan_weight, &b, Granularity::PerColumn).unwrap_err();
    assert_eq!(error, QuantError::NotFinite);
    assert_eq!(QuantMlp::new(&[], g).unwrap_err(), QuantError::Layout);
    assert_eq!(
        QuantMlp::new(std::slice::from_ref(&w), g).unwrap_err(),
        QuantError::Layout
    );
    // Widths 2 → 3, then a layer that expects 2 inputs: they do not chain.
    let next = Tensor::zeros(&[2, 1]).unwrap();
    let bias = Tensor::zeros(&[1]).unwrap();
    let chain = QuantMlp::new(&[w, b, next, bias], g).unwrap_err();
    assert_eq!(chain, QuantError::Layout);
}

#[test]
fn rejects_layers_too_wide_for_the_accumulator() {
    assert_eq!(quantize::MAX_INPUTS, 133_144);
    let inputs = quantize::MAX_INPUTS + 1;
    let w = Tensor::zeros(&[inputs, 1]).unwrap();
    let b = Tensor::zeros(&[1]).unwrap();
    let error = QuantLinear::new(&w, &b, Granularity::PerTensor).unwrap_err();
    assert_eq!(error, QuantError::TooWide(inputs));
    let ok = Tensor::zeros(&[quantize::MAX_INPUTS, 1]).unwrap();
    assert!(QuantLinear::new(&ok, &b, Granularity::PerTensor).is_ok());
}

fn small_model() -> (Model, Vec<Tensor>, Tensor) {
    let model = Model::new(
        &[3, 5, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(11),
    )
    .unwrap();
    let parameters = model.parameters().iter().map(Var::value).collect();
    let mut random = Random::new(12);
    let x: Vec<f64> = (0..24).map(|_| random.uniform() * 2.0 - 1.0).collect();
    (model, parameters, matrix(&x, &[8, 3]))
}

fn engine(model: &Model, x: &Tensor) -> Tensor {
    model.forward(&Var::constant(x.clone())).unwrap().value()
}

#[test]
fn quantized_logits_stay_close_to_the_f64_model() {
    let (model, parameters, x) = small_model();
    let reference = engine(&model, &x);
    for granularity in [Granularity::PerTensor, Granularity::PerColumn] {
        let mlp = QuantMlp::new(&parameters, granularity).unwrap();
        let out = mlp.logits(&x, Activations::F64).unwrap();
        assert_eq!(out.logits.shape(), [8, 2]);
        assert_eq!((out.saturated, out.largest_sum), (0, 0));
        let error = quantize::max_abs_diff(&out.logits, &reference);
        assert!(error > 0.0 && error < 0.05, "{error}");
        let int8 = mlp
            .logits(
                &x,
                Activations::Int8 {
                    input_scale: 1.0 / 127.0,
                },
            )
            .unwrap();
        let error = quantize::max_abs_diff(&int8.logits, &reference);
        assert!(error > 0.0 && error < 0.1, "{error}");
        assert!(int8.largest_sum > 0);
    }
}

#[test]
fn exactly_representable_weights_give_exact_logits() {
    // Weights on the grid 1/127 and inputs on the same grid: integer sums are
    // exact, so only the final scaling rounds.
    let w = matrix(&[127.0 / 127.0, -64.0 / 127.0, 3.0 / 127.0, 0.0], &[2, 2]);
    let b = matrix(&[0.25, -0.5], &[2]);
    let mlp = QuantMlp::new(&[w.clone(), b.clone()], Granularity::PerTensor).unwrap();
    let x = matrix(&[1.0, -1.0], &[1, 2]);
    let expected = x.matmul(&w).unwrap().try_add(&b).unwrap();
    let f64_out = mlp.logits(&x, Activations::F64).unwrap();
    assert!(quantize::max_abs_diff(&f64_out.logits, &expected) < 1e-15);
    let int_out = mlp
        .logits(
            &x,
            Activations::Int8 {
                input_scale: 1.0 / 127.0,
            },
        )
        .unwrap();
    assert!(quantize::max_abs_diff(&int_out.logits, &expected) < 1e-15);
    // Column 0: 127·127 + (-127)·3; column 1: 127·(-64).
    assert_eq!(int_out.largest_sum, 127 * 127 - 127 * 3);
    // With the signs swapped the largest sum is negative: its size counts.
    let negative = mlp.logits(
        &matrix(&[-1.0, 1.0], &[1, 2]),
        Activations::Int8 {
            input_scale: 1.0 / 127.0,
        },
    );
    assert_eq!(negative.unwrap().largest_sum, 127 * 127 - 127 * 3);
}

#[test]
fn the_input_scale_multiplies_integer_sums() {
    // Inputs on the grid 0.5: codes 2 and -1 stand for 1.0 and -0.5.
    let w = matrix(&[127.0 / 127.0, 0.0, 0.0, -127.0 / 127.0], &[2, 2]);
    let b = Tensor::zeros(&[2]).unwrap();
    let mlp = QuantMlp::new(&[w, b], Granularity::PerTensor).unwrap();
    let x = matrix(&[1.0, -0.5], &[1, 2]);
    let out = mlp
        .logits(&x, Activations::Int8 { input_scale: 0.5 })
        .unwrap();
    assert_eq!(out.logits.to_vec(), [1.0, 0.5]);
    assert_eq!(out.largest_sum, 2 * 127);
}

#[test]
fn hidden_layers_use_tanh() {
    // Two layers of identity weights: the output is tanh of the input.
    let eye = matrix(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let zero = Tensor::zeros(&[2]).unwrap();
    let mlp = QuantMlp::new(
        &[eye.clone(), zero.clone(), eye, zero],
        Granularity::PerTensor,
    )
    .unwrap();
    let x = matrix(&[0.5, -2.0], &[1, 2]);
    let out = mlp.logits(&x, Activations::F64).unwrap().logits.to_vec();
    // The second layer multiplies by 127 codes and a scale of 1/127, which
    // may change the last bit.
    assert!((out[0] - 0.5_f64.tanh()).abs() < 1e-15);
    assert!((out[1] - (-2.0_f64).tanh()).abs() < 1e-15);
}

#[test]
fn counts_saturated_inputs_only_in_the_first_layer() {
    let (_, parameters, _) = small_model();
    let mlp = QuantMlp::new(&parameters, Granularity::PerColumn).unwrap();
    let x = matrix(&[0.5, 3.0, -4.0], &[1, 3]);
    let out = mlp
        .logits(
            &x,
            Activations::Int8 {
                input_scale: 1.0 / 127.0,
            },
        )
        .unwrap();
    assert_eq!(out.saturated, 2);
}

#[test]
fn rejects_bad_inputs() {
    let (_, parameters, x) = small_model();
    let mlp = QuantMlp::new(&parameters, Granularity::PerTensor).unwrap();
    let wide = Tensor::zeros(&[2, 4]).unwrap();
    let expected = QuantError::Width {
        expected: 3,
        found: 4,
    };
    assert_eq!(mlp.logits(&wide, Activations::F64).unwrap_err(), expected);
    let vector = Tensor::zeros(&[3]).unwrap();
    assert!(matches!(
        mlp.logits(&vector, Activations::F64),
        Err(QuantError::Width { .. })
    ));
    // Rank 3 with a matching second size is still not a batch of rows.
    let cube = Tensor::zeros(&[1, 3, 1]).unwrap();
    assert!(matches!(
        mlp.logits(&cube, Activations::F64),
        Err(QuantError::Width { .. })
    ));
    let nan = matrix(&[0.0, f64::NAN, 0.0], &[1, 3]);
    assert_eq!(
        mlp.logits(&nan, Activations::F64).unwrap_err(),
        QuantError::NotFinite
    );
    let int8 = Activations::Int8 { input_scale: 1.0 };
    assert_eq!(mlp.logits(&nan, int8).unwrap_err(), QuantError::NotFinite);
    let bad_scale = Activations::Int8 { input_scale: 0.0 };
    assert_eq!(
        mlp.logits(&x, bad_scale).unwrap_err(),
        QuantError::Scale(0.0)
    );
}

#[test]
fn bytes_count_codes_scales_and_biases() {
    let (_, parameters, _) = small_model();
    let tensor = QuantMlp::new(&parameters, Granularity::PerTensor).unwrap();
    let column = QuantMlp::new(&parameters, Granularity::PerColumn).unwrap();
    // 3·5 + 5·2 = 25 codes and 7 biases; 2 or 5 + 2 scales.
    assert_eq!(tensor.bytes(), 25 + 8 * (2 + 7));
    assert_eq!(column.bytes(), 25 + 8 * (7 + 7));
    assert_eq!(tensor.layers().len(), 2);
}

#[test]
fn max_abs_diff_keeps_nan_visible() {
    let a = matrix(&[1.0, f64::NAN], &[2]);
    let b = matrix(&[0.0, 0.0], &[2]);
    assert!(quantize::max_abs_diff(&a, &b).is_nan());
    let c = matrix(&[f64::NAN, 1.0], &[2]);
    assert!(quantize::max_abs_diff(&c, &b).is_nan());
    assert_eq!(quantize::max_abs_diff(&matrix(&[1.0, -3.0], &[2]), &b), 3.0);
}

#[test]
fn errors_explain_themselves() {
    assert_eq!(
        QuantError::TooWide(9).to_string(),
        "9 inputs exceed the i32 accumulator bound"
    );
    let width = QuantError::Width {
        expected: 3,
        found: 4,
    };
    assert_eq!(width.to_string(), "expected 3 input columns, found 4");
}
```

:::

```bash
cargo test -p deriva-engine --test quantize
```

All 16 tests pass.

## Step 3 — Train, quantize and compare {#int8-run}

The example repeats the capstone's constants and training call so that it trains the same model, then checks that it did. It includes the capstone's module with `#[allow(dead_code)]` on that one `mod` line: this example does not call `save` or `load`, and without the attribute Clippy's `-D warnings` would reject the unused functions. The module itself is not changed.

::: code-group

```rust [crates/deriva-engine/examples/iris_int8.rs]
//! Quantizes the Iris capstone's trained model to int8 and compares the
//! quantized variants with the f64 model on the held-out rows.

// This example uses the capstone's parser and split but not its save and load
// functions; the module is shared unchanged, so allow those to go unused here.
#[allow(dead_code)]
#[path = "support/iris.rs"]
mod iris;
#[path = "support/quantize.rs"]
mod quantize;

use std::error::Error;
use std::fs;

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::metrics::predictions;
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, Standardizer};
use deriva_nn::{cross_entropy, evaluate};
use deriva_tensor::{Tensor, Var};
use quantize::{Activations, Granularity, QuantMlp};

// The capstone's settings, repeated so that this trains the same model.
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/iris.csv");
const VALIDATION_ROWS: usize = 30;
const SPLIT_SEED: u64 = 1936;
const MODEL_SEED: u64 = 7;
const WIDTHS: [usize; 3] = [iris::FEATURES, 8, 3];
const SETTINGS: FitSettings = FitSettings {
    epochs: 60,
    batch_size: 16,
    patience: None,
};

/// Loss, correct count and predictions of some logits.
fn score(logits: &Tensor, data: &Dataset) -> Result<(f64, usize, Vec<usize>), Box<dyn Error>> {
    let loss = cross_entropy(&Var::constant(logits.clone()), data.labels())?
        .value()
        .item()
        .ok_or("the loss is not a scalar")?;
    let predicted = predictions(logits)?;
    let correct = predicted
        .iter()
        .zip(data.labels())
        .filter(|(p, l)| p == l)
        .count();
    Ok((loss, correct, predicted))
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = iris::parse(&fs::read_to_string(DATA)?)?;
    let (train_raw, validation_raw) = iris::split(&data, VALIDATION_ROWS, SPLIT_SEED)?;
    let scaler = Standardizer::fit(&train_raw)?;
    let (train, validation) = (scaler.apply(&train_raw)?, scaler.apply(&validation_raw)?);
    let mut random = Random::new(MODEL_SEED);
    let model = Model::new(&WIDTHS, HiddenActivation::Tanh, Init::Xavier, &mut random)?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut optimizer = Adam::new(model.parameters(), settings)?;
    let backend = CpuBackend::PartV(Method::Packed);
    fit_with_backend(
        backend,
        &model,
        &mut optimizer,
        &train,
        &validation,
        SETTINGS,
        &mut random,
    )?;
    let check = evaluate(&model, &validation)?;
    println!(
        "f64 model (capstone recipe): validation loss {:.4}, accuracy {:.3}",
        check.loss, check.accuracy
    );

    let parameters: Vec<Tensor> = model.parameters().iter().map(Var::value).collect();
    let reference = |rows: &Dataset| -> Result<Tensor, Box<dyn Error>> {
        Ok(model
            .forward(&Var::constant(rows.features().clone()))?
            .value())
    };
    let (f64_validation, f64_train) = (reference(&validation)?, reference(&train)?);
    let (_, _, f64_predicted) = score(&f64_validation, &validation)?;

    // Calibrate the input grid on the 120 training rows only.
    let input_scale = quantize::symmetric_scale(&train.features().to_vec())?;
    println!(
        "input scale from training rows: {input_scale:.5} (max |x| = {:.4})",
        input_scale * 127.0
    );

    let per_tensor = QuantMlp::new(&parameters, Granularity::PerTensor)?;
    let per_column = QuantMlp::new(&parameters, Granularity::PerColumn)?;
    for (name, mlp) in [("per tensor", &per_tensor), ("per column", &per_column)] {
        for (layer, original) in mlp.layers().iter().zip(parameters.iter().step_by(2)) {
            let error = original
                .iter()
                .zip(layer.dequantized())
                .map(|(w, r)| (w - r).abs())
                .fold(0.0, f64::max);
            let half_step = layer.scales().iter().fold(0.0, |m: f64, s| m.max(*s)) / 2.0;
            println!(
                "{name}: weight {:?} max |w - s q| {error:.5}, largest s/2 {half_step:.5}",
                original.shape()
            );
        }
    }

    println!(
        "variant                               bytes  max|dlogit|  val loss  val  train  same"
    );
    let f64_bytes = 8 * parameters.iter().map(Tensor::len).sum::<usize>();
    let (loss, correct, _) = score(&f64_validation, &validation)?;
    let (_, train_correct, _) = score(&f64_train, &train)?;
    println!(
        "{:<36} {f64_bytes:>6}  {:>11.4}  {loss:>8.4}  {correct:>3}  {train_correct:>5}  {:>4}",
        "f64 (engine forward)", 0.0, VALIDATION_ROWS
    );
    let variants = [
        (
            "int8 weights per tensor, f64 maths",
            &per_tensor,
            Activations::F64,
        ),
        (
            "int8 weights per column, f64 maths",
            &per_column,
            Activations::F64,
        ),
        (
            "int8 weights per column + int8 acts",
            &per_column,
            Activations::Int8 { input_scale },
        ),
    ];
    for (name, mlp, activations) in variants {
        let out = mlp.logits(validation.features(), activations)?;
        let train_out = mlp.logits(train.features(), activations)?;
        let (loss, correct, predicted) = score(&out.logits, &validation)?;
        let (_, train_correct, _) = score(&train_out.logits, &train)?;
        let same = predicted
            .iter()
            .zip(&f64_predicted)
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "{name:<36} {:>6}  {:>11.4}  {loss:>8.4}  {correct:>3}  {train_correct:>5}  {same:>4}",
            mlp.bytes(),
            quantize::max_abs_diff(&out.logits, &f64_validation)
        );
        if let Activations::Int8 { .. } = activations {
            println!(
                "  saturated input codes: {} of {} validation, {} of {} training",
                out.saturated,
                validation.features().len(),
                train_out.saturated,
                train.features().len()
            );
            let bound = WIDTHS[..2].iter().max().expect("two widths") * 127 * 127;
            println!(
                "  largest |i32 sum|: {} (bound {bound}; i16 holds up to {})",
                out.largest_sum.max(train_out.largest_sum),
                i16::MAX
            );
        }
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example iris_int8
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example iris_int8]
f64 model (capstone recipe): validation loss 0.1399, accuracy 0.900
input scale from training rows: 0.02419 (max |x| = 3.0720)
per tensor: weight [4, 8] max |w - s q| 0.00724, largest s/2 0.00733
per tensor: weight [8, 3] max |w - s q| 0.00981, largest s/2 0.01029
per column: weight [4, 8] max |w - s q| 0.00569, largest s/2 0.00733
per column: weight [8, 3] max |w - s q| 0.00896, largest s/2 0.01029
variant                               bytes  max|dlogit|  val loss  val  train  same
f64 (engine forward)                    536       0.0000    0.1399   27    119    30
int8 weights per tensor, f64 maths      160       0.0430    0.1394   27    119    30
int8 weights per column, f64 maths      232       0.0261    0.1397   27    119    30
int8 weights per column + int8 acts     232       0.0589    0.1398   27    119    30
  saturated input codes: 0 of 120 validation, 0 of 480 training
  largest |i32 sum|: 76387 (bound 129032; i16 holds up to 32767)
```

:::

Columns: stored bytes; largest absolute logit difference from the f64 model over the validation rows; validation loss; validation and training correct counts out of 30 and 120; validation predictions equal to the f64 model's.

## Read the result {#int8-read}

- **Same model.** Validation loss 0.1399 and accuracy 0.900 are the capstone's, so the comparison is about the capstone's model.
- **Weights.** Every weight moved by less than half its step, as the encoding guarantees. Per-column scales reduced the largest weight error in both layers (0.00724 to 0.00569, and 0.00981 to 0.00896), but the largest half-step is the same, because the column with the largest weight keeps the per-tensor scale.
- **Logits.** The largest logit change was 0.0430 per tensor and 0.0261 per column, in the range estimated above. Quantizing the activations as well raised it to 0.0589.
- **Decisions.** In every variant all 30 validation predictions equalled the f64 model's, so the count stayed 27 of 30, and training stayed 119 of 120. The validation losses are 0.1394 to 0.1398, within 0.0005 of 0.1399. All three happen to be slightly lower; with 30 rows and logit changes of a few hundredths, that is not evidence that quantization helps. On 30 rows one prediction is 3.3 points ([one row is 3.3 points](/course/part-8/research-foundations/held-out-evaluation#heldout-granularity)), so "no change" means no row crossed a boundary, not that int8 is as good as f64 in general.
- **Storage.** 536 bytes of `f64` weights and biases became 160 or 232 bytes. With only 56 weights, the 11 `f64` biases and the scales are most of what is left: 88 bytes of biases in both, plus 16 or 88 bytes of scales.
- **Accumulator.** No input saturated, but not because the validation rows stay inside the training range: the third standardized feature spans $[-1.529, 1.736]$ in training and $[-1.587, 1.852]$ in validation, beyond it at both ends. Nothing saturated because there is one input scale for all four features, set by the largest training magnitude, 3.072 (the second feature), and every validation value has $|x| \le 2.307$, well inside $\pm 3.072$. The largest integer sum was 76,387, more than twice what `i16` can hold, as the bound said could happen.

## Threats to validity {#int8-threats}

- **One small model, one split.** 56 weights and 30 rows. Larger models with outlier channels are where per-column scales usually matter; here both granularities preserved every decision. Experiment 1 tries other splits.
- **No speed claim.** Inference here is a scalar loop in plain Rust, slower than the engine's matrix kernels. Integer arithmetic on hardware with int8 dot-product instructions is a different measurement ([separate calibration, quality and speed](/course/part-8/advanced-theory/quantization#quantization-evidence)).
- **Calibration rows.** The input scale comes from the largest training value, so a single outlier would widen the grid for all inputs. A percentile or a held-out calibration set would behave differently.
- **Platform digits.** The trained weights pass through `tanh` and `exp`, which come from the platform's maths library. The output prints four or five decimals, like the capstone, so last-digit differences do not show.

## Experiments {#int8-experiments}

1. **Other splits.** Pass a split seed as the capstone does (add an optional argument), and record for seeds 1 to 20 how many validation predictions change in each variant.
2. **Fewer bits.** Change `MAX_CODE` to 7 (4-bit codes) and then 1 (ternary codes: −1, 0, 1). Predict where the predictions start to change, then run. Which test needs updating, and why?
3. **An outlier weight.** Before quantizing, multiply one entry of the trained first-layer weight by 20 (this changes the model, so compare against the changed f64 model). Predict, then measure, the reconstruction error of the *other* weights per tensor and per column.
4. **Round toward zero.** Replace `round_ties_even` with `trunc`. Predict the effect on the largest weight error and on the loss, then measure.

## Common mistakes {#int8-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| Casting `(w / s) as i8` without a finiteness check | A NaN weight becomes code 0 and inference silently continues | Check `is_finite` first; `QuantError::NotFinite` keeps the failure visible. |
| One scale per row of `[inputs, outputs]` | Logits wrong by large amounts; the scale no longer factors out of the sum | Scale per output column for this layout. |
| Summing code products in `i16` | An overflow panic in a debug build; wrapped sums and wrong logits in release | Bound the reduction and use `i32`. |
| Calibrating the input scale on all 150 rows | No visible error; the validation rows have influenced the quantizer | Calibrate on training rows only. [Data leakage](/glossary/d-f#data-leakage) |
| Comparing only accuracy | "No change" hides a logit shift that a larger model would turn into errors | Report logit error and loss with accuracy. |

## Completion criteria {#int8-completion}

- [ ] `cargo test -p deriva-engine --test quantize` passes all 16 tests.
- [ ] My run prints the output above, starting with the capstone's loss 0.1399.
- [ ] I can explain why the scale is per output column here, and why it factors out of the integer sum.
- [ ] I can bound the accumulator for a layer of $n$ inputs and say why `i16` is not enough for this model.
- [ ] I can state what "27 of 30 in every variant" does and does not show.

## Next {#int8-next}

Return to [Quantization](/course/part-8/advanced-theory/quantization) and answer its investigation question: this experiment measured storage and quality, and its threats section lists what a speed measurement would need. Or see how narrower formats behave *during training* in [Simulated Reduced-Precision Training](/course/part-8/implementation-experiments/reduced-precision-training).
