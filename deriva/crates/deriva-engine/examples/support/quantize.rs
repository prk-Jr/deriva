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
