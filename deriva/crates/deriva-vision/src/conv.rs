//! The convolution layer: one small filter bank slid over every position.

use deriva_nn::{Init, Layer, NnError, Random};
use deriva_tensor::{Tensor, TensorError, Var};

use crate::{Window, selection_matrix};

/// A 2-D convolution (strictly, a cross-correlation) over images stored one
/// per row, channel by channel: an input row holds `channels · height ·
/// width` numbers, and the output row holds `filters · output_height ·
/// output_width`.
///
/// The weight has shape `[channels · size · size, filters]`: column `f` is
/// filter `f`, listed channel by channel and row by row within the window.
/// The bias has one number per filter.
pub struct Conv2d {
    window: Window,
    channels: usize,
    filters: usize,
    selection: Var,
    weight: Var,
    bias: Var,
}

impl Conv2d {
    /// A layer with random weights and zero biases. `init` sees each filter
    /// as a layer with `channels · size · size` inputs.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels or filters, and errors from
    /// [`Init::sample`].
    pub fn new(
        window: Window,
        channels: usize,
        filters: usize,
        init: Init,
        random: &mut Random,
    ) -> Result<Self, NnError> {
        if channels == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        let inputs = channels
            .checked_mul(window.area())
            .ok_or(TensorError::SizeOverflow {
                shape: vec![channels, window.area()],
            })?;
        let weight = init.sample(inputs, filters, random)?;
        Self::from_tensors(window, weight, Tensor::zeros(&[filters])?)
    }

    /// A layer with the given filters and biases.
    ///
    /// # Errors
    ///
    /// If the weight is not a matrix whose row count is a positive multiple
    /// of the window's area, or the bias does not have one number per filter.
    pub fn from_tensors(window: Window, weight: Tensor, bias: Tensor) -> Result<Self, NnError> {
        let &[rows, filters] = weight.shape() else {
            return Err(NnError::Tensor(TensorError::RankMismatch {
                expected: 2,
                actual: weight.rank(),
            }));
        };
        if filters == 0 {
            return Err(NnError::Zero { what: "filters" });
        }
        if rows == 0 || rows % window.area() != 0 {
            return Err(NnError::Shape {
                op: "conv2d weight",
                expected: vec![window.area(), filters],
                actual: vec![rows, filters],
            });
        }
        if bias.shape() != [filters] {
            return Err(NnError::Shape {
                op: "conv2d bias",
                expected: vec![filters],
                actual: bias.shape().to_vec(),
            });
        }
        Ok(Self {
            window,
            channels: rows / window.area(),
            filters,
            selection: Var::constant(selection_matrix(&window)?),
            weight: Var::new(weight),
            bias: Var::new(bias),
        })
    }

    /// A handle to the filters, shape `[channels · size · size, filters]`.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// A handle to the biases, one per filter.
    pub fn bias(&self) -> &Var {
        &self.bias
    }

    /// Where the filters go.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Numbers in one input row: `channels · height · width`.
    pub fn input_width(&self) -> usize {
        self.channels * self.window.pixels()
    }

    /// Numbers in one output row: `filters · output_height · output_width`.
    pub fn output_width(&self) -> usize {
        self.filters * self.window.positions()
    }
}

impl Layer for Conv2d {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let batch = check_rows(input, self.input_width(), "conv2d input")?;
        let (c, f) = (self.channels, self.filters);
        let (pixels, positions, area) = (
            self.window.pixels(),
            self.window.positions(),
            self.window.area(),
        );
        // One image channel per row, then every patch of that channel.
        let patches = input
            .reshape(&[batch * c, pixels])?
            .matmul(&self.selection)?;
        // Regroup so that each row is one position, all channels side by side.
        let rows = patches
            .reshape(&[batch, c, positions, area])?
            .transpose(1, 2)?
            .reshape(&[batch * positions, c * area])?;
        // Every filter on every patch at once, plus its bias.
        let responses = rows.matmul(&self.weight)?.try_add(&self.bias)?;
        // Back to one image per row, filter by filter.
        Ok(responses
            .reshape(&[batch, positions, f])?
            .transpose(1, 2)?
            .reshape(&[batch, f * positions])?)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn describe(&self) -> String {
        let w = &self.window;
        format!(
            "Conv2d {}x{}x{} -> {}x{}x{} ({}x{}, step {}, padding {})",
            self.channels,
            w.height(),
            w.width(),
            self.filters,
            w.output_height(),
            w.output_width(),
            w.size(),
            w.size(),
            w.step(),
            w.padding()
        )
    }
}

/// The number of rows of a batch whose rows must have exactly `width`
/// numbers. Checking before any reshape gives an error that names the layer
/// and the width it needs.
pub(crate) fn check_rows(input: &Var, width: usize, op: &'static str) -> Result<usize, NnError> {
    match input.shape()[..] {
        [batch, actual] if actual == width => Ok(batch),
        _ => Err(NnError::Shape {
            op,
            expected: vec![input.shape().first().copied().unwrap_or(0), width],
            actual: input.shape(),
        }),
    }
}
