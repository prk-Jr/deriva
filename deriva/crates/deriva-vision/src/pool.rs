//! Average pooling: the mean of each window, channel by channel.

use deriva_nn::{Layer, NnError};
use deriva_tensor::{Tensor, Var};

use crate::Window;
use crate::conv::check_rows;

/// Replaces every window of every channel by the mean of its pixels. Images
/// are stored one per row, channel by channel, as for
/// [`Conv2d`](crate::Conv2d).
///
/// The means are a matrix product with a constant `[pixels, positions]`
/// matrix that holds `1 / area` where a pixel lies in a window, so the
/// gradient needs no new operation. Padding counts as zeros in the mean.
pub struct AvgPool2d {
    window: Window,
    channels: usize,
    averaging: Var,
}

impl AvgPool2d {
    /// Pools `channels` channels with the given window.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no channels, and
    /// [`deriva_tensor::TensorError::SizeOverflow`] if the matrix cannot be
    /// stored.
    pub fn new(window: Window, channels: usize) -> Result<Self, NnError> {
        if channels == 0 {
            return Err(NnError::Zero { what: "channels" });
        }
        Ok(Self {
            window,
            channels,
            averaging: Var::constant(averaging_matrix(&window)?),
        })
    }

    /// Pools over the whole of each channel: one number per channel.
    ///
    /// # Errors
    ///
    /// As [`AvgPool2d::new`]; [`NnError::InvalidSetting`] unless the image
    /// is square, because windows are square.
    pub fn global(side: usize, columns: usize, channels: usize) -> Result<Self, NnError> {
        if side != columns {
            let name = "columns of a globally pooled image (must equal its rows)";
            return Err(NnError::InvalidSetting {
                name,
                value: columns as f64,
            });
        }
        Self::new(Window::new(side, side, side, 1, 0)?, channels)
    }

    /// Where the windows go.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Numbers in one input row: `channels · height · width`.
    pub fn input_width(&self) -> usize {
        self.channels * self.window.pixels()
    }

    /// Numbers in one output row: `channels · output_height · output_width`.
    pub fn output_width(&self) -> usize {
        self.channels * self.window.positions()
    }
}

/// The `[pixels, positions]` matrix whose column `p` holds `1 / area` at
/// every pixel inside window position `p`.
///
/// # Errors
///
/// [`deriva_tensor::TensorError::SizeOverflow`] if it cannot be stored.
pub fn averaging_matrix(window: &Window) -> Result<Tensor, NnError> {
    let (positions, size) = (window.positions(), window.size());
    let count = deriva_tensor::shape::element_count(&[window.pixels(), positions])?;
    let share = 1.0 / window.area() as f64;
    let mut data = vec![0.0; count];
    for p in 0..positions {
        let (oy, ox) = (p / window.output_width(), p % window.output_width());
        for (dy, dx) in (0..size).flat_map(|dy| (0..size).map(move |dx| (dy, dx))) {
            if let Some((y, x)) = window.source(oy, ox, dy, dx) {
                data[(y * window.width() + x) * positions + p] = share;
            }
        }
    }
    Ok(Tensor::from_vec(data, &[window.pixels(), positions])?)
}

impl Layer for AvgPool2d {
    fn forward(&self, input: &Var) -> Result<Var, NnError> {
        let batch = check_rows(input, self.input_width(), "avg_pool2d input")?;
        let c = self.channels;
        Ok(input
            .reshape(&[batch * c, self.window.pixels()])?
            .matmul(&self.averaging)?
            .reshape(&[batch, c * self.window.positions()])?)
    }

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn describe(&self) -> String {
        let w = &self.window;
        format!(
            "AvgPool2d {}x{}x{} -> {}x{}x{} ({}x{}, step {})",
            self.channels,
            w.height(),
            w.width(),
            self.channels,
            w.output_height(),
            w.output_width(),
            w.size(),
            w.size(),
            w.step()
        )
    }
}
