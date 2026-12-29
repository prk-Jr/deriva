//! A saved convolutional network: class names, the architecture as a list
//! of layer descriptions, and every parameter.
//!
//! Part IV's `Sequential` hides its layers behind `Box<dyn Layer>`, so the
//! architecture cannot be read back from a trained network. [`CnnSpec`]
//! describes it instead; the network is built from the description, both
//! when training starts and when a file is loaded.

use deriva_nn::metrics::predictions;
use deriva_nn::{Activation, Init, Layer, Linear, NnError, Random, Sequential};
use deriva_tensor::{Tensor, Var};
use deriva_vision::{AvgPool2d, Conv2d, Window};

use crate::archive::{
    ArchiveError, Kind, MAX_PARAMETERS, Reader, Writer, check_classes, read_classes, write_classes,
};
use crate::images::MAX_SIDE;

/// The most layers in one description.
pub const MAX_LAYERS: usize = 64;

/// The most entries in all selection and averaging matrices of a network
/// together (128 MiB of `f64`). These constant matrices are built from the
/// architecture alone, so the parameter limit does not bound them, and every
/// window layer builds its own.
pub const MAX_MATRIX: usize = 1 << 24;

/// The most filters in one convolution.
pub const MAX_FILTERS: usize = 1024;

/// The most numbers one image may occupy between two layers, or in a
/// convolution's patch matrix (512 KiB of `f64` per image). Prediction
/// memory grows with this number times the images in a batch.
pub const MAX_ACTIVATION: usize = 1 << 16;

/// One layer of a convolutional network. Inputs are one-channel images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CnnLayer {
    /// A convolution with `filters` square filters of `size` pixels.
    Conv {
        /// Rows and columns of each filter.
        size: usize,
        /// Pixels the window moves at a time.
        step: usize,
        /// Rows and columns of zeros around the image.
        padding: usize,
        /// Number of filters, which become the output channels.
        filters: usize,
    },
    /// ReLU on every number.
    Relu,
    /// Average pooling with a square window.
    AvgPool {
        /// Rows and columns of each window.
        size: usize,
        /// Pixels the window moves at a time.
        step: usize,
    },
    /// The mean of each channel over the whole (square) image.
    GlobalAvgPool,
    /// A dense layer on the flattened input.
    Linear {
        /// Number of outputs.
        outputs: usize,
    },
}

/// The input size and the layers of a convolutional network.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CnnSpec {
    /// Rows of every input image.
    pub height: usize,
    /// Columns of every input image.
    pub width: usize,
    /// The layers, first to last.
    pub layers: Vec<CnnLayer>,
}

/// What a layer turns into once its sizes are known.
enum Planned {
    Conv(Window, usize, usize),
    Relu,
    Pool(Window, usize),
    Linear(usize, usize),
}

/// The data between two layers.
#[derive(Clone, Copy)]
enum Signal {
    Image(usize, usize, usize),
    Flat(usize),
}

impl Signal {
    /// Numbers per image; saturates instead of overflowing.
    fn len(self) -> usize {
        match self {
            Self::Image(channels, height, width) => {
                channels.saturating_mul(height).saturating_mul(width)
            }
            Self::Flat(len) => len,
        }
    }
}

impl CnnSpec {
    /// The Part IX network: two convolutions with ReLU, an average pool
    /// between them, a global average pool, and a linear layer giving one
    /// score per class.
    pub fn part_nine(height: usize, width: usize, classes: usize) -> Self {
        let conv = |filters| CnnLayer::Conv {
            size: 3,
            step: 1,
            padding: 1,
            filters,
        };
        Self {
            height,
            width,
            layers: vec![
                conv(8),
                CnnLayer::Relu,
                CnnLayer::AvgPool { size: 2, step: 2 },
                conv(16),
                CnnLayer::Relu,
                CnnLayer::GlobalAvgPool,
                CnnLayer::Linear { outputs: classes },
            ],
        }
    }

    /// Works out every layer's sizes without building anything. Returns
    /// the plan, the number of parameter numbers and of outputs.
    fn plan(&self) -> Result<(Vec<Planned>, usize, usize), ArchiveError> {
        if !(1..=MAX_SIDE).contains(&self.height) || !(1..=MAX_SIDE).contains(&self.width) {
            return Err(ArchiveError::Invalid(format!(
                "images of {}×{} pixels; each side must be between 1 and {MAX_SIDE}",
                self.height, self.width
            )));
        }
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return Err(ArchiveError::Invalid(format!(
                "{} layers; a network needs between 1 and {MAX_LAYERS}",
                self.layers.len()
            )));
        }
        let mut signal = Signal::Image(1, self.height, self.width);
        let (mut plan, mut parameters, mut entries) = (Vec::new(), 0_usize, 0_usize);
        for (index, layer) in self.layers.iter().enumerate() {
            let needs_image = || {
                ArchiveError::Invalid(format!("layer {index} needs an image, not a flat vector"))
            };
            let (planned, next, count) = match (*layer, signal) {
                (
                    CnnLayer::Conv {
                        size,
                        step,
                        padding,
                        filters,
                    },
                    Signal::Image(c, h, w),
                ) => {
                    if filters == 0 || padding >= size {
                        return Err(ArchiveError::Invalid(format!(
                            "layer {index}: a convolution needs filters and padding below its size"
                        )));
                    }
                    if filters > MAX_FILTERS {
                        let (value, limit) = (filters, MAX_FILTERS);
                        let what = "filters in a convolution";
                        return Err(ArchiveError::TooLarge { what, value, limit });
                    }
                    let window = sized_window(h, w, size, step, padding, &mut entries)?;
                    let patches = c
                        .saturating_mul(window.positions())
                        .saturating_mul(size * size);
                    check_activation(patches)?;
                    let count = c
                        .checked_mul(size * size)
                        .and_then(|n| n.checked_mul(filters))
                        .and_then(|n| n.checked_add(filters));
                    let (oh, ow) = (window.output_height(), window.output_width());
                    (
                        Planned::Conv(window, c, filters),
                        Signal::Image(filters, oh, ow),
                        count,
                    )
                }
                (CnnLayer::AvgPool { size, step }, Signal::Image(c, h, w)) => {
                    let window = sized_window(h, w, size, step, 0, &mut entries)?;
                    let (oh, ow) = (window.output_height(), window.output_width());
                    (Planned::Pool(window, c), Signal::Image(c, oh, ow), Some(0))
                }
                (CnnLayer::GlobalAvgPool, Signal::Image(c, h, w)) if h == w => {
                    let window = sized_window(h, w, h, 1, 0, &mut entries)?;
                    (Planned::Pool(window, c), Signal::Flat(c), Some(0))
                }
                (CnnLayer::GlobalAvgPool, Signal::Image(..)) => {
                    return Err(ArchiveError::Invalid(format!(
                        "layer {index}: global pooling needs a square image"
                    )));
                }
                (CnnLayer::Relu, signal) => (Planned::Relu, signal, Some(0)),
                (CnnLayer::Linear { outputs }, signal) if outputs > 0 => {
                    let inputs = signal.len();
                    let count = inputs
                        .checked_mul(outputs)
                        .and_then(|n| n.checked_add(outputs));
                    (
                        Planned::Linear(inputs, outputs),
                        Signal::Flat(outputs),
                        count,
                    )
                }
                (CnnLayer::Linear { .. }, _) => {
                    return Err(ArchiveError::Invalid(format!(
                        "layer {index}: a linear layer needs at least one output"
                    )));
                }
                (_, Signal::Flat(_)) => return Err(needs_image()),
            };
            // `usize::MAX` is reported only if the count itself overflowed.
            parameters = match count.and_then(|n| parameters.checked_add(n)) {
                Some(total) if total <= MAX_PARAMETERS => total,
                total => {
                    return Err(ArchiveError::TooLarge {
                        what: "parameter numbers",
                        value: total.unwrap_or(usize::MAX),
                        limit: MAX_PARAMETERS,
                    });
                }
            };
            check_activation(next.len())?;
            plan.push(planned);
            signal = next;
        }
        Ok((plan, parameters, signal.len()))
    }

    /// The number of parameter numbers the network will have.
    ///
    /// # Errors
    ///
    /// [`ArchiveError::Invalid`] or [`ArchiveError::TooLarge`] for a
    /// description that cannot be built.
    pub fn parameter_count(&self) -> Result<usize, ArchiveError> {
        Ok(self.plan()?.1)
    }

    /// The number of scores the network gives per image.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::parameter_count`].
    pub fn outputs(&self) -> Result<usize, ArchiveError> {
        Ok(self.plan()?.2)
    }

    /// Builds the network with He-initialized weights, layer by layer.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::parameter_count`], and errors of the layers.
    pub fn build(&self, random: &mut Random) -> Result<Sequential, ArchiveError> {
        let mut layers: Vec<Box<dyn Layer>> = Vec::new();
        for planned in self.plan()?.0 {
            layers.push(match planned {
                Planned::Conv(window, channels, filters) => {
                    Box::new(Conv2d::new(window, channels, filters, Init::He, random)?)
                }
                Planned::Relu => Box::new(Activation::Relu),
                Planned::Pool(window, channels) => Box::new(AvgPool2d::new(window, channels)?),
                Planned::Linear(inputs, outputs) => {
                    Box::new(Linear::new(inputs, outputs, Init::He, random)?)
                }
            });
        }
        Ok(Sequential::new(layers))
    }
}

/// Refuses a layer whose numbers per image exceed [`MAX_ACTIVATION`].
fn check_activation(value: usize) -> Result<(), ArchiveError> {
    if value > MAX_ACTIVATION {
        let (what, limit) = ("numbers per image in a layer", MAX_ACTIVATION);
        return Err(ArchiveError::TooLarge { what, value, limit });
    }
    Ok(())
}

/// A window whose constant matrix, added to the `total` of the layers
/// before it, stays within [`MAX_MATRIX`] entries.
fn sized_window(
    height: usize,
    width: usize,
    size: usize,
    step: usize,
    padding: usize,
    total: &mut usize,
) -> Result<Window, ArchiveError> {
    let window = Window::new(height, width, size, step, padding)?;
    let entries = [window.positions(), size, size]
        .iter()
        .try_fold(window.pixels(), |n, &m| n.checked_mul(m))
        .and_then(|n| n.checked_add(*total));
    match entries {
        Some(entries) if entries <= MAX_MATRIX => {
            *total = entries;
            Ok(window)
        }
        _ => Err(ArchiveError::TooLarge {
            what: "entries of the window matrices",
            value: entries.unwrap_or(usize::MAX),
            limit: MAX_MATRIX,
        }),
    }
}

/// A convolutional network with its description and class names.
pub struct ImageModel {
    classes: Vec<String>,
    spec: CnnSpec,
    network: Sequential,
}

impl ImageModel {
    /// Builds a network from its description with random weights.
    ///
    /// # Errors
    ///
    /// As [`CnnSpec::build`], and [`ArchiveError::Invalid`] unless the
    /// network gives one score per class.
    pub fn new(
        spec: CnnSpec,
        classes: Vec<String>,
        random: &mut Random,
    ) -> Result<Self, ArchiveError> {
        check_classes(&classes, Some(spec.outputs()?))?;
        let network = spec.build(random)?;
        Ok(Self {
            classes,
            spec,
            network,
        })
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The architecture.
    pub fn spec(&self) -> &CnnSpec {
        &self.spec
    }

    /// One row of class scores per image (one image per row).
    ///
    /// # Errors
    ///
    /// If the images have another number of pixels.
    pub fn scores(&self, images: &Tensor) -> Result<Tensor, NnError> {
        Ok(self.forward(&Var::constant(images.clone()))?.value())
    }

    /// The label with the largest score for each image.
    ///
    /// # Errors
    ///
    /// As [`ImageModel::scores`].
    pub fn predict(&self, images: &Tensor) -> Result<Vec<usize>, NnError> {
        predictions(&self.scores(images)?)
    }

    /// The file's bytes.
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let mut writer = Writer::new(Kind::Image);
        write_classes(&mut writer, &self.classes)?;
        writer.size("image rows", self.spec.height)?;
        writer.size("image columns", self.spec.width)?;
        writer.size("layers", self.spec.layers.len())?;
        for layer in &self.spec.layers {
            let (tag, sizes) = match *layer {
                CnnLayer::Conv {
                    size,
                    step,
                    padding,
                    filters,
                } => (1, vec![size, step, padding, filters]),
                CnnLayer::Relu => (2, vec![]),
                CnnLayer::AvgPool { size, step } => (3, vec![size, step]),
                CnnLayer::GlobalAvgPool => (4, vec![]),
                CnnLayer::Linear { outputs } => (5, vec![outputs]),
            };
            writer.u8(tag);
            for value in sizes {
                writer.size("a layer size", value)?;
            }
        }
        writer.parameters(&self.network.parameters())?;
        Ok(writer.finish())
    }

    /// Reads and checks an image-model file.
    ///
    /// # Errors
    ///
    /// Any [`ArchiveError`]. The description is checked, and the parameter
    /// bytes counted, before any layer is built.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let mut reader = Reader::new(bytes, Kind::Image)?;
        let classes = read_classes(&mut reader)?;
        let height = reader.size("image rows", MAX_SIDE)?;
        let width = reader.size("image columns", MAX_SIDE)?;
        let count = reader.size("layers", MAX_LAYERS)?;
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let tag = reader.u8()?;
            let mut size = || reader.size("a layer size", MAX_PARAMETERS);
            layers.push(match tag {
                1 => CnnLayer::Conv {
                    size: size()?,
                    step: size()?,
                    padding: size()?,
                    filters: size()?,
                },
                2 => CnnLayer::Relu,
                3 => CnnLayer::AvgPool {
                    size: size()?,
                    step: size()?,
                },
                4 => CnnLayer::GlobalAvgPool,
                5 => CnnLayer::Linear { outputs: size()? },
                _ => return Err(ArchiveError::Invalid(format!("unknown layer tag {tag}"))),
            });
        }
        let spec = CnnSpec {
            height,
            width,
            layers,
        };
        let needed = spec.parameter_count()?.saturating_mul(8);
        if reader.remaining() < needed {
            return Err(ArchiveError::Truncated);
        }
        // The weights drawn here are all replaced by the stored ones.
        let model = Self::new(spec, classes, &mut Random::new(0))?;
        reader.parameters(&model.network.parameters())?;
        reader.finish()?;
        Ok(model)
    }
}

impl Layer for ImageModel {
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
