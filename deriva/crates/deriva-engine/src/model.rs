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
