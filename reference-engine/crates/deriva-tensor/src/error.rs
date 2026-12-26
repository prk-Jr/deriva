//! The errors every tensor operation can report.

use std::fmt;

/// Why a tensor operation could not be carried out.
///
/// Shapes are stored as `Vec<usize>` so a message can show both operands.
/// Because no variant holds an `f64`, the type can be `Eq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// The number of elements in a shape does not fit in `usize`, or that many
    /// `f64` values would not fit in one allocation.
    SizeOverflow {
        /// The shape whose product overflowed.
        shape: Vec<usize>,
    },
    /// The data does not hold exactly one value per element of the shape.
    DataLength {
        /// Elements the shape requires.
        expected: usize,
        /// Elements supplied.
        actual: usize,
    },
    /// An index or permutation has the wrong number of entries.
    RankMismatch {
        /// Entries required.
        expected: usize,
        /// Entries supplied.
        actual: usize,
    },
    /// An axis number is not smaller than the tensor's rank.
    AxisOutOfRange {
        /// The rejected axis.
        axis: usize,
        /// The tensor's rank.
        rank: usize,
    },
    /// A position along one axis lies outside it.
    IndexOutOfBounds {
        /// The axis being indexed.
        axis: usize,
        /// The rejected position.
        index: usize,
        /// The length of that axis.
        size: usize,
    },
    /// A permutation does not name every axis exactly once.
    InvalidPermutation {
        /// The rejected list of axes.
        axes: Vec<usize>,
    },
    /// A reshape would change the number of elements.
    ReshapeMismatch {
        /// The current shape.
        from: Vec<usize>,
        /// The requested shape.
        to: Vec<usize>,
    },
    /// Two operands have shapes the operation cannot combine.
    ShapeMismatch {
        /// The operation's name.
        op: &'static str,
        /// The left operand's shape.
        left: Vec<usize>,
        /// The right operand's shape.
        right: Vec<usize>,
    },
    /// A mean or maximum was requested over zero elements.
    EmptyReduction {
        /// The reduction's name.
        op: &'static str,
    },
    /// `backward` was called on a value that does not have exactly one element.
    NonScalarBackward {
        /// The shape of that value.
        shape: Vec<usize>,
    },
    /// The value of a computed (non-leaf) variable was about to be replaced.
    NotALeaf,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow { shape } => {
                write!(f, "shape {shape:?} has too many elements to store")
            }
            Self::DataLength { expected, actual } => {
                write!(f, "shape needs {expected} elements, got {actual}")
            }
            Self::RankMismatch { expected, actual } => {
                write!(f, "expected {expected} axes, got {actual}")
            }
            Self::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} does not exist in a tensor of rank {rank}")
            }
            Self::IndexOutOfBounds { axis, index, size } => {
                write!(
                    f,
                    "index {index} is out of bounds for axis {axis} of size {size}"
                )
            }
            Self::InvalidPermutation { axes } => {
                write!(f, "{axes:?} does not list every axis exactly once")
            }
            Self::ReshapeMismatch { from, to } => {
                write!(
                    f,
                    "cannot reshape {from:?} into {to:?}: element counts differ"
                )
            }
            Self::ShapeMismatch { op, left, right } => {
                write!(f, "{op}: shapes {left:?} and {right:?} are incompatible")
            }
            Self::EmptyReduction { op } => write!(f, "{op} of zero elements is undefined"),
            Self::NonScalarBackward { shape } => {
                write!(f, "backward needs a one-element value, got shape {shape:?}")
            }
            Self::NotALeaf => write!(f, "only leaf variables can be given a new value"),
        }
    }
}

impl std::error::Error for TensorError {}
