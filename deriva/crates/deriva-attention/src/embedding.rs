//! Token ids become vectors; positions become fixed patterns.

use deriva_nn::loss::one_hot;
use deriva_nn::{Init, NnError, Random};
use deriva_tensor::{Tensor, Var};

/// Rows of `matrix`, in the order given: row `k` of the result is row
/// `rows[k]` of `matrix`. Computed as a one-hot matrix times `matrix`, so the
/// gradient of each chosen row is the sum of the gradients of its copies.
///
/// # Errors
///
/// If `matrix` is not a matrix, `rows` is empty, or a row does not exist.
pub fn select_rows(matrix: &Var, rows: &[usize]) -> Result<Var, NnError> {
    let shape = matrix.shape();
    let &[count, _] = shape.as_slice() else {
        return Err(NnError::Shape {
            op: "select_rows matrix",
            expected: vec![0, 0],
            actual: shape,
        });
    };
    if rows.is_empty() {
        return Err(NnError::Zero { what: "rows" });
    }
    let chooser = Var::constant(one_hot(rows, count)?);
    Ok(chooser.matmul(matrix)?)
}

/// A table with one learned vector per token.
pub struct Embedding {
    table: Var,
}

impl Embedding {
    /// A `[vocab, dim]` table of normal random numbers with standard deviation
    /// `std`.
    ///
    /// # Errors
    ///
    /// As [`Init::sample`].
    pub fn new(vocab: usize, dim: usize, std: f64, random: &mut Random) -> Result<Self, NnError> {
        Ok(Self::from_tensor(
            Init::Normal(std).sample(vocab, dim, random)?,
        ))
    }

    /// An embedding with the given `[vocab, dim]` table.
    pub fn from_tensor(table: Tensor) -> Self {
        Self {
            table: Var::new(table),
        }
    }

    /// A handle to the table.
    pub fn table(&self) -> &Var {
        &self.table
    }

    /// One row per token: shape `[tokens.len(), dim]`.
    ///
    /// # Errors
    ///
    /// [`NnError::LabelOutOfRange`] for a token outside the vocabulary,
    /// [`NnError::Zero`] for no tokens.
    pub fn forward(&self, tokens: &[usize]) -> Result<Var, NnError> {
        select_rows(&self.table, tokens)
    }
}

/// The fixed position codes of "Attention Is All You Need": row `p`, column
/// `2i` is `sin(p / 10000^(2i / dim))` and column `2i + 1` is the cosine of
/// the same angle.
///
/// # Errors
///
/// [`NnError::Zero`] if `len` or `dim` is 0.
pub fn sinusoidal_positions(len: usize, dim: usize) -> Result<Tensor, NnError> {
    for (what, count) in [("positions", len), ("dimensions", dim)] {
        if count == 0 {
            return Err(NnError::Zero { what });
        }
    }
    let mut values = Vec::with_capacity(len * dim);
    for position in 0..len {
        for column in 0..dim {
            let pair = (column / 2) as f64;
            let frequency = 10_000_f64.powf(-2.0 * pair / dim as f64);
            let angle = position as f64 * frequency;
            values.push(if column % 2 == 0 {
                angle.sin()
            } else {
                angle.cos()
            });
        }
    }
    Ok(Tensor::from_vec(values, &[len, dim])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_is_sine_zero_cosine_one() {
        let codes = sinusoidal_positions(3, 4).unwrap();
        assert_eq!(codes.shape(), [3, 4]);
        assert_eq!(codes.to_vec()[..4], [0.0, 1.0, 0.0, 1.0]);
        // Column 0 has frequency 1: row 2 is sin(2).
        assert_eq!(codes.get(&[2, 0]).unwrap(), 2.0_f64.sin());
        // Column 3 has frequency 10000^(-1/2) = 0.01: row 1 is cos(0.01).
        assert!((codes.get(&[1, 3]).unwrap() - 0.01_f64.cos()).abs() < 1e-15);
    }

    #[test]
    fn empty_sizes_are_rejected() {
        assert_eq!(
            sinusoidal_positions(0, 4),
            Err(NnError::Zero { what: "positions" })
        );
        assert_eq!(
            sinusoidal_positions(4, 0),
            Err(NnError::Zero { what: "dimensions" })
        );
    }
}
