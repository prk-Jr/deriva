//! Compressed sparse row (CSR) matrices and their product with a dense matrix.
//!
//! Shared by the `csr_matmul` example and `tests/csr.rs`.

use std::error::Error;
use std::fmt;

use deriva_nn::Random;
use deriva_tensor::Tensor;

/// Why a CSR matrix or a product could not be built.
#[derive(Debug, PartialEq)]
pub enum CsrError {
    /// The dense input is not a matrix (rank 2).
    NotAMatrix {
        /// The rank found.
        rank: usize,
    },
    /// The offsets array does not have one entry more than there are rows.
    OffsetCount {
        /// Entries expected: rows + 1.
        expected: usize,
        /// Entries found.
        found: usize,
    },
    /// The first offset is not 0 or the last is not the number of values.
    OffsetEnds,
    /// An offset is smaller than the one before it.
    DecreasingOffsets {
        /// The row whose end lies before its start.
        row: usize,
    },
    /// The values and column indexes have different lengths.
    ColumnCount {
        /// Number of values.
        values: usize,
        /// Number of column indexes.
        columns: usize,
    },
    /// A column index is not below the column count.
    ColumnOutOfRange {
        /// The row holding the entry.
        row: usize,
        /// The column index found.
        column: u32,
    },
    /// Within a row, a column index is not larger than the one before it.
    UnsortedColumns {
        /// The row holding the entries.
        row: usize,
    },
    /// A size or index does not fit in 32 bits.
    TooLarge,
    /// A stored value or a dense operand entry is NaN or infinite.
    NotFinite,
    /// The inner sizes of a product disagree.
    Shape {
        /// Columns of the sparse matrix.
        left: usize,
        /// Rows of the dense matrix.
        right: usize,
    },
}

impl fmt::Display for CsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAMatrix { rank } => write!(f, "expected a matrix, found rank {rank}"),
            Self::OffsetCount { expected, found } => {
                write!(f, "expected {expected} offsets, found {found}")
            }
            Self::OffsetEnds => f.write_str("offsets must start at 0 and end at the value count"),
            Self::DecreasingOffsets { row } => write!(f, "row {row}: offsets decrease"),
            Self::ColumnCount { values, columns } => {
                write!(f, "{values} values but {columns} column indexes")
            }
            Self::ColumnOutOfRange { row, column } => {
                write!(f, "row {row}: column {column} is out of range")
            }
            Self::UnsortedColumns { row } => {
                write!(f, "row {row}: columns are not strictly increasing")
            }
            Self::TooLarge => f.write_str("a size does not fit in 32 bits"),
            Self::NotFinite => f.write_str("a value is not finite"),
            Self::Shape { left, right } => {
                write!(f, "inner sizes differ: {left} columns, {right} rows")
            }
        }
    }
}

impl Error for CsrError {}

/// A matrix that stores only selected entries, grouped by row.
///
/// Row `i` owns the stored entries `offsets[i]..offsets[i + 1]`; within a row,
/// columns are strictly increasing. Every other entry is an implicit zero.
#[derive(Debug, Clone, PartialEq)]
pub struct Csr {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
    columns: Vec<u32>,
    offsets: Vec<u32>,
}

impl Csr {
    /// Checks the three arrays and builds the matrix.
    ///
    /// Explicitly stored zeros are allowed; duplicate columns are not.
    ///
    /// # Errors
    ///
    /// The first violated rule, checked in the order of [`CsrError`]'s
    /// offset, column and value variants.
    pub fn new(
        rows: usize,
        cols: usize,
        values: Vec<f64>,
        columns: Vec<u32>,
        offsets: Vec<u32>,
    ) -> Result<Self, CsrError> {
        if u32::try_from(cols).is_err() || u32::try_from(values.len()).is_err() {
            return Err(CsrError::TooLarge);
        }
        let expected = rows.checked_add(1).ok_or(CsrError::TooLarge)?;
        if offsets.len() != expected {
            let found = offsets.len();
            return Err(CsrError::OffsetCount { expected, found });
        }
        if offsets[0] != 0 || offsets[rows] as usize != values.len() {
            return Err(CsrError::OffsetEnds);
        }
        if let Some(row) = offsets.windows(2).position(|pair| pair[1] < pair[0]) {
            return Err(CsrError::DecreasingOffsets { row });
        }
        if columns.len() != values.len() {
            return Err(CsrError::ColumnCount {
                values: values.len(),
                columns: columns.len(),
            });
        }
        for row in 0..rows {
            let owned = &columns[offsets[row] as usize..offsets[row + 1] as usize];
            if let Some(&column) = owned.iter().find(|&&c| c as usize >= cols) {
                return Err(CsrError::ColumnOutOfRange { row, column });
            }
            if owned.windows(2).any(|pair| pair[1] <= pair[0]) {
                return Err(CsrError::UnsortedColumns { row });
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(CsrError::NotFinite);
        }
        Ok(Self {
            rows,
            cols,
            values,
            columns,
            offsets,
        })
    }

    /// Stores every entry of a dense matrix that is not zero (`-0.0` counts
    /// as zero).
    ///
    /// # Errors
    ///
    /// If the tensor is not a matrix, holds a non-finite value or is too large
    /// for 32-bit indexes.
    pub fn from_dense(dense: &Tensor) -> Result<Self, CsrError> {
        let &[rows, cols] = dense.shape() else {
            return Err(CsrError::NotAMatrix { rank: dense.rank() });
        };
        let mut values = Vec::new();
        let mut columns = Vec::new();
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        let data = dense.to_vec();
        for row in 0..rows {
            for (column, &value) in data[row * cols..(row + 1) * cols].iter().enumerate() {
                if value != 0.0 {
                    values.push(value);
                    columns.push(u32::try_from(column).map_err(|_| CsrError::TooLarge)?);
                }
            }
            offsets.push(u32::try_from(values.len()).map_err(|_| CsrError::TooLarge)?);
        }
        Self::new(rows, cols, values, columns, offsets)
    }

    /// The `[rows, cols]` shape.
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// How many entries are stored, explicit zeros included.
    pub fn stored(&self) -> usize {
        self.values.len()
    }

    /// Bytes of the three arrays: 8 per value, 4 per column index, 4 per
    /// offset. Shapes, allocation overhead and padding are not counted.
    pub fn bytes(&self) -> usize {
        12 * self.values.len() + 4 * self.offsets.len()
    }

    /// The same matrix with every implicit zero written out.
    pub fn to_dense(&self) -> Tensor {
        let mut data = vec![0.0; self.rows * self.cols];
        for row in 0..self.rows {
            for index in self.offsets[row] as usize..self.offsets[row + 1] as usize {
                data[row * self.cols + self.columns[index] as usize] = self.values[index];
            }
        }
        Tensor::from_vec(data, &[self.rows, self.cols]).expect("rows × cols values")
    }

    /// The product with a dense `[cols, n]` matrix, visiting stored entries
    /// only.
    ///
    /// For each output row it adds `value * dense[column, ..]` in increasing
    /// column order, starting from `0.0`: the order `Tensor::matmul` uses,
    /// minus the terms whose left factor is zero.
    ///
    /// # Errors
    ///
    /// If `dense` is not a matrix, its row count differs from `cols`, or it
    /// holds a non-finite value. Skipping a zero would hide `0 × inf = NaN`,
    /// so non-finite operands are rejected instead.
    pub fn matmul(&self, dense: &Tensor) -> Result<Tensor, CsrError> {
        let &[inner, n] = dense.shape() else {
            return Err(CsrError::NotAMatrix { rank: dense.rank() });
        };
        if inner != self.cols {
            return Err(CsrError::Shape {
                left: self.cols,
                right: inner,
            });
        }
        let b = dense.to_vec();
        if !b.iter().all(|v| v.is_finite()) {
            return Err(CsrError::NotFinite);
        }
        let mut c = vec![0.0; self.rows * n];
        if n > 0 {
            for (row, c_row) in c.chunks_exact_mut(n).enumerate() {
                for index in self.offsets[row] as usize..self.offsets[row + 1] as usize {
                    let a = self.values[index];
                    let start = self.columns[index] as usize * n;
                    for (c_ij, &b_pj) in c_row.iter_mut().zip(&b[start..start + n]) {
                        *c_ij += a * b_pj;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(c, &[self.rows, n]).expect("rows × n values"))
    }
}

/// A `[rows, cols]` matrix in which each entry is, independently with
/// probability `density`, a value drawn uniformly from [-1, 1) and otherwise 0.
pub fn random_matrix(rows: usize, cols: usize, density: f64, random: &mut Random) -> Tensor {
    let data = (0..rows * cols)
        .map(|_| {
            let keep = random.uniform() < density;
            let value = 2.0 * random.uniform() - 1.0;
            if keep { value } else { 0.0 }
        })
        .collect();
    Tensor::from_vec(data, &[rows, cols]).expect("rows × cols values")
}

/// True if both tensors have the same shape and every pair of values has the
/// same bits.
pub fn same_bits(a: &Tensor, b: &Tensor) -> bool {
    a.shape() == b.shape()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}
