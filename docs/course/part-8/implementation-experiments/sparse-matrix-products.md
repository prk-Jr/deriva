---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: Sparse Tensors
    link: /course/part-8/advanced-theory/sparse-tensors
  - text: Matrix Multiplication
    link: /course/part-3/theory/08-matrix-multiplication
  - text: Designing Experiments
    link: /course/part-8/research-foundations/designing-experiments
companions:
  - text: Sparse Tensors
    link: /course/part-8/advanced-theory/sparse-tensors
  - text: Matrix Multiplication (implementation)
    link: /course/part-3/implementation/05-matrix-multiplication
---

# Sparse Matrix Products

<LessonMeta />

[Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors) described compressed sparse row (CSR) storage on paper. This experiment builds it: a validated `Csr` type, a CSR × dense product, and a comparison with Part III's dense `Tensor::matmul` on generated matrices from empty to completely full. The comparison asks for the same bits, not for "close". Time is measured separately, in release mode, and reported as an observation about one machine.

The experiment adds no dependency and changes no existing file. It adds one shared module, one example and one integration test to `crates/deriva-engine`.

## Learning objective {#sparse-objective}

Implement CSR storage with every rule from the theory page checked, show that skipping implicit zeros reproduces the dense product bit for bit when the addition order is kept, and measure how storage, work and time change with density.

## Question and prediction {#sparse-question}

**Question.** For a $64 \times 256$ matrix $A$ at densities from 0 to 1 and a dense $256 \times 64$ matrix $B$, does a CSR product give exactly the bits of `Tensor::matmul`? At which density does CSR stop saving bytes, and how does its time compare with the dense product?

**Prediction.** Work these out from the theory before you run the example; the recorded run below checks them.

- *Bits.* `Tensor::matmul` computes each output as a sum over $p$ in increasing order, starting from `0.0` ([six loop orders](/course/part-3/theory/08-matrix-multiplication#loop-orders); Part III uses i, p, j). A CSR row visits its stored columns in increasing order too, so it adds the same non-zero terms in the same order. The skipped terms are $0 \times b_{pj}$, which are $\pm 0$, and adding $\pm 0$ to a running sum leaves it unchanged (a sum that starts at $+0$ never becomes $-0$ by adding finite terms under round-to-nearest). Prediction: identical bits at every density, *provided $B$ is finite*: with an infinity in $B$, the dense product computes $0 \times \infty = \text{NaN}$ where CSR computes nothing ([the contract](/course/part-8/advanced-theory/sparse-tensors#sparse-contract)).
- *Bytes.* With 8-byte values, 4-byte column indexes and 4-byte offsets, CSR uses $12k + 4(m+1)$ bytes for $k$ stored entries, against $8mn$ dense ([storage estimate](/course/part-8/advanced-theory/sparse-tensors#csr-example)). Equal when $k \approx \tfrac{2}{3}mn$: CSR should lose at density 1.0 and win at 0.5.
- *Time.* Multiply-adds fall in proportion to density. Prediction: CSR faster at low density, slower than dense at density 1.0, because it does the same arithmetic plus index reads ([when sparse execution helps](/course/part-8/advanced-theory/sparse-tensors#sparse-tradeoffs)).

## Method {#sparse-method}

Fixed in the code, and not tuned after looking at the results:

1. Generate $B$ once, all entries uniform in $[-1, 1)$, from `Random::new(2024)`. Then, from the same generator, generate one $A$ per target density $0, 0.01, 0.05, 0.1, 0.25, 0.5, 1$: each entry is kept with that probability and otherwise zero. The values use many significant bits, so almost every product and sum rounds.
2. For each $A$: convert to CSR, multiply, and compare with `A.matmul(&B)` using `f64::to_bits` on every entry. Also convert back to dense and compare with $A$.
3. Print the stored count, the CSR and dense byte counts, and the multiply-add counts $k \cdot 64$ and $64 \cdot 256 \cdot 64$. These are exact and go in the checked output.
4. Only with the argument `time`, time the dense product, the CSR product and the conversion: one warm-up, then 15 runs each, reporting median, minimum and maximum. The code does not check the build profile, so it is your job to run the timing only with `--release`; a debug build's times measure unoptimized code. Run the whole program three times. Times never go in a checked output block. [Reproducible measurements](/course/part-8/research-foundations/reproducible-measurements#record-what-ran)

## What you will build {#sparse-build}

```text
crates/deriva-engine/
  examples/support/csr.rs   the Csr type, its checks and its product (shared)
  examples/csr_matmul.rs    the comparison, with optional timing
  tests/csr.rs              validation, conversion and bit-exact products
```

**Overview only:**

```rust
impl Csr {
    pub fn new(rows: usize, cols: usize, values: Vec<f64>, columns: Vec<u32>, offsets: Vec<u32>) -> Result<Csr, CsrError>;
    pub fn from_dense(dense: &Tensor) -> Result<Csr, CsrError>;
    pub fn matmul(&self, dense: &Tensor) -> Result<Tensor, CsrError>;
    pub fn to_dense(&self) -> Tensor;
    pub fn stored(&self) -> usize;
    pub fn bytes(&self) -> usize;
}
pub fn random_matrix(rows: usize, cols: usize, density: f64, random: &mut Random) -> Tensor;
pub fn same_bits(a: &Tensor, b: &Tensor) -> bool;
```

## Step 1 — The CSR type {#sparse-support}

`Csr::new` is the only way to build the type, and it checks every rule from [the theory page](/course/part-8/advanced-theory/sparse-tensors#sparse-contract) before storing anything: one more offset than rows, first offset 0 and last equal to the value count, offsets that never decrease, as many column indexes as values, columns in range, and strictly increasing columns within a row (so a duplicate coordinate is rejected rather than silently merged). Explicitly stored zeros are allowed, as the theory page notes formats may permit. Because the checks run in that order, every slice taken afterwards is in bounds.

`matmul` rejects a non-finite dense operand. That is the contract choice from the theory page: skipping an implicit zero would hide a `0 × inf` or `0 × NaN` that the dense product turns into NaN, so the CSR product refuses to answer instead of answering differently.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Vec<u32>` for columns and offsets | Four-byte indexes, as in the theory page's byte count. `u32::try_from` turns a matrix too large for them into `TooLarge` instead of a silent wrap. | [Storage estimate](/course/part-8/advanced-theory/sparse-tensors#csr-example), [checked arithmetic](/glossary/a-c#checked-arithmetic) |
| `windows(2)` with `position` and `any` | Compare each offset with the next, and each column with the next inside a row, without index arithmetic. | [Iterators](/course/part-3/theory/06-element-wise-operations#iterators) |
| `offsets[row] as usize..offsets[row + 1] as usize` | The stored entries row `row` owns. An empty row has equal ends and contributes nothing. | [Reading CSR](/course/part-8/advanced-theory/sparse-tensors#csr-example) |
| `chunks_exact_mut(n)` and `zip` | One output row at a time, adding `a × B[column, ..]` element by element, in the same p-then-j order as Part III. | [Loops without indices](/course/part-3/theory/08-matrix-multiplication#chunks) |
| `let &[rows, cols] = dense.shape() else { … }` | Accept only rank 2, and name the two sizes in one step. | [Rust building blocks](/course/theory/08-rust-building-blocks) |
| `f64::to_bits` in `same_bits` | Compare bit patterns, so `0.0` and `-0.0`, or two values one unit in the last place apart, count as different. | [Rust byte encoding](/course/part-7/theory/08-serialization#rust-encoding) |
| `Random::uniform` | Part IV's seeded generator. `uniform` uses only integer operations and one division, so the generated matrices are the same on every platform. | [Reproducibility](/course/part-4/theory/07-training-and-evaluation#reproducibility) |
| `#[derive(PartialEq)]` on `Csr` and `CsrError` | Tests compare whole matrices and whole errors, including the row a problem was found in. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |

**Alternatives not chosen.**

- *`usize` indexes.* Simpler, with no conversion, but 8 bytes each on a 64-bit machine. The byte counts would no longer match the theory page, and the point of the format is fewer bytes.
- *Merging duplicate coordinates.* Some libraries add duplicates together. That needs a declared addition order and hides a likely mistake in whoever built the arrays. Rejecting them keeps the format unambiguous.
- *Defining how omitted terms propagate NaN.* The other contract the theory page allows. It would need a scan of each column of $B$ that meets an implicit zero, which costs as much as the dense product. Rejecting non-finite operands is cheap and keeps the bitwise claim true.
- *A sparse `Var` with gradients.* The forward product is enough to test the representation. Which zeros may become non-zero during training is a separate design question ([the theory page](/course/part-8/advanced-theory/sparse-tensors#sparse-contract)).

::: code-group

```rust [crates/deriva-engine/examples/support/csr.rs]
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
```

:::

## Step 2 — Test the rules {#sparse-tests}

The tests use the theory page's $3 \times 4$ matrix with an empty middle row, so the arrays `values = [2, 3, 4]`, `columns = [1, 0, 2]`, `offsets = [0, 1, 1, 3]`, the 52 bytes and the product $(4, 0, 15)$ come straight from the page. They then check:

- bit-identical products against `Tensor::matmul` at five densities, with odd sizes (17 × 23 times 23 × 11);
- every rejection: offset count, ends, a decreasing offset (with the row reported), column count, a column out of range, duplicate and descending columns, non-finite stored values, non-finite dense operands where they meet only an implicit zero, wrong ranks and inner sizes;
- `-0.0` is not stored, explicit zeros are kept, zero-sized shapes behave like the dense definition, and `same_bits` tells `0.0` from `-0.0`.

::: code-group

```rust [crates/deriva-engine/tests/csr.rs]
//! CSR storage: validation, conversion and the product with a dense matrix.

#[path = "../examples/support/csr.rs"]
mod csr;

use csr::{Csr, CsrError};
use deriva_nn::Random;
use deriva_tensor::Tensor;

/// The matrix of the Sparse Tensors theory page, with an empty middle row.
fn theory_matrix() -> Tensor {
    let values = vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    Tensor::from_vec(values, &[3, 4]).unwrap()
}

#[test]
fn the_theory_example_has_the_arrays_and_bytes_on_the_page() {
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let expected = Csr::new(3, 4, vec![2.0, 3.0, 4.0], vec![1, 0, 2], vec![0, 1, 1, 3]).unwrap();
    assert_eq!(a, expected);
    assert_eq!(a.shape(), [3, 4]);
    assert_eq!(a.stored(), 3);
    assert_eq!(a.bytes(), 52);
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[4, 1]).unwrap();
    assert_eq!(a.matmul(&x).unwrap().to_vec(), [4.0, 0.0, 15.0]);
    assert_eq!(a.to_dense(), theory_matrix());
}

#[test]
fn products_match_the_dense_result_bit_for_bit() {
    let mut random = Random::new(5);
    for density in [0.0, 0.03, 0.3, 0.9, 1.0] {
        let sparse = csr::random_matrix(17, 23, density, &mut random);
        let dense = csr::random_matrix(23, 11, 1.0, &mut random);
        let a = Csr::from_dense(&sparse).unwrap();
        let product = a.matmul(&dense).unwrap();
        assert!(csr::same_bits(&product, &sparse.matmul(&dense).unwrap()));
        assert_eq!(a.to_dense(), sparse);
    }
}

#[test]
fn a_dense_row_of_all_values_counts_every_entry() {
    let mut random = Random::new(9);
    let full = csr::random_matrix(4, 6, 1.0, &mut random);
    let a = Csr::from_dense(&full).unwrap();
    assert_eq!(a.stored(), 24);
    assert_eq!(a.bytes(), 12 * 24 + 4 * 5);
}

#[test]
fn negative_zero_is_not_stored_and_explicit_zeros_are_kept() {
    let dense = Tensor::from_vec(vec![-0.0, 1.0], &[1, 2]).unwrap();
    assert_eq!(Csr::from_dense(&dense).unwrap().stored(), 1);
    let explicit = Csr::new(1, 2, vec![0.0, 1.0], vec![0, 1], vec![0, 2]).unwrap();
    assert_eq!(explicit.stored(), 2);
    assert_eq!(explicit.to_dense().to_vec(), [0.0, 1.0]);
}

#[test]
fn zero_sized_shapes_follow_the_dense_definition() {
    let no_rows = Csr::from_dense(&Tensor::zeros(&[0, 3]).unwrap()).unwrap();
    let product = no_rows.matmul(&Tensor::zeros(&[3, 2]).unwrap()).unwrap();
    assert_eq!(product.shape(), [0, 2]);
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let no_columns = a.matmul(&Tensor::zeros(&[4, 0]).unwrap()).unwrap();
    assert_eq!(no_columns.shape(), [3, 0]);
    let empty_inner = Csr::new(2, 0, vec![], vec![], vec![0, 0, 0]).unwrap();
    let zeros = empty_inner
        .matmul(&Tensor::zeros(&[0, 2]).unwrap())
        .unwrap();
    assert_eq!(zeros.to_vec(), [0.0; 4]);
}

#[test]
fn rejects_malformed_offsets() {
    let new = |offsets: Vec<u32>| Csr::new(2, 3, vec![1.0, 2.0], vec![0, 1], offsets);
    let expected = CsrError::OffsetCount {
        expected: 3,
        found: 2,
    };
    assert_eq!(new(vec![0, 2]).unwrap_err(), expected);
    assert_eq!(new(vec![1, 1, 2]).unwrap_err(), CsrError::OffsetEnds);
    assert_eq!(new(vec![0, 1, 1]).unwrap_err(), CsrError::OffsetEnds);
    assert_eq!(
        Csr::new(2, 3, vec![1.0, 2.0], vec![0, 1], vec![0, 3, 2]).unwrap_err(),
        CsrError::DecreasingOffsets { row: 1 }
    );
    let three = Csr::new(3, 3, vec![1.0, 2.0], vec![0, 1], vec![0, 0, 3, 2]);
    assert_eq!(three.unwrap_err(), CsrError::DecreasingOffsets { row: 2 });
}

#[test]
fn rejects_bad_columns() {
    let counts = Csr::new(1, 3, vec![1.0, 2.0], vec![0], vec![0, 2]).unwrap_err();
    let expected = CsrError::ColumnCount {
        values: 2,
        columns: 1,
    };
    assert_eq!(counts, expected);
    let range = Csr::new(2, 3, vec![1.0, 2.0], vec![0, 3], vec![0, 1, 2]).unwrap_err();
    assert_eq!(range, CsrError::ColumnOutOfRange { row: 1, column: 3 });
    let duplicate = Csr::new(1, 3, vec![1.0, 2.0], vec![1, 1], vec![0, 2]).unwrap_err();
    assert_eq!(duplicate, CsrError::UnsortedColumns { row: 0 });
    let descending = Csr::new(1, 3, vec![1.0, 2.0], vec![2, 0], vec![0, 2]).unwrap_err();
    assert_eq!(descending, CsrError::UnsortedColumns { row: 0 });
    // Strictly increasing columns in different rows may repeat.
    assert!(Csr::new(2, 3, vec![1.0, 2.0], vec![1, 1], vec![0, 1, 2]).is_ok());
}

#[test]
fn rejects_non_finite_values_and_operands() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let stored = Csr::new(1, 2, vec![bad], vec![0], vec![0, 1]).unwrap_err();
        assert_eq!(stored, CsrError::NotFinite);
        let dense = Tensor::from_vec(vec![bad, 1.0], &[1, 2]).unwrap();
        assert_eq!(Csr::from_dense(&dense).unwrap_err(), CsrError::NotFinite);
        // Row 1 of the operand meets only an implicit zero of `a`; the dense
        // product would give NaN there, so the sparse one must not answer.
        let a = Csr::from_dense(&Tensor::from_vec(vec![1.0, 0.0], &[1, 2]).unwrap()).unwrap();
        let operand = Tensor::from_vec(vec![1.0, bad], &[2, 1]).unwrap();
        assert!(a.matmul(&operand).is_err());
        assert_eq!(a.matmul(&operand).unwrap_err(), CsrError::NotFinite);
    }
}

#[test]
fn rejects_wrong_ranks_and_inner_sizes() {
    let a = Csr::from_dense(&theory_matrix()).unwrap();
    let wrong = a.matmul(&Tensor::zeros(&[3, 2]).unwrap()).unwrap_err();
    assert_eq!(wrong, CsrError::Shape { left: 4, right: 3 });
    let vector = a.matmul(&Tensor::zeros(&[4]).unwrap()).unwrap_err();
    assert_eq!(vector, CsrError::NotAMatrix { rank: 1 });
    let cube = Csr::from_dense(&Tensor::zeros(&[1, 1, 1]).unwrap()).unwrap_err();
    assert_eq!(cube, CsrError::NotAMatrix { rank: 3 });
}

#[test]
fn errors_explain_themselves() {
    let error = CsrError::ColumnOutOfRange { row: 1, column: 3 };
    assert_eq!(error.to_string(), "row 1: column 3 is out of range");
    let error = CsrError::Shape { left: 4, right: 3 };
    assert_eq!(error.to_string(), "inner sizes differ: 4 columns, 3 rows");
}

#[test]
fn same_bits_distinguishes_signed_zeros_and_shapes() {
    let positive = Tensor::from_vec(vec![0.0], &[1, 1]).unwrap();
    let negative = Tensor::from_vec(vec![-0.0], &[1, 1]).unwrap();
    assert!(!csr::same_bits(&positive, &negative));
    assert!(!csr::same_bits(&positive, &Tensor::zeros(&[1]).unwrap()));
    assert!(csr::same_bits(&positive, &positive.clone()));
}

#[test]
fn random_matrices_have_roughly_the_requested_density() {
    let mut random = Random::new(1);
    let stored = |t: &Tensor| t.iter().filter(|v| *v != 0.0).count();
    assert_eq!(stored(&csr::random_matrix(50, 40, 0.0, &mut random)), 0);
    assert_eq!(stored(&csr::random_matrix(50, 40, 1.0, &mut random)), 2000);
    let quarter = stored(&csr::random_matrix(50, 40, 0.25, &mut random));
    assert!((400..600).contains(&quarter), "{quarter}");
    let values = csr::random_matrix(50, 40, 1.0, &mut random);
    assert!(values.iter().all(|v| (-1.0..1.0).contains(&v)));
}
```

:::

```bash
cargo test -p deriva-engine --test csr
```

All 12 tests pass.

## Step 3 — Compare with the dense product {#sparse-run}

| Primitive | Why here |
| --- | --- |
| `env::args().nth(1).as_deref()` and a `match` | No argument checks correctness; `time` adds timing; anything else is an error with exit code 2, not a silent default. |
| `std::time::Instant`, `elapsed().as_secs_f64()` | A monotonic clock for each run. [Benchmark](/glossary/a-c#benchmark) |
| `std::hint::black_box` | Keeps the compiler from discarding a product whose result is never read. |
| `sort_by(f64::total_cmp)` | Sorts samples to read the median, minimum and maximum; `total_cmp` gives a total order without `unwrap` on a comparison. |

::: code-group

```rust [crates/deriva-engine/examples/csr_matmul.rs]
//! Compares a CSR × dense product with the dense `Tensor::matmul` result.
//!
//! `cargo run --example csr_matmul` checks correctness and counts storage and
//! work. `cargo run --release --example csr_matmul -- time` also measures
//! time; those numbers depend on the machine and are not part of the check.

#[path = "support/csr.rs"]
mod csr;

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;
use std::{env, process};

use csr::Csr;
use deriva_nn::Random;
use deriva_tensor::Tensor;

const ROWS: usize = 64;
const INNER: usize = 256;
const COLS: usize = 64;
const SEED: u64 = 2024;
const DENSITIES: [f64; 7] = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0];
const SAMPLES: usize = 15;

/// Median, minimum and maximum of one operation's run time in microseconds.
fn time(mut run: impl FnMut()) -> [f64; 3] {
    run(); // warm-up
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    [samples[SAMPLES / 2], samples[0], samples[SAMPLES - 1]]
}

fn check(density: f64, sparse: &Tensor, dense: &Tensor) -> Result<(), Box<dyn Error>> {
    let a = Csr::from_dense(sparse)?;
    let reference = sparse.matmul(dense)?;
    let product = a.matmul(dense)?;
    let stored = a.stored();
    let [rows, inner] = a.shape();
    println!(
        "{density:>7.2} {:>7.4} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>10}",
        stored as f64 / (rows * inner) as f64,
        stored,
        a.bytes(),
        8 * rows * inner,
        stored * COLS,
        rows * inner * COLS,
        csr::same_bits(&product, &reference),
        a.to_dense() == *sparse,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let timing = match env::args().nth(1).as_deref() {
        None => false,
        Some("time") => true,
        Some(other) => {
            eprintln!("unknown argument {other:?}; the only option is \"time\"");
            process::exit(2);
        }
    };
    let mut random = Random::new(SEED);
    let dense = csr::random_matrix(INNER, COLS, 1.0, &mut random);
    println!("A: [{ROWS}, {INNER}] at each density, B: dense [{INNER}, {COLS}], seed {SEED}");
    println!(
        "{:>7} {:>7} {:>6} {:>7} {:>7} {:>8} {:>9} {:>9} {:>10}",
        "target",
        "actual",
        "stored",
        "CSR B",
        "dense B",
        "CSR mul",
        "dense mul",
        "same bits",
        "round trip"
    );
    let mut cases = Vec::new();
    for density in DENSITIES {
        let sparse = csr::random_matrix(ROWS, INNER, density, &mut random);
        check(density, &sparse, &dense)?;
        cases.push((density, sparse));
    }
    if timing {
        println!("time in microseconds: median [min, max] of {SAMPLES} runs");
        for (density, sparse) in &cases {
            let a = Csr::from_dense(sparse)?;
            let dense_time = time(|| drop(black_box(sparse.matmul(&dense))));
            let csr_time = time(|| drop(black_box(a.matmul(&dense))));
            let convert = time(|| drop(black_box(Csr::from_dense(sparse))));
            println!(
                "{density:>5.2}: dense {:>8.1} [{:.1}, {:.1}]  csr {:>8.1} [{:.1}, {:.1}]  convert {:>7.1}",
                dense_time[0],
                dense_time[1],
                dense_time[2],
                csr_time[0],
                csr_time[1],
                csr_time[2],
                convert[0]
            );
        }
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example csr_matmul
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example csr_matmul]
A: [64, 256] at each density, B: dense [256, 64], seed 2024
 target  actual stored   CSR B dense B  CSR mul dense mul same bits round trip
   0.00  0.0000      0     260  131072        0   1048576      true       true
   0.01  0.0098    160    2180  131072    10240   1048576      true       true
   0.05  0.0526    861   10592  131072    55104   1048576      true       true
   0.10  0.1031   1689   20528  131072   108096   1048576      true       true
   0.25  0.2499   4095   49400  131072   262080   1048576      true       true
   0.50  0.5060   8290   99740  131072   530560   1048576      true       true
   1.00  1.0000  16384  196868  131072  1048576   1048576      true       true
```

:::

Columns: target and actual density, stored entries $k$, CSR bytes $12k + 4 \cdot 65$, dense bytes $8 \cdot 64 \cdot 256$, multiply-adds of each product, whether the two products have identical bits, and whether converting back gives $A$.

## Record time separately {#sparse-measure}

```bash
cargo run --quiet --release -p deriva-engine --example csr_matmul -- time
```

Measured on Apple M3, macOS 27.2.1, Rust 1.99.1, in three separate runs; your numbers will differ. Each cell is the median of 15 runs in microseconds, with the three processes' medians separated by slashes. For the two products, every minimum and maximum lay within 13 percent of its process's median; conversion was printed as a median only. The machine was a shared laptop, not an isolated benchmark host.

```text
density  dense product        CSR product          conversion to CSR
 0.00    136.6 / 125.5 / 142.0    8.5 /   7.8 /   8.8    9.3 /  8.2 /  9.3
 0.01    136.9 / 125.9 / 126.0    9.8 /   9.1 /   9.0   11.1 / 10.3 / 10.4
 0.05    138.1 / 125.5 / 125.8   17.2 /  15.5 /  15.4   12.8 / 11.0 / 11.1
 0.10    142.8 / 142.0 / 136.5   25.4 /  25.5 /  24.8   14.0 / 13.9 / 13.6
 0.25    142.4 / 142.2 / 137.3   45.6 /  46.1 /  44.0   19.8 / 19.8 / 19.0
 0.50    142.3 / 142.5 / 136.6   85.8 /  83.1 /  79.8   35.0 / 33.4 / 32.6
 1.00    148.6 / 136.8 / 136.8  167.1 / 147.0 / 146.4   42.1 / 36.8 / 37.0
```

## Read the result {#sparse-read}

- **Bits.** Identical at every density, as the argument above says. The claim rests on the addition order, not on luck: the integration test also checks it on other sizes and seeds, and Experiment 2 below shows what breaks it.
- **Bytes.** CSR is smaller up to density 0.5 (99,740 against 131,072 bytes) and larger when full (196,868), matching the $\tfrac{2}{3}$ crossover. At density 0 it still stores 65 offsets: 260 bytes.
- **Work.** Multiply-adds are exactly $64k$, from 0 to the dense 1,048,576.
- **Time.** On this machine the dense product took about 125 to 149 µs whatever the density, because it does the same work for zeros. The CSR product grew roughly in proportion to the stored entries, was 8 to 16 times faster at densities up to 0.05, and was slower than dense at density 1.0 in all three runs (146 to 167 µs). At density 0 it still took about 8 µs: `to_vec` copies $B$, every entry is checked for finiteness and the output is allocated. Converting a dense matrix to CSR cost 7 to 28 percent of a dense product at the densities measured, so a matrix used once, and converted first, loses part of its advantage.

## Threats to validity {#sparse-threats}

- **One pattern.** Entries are kept independently, so rows have similar lengths. Real sparse matrices often have a few long rows, or clustered blocks, which change both cache behaviour and how work splits across threads ([the theory page](/course/part-8/advanced-theory/sparse-tensors#sparse-tradeoffs)). The timing says nothing about those.
- **Both products copy.** `Tensor::matmul` copies both operands with `to_vec` and CSR copies $B$. A library that borrows contiguous storage would shift every number, most at low density.
- **One shape, one machine, sequential code.** The dense side is Part III's simple loop, not the Part V packed kernels; against those the time crossover would probably move to a lower density (not measured; Experiment 4). Times are medians from one shared laptop, with no significance claim.
- **The bitwise claim has conditions.** It holds for finite operands, with columns visited in increasing order and the sum started at `+0.0`. Change any of those and only closeness can be expected.

## Experiments {#sparse-experiments}

1. **Predict, then measure, the crossover.** From the table, at which density does the CSR product take as long as the dense one on your machine? Add densities 0.6, 0.7, 0.8 and 0.9 to `DENSITIES` and find out. Is it the same density at which bytes cross?
2. **Break the bits on purpose.** In `Csr::matmul`, visit each row's stored entries in reverse (`(start..end).rev()`). Predict which densities still give `same bits: true`, run the example, and explain the result with the addition order. Then undo the change. (One test fails; which?)
3. **Uneven rows.** Write a generator that puts half of all stored entries in the first row. Keep the count the same and compare times. Which product is affected?
4. **Against the Part V kernel.** Time `deriva_cpu::matmul::matmul_with(Method::Packed, …)` on the same dense pair. Where does the crossover move?

## Common mistakes {#sparse-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| Using `<` instead of `<=` in the column check, so duplicate columns pass | `rejects_bad_columns` fails: a row with columns `[1, 1]` is accepted | Columns inside a row must be *strictly* increasing. |
| Checking `value != 0.0` with `to_bits() != 0` instead | `-0.0` is stored; `negative_zero_is_not_stored_and_explicit_zeros_are_kept` fails | `-0.0 == 0.0` is true in IEEE 754; compare values, not bits, when deciding what is zero. |
| Comparing the products with a tolerance | Passes even after Experiment 2's reversal | The claim is about bits; use `same_bits`. |
| Timing a debug build | Times that describe unoptimized code, not the algorithm | Time only with `--release`; keep correctness runs in the default profile. |

## Completion criteria {#sparse-completion}

- [ ] `cargo test -p deriva-engine --test csr` passes all 12 tests.
- [ ] My run prints the output above, with `true` in both last columns of every row.
- [ ] I can explain why the CSR and dense products have identical bits, and name three changes that would break that.
- [ ] I can compute the byte crossover density for this layout.
- [ ] I have recorded my own timing runs with the machine, compiler and spread, separately from the checked output.

## Next {#sparse-next}

Return to [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors) and check its storage and scheduling answers against your byte counts and Experiment 3, or continue with the other [Part VIII experiments](/course/part-8/implementation-experiments/iris-capstone).
