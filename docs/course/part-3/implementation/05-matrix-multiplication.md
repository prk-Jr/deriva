---
track: implementation
lesson: Part III · Implementation lesson 5
status: available
prerequisites:
  - text: Matrix Multiplication (theory)
    link: /course/part-3/theory/08-matrix-multiplication
  - text: Broadcasting Engine
    link: /course/part-3/implementation/04-broadcasting-engine
companions:
  - text: Matrix Multiplication (theory)
    link: /course/part-3/theory/08-matrix-multiplication
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
---

# Matrix Multiplication

<LessonMeta />

You implement the operation that does most of a network's arithmetic, check it against its algebraic laws, and prepare a timing experiment.

## Learning objective

Multiply matrices correctly for every layout and size, including zero, using a loop order that suits row-major memory.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The definition and shape rule | [Theory 8 §2](/course/part-3/theory/08-matrix-multiplication#definition) |
| The algebraic laws | [Theory 8 §3](/course/part-3/theory/08-matrix-multiplication#laws) |
| Loop orders | [Theory 8 §6](/course/part-3/theory/08-matrix-multiplication#loop-orders) |
| `chunks_exact` | [Theory 8](/course/part-3/theory/08-matrix-multiplication#chunks) |
| Cache lines | [Theory 3 §6](/course/part-3/theory/03-memory-layout-and-strides#cache) |

**Tools:** the crate from lesson 4.

## What you will build

```text
crates/deriva-tensor/
├── src/matmul.rs                       ← step 1
├── src/lib.rs                          ← step 2 (replaced)
├── tests/matmul.rs                     ← step 3
├── examples/tensor_matmul.rs           ← step 4
└── examples/tensor_layout_timing.rs    ← step 5
```

```rust
// Overview only.
a.matmul(&b)?   // [m, k] by [k, n] gives [m, n]
```

## Step 1 — The product

**Why.** One clear, correct implementation that later backends can be compared with.

| Primitive | Why here |
| --- | --- |
| Slice patterns `(&[m, k], &[inner, n])` | Check both ranks and name the sizes in one step · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `if k == inner` | A match guard for the inner sizes |
| `chunks_exact`, `chunks_exact_mut` | Rows of a flat matrix, without index arithmetic |
| `zip` | Walks rows and elements together |

**Design notes.**

- Inputs are converted with `to_vec`, which handles every layout at the cost of one copy each. That is $O(n^2)$ work next to $O(n^3)$.
- There is no "skip if `a_ip` is zero" shortcut: $0 \times \text{NaN}$ is NaN, and skipping would hide it. A test pins this down.
- Rank 2 only. Vectors can be reshaped to one row or column; batched products can be added when something needs them.

*Alternatives not chosen:* the textbook i, j, p order (slower; see the [measurements](/course/part-3/practice/experiments#loop-order)); blocking and threads (Part V); BLAS (hides the lesson); pairwise summation inside (would need the i, j, p order).

::: code-group

```rust [crates/deriva-tensor/src/matmul.rs]
//! Matrix multiplication.

use crate::shape::element_count;
use crate::{Tensor, TensorError};

impl Tensor {
    /// The matrix product of an `[m, k]` and a `[k, n]` tensor.
    ///
    /// Element `[i, j]` of the `[m, n]` result is the sum over `p` of
    /// `self[i, p] * other[p, j]`. Inputs that are not contiguous are copied.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] unless both tensors have rank 2 and the
    /// inner sizes agree, or [`TensorError::SizeOverflow`].
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        let (m, k, n) = match (self.shape(), other.shape()) {
            (&[m, k], &[inner, n]) if k == inner => (m, k, n),
            _ => {
                return Err(TensorError::ShapeMismatch {
                    op: "matmul",
                    left: self.shape.clone(),
                    right: other.shape.clone(),
                });
            }
        };
        let mut c = vec![0.0; element_count(&[m, n])?];
        // With k = 0 every sum is empty; with m = 0 or n = 0 there is no
        // result. `chunks_exact` does not accept a length of 0.
        if k > 0 && !c.is_empty() {
            multiply(&self.to_vec(), &other.to_vec(), &mut c, k, n);
        }
        Tensor::from_vec(c, &[m, n])
    }
}

/// Adds the product of row-major `a` (rows of length `k`) and `b` (rows of
/// length `n`) into `c`, in loop order i, p, j: every inner step moves by one
/// element in both `b` and `c`.
fn multiply(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                *c_ij += a_ip * b_pj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_a_known_pair() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn rejects_wrong_ranks_and_inner_sizes() {
        let a = Tensor::zeros(&[2, 3]).unwrap();
        assert!(a.matmul(&a).is_err());
        assert!(a.matmul(&Tensor::arange(3)).is_err());
        assert!(Tensor::scalar(1.0).matmul(&a).is_err());
    }

    #[test]
    fn zero_sized_matrices_follow_the_definition() {
        let product = |m, k, n| {
            let a = Tensor::zeros(&[m, k]).unwrap();
            a.matmul(&Tensor::zeros(&[k, n]).unwrap()).unwrap()
        };
        assert_eq!(product(2, 0, 3), Tensor::zeros(&[2, 3]).unwrap());
        assert_eq!(product(0, 2, 3).shape(), &[0, 3]);
        assert_eq!(product(2, 3, 0).shape(), &[2, 0]);
    }

    #[test]
    fn nan_is_not_hidden_by_a_zero() {
        let zero = Tensor::zeros(&[1, 1]).unwrap();
        let nan = Tensor::full(&[1, 1], f64::NAN).unwrap();
        assert!(zero.matmul(&nan).unwrap().item().unwrap().is_nan());
    }
}
```

:::

## Step 2 — The crate root

**Why.** Declares the module.

| Primitive | Why here |
| --- | --- |
| Doc test | Keeps the documented product correct |

*Alternative not chosen:* putting `matmul` into `ops.rs`; it is not element-wise.

::: code-group

```rust [crates/deriva-tensor/src/lib.rs]
//! # deriva-tensor
//!
//! N-dimensional `f64` tensors, built from first principles.
//!
//! ```
//! use deriva_tensor::Tensor;
//!
//! let a = Tensor::arange(6).reshape(&[2, 3])?;
//! let product = a.matmul(&a.transpose(0, 1)?)?;
//! assert_eq!(product.to_vec(), [5.0, 14.0, 14.0, 50.0]);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod broadcast;
pub mod elementwise;
pub mod error;
pub mod indexing;
pub mod matmul;
pub mod ops;
pub mod reduce;
pub mod shape;
pub mod summation;
pub mod tensor;

pub use broadcast::broadcast_shapes;
pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;
```

:::

## Step 3 — Testing with laws

**Why.** Three laws (associativity, the transpose of a product, the identity) and two comparisons with an independent version of the definition, 200 random cases each, plus one fixed counterexample to commutativity.

| Primitive | Why here |
| --- | --- |
| `select` | Extracts the row and column the definition names |
| `[(); 4].map(…)` | Builds an array of four random sizes |
| `step_by(n + 1)` | Visits the diagonal of a flat `n` by `n` matrix |

*Alternative not chosen:* comparison with another library, which would add a dependency just for tests.

::: code-group

```rust [crates/deriva-tensor/tests/matmul.rs]
//! Algebraic laws of matrix multiplication on many generated matrices.

mod support;

use deriva_tensor::Tensor;
use support::Random;

/// The definition, one element at a time.
fn by_definition(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let mut values = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let row = a.select(0, i).unwrap();
            let column = b.select(1, j).unwrap();
            assert_eq!((row.len(), column.len()), (k, k));
            values.push((&row * &column).sum());
        }
    }
    Tensor::from_vec(values, &[m, n]).unwrap()
}

fn for_many(seed: u64, mut check: impl FnMut([usize; 4], &mut Random)) {
    let mut random = Random(seed);
    for _ in 0..200 {
        let sizes = [(); 4].map(|()| random.size(5));
        check(sizes, &mut random);
    }
}

fn t(a: &Tensor) -> Tensor {
    a.transpose(0, 1).unwrap()
}

#[test]
fn agrees_with_the_definition() {
    for_many(21, |[m, k, n, _], random| {
        let (a, b) = (random.tensor(&[m, k]), random.tensor(&[k, n]));
        assert_eq!(a.matmul(&b).unwrap(), by_definition(&a, &b));
    });
}

#[test]
fn accepts_transposed_and_broadcast_views() {
    for_many(22, |[m, k, n, _], random| {
        let a = t(&random.tensor(&[k, m]));
        let b = random.tensor(&[n]).broadcast_to(&[k, n]).unwrap();
        assert_eq!(a.matmul(&b).unwrap(), by_definition(&a, &b));
    });
}

#[test]
fn is_associative() {
    for_many(23, |[m, k, n, p], random| {
        let a = random.tensor(&[m, k]);
        let b = random.tensor(&[k, n]);
        let c = random.tensor(&[n, p]);
        let left = a.matmul(&b).unwrap().matmul(&c).unwrap();
        let right = a.matmul(&b.matmul(&c).unwrap()).unwrap();
        assert_eq!(left, right);
    });
}

#[test]
fn the_transpose_of_a_product_reverses_the_factors() {
    for_many(24, |[m, k, n, _], random| {
        let (a, b) = (random.tensor(&[m, k]), random.tensor(&[k, n]));
        let left = t(&a.matmul(&b).unwrap());
        assert_eq!(left, t(&b).matmul(&t(&a)).unwrap());
    });
}

#[test]
fn the_identity_changes_nothing() {
    for_many(25, |[m, n, _, _], random| {
        let a = random.tensor(&[m, n]);
        let mut values = vec![0.0; n * n];
        values.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        let identity = Tensor::from_vec(values, &[n, n]).unwrap();
        assert_eq!(a.matmul(&identity).unwrap(), a);
    });
}

#[test]
fn does_not_commute() {
    let a = Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], &[2, 2]).unwrap();
    assert_ne!(a.matmul(&t(&a)).unwrap(), t(&a).matmul(&a).unwrap());
}
```

:::

```bash
cargo test -p deriva-tensor
```

You should see 41 unit tests, 24 integration tests (4, 7, 6 and 7) and 2 doc tests pass.

## Step 4 — The example

**Why.** Verifies the hand computation from the theory and runs a linear layer on a batch.

| Primitive | Why here |
| --- | --- |
| `&x.matmul(&w)? + &bias` | A product, then a broadcast addition · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

*Alternative not chosen:* a large example. The printed numbers can be checked on paper.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_matmul.rs]
//! Matrix multiplication, its laws, and a linear layer.
//!
//! Theory: Part III theory lesson 8.
//! Run with: `cargo run --example tensor_matmul`
//! Experiment: change the batch size and predict which shapes change.

use deriva_tensor::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])?;
    let c = a.matmul(&b)?;
    println!("A B =\n{c}");
    println!("B A =\n{}", b.matmul(&a)?);

    let left = c.transpose(0, 1)?;
    let right = b.transpose(0, 1)?.matmul(&a.transpose(0, 1)?)?;
    println!("(A B)^T == B^T A^T: {}", left == right);

    match a.matmul(&a) {
        Ok(_) => println!("unexpectedly multiplied"),
        Err(error) => println!("A A: {error}"),
    }

    // A linear layer: a batch of 4 examples, 3 inputs each, 2 outputs.
    let x = Tensor::arange(12).reshape(&[4, 3])?;
    let w = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2])?;
    let bias = Tensor::vector(&[0.5, -0.5]);
    println!("X W + b =\n{}", &x.matmul(&w)? + &bias);
    Ok(())
}
```

:::

```bash
cargo run --example tensor_matmul
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_matmul]
A B =
[[58, 64],
 [139, 154]]
B A =
[[39, 54, 69],
 [49, 68, 87],
 [59, 82, 105]]
(A B)^T == B^T A^T: true
A A: matmul: shapes [2, 3] and [2, 3] are incompatible
X W + b =
[[2.5, 2.5],
 [8.5, 8.5],
 [14.5, 14.5],
 [20.5, 20.5]]
```

:::

**How to read it.** $AB$ matches [Theory 8 §2](/course/part-3/theory/08-matrix-multiplication#definition). $BA$ exists but has another shape: multiplication does not commute. The last block is $XW + \mathbf{b}$ for four examples.

## Step 5 — The timing program

**Why.** Measures what [Theory 3](/course/part-3/theory/03-memory-layout-and-strides#cache) and [Theory 8](/course/part-3/theory/08-matrix-multiplication#loop-orders) predict. Its output differs on every run, so this page does not show an exact output. The results are in [Memory Layout Experiments](/course/part-3/practice/experiments).

| Primitive | Why here |
| --- | --- |
| `Instant::now()`, `elapsed()` | A clock that never goes backwards |
| `std::hint::black_box` | Asks the optimiser not to remove work whose result is unused |
| `cfg!(debug_assertions)` | True in a debug build; used to print a warning |
| `sort_unstable` | Orders the runs, to show fastest, median and slowest |
| Index loops | Here the access pattern *is* the subject, so it must be visible |

*Alternative not chosen:* Criterion, a statistical benchmarking library. It is the better tool for small differences and is a candidate for Part V. The differences here are large enough for a simple clock.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_layout_timing.rs]
//! Measures how the order of memory accesses affects running time.
//!
//! Theory: Part III theory lessons 3, 4 and 8.
//! Run with: `cargo run --release --example tensor_layout_timing`
//! Timings differ between machines and runs; only compare rows of one run.
//! Experiment: change the sizes and watch where the ratios change.

use std::hint::black_box;
use std::time::{Duration, Instant};

use deriva_tensor::{Tensor, TensorError};

const RUNS: usize = 7;

/// Runs `work` several times and prints the fastest, median and slowest run.
fn time(name: &str, mut work: impl FnMut() -> f64) {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            black_box(work());
            start.elapsed()
        })
        .collect();
    times.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "{name:<28} {:>10.2} {:>10.2} {:>10.2}",
        ms(times[0]),
        ms(times[RUNS / 2]),
        ms(times[RUNS - 1])
    );
}

/// Adds all elements of a row-major `n` by `n` matrix, row after row.
fn sum_by_rows(data: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            sum += data[i * n + j];
        }
    }
    sum
}

/// The same additions, column after column: each step jumps `n` elements.
fn sum_by_columns(data: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for j in 0..n {
        for i in 0..n {
            sum += data[i * n + j];
        }
    }
    sum
}

/// Square matrix product with loop order i, j, p.
fn product_ijp(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            for p in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

/// Square matrix product with loop order i, p, j.
fn product_ipj(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for p in 0..n {
            for j in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

/// Square matrix product with loop order j, p, i.
fn product_jpi(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        for p in 0..n {
            for i in 0..n {
                c[i * n + j] += a[i * n + p] * b[p * n + j];
            }
        }
    }
    c[n * n - 1]
}

fn main() -> Result<(), TensorError> {
    if cfg!(debug_assertions) {
        println!("Debug build: these timings mean little. Add --release.\n");
    }
    println!("milliseconds, {RUNS} runs each");
    println!(
        "{:<28} {:>10} {:>10} {:>10}",
        "", "fastest", "median", "slowest"
    );

    for n in [128, 1024, 4096] {
        let data = vec![1.0; n * n];
        println!("sum of {n} x {n}");
        time("  by rows", || sum_by_rows(black_box(&data), n));
        time("  by columns", || sum_by_columns(black_box(&data), n));
    }

    let n = 1024;
    let t = Tensor::ones(&[n, n])?;
    let view = t.transpose(0, 1)?;
    println!("copy a {n} x {n} tensor to a Vec");
    time("  contiguous", || black_box(&t).to_vec()[0]);
    time("  transposed view", || black_box(&view).to_vec()[0]);
    println!("add two {n} x {n} tensors");
    time("  contiguous + contiguous", || {
        (&t + &t).item().unwrap_or(0.0)
    });
    time("  contiguous + transposed", || {
        (&t + &view).item().unwrap_or(0.0)
    });

    for n in [128, 500, 512] {
        let a = vec![1.0; n * n];
        let b = vec![2.0; n * n];
        println!("product of {n} x {n} matrices");
        time("  order i, j, p", || {
            product_ijp(black_box(&a), black_box(&b), n)
        });
        time("  order i, p, j", || {
            product_ipj(black_box(&a), black_box(&b), n)
        });
        time("  order j, p, i", || {
            product_jpi(black_box(&a), black_box(&b), n)
        });
    }
    Ok(())
}
```

:::

Run it in a **release** build. A debug build is not optimised and tells you nothing useful:

```bash
cargo run --release --example tensor_layout_timing
```

## Experiments

1. Multiply in the order i, j, p in `matmul.rs`. Do all the tests pass?
2. Add "skip when `a_ip == 0.0`". Which test fails?
3. Use non-integer random values in `is_associative`. What happens, and why?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `matmul: shapes [2, 3] and [2, 3] are incompatible` | Inner sizes differ | Transpose one operand, if that is what you mean |
| `matmul` rejects a vector | It takes rank 2 only | `reshape(&[n, 1])` or `reshape(&[1, n])` |
| Very slow | A debug build | `--release` |
| Right shape, wrong numbers | Factors in the wrong order with square matrices | Test with sizes that differ |

## Completion criteria

- [ ] `scripts/check.sh` passes.
- [ ] You can explain which memory steps each of the three loops makes.
- [ ] You can explain why zero sizes are handled separately.

## Next

Continue to [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd).
