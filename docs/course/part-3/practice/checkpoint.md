---
title: Part III Checkpoint
---

# Part III Checkpoint

Work **without the course open**. Do each section from memory first, then use the answers to find gaps.

## 1. Explain without the documentation

1. What is a tensor in deep learning, and how does it differ from a physicist's?
2. What do shape, strides and offset each describe?
3. When is a tensor contiguous, and why might a reshape copy?
4. State the broadcasting rule. Why does its gradient need a sum?
5. Why does `Tensor` use `Arc`, and `Var` use `Rc`?
6. Why can the same matrix product take several times as long in another loop order?
7. Why is pairwise summation more accurate than adding in order?
8. Derive the gradients of $C = AB$.
9. Name the two kinds of gradient accumulation.

::: details What a good answer includes
1. An n-dimensional array of numbers; a physics tensor must also transform by rules when coordinates change.
2. The size of each axis; the storage distance between neighbours along each axis; the position of element $(0, \dots, 0)$.
3. When row-major neighbours are consecutive, ignoring axes of size 1. If the required order cannot be described by one stride per axis, the elements must be rearranged.
4. Align at the last axis; missing is 1; equal or 1. A stretched value is used many times, and the effects of all uses add.
5. Tensors will be shared between threads (Part V), so the counter must be atomic. A graph belongs to one thread, and `RefCell` is single-threaded anyway.
6. Same arithmetic, different memory steps: whole cache lines used or wasted, independent or dependent additions.
7. Each element passes through about $\log_2 n$ roundings instead of up to $n - 1$.
8. $\bar A_{ip} = \sum_j \bar C_{ij}B_{pj}$, so $\bar A = \bar C B^\top$; likewise $\bar B = A^\top \bar C$.
9. Within a pass, over all uses of a value (required by the chain rule); across passes, until `zero_grad` (a convention).
:::

## 2. Implement independently

**Task A.** Add `pub fn diagonal(&self) -> Result<Tensor, TensorError>` to `Tensor`: the main diagonal of a matrix, as a **view**. Anything but rank 2 is an error. Work out the stride first.

**Task B.** Add `Var::sqrt(&self) -> Var`, with a new `Op` variant and its backward rule, and a gradient check.

Requirements: documentation comments; unit tests for the diagonal of a matrix, of its transpose, and of a narrowed block; `scripts/check.sh` passes.

Task A comes with an **acceptance test file**. Write your `diagonal` first, save this file under `crates/deriva-tensor/tests/`, and run the command under it. It compares every element with `get([i, i])` on the original tensor and checks that the result shares its storage, so it passes for any correct view without giving away the stride.

::: code-group

```rust [crates/deriva-tensor/tests/checkpoint_diagonal.rs]
//! Acceptance tests for the Part III checkpoint, task A: `Tensor::diagonal`.
//!
//! They call `Tensor::diagonal(&self) -> Result<Tensor, TensorError>` and
//! compare every element with `get([i, i])` on the original tensor.

use deriva_tensor::Tensor;

fn grid(rows: usize, columns: usize) -> Tensor {
    Tensor::arange(rows * columns)
        .reshape(&[rows, columns])
        .unwrap()
}

/// The diagonal read element by element from the original.
fn expected(matrix: &Tensor) -> Vec<f64> {
    let n = matrix.shape()[0].min(matrix.shape()[1]);
    (0..n).map(|i| matrix.get(&[i, i]).unwrap()).collect()
}

fn assert_diagonal_view(name: &str, matrix: &Tensor) {
    let d = matrix.diagonal().unwrap();
    assert_eq!(d.shape(), &[expected(matrix).len()], "{name}: shape");
    assert_eq!(d.to_vec(), expected(matrix), "{name}: values");
    assert!(
        d.shares_storage_with(matrix),
        "{name}: must be a view, not a copy"
    );
}

#[test]
fn square_wide_and_tall_matrices() {
    for (rows, columns) in [(3, 3), (2, 5), (5, 2), (1, 4), (4, 1)] {
        assert_diagonal_view(&format!("{rows}x{columns}"), &grid(rows, columns));
    }
}

#[test]
fn a_transposed_matrix_has_the_same_diagonal() {
    let a = grid(3, 4);
    let t = a.transpose(0, 1).unwrap();
    assert_diagonal_view("transpose", &t);
    assert_eq!(
        t.diagonal().unwrap().to_vec(),
        a.diagonal().unwrap().to_vec()
    );
}

#[test]
fn narrowed_blocks_start_at_their_own_corner() {
    let a = grid(4, 5);
    let block = a.narrow(0, 1, 3).unwrap().narrow(1, 2, 3).unwrap();
    assert_diagonal_view("block", &block);
    let strided = a.transpose(0, 1).unwrap().narrow(0, 1, 3).unwrap();
    assert_diagonal_view("transposed block", &strided);
}

#[test]
fn an_empty_matrix_has_an_empty_diagonal() {
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(empty.diagonal().unwrap().to_vec(), Vec::<f64>::new());
}

#[test]
fn anything_but_a_matrix_is_an_error() {
    assert!(Tensor::scalar(1.0).diagonal().is_err());
    assert!(Tensor::arange(3).diagonal().is_err());
    assert!(Tensor::zeros(&[2, 2, 2]).unwrap().diagonal().is_err());
    let d = grid(3, 3).diagonal().unwrap();
    assert!(d.diagonal().is_err(), "a diagonal is a vector");
}
```

:::

```bash
cargo test -p deriva-tensor --test checkpoint_diagonal
```

Task B has no acceptance file. Its `Op` enum lives in the private `backward` module and the constructor for computed nodes is private to `autograd.rs`, so a checked reference would have to reprint both lesson files in full. Its own gradient check is the test.

:::: details Reference solution
One diagonal step is one row *and* one column, so its stride is the **sum** of the two strides. The reference puts `diagonal` in a second `impl Tensor` block in its own file, which works because the fields of `Tensor` are visible to the whole crate (`pub(crate)`). You can equally write it inside `impl Tensor` in `indexing.rs`.

::: code-group

```rust [crates/deriva-tensor/src/diagonal.rs]
//! The main diagonal of a matrix, as a view: the Part III checkpoint task.
//!
//! A second `impl Tensor` block. It can live in its own file because the
//! fields of [`Tensor`] are visible to the whole crate (`pub(crate)`).

use std::sync::Arc;

use crate::{Tensor, TensorError};

impl Tensor {
    /// A view of the main diagonal of a matrix: elements `[i, i]` for
    /// `i < min(rows, columns)`. No numbers are copied.
    ///
    /// # Errors
    ///
    /// [`TensorError::RankMismatch`] unless the rank is 2.
    pub fn diagonal(&self) -> Result<Tensor, TensorError> {
        let (&[m, n], &[down, right]) = (&self.shape[..], &self.strides[..]) else {
            return Err(TensorError::RankMismatch {
                expected: 2,
                actual: self.rank(),
            });
        };
        // One diagonal step is one row *and* one column.
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: vec![m.min(n)],
            strides: vec![down + right],
            offset: self.offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [[0, 1, 2], [3, 4, 5]]
    fn matrix() -> Tensor {
        Tensor::arange(6).reshape(&[2, 3]).unwrap()
    }

    #[test]
    fn the_diagonal_is_a_view_with_the_sum_of_the_strides() {
        let a = matrix();
        let d = a.diagonal().unwrap();
        assert_eq!((d.strides(), d.to_vec()), (&[4][..], vec![0.0, 4.0]));
        assert!(d.shares_storage_with(&a));
        let t = a.transpose(0, 1).unwrap();
        assert_eq!(t.diagonal().unwrap(), d);
        let block = a.narrow(1, 1, 2).unwrap();
        assert_eq!(block.diagonal().unwrap().to_vec(), [1.0, 5.0]);
        assert!(Tensor::arange(3).diagonal().is_err());
    }
}
```

:::

`lib.rs` declares the new module with `mod diagonal;`. Nothing else changes from [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd):

::: code-group

```rust [crates/deriva-tensor/src/lib.rs]
//! # deriva-tensor
//!
//! N-dimensional `f64` tensors with automatic differentiation, built from
//! first principles.
//!
//! ```
//! use deriva_tensor::{Tensor, Var};
//!
//! // L = sum(x * x), so the gradient of L with respect to x is 2x.
//! let x = Var::new(Tensor::vector(&[1.0, -2.0, 3.0]));
//! x.try_mul(&x)?.sum().backward()?;
//! assert_eq!(x.grad().unwrap().to_vec(), [2.0, -4.0, 6.0]);
//! # Ok::<(), deriva_tensor::TensorError>(())
//! ```

pub mod autograd;
mod backward;
pub mod broadcast;
mod diagonal;
pub mod elementwise;
pub mod error;
pub mod indexing;
pub mod matmul;
pub mod ops;
pub mod reduce;
pub mod shape;
pub mod summation;
pub mod tensor;

pub use autograd::Var;
pub use broadcast::broadcast_shapes;
pub use error::TensorError;
pub use indexing::Iter;
pub use tensor::Tensor;
```

:::

The diagonal module and the acceptance tests are checked in CI against the Part III code: `scripts/check.sh` passes (rustfmt, clippy with `-D warnings`, every test).

For `sqrt`, the derivative is $\frac{1}{2\sqrt{x}}$, so the rule can use the saved *result*. In `backward.rs`, add the variant `Sqrt(Tensor),` to `Op` after `Sum,` and this arm before the one for `Op::Sum`:

```rust
        Op::Sqrt(result) => vec![g.zip_with(result, "sqrt", |g, y| g / (2.0 * y))?],
```

In `autograd.rs`:

```rust
    /// The square root of every element.
    pub fn sqrt(&self) -> Var {
        let value = self.value().map(f64::sqrt);
        Self::computed(value.clone(), Op::Sqrt(value), self.alone())
    }
```

And in `gradient_check.rs`, inside `unary_operations`:

```rust
    check("sqrt", |v| Ok(v[0].sqrt()), &[positive(&[2, 3])]);
```

The `sqrt` changes were applied by hand to the lessons' code: the unit, integration and doc tests passed, and `cargo clippy -D warnings` and `cargo fmt --check` were clean. Part VII reprints `backward.rs` and `autograd.rs`; when you reach it, the lesson files replace your `sqrt`.
::::

## 3. Debug an incorrect implementation

Each bug changes **one place** in the lessons' code. Say what is wrong, what kind of input reveals it and which tests should fail. Then try it: make the change, run `cargo test -p deriva-tensor --no-fail-fast`, compare, and revert. The answers count the lessons' tests only: move your section 2 files aside first, or expect extra failures in them.

**Bug A**, in `backward` (`backward.rs`):

```rust
// was: let sum = accumulate(pass.remove(&key), extra)?;
let sum = extra;
```

**Bug B**, in `as_slice` (`indexing.rs`):

```rust
// was: .then(|| &self.storage[self.offset..self.offset + self.len()])
.then(|| &self.storage[..self.len()])
```

**Bug C**, in `parent_gradients` (`backward.rs`), the second gradient of `Op::Div`:

```rust
// was: let to_b = -&to_a.try_mul(a)?.try_div(b)?;
let to_b = to_a.try_mul(a)?.try_div(b)?;
```

**Bug D**, in `broadcast_shapes` (`broadcast.rs`): delete the match arm `(a, 1) => Ok(a),`.

**Bug E**, in `reduce_axis` (`reduce.rs`):

```rust
// was: lane.extend((0..size).map(|k| self.storage[start + k * stride]));
lane.extend((0..size).map(|k| self.storage[start + k]));
```

**Bug F**, in `narrow` (`indexing.rs`): delete the line `view.offset += start * self.strides[axis];`.

**Bug G**, in `topological_order` (`backward.rs`):

```rust
// was: } else if var.requires_grad() && visited.insert(Rc::as_ptr(&var.node)) {
} else if var.requires_grad() {
    visited.insert(Rc::as_ptr(&var.node));
```

::: details Answers
**A. No accumulation within a pass.** A value used twice keeps only its last contribution. 4 tests and the crate's documentation test (`src/lib.rs`) fail: `a_diamond_is_not_counted_twice`, `a_variable_used_twice_receives_both_contributions`, `an_old_graph_keeps_the_values_it_was_computed_with` and `a_two_layer_network_with_softmax_and_cross_entropy`.

**B. The slice starts at the storage, not at the view.** Only a contiguous view that does not begin at element 0 of its storage reads wrong values: row 1 of a `[2, 3]` matrix, taken with `select(0, 1)`, reads as row 0, and its `sum` is 6 instead of 15. Whole tensors and non-contiguous views are unaffected, because their offset is 0 or they never reach `as_slice`. 3 tests fail: `reshape_keeps_the_offset_of_a_contiguous_view` and the matrix-product tests `accepts_transposed_and_broadcast_views` and `agrees_with_the_definition`. The test that names the bug is the one that builds a contiguous view with an offset.

**C. Wrong sign.** 2 tests fail, both gradient checks: `binary_operations_with_every_kind_of_broadcast` and `a_two_layer_network_with_softmax_and_cross_entropy`. No forward test can notice a wrong gradient.

**D. Broadcasting works in one direction only.** The left operand may still be stretched, but a right operand of size 1 (or missing) on an axis where the left one is larger now falls through to the error arm. `b + m` works for a `[2, 3]` matrix `m` and a `[3]` vector `b`, while `m + b` returns `ShapeMismatch { op: "add", left: [2, 3], right: [3] }`. Every `x + bias` and every scalar on the right breaks, and so does `sum_to_shape`, which checks its target by combining it with the tensor's own, larger shape on the left. 11 tests fail: `compatible_shapes_stretch`, `broadcasting_is_symmetric`, `a_vector_aligns_with_the_last_axis_not_the_first`, `broadcast_addition_matches_the_definition`, `sum_to_shape_adds_the_copies`, `summing_back_is_the_mirror_image_of_stretching`, `binary_operations_with_every_kind_of_broadcast`, `a_broadcast_operand_gets_a_gradient_of_its_own_shape`, `relu_does_not_hide_nan_in_the_backward_pass` (it multiplies by a NaN scalar on the right), `a_linear_layer_can_be_fitted_by_gradient_descent` and `a_two_layer_network_with_softmax_and_cross_entropy`. `broadcasting_is_symmetric` says exactly what went wrong.

**E. Lanes read neighbours instead of stepping by the stride.** A reduction along the last axis of a contiguous tensor (stride 1) is still right, so `sum_axis(1)` of `[[1, 2, 3], [4, 5, 6]]` gives `[6, 15]`, but `sum_axis(0)` gives `[3, 5, 7]` instead of `[5, 7, 9]`. The whole-tensor `sum`, which does not use lanes, is unaffected. Gradients of broadcast operands go through `sum_to_shape`, which reduces axis 0, so they break too. 9 tests fail: `reducing_an_axis_removes_it`, `sum_to_shape_adds_the_copies`, `summing_axis_by_axis_gives_the_total`, `layout_never_changes_a_result`, `summing_back_is_the_mirror_image_of_stretching`, `binary_operations_with_every_kind_of_broadcast`, `a_broadcast_operand_gets_a_gradient_of_its_own_shape`, the gradient check `reductions` and `a_two_layer_network_with_softmax_and_cross_entropy`. The compiler also warns that `stride` is now unused: read warnings before tests.

**F. The offset is lost.** A range that does not start at 0 reads from 0. Only 1 test of the lessons' code fails: `views_compose` (2 if your narrowed-diagonal test from section 2 is present). One test stands between this bug and you; what other test would you add?

**G. Nodes listed several times.** Only 1 test fails: `order_lists_each_shared_node_once_after_its_parents` (5 entries instead of 3). Every gradient is still *correct*: each repeat visit passes on only the contributions that arrived since the previous visit, and because every backward rule is linear in the incoming gradient and stored gradients add, the pieces sum to the right total. But a chain of $n$ steps that each use the previous value twice is walked about $2^n$ times. Correct results do not mean a correct algorithm.

These failures were observed by making each change to the lessons' code.
:::

## 4. Explain the architectural decisions

10. Why shared storage with strided views, rather than an owned `Vec` per tensor?
11. Why are tensors immutable?
12. Why do both `try_add` and `+` exist, and why does `Var` have no operators?
13. Why is broadcasting a view and not a copy?
14. Why do nodes save operand tensors instead of reading their parents during backward?
15. Why is `Op` an enum and not a closure?
16. Why no `ndarray`, BLAS or `proptest`? When would you choose each?
17. Why does the gradient check weight the outputs?

::: details What a good answer includes
10. Views are the subject; broadcasting becomes stride 0; saving tensors for backward is cheap ([Theory 4 §7](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#decision)).
11. Sharing plus mutation is aliasing; saved values could change silently.
12. Errors for unknown shapes, readability for known ones; in a graph every `?` marks a place where shapes matter.
13. Memory independent of the result's size, and one rule serves every operation.
14. Parameters can be updated between forward and backward; the rule needs the old values.
15. It can be matched exhaustively and inspected, so a missing rule does not compile.
16. Learning is the goal. `ndarray` for applications; BLAS when product speed matters; `proptest` when inputs are complex and shrinking a failure helps.
17. So that errors in position or order cannot cancel.
:::

## Completion criteria

- [ ] You answered sections 1 and 4 before opening the answers.
- [ ] Your `diagonal` passes the acceptance tests, and your `diagonal` and `sqrt` pass your own tests and `scripts/check.sh`.
- [ ] You predicted which kind of test catches each bug, and reverted every change.

## Next {#next}

Continue to [What Is a Neuron?](/course/part-4/theory/01-what-is-a-neuron).
