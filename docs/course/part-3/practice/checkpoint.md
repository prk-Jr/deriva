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

**Task A.** Add `Tensor::diagonal(&self) -> Result<Tensor, TensorError>` to `indexing.rs`: the main diagonal of a matrix, as a **view**. Anything but rank 2 is an error. Work out the stride first.

**Task B.** Add `Var::sqrt(&self) -> Var`, with a new `Op` variant and its backward rule, and a gradient check.

Requirements: documentation comments; unit tests for the diagonal of a matrix, of its transpose, and of a narrowed block; `scripts/check.sh` passes.

::: details Reference solution
One diagonal step is one row *and* one column, so its stride is the **sum** of the two strides. In `indexing.rs`, inside `impl Tensor`:

```rust
    /// A view of the main diagonal of a matrix.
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
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: vec![m.min(n)],
            strides: vec![down + right],
            offset: self.offset,
        })
    }
```

Its test, inside `mod tests`:

```rust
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
```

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

This solution was applied to the lessons' code: all 44 unit tests, 44 integration tests and 2 doc tests passed, and `cargo clippy -D warnings` and `cargo fmt --check` were clean.
:::

## 3. Debug an incorrect implementation

Each bug changes **one place** in the lessons' code. Say what is wrong, what kind of input reveals it and which tests should fail. Then try it: make the change, run `cargo test -p deriva-tensor --no-fail-fast`, compare, and revert.

**Bug A**, in `backward` (`backward.rs`):

```rust
// was: let sum = accumulate(pass.remove(&key), extra)?;
let sum = extra;
```

**Bug B**, in `reshape` (`indexing.rs`):

```rust
// was: let base = self.to_contiguous();
let base = self.clone();
```

**Bug C**, in `parent_gradients` (`backward.rs`), the second gradient of `Op::Div`:

```rust
// was: let to_b = -&to_a.try_mul(a)?.try_div(b)?;
let to_b = to_a.try_mul(a)?.try_div(b)?;
```

**Bug D**, in `broadcast_to` (`broadcast.rs`):

```rust
// was: let missing = shape.len() - self.rank();
let missing = 0;
```

**Bug E**, in `max_of` (`reduce.rs`):

```rust
// was: fold(f64::NEG_INFINITY, …)
values.iter().fold(0.0, |best, &x| {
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

**B. Reshape never copies.** Wrong for non-contiguous tensors only. 2 tests fail: `reshape_copies_only_when_it_must` and the gradient check `shape_operations`.

**C. Wrong sign.** 2 tests fail, both gradient checks: `binary_operations_with_every_kind_of_broadcast` and `a_two_layer_network_with_softmax_and_cross_entropy`. No forward test can notice a wrong gradient.

**D. Aligned at the first axis.** 5 tests fail: `broadcast_to_is_a_view_with_zero_strides`, `broadcast_addition_matches_the_definition`, `summing_back_is_the_mirror_image_of_stretching`, `binary_operations_with_every_kind_of_broadcast` and `a_two_layer_network_with_softmax_and_cross_entropy`.

**E. The wrong identity.** All-negative input reports 0. 2 tests fail: `max_handles_negatives_and_propagates_nan` and `the_maximum_is_an_element_and_bounds_every_element`.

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
- [ ] Your `diagonal` and `sqrt` pass your own tests and `scripts/check.sh`.
- [ ] You predicted which kind of test catches each bug, and reverted every change.

## Next {#next}

Continue to [What Is a Neuron?](/course/part-4/theory/01-what-is-a-neuron).
