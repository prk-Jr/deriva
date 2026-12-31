---
track: implementation
lesson: Part XII · Implementation lesson 1
status: available
prerequisites:
  - text: Square Roots, Maxima and Gathers
    link: /course/part-12/theory/01-square-roots-maxima-and-gathers
  - text: Tensor Autograd
    link: /course/part-3/implementation/06-tensor-autograd
  - text: Integrated Training Engine
    link: /course/part-7/implementation/06-integrated-training-engine
companions:
  - text: Square Roots, Maxima and Gathers
    link: /course/part-12/theory/01-square-roots-maxima-and-gathers
---

# New Autograd Operations

<LessonMeta />

Give the tensor engine four new differentiable operations: `sqrt`, an element-wise `maximum`, a `max_axis` reduction and `gather`. Also give it a way to overwrite a gradient, `set_grad`, which gradient clipping needs in lesson 3. The backward rules live in a crate-private enum, so the only way to add them is to print complete new versions of three files of `deriva-tensor`. Part VII did the same for `autograd.rs` and `backward.rs`. Continue in your workspace after [Shipping All Three Models](/course/part-11/implementation/05-shipping-all-three-models).

## Learning objective {#l1-objective}

Add four operations whose gradients match finite differences away from their corners, and whose behaviour at the corners is exact and tested:

- `sqrt` at `0` and at `-0.0`;
- `maximum` and `max_axis` at ties and with NaN;
- `gather` with repeated indices.

Then show that every earlier test, example and recorded output still holds.

## Before you start {#l1-before}

| Theory | Used for |
| --- | --- |
| [Why new operations now](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-why) | Why the files are replaced and not extended. |
| [The square root](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-sqrt) | `Op::Sqrt`, the `abs` in its rule, and the NaN at $0\cdot\infty$. |
| [The element-wise maximum](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum) | `share_of_maximum` and the half split at a tie. |
| [The maximum along an axis](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-max-axis) | `is_lane_maximum`, the tie count and NaN lanes. |
| [Gather and scatter-add](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather) | `Tensor::gather`, `Tensor::scatter_add` and the cross-entropy pick. |
| [Tensor differentiation](/course/part-3/theory/10-tensor-differentiation) | How `parent_gradients` and `backward` fit together. |

Tools: as before. The outputs were recorded with Rust 1.99.1 on an Apple M3 (macOS). This lesson's outputs contain no transcendental functions, so they are the same on every platform.

## What you will build {#l1-build}

```text
crates/deriva-tensor/
  src/ops.rs                  (replaced) Tensor::sqrt, maximum, gather, scatter_add
  src/autograd.rs             (replaced) Var::sqrt, maximum, max_axis, gather, set_grad
  src/backward.rs             (replaced) four new Op variants and their rules
  tests/new_operations.rs     new
  examples/tensor_new_ops.rs  new
```

**Overview only:**

```rust
impl Tensor {
    pub fn sqrt(&self) -> Tensor;
    pub fn maximum(&self, other: &Tensor) -> Result<Tensor, TensorError>;
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Tensor, TensorError>;
    pub fn scatter_add(&self, axis: usize, indices: &[usize], shape: &[usize])
        -> Result<Tensor, TensorError>;
}
impl Var {
    pub fn sqrt(&self) -> Var;
    pub fn maximum(&self, other: &Var) -> Result<Var, TensorError>;
    pub fn max_axis(&self, axis: usize, keep_dim: bool) -> Result<Var, TensorError>;
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Var, TensorError>;
    pub fn set_grad(&self, grad: Tensor) -> Result<(), TensorError>;
}
```

### What changes in earlier files {#l1-replacements}

Every line of the three earlier files is kept. The new versions only add:

- **`src/ops.rs`** (Part III, [Tensor Operations](/course/part-3/implementation/03-tensor-operations)). Four `Tensor` functions, two private helpers and three unit tests. The module's first line now mentions selection.
- **`src/autograd.rs`** (Part III, replaced in [Part VII](/course/part-7/implementation/06-integrated-training-engine#autograd-replacement)). Five `Var` methods. The matmul kernel scope from Part VII is unchanged.
- **`src/backward.rs`** (same history). Four `Op` variants, their rules and two private helpers. The lines Part III's checkpoint asks you to break are unchanged.

Later lessons and the product use these versions. Part III and Part VII, their checkpoints and their snapshots keep the versions they print. See [Step 8](#l1-recheck).

## Step 1 — src/ops.rs {#l1-ops}

The plain-tensor half of the new operations. The `Var` methods in Step 2 call these, just as `Var::exp` calls `Tensor::exp`. Clipping (lesson 3) and running statistics (lesson 5) also use them directly on tensors that are not in a graph.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `map(f64::sqrt)` | One correctly rounded square root per element. IEEE 754 requires `sqrt(-0.0) = -0.0` and NaN for negative numbers. | [The square root](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-sqrt) |
| `zip_with(other, "maximum", larger)` | Broadcasting and the shape error come from Part III, so `maximum` only says what to do with one pair. | [Broadcasting](/course/part-3/theory/05-broadcasting#rule) |
| `larger` with `is_nan` first | `f64::max(NaN, 1.0)` returns `1.0` and hides the NaN. This is the trap of SPEC addendum 1 and of the Metal shader in Part VI. | [The element-wise maximum](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum) |
| `transpose(0, axis)` then `to_contiguous` | Moves the chosen axis to the front, so each slice along it is one contiguous run of `slice` numbers. One copy loop then serves every axis. | [Strides and views](/course/part-3/theory/03-memory-layout-and-strides) |
| `extend_from_slice` and `+=` over slices | Gather copies whole slices. Scatter-add adds them in index order, so a repeated index accumulates. | [Gather and scatter-add](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather) |
| `TensorError::IndexOutOfBounds` | An index past the end is reported with its axis and the axis length, the same error `select` and `narrow` use. | [Tensor indexing](/course/part-3/implementation/02-tensor-indexing) |

**Alternatives not chosen.**

- *`f64::max` in `maximum`.* Shorter, but NaN would disappear from both the value and the gradient.
- *Gather through `select` and a concatenation.* `Tensor` has no concatenation, and one view per index would copy the same data again.
- *A new module `gather.rs`.* Cleaner on paper, but `lib.rs` would have to be replaced too. `ops.rs` already holds named operations on `Tensor`, so three replaced files are enough.

::: code-group

```rust [crates/deriva-tensor/src/ops.rs]
//! Named element-wise and selection operations, and Rust's arithmetic operators.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::shape::element_count;
use crate::{Tensor, TensorError};

impl Tensor {
    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "add", |a, b| a + b)
    }

    /// Element-wise difference.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "sub", |a, b| a - b)
    }

    /// Element-wise (Hadamard) product. Not matrix multiplication.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "mul", |a, b| a * b)
    }

    /// Element-wise quotient. Dividing by zero gives infinity or NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn try_div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "div", |a, b| a / b)
    }

    /// Adds one number to every element.
    pub fn add_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x + c)
    }

    /// Multiplies every element by one number.
    pub fn mul_scalar(&self, c: f64) -> Tensor {
        self.map(|x| x * c)
    }

    /// `e` to the power of every element.
    pub fn exp(&self) -> Tensor {
        self.map(f64::exp)
    }

    /// The natural logarithm of every element. NaN for negative elements.
    pub fn ln(&self) -> Tensor {
        self.map(f64::ln)
    }

    /// The hyperbolic tangent of every element.
    pub fn tanh(&self) -> Tensor {
        self.map(f64::tanh)
    }

    /// `max(0, x)` for every element. NaN stays NaN.
    pub fn relu(&self) -> Tensor {
        self.map(|x| if x <= 0.0 { 0.0 } else { x })
    }

    /// The square root of every element. NaN for negative elements, and
    /// `-0.0` for `-0.0`, as IEEE 754 requires.
    pub fn sqrt(&self) -> Tensor {
        self.map(f64::sqrt)
    }

    /// The larger of each pair of matching elements, with broadcasting.
    /// NaN where either element is NaN.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] if the shapes cannot be combined.
    pub fn maximum(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, "maximum", larger)
    }

    /// The slices at `indices` along `axis`, in that order. Slice `k` of the
    /// result is slice `indices[k]` of this tensor; an index may repeat.
    /// The result has the same shape except that `axis` has `indices.len()`
    /// positions.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], or [`TensorError::IndexOutOfBounds`]
    /// for the first index past the end of the axis.
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Tensor, TensorError> {
        let front = self.transpose(0, axis)?.to_contiguous();
        let (size, slice) = front_layout(front.shape())?;
        let source = front.to_vec();
        let mut values = Vec::with_capacity(indices.len().saturating_mul(slice));
        for &index in indices {
            if index >= size {
                return Err(TensorError::IndexOutOfBounds { axis, index, size });
            }
            values.extend_from_slice(&source[index * slice..(index + 1) * slice]);
        }
        let mut shape = front.shape().to_vec();
        shape[0] = indices.len();
        Tensor::from_vec(values, &shape)?.transpose(0, axis)
    }

    /// The reverse of [`Tensor::gather`]: a tensor of shape `shape`, zero
    /// except that slice `k` of this tensor is *added* to slice `indices[k]`
    /// along `axis`. Repeated indices add up, in the order given.
    ///
    /// # Errors
    ///
    /// [`TensorError::AxisOutOfRange`], [`TensorError::ShapeMismatch`] unless
    /// this tensor has the shape `gather` would give, and
    /// [`TensorError::IndexOutOfBounds`].
    pub fn scatter_add(
        &self,
        axis: usize,
        indices: &[usize],
        shape: &[usize],
    ) -> Result<Tensor, TensorError> {
        let mut expected = shape.to_vec();
        if axis < expected.len() {
            expected[axis] = indices.len();
        }
        if self.shape() != expected {
            return Err(TensorError::ShapeMismatch {
                op: "scatter_add",
                left: self.shape().to_vec(),
                right: shape.to_vec(),
            });
        }
        let source = self.transpose(0, axis)?.to_contiguous().to_vec();
        let mut target_shape = shape.to_vec();
        target_shape.swap(0, axis);
        let (size, slice) = front_layout(&target_shape)?;
        let mut values = vec![0.0; element_count(&target_shape)?];
        for (k, &index) in indices.iter().enumerate() {
            if index >= size {
                return Err(TensorError::IndexOutOfBounds { axis, index, size });
            }
            let to = &mut values[index * slice..(index + 1) * slice];
            for (sum, &extra) in to.iter_mut().zip(&source[k * slice..(k + 1) * slice]) {
                *sum += extra;
            }
        }
        Tensor::from_vec(values, &target_shape)?.transpose(0, axis)
    }
}

/// The larger of two numbers, or NaN if either is NaN. `f64::max` would
/// return the other number and hide the NaN.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// For a shape `[n, rest…]`: `n`, and the number of elements in one slice.
fn front_layout(shape: &[usize]) -> Result<(usize, usize), TensorError> {
    Ok((shape[0], element_count(&shape[1..])?))
}

/// Unwraps an operator's result. Operators cannot return `Result` usefully.
fn or_panic(result: Result<Tensor, TensorError>) -> Tensor {
    result.unwrap_or_else(|error| panic!("{error}"))
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_add`].
impl Add for &Tensor {
    type Output = Tensor;

    fn add(self, other: &Tensor) -> Tensor {
        or_panic(self.try_add(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_sub`].
impl Sub for &Tensor {
    type Output = Tensor;

    fn sub(self, other: &Tensor) -> Tensor {
        or_panic(self.try_sub(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_mul`].
impl Mul for &Tensor {
    type Output = Tensor;

    fn mul(self, other: &Tensor) -> Tensor {
        or_panic(self.try_mul(other))
    }
}

/// Panics if the shapes cannot be combined; see [`Tensor::try_div`].
impl Div for &Tensor {
    type Output = Tensor;

    fn div(self, other: &Tensor) -> Tensor {
        or_panic(self.try_div(other))
    }
}

impl Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.map(|x| -x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(values: &[f64]) -> Tensor {
        Tensor::vector(values)
    }

    #[test]
    fn the_four_operations_work_element_by_element() {
        let (a, b) = (v(&[6.0, 8.0]), v(&[2.0, 4.0]));
        assert_eq!(&a + &b, v(&[8.0, 12.0]));
        assert_eq!(&a - &b, v(&[4.0, 4.0]));
        assert_eq!(&a * &b, v(&[12.0, 32.0]));
        assert_eq!(&a / &b, v(&[3.0, 2.0]));
        assert_eq!(-&a, v(&[-6.0, -8.0]));
    }

    #[test]
    fn scalars_apply_to_every_element() {
        let a = v(&[1.0, -2.0]);
        assert_eq!(a.add_scalar(0.5), v(&[1.5, -1.5]));
        assert_eq!(a.mul_scalar(-2.0), v(&[-2.0, 4.0]));
    }

    #[test]
    fn unary_functions_have_their_known_values() {
        assert_eq!(v(&[0.0]).exp(), v(&[1.0]));
        assert_eq!(v(&[1.0]).ln(), v(&[0.0]));
        assert_eq!(v(&[0.0]).tanh(), v(&[0.0]));
        assert_eq!(v(&[-1.0, 0.0, 2.0]).relu(), v(&[0.0, 0.0, 2.0]));
    }

    #[test]
    fn invalid_arithmetic_is_visible_as_nan_or_infinity() {
        let q = &v(&[1.0, 0.0]) / &v(&[0.0, 0.0]);
        assert_eq!(q.get(&[0]), Ok(f64::INFINITY));
        assert!(q.get(&[1]).unwrap().is_nan());
        assert!(v(&[f64::NAN]).relu().item().unwrap().is_nan());
    }

    #[test]
    fn sqrt_and_maximum_keep_nan_visible() {
        assert_eq!(v(&[4.0, 0.25]).sqrt(), v(&[2.0, 0.5]));
        assert!(v(&[-1.0]).sqrt().item().unwrap().is_nan());
        assert!(v(&[-0.0]).sqrt().item().unwrap().is_sign_negative());
        let m = v(&[1.0, 5.0, f64::NAN])
            .maximum(&v(&[3.0, 2.0, 0.0]))
            .unwrap();
        assert_eq!(m.get(&[0]), Ok(3.0));
        assert_eq!(m.get(&[1]), Ok(5.0));
        assert!(m.get(&[2]).unwrap().is_nan());
        let row = Tensor::from_vec(vec![1.0, 7.0], &[2, 1]).unwrap();
        assert_eq!(row.maximum(&v(&[4.0])).unwrap().to_vec(), [4.0, 7.0]);
    }

    #[test]
    fn gather_copies_slices_and_scatter_add_sums_them_back() {
        let m = Tensor::from_vec((0..6).map(f64::from).collect(), &[3, 2]).unwrap();
        let rows = m.gather(0, &[2, 0, 2]).unwrap();
        assert_eq!(rows.shape(), [3, 2]);
        assert_eq!(rows.to_vec(), [4.0, 5.0, 0.0, 1.0, 4.0, 5.0]);
        let columns = m.gather(1, &[1]).unwrap();
        assert_eq!(columns.shape(), [3, 1]);
        assert_eq!(columns.to_vec(), [1.0, 3.0, 5.0]);
        let ones = Tensor::ones(&[3, 2]).unwrap();
        let back = ones.scatter_add(0, &[2, 0, 2], &[3, 2]).unwrap();
        assert_eq!(back.to_vec(), [1.0, 1.0, 0.0, 0.0, 2.0, 2.0]);
    }

    #[test]
    fn gather_and_scatter_add_report_bad_indices_and_shapes() {
        let m = Tensor::zeros(&[3, 2]).unwrap();
        let bad = TensorError::IndexOutOfBounds {
            axis: 0,
            index: 3,
            size: 3,
        };
        assert_eq!(m.gather(0, &[0, 3]), Err(bad.clone()));
        assert!(matches!(
            m.gather(2, &[0]),
            Err(TensorError::AxisOutOfRange { axis: 2, rank: 2 })
        ));
        let g = Tensor::zeros(&[2, 2]).unwrap();
        assert_eq!(g.scatter_add(0, &[0, 3], &[3, 2]), Err(bad));
        assert!(matches!(
            g.scatter_add(0, &[0], &[3, 2]),
            Err(TensorError::ShapeMismatch {
                op: "scatter_add",
                ..
            })
        ));
        assert_eq!(m.gather(0, &[]).unwrap().shape(), [0, 2]);
    }

    #[test]
    #[should_panic(expected = "add: shapes [2] and [3] are incompatible")]
    fn operators_panic_with_the_error_message() {
        let _ = &v(&[1.0, 2.0]) + &v(&[1.0, 2.0, 3.0]);
    }
}
```

:::

`front_layout` reads `shape[0]`, which exists because `transpose(0, axis)` has already checked that `axis` is valid. `scatter_add` checks the gradient's shape first, so a wrong shape is an error, not a slice past the end. Empty `indices` are allowed: the result has length 0 on that axis, and its scatter-add is all zeros.

## Step 2 — src/autograd.rs, milestone version {#l1-autograd-m1}

Start with the two element-wise operations. Each has a forward method here and a rule in Step 3, and both steps must be pasted before anything compiles. The `match` in `parent_gradients` is exhaustive, so an `Op` variant without a rule is a compile error. That is a feature: the compiler will not let an operation exist without its derivative.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `Op::Sqrt(value)`, saving the result | The rule needs $\sqrt x$, not $x$. `Exp` and `Tanh` save their results for the same reason. | [The square root](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-sqrt) |
| `Op::Maximum(a, b)`, saving both operands | The rule compares the operands again to decide who gets the gradient, before broadcasting. | [The element-wise maximum](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum) |
| `Self::computed` | Records the node only if a parent needs a gradient, exactly as for the old operations. | [Tensor Autograd](/course/part-3/implementation/06-tensor-autograd) |

::: code-group

```rust [crates/deriva-tensor/src/autograd.rs (milestone 1)]
//! Tensor variables that remember how they were computed.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::backward::{Op, backward};
use crate::{Tensor, TensorError};

pub(crate) type MatmulKernel = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

std::thread_local! {
    static MATMUL_KERNEL: Cell<MatmulKernel> = const { Cell::new(Tensor::matmul) };
}

struct RestoreKernel(MatmulKernel);

impl Drop for RestoreKernel {
    fn drop(&mut self) {
        MATMUL_KERNEL.set(self.0);
    }
}

/// One value in the computation graph.
pub(crate) struct Node {
    pub(crate) value: RefCell<Tensor>,
    pub(crate) grad: RefCell<Option<Tensor>>,
    pub(crate) op: Op,
    pub(crate) parents: Vec<Var>,
    pub(crate) requires_grad: bool,
}

/// A tensor in a computation graph.
///
/// Cloning a `Var` gives a second handle to the *same* node. Operations build
/// the graph as they compute; [`Var::backward`] walks it in reverse.
#[derive(Clone)]
pub struct Var {
    pub(crate) node: Rc<Node>,
}

impl Var {
    fn from_parts(value: Tensor, op: Op, parents: Vec<Var>, requires_grad: bool) -> Self {
        Self {
            node: Rc::new(Node {
                value: RefCell::new(value),
                grad: RefCell::new(None),
                op,
                parents,
                requires_grad,
            }),
        }
    }

    /// A leaf whose gradient is wanted: a parameter or an input to study.
    pub fn new(value: Tensor) -> Self {
        Self::from_parts(value, Op::Leaf, Vec::new(), true)
    }

    /// A leaf whose gradient is not wanted: data or a fixed number.
    pub fn constant(value: Tensor) -> Self {
        Self::from_parts(value, Op::Leaf, Vec::new(), false)
    }

    /// The result of an operation. It needs a gradient if any parent does.
    fn computed(value: Tensor, op: Op, parents: Vec<Var>) -> Self {
        let requires_grad = parents.iter().any(Var::requires_grad);
        if requires_grad {
            Self::from_parts(value, op, parents, true)
        } else {
            Self::constant(value) // nothing to differentiate: forget the history
        }
    }

    /// The current value. Cheap: the numbers are shared, not copied.
    pub fn value(&self) -> Tensor {
        self.node.value.borrow().clone()
    }

    /// The shape of the value.
    pub fn shape(&self) -> Vec<usize> {
        self.node.value.borrow().shape().to_vec()
    }

    /// The gradient accumulated by [`Var::backward`], or `None` before it.
    pub fn grad(&self) -> Option<Tensor> {
        self.node.grad.borrow().clone()
    }

    /// Whether `backward` computes a gradient for this variable.
    pub fn requires_grad(&self) -> bool {
        self.node.requires_grad
    }

    /// Whether this variable has no recorded operation: it was created
    /// directly, or every operand of the operation that made it was constant.
    pub fn is_leaf(&self) -> bool {
        matches!(self.node.op, Op::Leaf)
    }

    /// Forgets the accumulated gradient of this variable.
    pub fn zero_grad(&self) {
        self.node.grad.replace(None);
    }

    /// Replaces a leaf's value, for example after an optimizer step.
    ///
    /// Graphs built earlier keep the values they were computed with.
    ///
    /// # Errors
    ///
    /// [`TensorError::NotALeaf`], or [`TensorError::ShapeMismatch`] if the new
    /// value has another shape.
    pub fn set_value(&self, value: Tensor) -> Result<(), TensorError> {
        if !self.is_leaf() {
            return Err(TensorError::NotALeaf);
        }
        let shape = self.shape();
        if value.shape() != shape {
            return Err(TensorError::ShapeMismatch {
                op: "set_value",
                left: shape,
                right: value.shape().to_vec(),
            });
        }
        self.node.value.replace(value);
        Ok(())
    }

    /// The same value as a constant, cut off from the graph.
    pub fn detach(&self) -> Var {
        Self::constant(self.value())
    }

    /// Computes the gradient of this one-element value with respect to every
    /// variable it depends on, and adds each to that variable's gradient.
    ///
    /// # Errors
    ///
    /// [`TensorError::NonScalarBackward`] if the value does not have exactly
    /// one element.
    pub fn backward(&self) -> Result<(), TensorError> {
        backward(self)
    }

    /// Element-wise sum, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_add`].
    pub fn try_add(&self, other: &Var) -> Result<Var, TensorError> {
        let value = self.value().try_add(&other.value())?;
        Ok(Self::computed(value, Op::Add, self.and(other)))
    }

    /// Element-wise difference, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_sub`].
    pub fn try_sub(&self, other: &Var) -> Result<Var, TensorError> {
        let value = self.value().try_sub(&other.value())?;
        Ok(Self::computed(value, Op::Sub, self.and(other)))
    }

    /// Element-wise product, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_mul`].
    pub fn try_mul(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.try_mul(&b)?;
        Ok(Self::computed(value, Op::Mul(a, b), self.and(other)))
    }

    /// Element-wise quotient, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_div`].
    pub fn try_div(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.try_div(&b)?;
        Ok(Self::computed(value, Op::Div(a, b), self.and(other)))
    }

    /// Runs a synchronous CPU scope with a selected `f64` matrix product.
    ///
    /// The function must obey the shape and numerical contract of
    /// [`Tensor::matmul`]. Each new matrix-product node saves the function
    /// so its backward pass uses it even after this scope ends.
    /// Nested scopes restore the previous function when they exit.
    pub fn with_matmul_kernel<R>(
        kernel: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
        run: impl FnOnce() -> R,
    ) -> R {
        let _restore = RestoreKernel(MATMUL_KERNEL.replace(kernel));
        run()
    }

    /// Matrix product.
    ///
    /// # Errors
    ///
    /// As [`Tensor::matmul`].
    pub fn matmul(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let kernel = MATMUL_KERNEL.get();
        let value = kernel(&a, &b)?;
        Ok(Self::computed(
            value,
            Op::MatMul(a, b, kernel),
            self.and(other),
        ))
    }

    /// Every element negated.
    pub fn negate(&self) -> Var {
        self.mul_scalar(-1.0)
    }

    /// Adds one number to every element.
    pub fn add_scalar(&self, c: f64) -> Var {
        Self::computed(self.value().add_scalar(c), Op::AddScalar, self.alone())
    }

    /// Multiplies every element by one number.
    pub fn mul_scalar(&self, c: f64) -> Var {
        Self::computed(self.value().mul_scalar(c), Op::MulScalar(c), self.alone())
    }

    /// `e` to the power of every element.
    pub fn exp(&self) -> Var {
        let value = self.value().exp();
        Self::computed(value.clone(), Op::Exp(value), self.alone())
    }

    /// The natural logarithm of every element.
    pub fn ln(&self) -> Var {
        let x = self.value();
        Self::computed(x.ln(), Op::Ln(x), self.alone())
    }

    /// The hyperbolic tangent of every element.
    pub fn tanh(&self) -> Var {
        let value = self.value().tanh();
        Self::computed(value.clone(), Op::Tanh(value), self.alone())
    }

    /// `max(0, x)` for every element. The slope at 0 is taken to be 0.
    pub fn relu(&self) -> Var {
        let x = self.value();
        Self::computed(x.relu(), Op::Relu(x), self.alone())
    }

    /// The square root of every element. Its slope `1 / (2 sqrt(x))` is
    /// infinite at 0 (also for `-0.0`) and NaN for negative elements.
    pub fn sqrt(&self) -> Var {
        let value = self.value().sqrt();
        Self::computed(value.clone(), Op::Sqrt(value), self.alone())
    }

    /// The larger of each pair of matching elements, with broadcasting. At a
    /// tie each side receives half of the gradient.
    ///
    /// # Errors
    ///
    /// As [`Tensor::maximum`].
    pub fn maximum(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.maximum(&b)?;
        Ok(Self::computed(value, Op::Maximum(a, b), self.and(other)))
    }

    /// The sum of all elements, as a scalar.
    pub fn sum(&self) -> Var {
        let value = Tensor::scalar(self.value().sum());
        Self::computed(value, Op::Sum, self.alone())
    }

    /// The mean of all elements, as a scalar.
    ///
    /// # Errors
    ///
    /// As [`Tensor::mean`].
    pub fn mean(&self) -> Result<Var, TensorError> {
        let x = self.value();
        x.mean()?; // reports an empty tensor
        Ok(self.sum().mul_scalar(1.0 / x.len() as f64))
    }

    /// Sums along one axis. `keep_dim` leaves that axis with length 1.
    ///
    /// # Errors
    ///
    /// As [`Tensor::sum_axis`].
    pub fn sum_axis(&self, axis: usize, keep_dim: bool) -> Result<Var, TensorError> {
        let value = self.value().sum_axis(axis, keep_dim)?;
        Ok(Self::computed(value, Op::SumAxis(axis), self.alone()))
    }

    /// The same elements under another shape.
    ///
    /// # Errors
    ///
    /// As [`Tensor::reshape`].
    pub fn reshape(&self, shape: &[usize]) -> Result<Var, TensorError> {
        let value = self.value().reshape(shape)?;
        Ok(Self::computed(value, Op::Reshape, self.alone()))
    }

    /// Two axes exchanged.
    ///
    /// # Errors
    ///
    /// As [`Tensor::transpose`].
    pub fn transpose(&self, a: usize, b: usize) -> Result<Var, TensorError> {
        let value = self.value().transpose(a, b)?;
        Ok(Self::computed(value, Op::Transpose(a, b), self.alone()))
    }

    /// The parent list of a one-input operation.
    fn alone(&self) -> Vec<Var> {
        vec![self.clone()]
    }

    /// The parent list of a two-input operation.
    fn and(&self, other: &Var) -> Vec<Var> {
        vec![self.clone(), other.clone()]
    }
}

/// Prints the value and gradient, but not the graph behind them.
impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var")
            .field("value", &self.value())
            .field("grad", &self.grad())
            .finish_non_exhaustive()
    }
}
```

:::

## Step 3 — src/backward.rs, milestone version {#l1-backward-m1}

The two rules.

- **`sqrt`:** $g/(2|y|)$. The `abs` turns $-0.0$ into $+0$, so the slope at both zeros is $+\infty$, as Part III's `ln_domain` does for `ln`.
- **`maximum`:** the gradient times a share, which is 1, ½ or 0, or NaN when either operand is NaN.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `zip_with(result, "sqrt", …)` | A rule that needs both $g$ and $y$ at each position. | [The square root](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-sqrt) |
| `share_of_maximum` as a plain `fn` | Called twice, with the operands swapped, so `to_a + to_b = g` at every position. | [The element-wise maximum](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum) |
| Returning the broadcast shape | `backward` already sums each gradient back to its parent's shape with `sum_to_shape`. | [Gradients through broadcasting](/course/part-3/theory/10-tensor-differentiation) |

**Alternatives not chosen.**

- *Slope 0 at a tie, like relu.* That is not symmetric: `maximum(a, b)` and `maximum(b, a)` would differentiate differently.
- *Gradient 0 for `sqrt` when $g = 0$.* That would hide the singularity at 0. IEEE arithmetic gives $0/0 = \text{NaN}$, and the course keeps that visible.

::: code-group

```rust [crates/deriva-tensor/src/backward.rs (milestone 1)]
//! Reverse-mode differentiation over the graph built by [`Var`] operations.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::autograd::{MatmulKernel, Node};
use crate::{Tensor, TensorError, Var};

/// How a node was computed, with the tensors its gradient rule needs.
pub(crate) enum Op {
    Leaf,
    Add,
    Sub,
    Mul(Tensor, Tensor),
    Div(Tensor, Tensor),
    MatMul(Tensor, Tensor, MatmulKernel),
    AddScalar,
    MulScalar(f64),
    Exp(Tensor),
    Ln(Tensor),
    Tanh(Tensor),
    Relu(Tensor),
    Sum,
    SumAxis(usize),
    Reshape,
    Transpose(usize, usize),
    Sqrt(Tensor),
    Maximum(Tensor, Tensor),
}

/// The gradient each parent receives, given the gradient `g` of the result.
/// Element-wise rules may return the broadcast shape; `backward` sums it back.
fn parent_gradients(node: &Node, g: &Tensor) -> Result<Vec<Tensor>, TensorError> {
    let parent_shape = |i: usize| node.parents[i].shape();
    Ok(match &node.op {
        Op::Leaf => vec![],
        Op::Add => vec![g.clone(), g.clone()],
        Op::Sub => vec![g.clone(), -g],
        Op::Mul(a, b) => vec![g.try_mul(b)?, g.try_mul(a)?],
        Op::Div(a, b) => {
            let to_a = g.try_div(b)?;
            let to_b = -&to_a.try_mul(a)?.try_div(b)?;
            vec![to_a, to_b]
        }
        Op::MatMul(a, b, kernel) => vec![
            kernel(g, &b.transpose(0, 1)?)?,
            kernel(&a.transpose(0, 1)?, g)?,
        ],
        Op::AddScalar => vec![g.clone()],
        Op::MulScalar(c) => vec![g.mul_scalar(*c)],
        Op::Exp(result) => vec![g.try_mul(result)?],
        Op::Ln(x) => vec![g.try_div(&x.map(ln_domain))?],
        Op::Tanh(result) => vec![g.zip_with(result, "tanh", |g, y| g * (1.0 - y * y))?],
        Op::Relu(x) => vec![g.try_mul(&x.map(relu_slope))?],
        Op::Sum => vec![g.broadcast_to(&parent_shape(0))?],
        Op::SumAxis(axis) => {
            let shape = parent_shape(0);
            let mut kept = shape.clone();
            kept[*axis] = 1;
            vec![g.reshape(&kept)?.broadcast_to(&shape)?]
        }
        Op::Reshape => vec![g.reshape(&parent_shape(0))?],
        Op::Transpose(a, b) => vec![g.transpose(*a, *b)?],
        Op::Sqrt(result) => vec![g.zip_with(result, "sqrt", |g, y| g / (2.0 * y.abs()))?],
        Op::Maximum(a, b) => vec![
            g.try_mul(&a.zip_with(b, "maximum", share_of_maximum)?)?,
            g.try_mul(&b.zip_with(a, "maximum", share_of_maximum)?)?,
        ],
    })
}

/// How much of the gradient of `max(a, b)` goes to `a`: all of it if `a` is
/// larger, half at a tie, NaN if either is NaN.
fn share_of_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

/// ln is NaN for a negative input, so its slope must be NaN there too.
/// Dividing by NaN gives NaN. `-0.0` becomes `0.0`, the same point, so its
/// slope is +inf like that of `0.0`, not -inf. Positive inputs are returned
/// unchanged, so `g / x` keeps its exact value where ln is defined.
fn ln_domain(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { x.abs() }
}

/// The slope of relu. NaN has no slope, and answering 0 would hide it.
fn relu_slope(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Every node that needs a gradient, each after all of its parents.
fn topological_order(root: &Var) -> Vec<Var> {
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![(root.clone(), false)];
    while let Some((var, parents_done)) = stack.pop() {
        if parents_done {
            order.push(var);
        } else if var.requires_grad() && visited.insert(Rc::as_ptr(&var.node)) {
            stack.push((var.clone(), true));
            for parent in &var.node.parents {
                stack.push((parent.clone(), false));
            }
        }
    }
    order
}

/// Adds `extra` to whatever is already there.
fn accumulate(existing: Option<Tensor>, extra: Tensor) -> Result<Tensor, TensorError> {
    match existing {
        Some(sum) => sum.try_add(&extra),
        None => Ok(extra),
    }
}

/// See [`Var::backward`].
pub(crate) fn backward(root: &Var) -> Result<(), TensorError> {
    let shape = root.shape();
    if root.value().len() != 1 {
        return Err(TensorError::NonScalarBackward { shape });
    }
    let order = topological_order(root);
    // Gradients of this pass only, so that a second pass starts fresh.
    let mut pass: HashMap<*const Node, Tensor> = HashMap::new();
    pass.insert(Rc::as_ptr(&root.node), Tensor::ones(&shape)?);

    for var in order.iter().rev() {
        let Some(g) = pass.remove(&Rc::as_ptr(&var.node)) else {
            continue;
        };
        for (parent, extra) in var
            .node
            .parents
            .iter()
            .zip(parent_gradients(&var.node, &g)?)
        {
            if parent.requires_grad() {
                let extra = extra.sum_to_shape(&parent.shape())?;
                let key = Rc::as_ptr(&parent.node);
                let sum = accumulate(pass.remove(&key), extra)?;
                pass.insert(key, sum);
            }
        }
        let total = accumulate(var.grad(), g)?;
        var.node.grad.replace(Some(total.to_contiguous()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_lists_each_shared_node_once_after_its_parents() {
        let x = Var::new(Tensor::scalar(2.0));
        let square = x.try_mul(&x).unwrap();
        let y = square.try_add(&x).unwrap();
        let order = topological_order(&y);
        let expected = [&x, &square, &y];
        assert_eq!(order.len(), 3);
        for (found, wanted) in order.iter().zip(expected) {
            assert!(Rc::ptr_eq(&found.node, &wanted.node));
        }
    }

    #[test]
    fn constants_are_left_out_of_the_order() {
        let x = Var::new(Tensor::scalar(2.0));
        let c = Var::constant(Tensor::scalar(3.0));
        assert_eq!(topological_order(&x.try_mul(&c).unwrap()).len(), 2);
        assert!(topological_order(&c).is_empty());
    }
}
```

:::

## Step 4 — A first example {#l1-example-m1}

Save this as `crates/deriva-tensor/examples/tensor_new_ops.rs`. Step 7 replaces it with the complete version.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_new_ops.rs (milestone 1)]
//! The new operations of Part XII, with their values and gradients.
use deriva_tensor::{Tensor, TensorError, Var};

fn show(name: &str, values: &Tensor) {
    let numbers: Vec<String> = values.iter().map(|x| format!("{x}")).collect();
    println!("{name:<28} [{}]", numbers.join(", "));
}

fn main() -> Result<(), TensorError> {
    // sqrt: the slope 1 / (2 sqrt(x)) grows without bound near 0.
    let x = Var::new(Tensor::vector(&[4.0, 9.0, 0.25, 0.0]));
    let y = x.sqrt();
    y.sum().backward()?;
    show("sqrt(x)", &y.value());
    show("d/dx sum sqrt(x)", &x.grad().unwrap());

    // maximum: the larger side gets the gradient; a tie splits it.
    let a = Var::new(Tensor::vector(&[1.0, 3.0, 2.0]));
    let b = Var::new(Tensor::vector(&[2.0, 3.0, 1.0]));
    let m = a.maximum(&b)?;
    m.sum().backward()?;
    show("maximum(a, b)", &m.value());
    show("gradient to a", &a.grad().unwrap());
    show("gradient to b", &b.grad().unwrap());

    Ok(())
}
```

:::

### Milestone 1: sqrt and maximum work {#l1-milestone}

Run the example from the workspace root:

```bash
cargo run --quiet --example tensor_new_ops
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example tensor_new_ops]
sqrt(x)                      [2, 3, 0.5, 0]
d/dx sum sqrt(x)             [0.25, 0.16666666666666666, 1, inf]
maximum(a, b)                [2, 3, 2]
gradient to a                [0, 0.5, 1]
gradient to b                [1, 0.5, 0]
```

:::

Check two of the lines by hand:

- **The square root.** $1/(2\sqrt{9}) = 1/6$. The gradient at 0 is `inf`, from $1/(2\cdot 0)$.
- **The maximum.** The middle pair is a tie at 3, so each side receives 0.5.

## Step 5 — src/autograd.rs, complete {#l1-autograd}

The complete file adds `max_axis`, `gather` and `set_grad`.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `x.max_axis(axis, true)` saved as `kept` | The rule needs the maximum of each lane in a shape that broadcasts against `x`. With `keep_dim` false, the value is the same numbers reshaped. | [The maximum along an axis](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-max-axis) |
| `Op::Gather(axis, indices.to_vec())` | The rule needs the indices, not the values. `to_vec` gives the node its own copy, because the caller's slice may not live as long as the graph. | [Gather and scatter-add](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather) |
| `set_grad` with a shape check and `to_contiguous` | Gradients stored by `backward` are contiguous and have the variable's shape. `set_grad` keeps both promises, so optimizers can read the gradient as before. | [Exploding Gradients and Clipping](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-set-grad) |

`set_grad` works on any variable, not only on leaves. A gradient on a computed node is only read by code that asks for it, and nothing in the engine does. Restricting it would need a new error variant, which means replacing `error.rs` too.

::: code-group

```rust [crates/deriva-tensor/src/autograd.rs]
//! Tensor variables that remember how they were computed.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::backward::{Op, backward};
use crate::{Tensor, TensorError};

pub(crate) type MatmulKernel = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

std::thread_local! {
    static MATMUL_KERNEL: Cell<MatmulKernel> = const { Cell::new(Tensor::matmul) };
}

struct RestoreKernel(MatmulKernel);

impl Drop for RestoreKernel {
    fn drop(&mut self) {
        MATMUL_KERNEL.set(self.0);
    }
}

/// One value in the computation graph.
pub(crate) struct Node {
    pub(crate) value: RefCell<Tensor>,
    pub(crate) grad: RefCell<Option<Tensor>>,
    pub(crate) op: Op,
    pub(crate) parents: Vec<Var>,
    pub(crate) requires_grad: bool,
}

/// A tensor in a computation graph.
///
/// Cloning a `Var` gives a second handle to the *same* node. Operations build
/// the graph as they compute; [`Var::backward`] walks it in reverse.
#[derive(Clone)]
pub struct Var {
    pub(crate) node: Rc<Node>,
}

impl Var {
    fn from_parts(value: Tensor, op: Op, parents: Vec<Var>, requires_grad: bool) -> Self {
        Self {
            node: Rc::new(Node {
                value: RefCell::new(value),
                grad: RefCell::new(None),
                op,
                parents,
                requires_grad,
            }),
        }
    }

    /// A leaf whose gradient is wanted: a parameter or an input to study.
    pub fn new(value: Tensor) -> Self {
        Self::from_parts(value, Op::Leaf, Vec::new(), true)
    }

    /// A leaf whose gradient is not wanted: data or a fixed number.
    pub fn constant(value: Tensor) -> Self {
        Self::from_parts(value, Op::Leaf, Vec::new(), false)
    }

    /// The result of an operation. It needs a gradient if any parent does.
    fn computed(value: Tensor, op: Op, parents: Vec<Var>) -> Self {
        let requires_grad = parents.iter().any(Var::requires_grad);
        if requires_grad {
            Self::from_parts(value, op, parents, true)
        } else {
            Self::constant(value) // nothing to differentiate: forget the history
        }
    }

    /// The current value. Cheap: the numbers are shared, not copied.
    pub fn value(&self) -> Tensor {
        self.node.value.borrow().clone()
    }

    /// The shape of the value.
    pub fn shape(&self) -> Vec<usize> {
        self.node.value.borrow().shape().to_vec()
    }

    /// The gradient accumulated by [`Var::backward`], or `None` before it.
    pub fn grad(&self) -> Option<Tensor> {
        self.node.grad.borrow().clone()
    }

    /// Whether `backward` computes a gradient for this variable.
    pub fn requires_grad(&self) -> bool {
        self.node.requires_grad
    }

    /// Whether this variable has no recorded operation: it was created
    /// directly, or every operand of the operation that made it was constant.
    pub fn is_leaf(&self) -> bool {
        matches!(self.node.op, Op::Leaf)
    }

    /// Forgets the accumulated gradient of this variable.
    pub fn zero_grad(&self) {
        self.node.grad.replace(None);
    }

    /// Replaces the accumulated gradient, for example to clip it before an
    /// optimizer step.
    ///
    /// # Errors
    ///
    /// [`TensorError::ShapeMismatch`] unless `grad` has this variable's shape.
    pub fn set_grad(&self, grad: Tensor) -> Result<(), TensorError> {
        let shape = self.shape();
        if grad.shape() != shape {
            return Err(TensorError::ShapeMismatch {
                op: "set_grad",
                left: shape,
                right: grad.shape().to_vec(),
            });
        }
        self.node.grad.replace(Some(grad.to_contiguous()));
        Ok(())
    }

    /// Replaces a leaf's value, for example after an optimizer step.
    ///
    /// Graphs built earlier keep the values they were computed with.
    ///
    /// # Errors
    ///
    /// [`TensorError::NotALeaf`], or [`TensorError::ShapeMismatch`] if the new
    /// value has another shape.
    pub fn set_value(&self, value: Tensor) -> Result<(), TensorError> {
        if !self.is_leaf() {
            return Err(TensorError::NotALeaf);
        }
        let shape = self.shape();
        if value.shape() != shape {
            return Err(TensorError::ShapeMismatch {
                op: "set_value",
                left: shape,
                right: value.shape().to_vec(),
            });
        }
        self.node.value.replace(value);
        Ok(())
    }

    /// The same value as a constant, cut off from the graph.
    pub fn detach(&self) -> Var {
        Self::constant(self.value())
    }

    /// Computes the gradient of this one-element value with respect to every
    /// variable it depends on, and adds each to that variable's gradient.
    ///
    /// # Errors
    ///
    /// [`TensorError::NonScalarBackward`] if the value does not have exactly
    /// one element.
    pub fn backward(&self) -> Result<(), TensorError> {
        backward(self)
    }

    /// Element-wise sum, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_add`].
    pub fn try_add(&self, other: &Var) -> Result<Var, TensorError> {
        let value = self.value().try_add(&other.value())?;
        Ok(Self::computed(value, Op::Add, self.and(other)))
    }

    /// Element-wise difference, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_sub`].
    pub fn try_sub(&self, other: &Var) -> Result<Var, TensorError> {
        let value = self.value().try_sub(&other.value())?;
        Ok(Self::computed(value, Op::Sub, self.and(other)))
    }

    /// Element-wise product, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_mul`].
    pub fn try_mul(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.try_mul(&b)?;
        Ok(Self::computed(value, Op::Mul(a, b), self.and(other)))
    }

    /// Element-wise quotient, with broadcasting.
    ///
    /// # Errors
    ///
    /// As [`Tensor::try_div`].
    pub fn try_div(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.try_div(&b)?;
        Ok(Self::computed(value, Op::Div(a, b), self.and(other)))
    }

    /// Runs a synchronous CPU scope with a selected `f64` matrix product.
    ///
    /// The function must obey the shape and numerical contract of
    /// [`Tensor::matmul`]. Each new matrix-product node saves the function
    /// so its backward pass uses it even after this scope ends.
    /// Nested scopes restore the previous function when they exit.
    pub fn with_matmul_kernel<R>(
        kernel: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
        run: impl FnOnce() -> R,
    ) -> R {
        let _restore = RestoreKernel(MATMUL_KERNEL.replace(kernel));
        run()
    }

    /// Matrix product.
    ///
    /// # Errors
    ///
    /// As [`Tensor::matmul`].
    pub fn matmul(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let kernel = MATMUL_KERNEL.get();
        let value = kernel(&a, &b)?;
        Ok(Self::computed(
            value,
            Op::MatMul(a, b, kernel),
            self.and(other),
        ))
    }

    /// Every element negated.
    pub fn negate(&self) -> Var {
        self.mul_scalar(-1.0)
    }

    /// Adds one number to every element.
    pub fn add_scalar(&self, c: f64) -> Var {
        Self::computed(self.value().add_scalar(c), Op::AddScalar, self.alone())
    }

    /// Multiplies every element by one number.
    pub fn mul_scalar(&self, c: f64) -> Var {
        Self::computed(self.value().mul_scalar(c), Op::MulScalar(c), self.alone())
    }

    /// `e` to the power of every element.
    pub fn exp(&self) -> Var {
        let value = self.value().exp();
        Self::computed(value.clone(), Op::Exp(value), self.alone())
    }

    /// The natural logarithm of every element.
    pub fn ln(&self) -> Var {
        let x = self.value();
        Self::computed(x.ln(), Op::Ln(x), self.alone())
    }

    /// The hyperbolic tangent of every element.
    pub fn tanh(&self) -> Var {
        let value = self.value().tanh();
        Self::computed(value.clone(), Op::Tanh(value), self.alone())
    }

    /// `max(0, x)` for every element. The slope at 0 is taken to be 0.
    pub fn relu(&self) -> Var {
        let x = self.value();
        Self::computed(x.relu(), Op::Relu(x), self.alone())
    }

    /// The square root of every element. Its slope `1 / (2 sqrt(x))` is
    /// infinite at 0 (also for `-0.0`) and NaN for negative elements.
    pub fn sqrt(&self) -> Var {
        let value = self.value().sqrt();
        Self::computed(value.clone(), Op::Sqrt(value), self.alone())
    }

    /// The larger of each pair of matching elements, with broadcasting. At a
    /// tie each side receives half of the gradient.
    ///
    /// # Errors
    ///
    /// As [`Tensor::maximum`].
    pub fn maximum(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.maximum(&b)?;
        Ok(Self::computed(value, Op::Maximum(a, b), self.and(other)))
    }

    /// The maximum along one axis. `keep_dim` leaves that axis with length 1.
    /// The gradient goes to the largest element of each lane; `k` tied
    /// largest elements receive `1/k` of it each.
    ///
    /// # Errors
    ///
    /// As [`Tensor::max_axis`].
    pub fn max_axis(&self, axis: usize, keep_dim: bool) -> Result<Var, TensorError> {
        let x = self.value();
        let kept = x.max_axis(axis, true)?;
        let value = if keep_dim {
            kept.clone()
        } else {
            let mut shape = x.shape().to_vec();
            shape.remove(axis);
            kept.reshape(&shape)?
        };
        Ok(Self::computed(
            value,
            Op::MaxAxis(x, kept, axis),
            self.alone(),
        ))
    }

    /// The slices at `indices` along `axis`, in that order; see
    /// [`Tensor::gather`]. The gradient of a slice chosen several times is the
    /// sum of the gradients of its copies.
    ///
    /// # Errors
    ///
    /// As [`Tensor::gather`].
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Var, TensorError> {
        let value = self.value().gather(axis, indices)?;
        let op = Op::Gather(axis, indices.to_vec());
        Ok(Self::computed(value, op, self.alone()))
    }

    /// The sum of all elements, as a scalar.
    pub fn sum(&self) -> Var {
        let value = Tensor::scalar(self.value().sum());
        Self::computed(value, Op::Sum, self.alone())
    }

    /// The mean of all elements, as a scalar.
    ///
    /// # Errors
    ///
    /// As [`Tensor::mean`].
    pub fn mean(&self) -> Result<Var, TensorError> {
        let x = self.value();
        x.mean()?; // reports an empty tensor
        Ok(self.sum().mul_scalar(1.0 / x.len() as f64))
    }

    /// Sums along one axis. `keep_dim` leaves that axis with length 1.
    ///
    /// # Errors
    ///
    /// As [`Tensor::sum_axis`].
    pub fn sum_axis(&self, axis: usize, keep_dim: bool) -> Result<Var, TensorError> {
        let value = self.value().sum_axis(axis, keep_dim)?;
        Ok(Self::computed(value, Op::SumAxis(axis), self.alone()))
    }

    /// The same elements under another shape.
    ///
    /// # Errors
    ///
    /// As [`Tensor::reshape`].
    pub fn reshape(&self, shape: &[usize]) -> Result<Var, TensorError> {
        let value = self.value().reshape(shape)?;
        Ok(Self::computed(value, Op::Reshape, self.alone()))
    }

    /// Two axes exchanged.
    ///
    /// # Errors
    ///
    /// As [`Tensor::transpose`].
    pub fn transpose(&self, a: usize, b: usize) -> Result<Var, TensorError> {
        let value = self.value().transpose(a, b)?;
        Ok(Self::computed(value, Op::Transpose(a, b), self.alone()))
    }

    /// The parent list of a one-input operation.
    fn alone(&self) -> Vec<Var> {
        vec![self.clone()]
    }

    /// The parent list of a two-input operation.
    fn and(&self, other: &Var) -> Vec<Var> {
        vec![self.clone(), other.clone()]
    }
}

/// Prints the value and gradient, but not the graph behind them.
impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var")
            .field("value", &self.value())
            .field("grad", &self.grad())
            .finish_non_exhaustive()
    }
}
```

:::

## Step 6 — src/backward.rs, complete {#l1-backward}

The two remaining rules:

- **`max_axis`:** build a mask with 1 at each lane's maximum, count the ones per lane, and give each marked position $g/k$. A NaN maximum makes the whole lane's mask NaN.
- **`gather`:** a scatter-add of $g$ into a tensor of the parent's shape.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `is_lane_maximum` through `zip_with(kept, …)` | `kept` broadcasts along the reduced axis, so each element is compared with its own lane's maximum. | [The maximum along an axis](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-max-axis) |
| `mask.sum_axis(axis, true)` | The number of tied maxima per lane, as a divisor that broadcasts back. | [Reducing along an axis](/course/part-3/theory/07-reductions#axis) |
| `g.reshape(kept.shape())` | $g$ arrives in the reduced shape, with or without `keep_dim`. Reshaping to the kept shape works for both. | [Tensor differentiation](/course/part-3/theory/10-tensor-differentiation) |
| `g.scatter_add(axis, indices, &parent_shape(0))` | The adjoint of gather. The parent's shape is the one `Op::Sum` and `Op::Reshape` already use. | [Gather and scatter-add](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather) |

**Alternatives not chosen.**

- *All of $g$ to the first maximum.* That is what PyTorch's `max(dim)` does, because it returns indices. It depends on the order of the elements and breaks the symmetry of the theory.
- *All of $g$ to every tied maximum.* The lane's gradients would then add up to $k\cdot g$.

::: code-group

```rust [crates/deriva-tensor/src/backward.rs]
//! Reverse-mode differentiation over the graph built by [`Var`] operations.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::autograd::{MatmulKernel, Node};
use crate::{Tensor, TensorError, Var};

/// How a node was computed, with the tensors its gradient rule needs.
pub(crate) enum Op {
    Leaf,
    Add,
    Sub,
    Mul(Tensor, Tensor),
    Div(Tensor, Tensor),
    MatMul(Tensor, Tensor, MatmulKernel),
    AddScalar,
    MulScalar(f64),
    Exp(Tensor),
    Ln(Tensor),
    Tanh(Tensor),
    Relu(Tensor),
    Sum,
    SumAxis(usize),
    Reshape,
    Transpose(usize, usize),
    Sqrt(Tensor),
    Maximum(Tensor, Tensor),
    MaxAxis(Tensor, Tensor, usize),
    Gather(usize, Vec<usize>),
}

/// The gradient each parent receives, given the gradient `g` of the result.
/// Element-wise rules may return the broadcast shape; `backward` sums it back.
fn parent_gradients(node: &Node, g: &Tensor) -> Result<Vec<Tensor>, TensorError> {
    let parent_shape = |i: usize| node.parents[i].shape();
    Ok(match &node.op {
        Op::Leaf => vec![],
        Op::Add => vec![g.clone(), g.clone()],
        Op::Sub => vec![g.clone(), -g],
        Op::Mul(a, b) => vec![g.try_mul(b)?, g.try_mul(a)?],
        Op::Div(a, b) => {
            let to_a = g.try_div(b)?;
            let to_b = -&to_a.try_mul(a)?.try_div(b)?;
            vec![to_a, to_b]
        }
        Op::MatMul(a, b, kernel) => vec![
            kernel(g, &b.transpose(0, 1)?)?,
            kernel(&a.transpose(0, 1)?, g)?,
        ],
        Op::AddScalar => vec![g.clone()],
        Op::MulScalar(c) => vec![g.mul_scalar(*c)],
        Op::Exp(result) => vec![g.try_mul(result)?],
        Op::Ln(x) => vec![g.try_div(&x.map(ln_domain))?],
        Op::Tanh(result) => vec![g.zip_with(result, "tanh", |g, y| g * (1.0 - y * y))?],
        Op::Relu(x) => vec![g.try_mul(&x.map(relu_slope))?],
        Op::Sum => vec![g.broadcast_to(&parent_shape(0))?],
        Op::SumAxis(axis) => {
            let shape = parent_shape(0);
            let mut kept = shape.clone();
            kept[*axis] = 1;
            vec![g.reshape(&kept)?.broadcast_to(&shape)?]
        }
        Op::Reshape => vec![g.reshape(&parent_shape(0))?],
        Op::Transpose(a, b) => vec![g.transpose(*a, *b)?],
        Op::Sqrt(result) => vec![g.zip_with(result, "sqrt", |g, y| g / (2.0 * y.abs()))?],
        Op::Maximum(a, b) => vec![
            g.try_mul(&a.zip_with(b, "maximum", share_of_maximum)?)?,
            g.try_mul(&b.zip_with(a, "maximum", share_of_maximum)?)?,
        ],
        Op::MaxAxis(x, kept, axis) => {
            let mask = x.zip_with(kept, "max_axis", is_lane_maximum)?;
            let ties = mask.sum_axis(*axis, true)?;
            let each = g.reshape(kept.shape())?.try_div(&ties)?;
            vec![mask.try_mul(&each)?]
        }
        Op::Gather(axis, indices) => vec![g.scatter_add(*axis, indices, &parent_shape(0))?],
    })
}

/// How much of the gradient of `max(a, b)` goes to `a`: all of it if `a` is
/// larger, half at a tie, NaN if either is NaN.
fn share_of_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

/// 1 where `x` equals its lane's maximum `m`, else 0. A NaN maximum makes
/// the whole lane NaN, so a NaN anywhere in a lane reaches every gradient.
fn is_lane_maximum(x: f64, m: f64) -> f64 {
    if m.is_nan() {
        f64::NAN
    } else if x == m {
        1.0
    } else {
        0.0
    }
}

/// ln is NaN for a negative input, so its slope must be NaN there too.
/// Dividing by NaN gives NaN. `-0.0` becomes `0.0`, the same point, so its
/// slope is +inf like that of `0.0`, not -inf. Positive inputs are returned
/// unchanged, so `g / x` keeps its exact value where ln is defined.
fn ln_domain(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { x.abs() }
}

/// The slope of relu. NaN has no slope, and answering 0 would hide it.
fn relu_slope(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Every node that needs a gradient, each after all of its parents.
fn topological_order(root: &Var) -> Vec<Var> {
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![(root.clone(), false)];
    while let Some((var, parents_done)) = stack.pop() {
        if parents_done {
            order.push(var);
        } else if var.requires_grad() && visited.insert(Rc::as_ptr(&var.node)) {
            stack.push((var.clone(), true));
            for parent in &var.node.parents {
                stack.push((parent.clone(), false));
            }
        }
    }
    order
}

/// Adds `extra` to whatever is already there.
fn accumulate(existing: Option<Tensor>, extra: Tensor) -> Result<Tensor, TensorError> {
    match existing {
        Some(sum) => sum.try_add(&extra),
        None => Ok(extra),
    }
}

/// See [`Var::backward`].
pub(crate) fn backward(root: &Var) -> Result<(), TensorError> {
    let shape = root.shape();
    if root.value().len() != 1 {
        return Err(TensorError::NonScalarBackward { shape });
    }
    let order = topological_order(root);
    // Gradients of this pass only, so that a second pass starts fresh.
    let mut pass: HashMap<*const Node, Tensor> = HashMap::new();
    pass.insert(Rc::as_ptr(&root.node), Tensor::ones(&shape)?);

    for var in order.iter().rev() {
        let Some(g) = pass.remove(&Rc::as_ptr(&var.node)) else {
            continue;
        };
        for (parent, extra) in var
            .node
            .parents
            .iter()
            .zip(parent_gradients(&var.node, &g)?)
        {
            if parent.requires_grad() {
                let extra = extra.sum_to_shape(&parent.shape())?;
                let key = Rc::as_ptr(&parent.node);
                let sum = accumulate(pass.remove(&key), extra)?;
                pass.insert(key, sum);
            }
        }
        let total = accumulate(var.grad(), g)?;
        var.node.grad.replace(Some(total.to_contiguous()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_lists_each_shared_node_once_after_its_parents() {
        let x = Var::new(Tensor::scalar(2.0));
        let square = x.try_mul(&x).unwrap();
        let y = square.try_add(&x).unwrap();
        let order = topological_order(&y);
        let expected = [&x, &square, &y];
        assert_eq!(order.len(), 3);
        for (found, wanted) in order.iter().zip(expected) {
            assert!(Rc::ptr_eq(&found.node, &wanted.node));
        }
    }

    #[test]
    fn constants_are_left_out_of_the_order() {
        let x = Var::new(Tensor::scalar(2.0));
        let c = Var::constant(Tensor::scalar(3.0));
        assert_eq!(topological_order(&x.try_mul(&c).unwrap()).len(), 2);
        assert!(topological_order(&c).is_empty());
    }
}
```

:::

## Step 7 — Tests and the complete example {#l1-tests}

Two kinds of tests:

- **Finite differences** on inputs whose values are at least 0.17 apart, so no tie or kink is within the step.
- **Exact tests at the corners:**
  - zeros of both signs;
  - $0\cdot\infty$;
  - negative numbers;
  - ties of two and four;
  - NaN in a lane;
  - lanes of $-\infty$;
  - an empty axis;
  - repeated and unused indices;
  - a NaN in a row that `gather` does not choose.

The checker is a copy of the one in Part III's `gradient_check.rs`, because each integration-test file is its own crate.

::: code-group

```rust [crates/deriva-tensor/tests/new_operations.rs]
//! The four operations of Part XII: sqrt, maximum, max_axis and gather.
//! Finite differences away from corners; exact values at the corners.

use deriva_core::central_difference;
use deriva_tensor::{Tensor, TensorError, Var};

const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

type Function = fn(&[Var]) -> Result<Var, TensorError>;

/// Weights every element differently, so misplaced gradients cannot cancel.
fn weighted_sum(y: &Var) -> Result<Var, TensorError> {
    let weights = Tensor::arange(y.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&y.shape())?;
    Ok(y.try_mul(&Var::constant(weights))?.sum())
}

fn loss_value(f: Function, inputs: &[Tensor]) -> f64 {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    let loss = weighted_sum(&f(&vars).unwrap()).unwrap();
    loss.value().item().unwrap()
}

/// Compares every element of every input's gradient with a central difference.
fn check(name: &str, f: Function, inputs: &[Tensor]) {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    for (which, input) in inputs.iter().enumerate() {
        let grad = vars[which].grad().expect("every input affects the loss");
        assert_eq!(grad.shape(), input.shape(), "{name}: input {which}");
        let values = input.to_vec();
        for (position, &computed) in grad.to_vec().iter().enumerate() {
            let at = |x: f64| {
                let mut changed = values.clone();
                changed[position] = x;
                let mut all = inputs.to_vec();
                all[which] = Tensor::from_vec(changed, input.shape()).unwrap();
                loss_value(f, &all)
            };
            let estimate = central_difference(at, values[position], H).unwrap();
            assert!(
                (computed - estimate).abs() < TOLERANCE * estimate.abs().max(1.0),
                "{name}: input {which}, element {position}: {computed} vs {estimate}"
            );
        }
    }
}

/// Distinct values at least 0.17 apart, so no maximum is tied within `H`.
fn distinct(shape: &[usize], start: f64) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| start + (i * 7 % 11) as f64 * 0.17 + i as f64 * 0.01);
    Tensor::from_vec(values.collect(), shape).unwrap()
}

fn gradient_of(x: &Var, y: &Var) -> Vec<f64> {
    weighted_sum(y).unwrap().backward().unwrap();
    x.grad().unwrap().to_vec()
}

#[test]
fn sqrt_matches_finite_differences() {
    check("sqrt", |v| Ok(v[0].sqrt()), &[distinct(&[2, 3], 0.3)]);
}

#[test]
fn maximum_matches_finite_differences_with_broadcasting() {
    let a = distinct(&[2, 3], 0.2);
    let b = Tensor::vector(&[0.9, 1.05, 2.0]);
    check("maximum", |v| v[0].maximum(&v[1]), &[a, b]);
}

#[test]
fn max_axis_matches_finite_differences_on_both_axes() {
    let x = distinct(&[3, 4], -1.0);
    check(
        "max_axis 0",
        |v| v[0].max_axis(0, false),
        std::slice::from_ref(&x),
    );
    check("max_axis 1", |v| v[0].max_axis(1, true), &[x]);
}

#[test]
fn gather_matches_finite_differences_with_repeated_indices() {
    let x = distinct(&[4, 3], 0.1);
    check(
        "gather rows",
        |v| v[0].gather(0, &[3, 1, 3, 3]),
        std::slice::from_ref(&x),
    );
    check("gather columns", |v| v[0].gather(1, &[2, 0]), &[x]);
}

#[test]
fn sqrt_slope_at_zero_is_infinite_for_both_zeros_and_nan_for_a_zero_gradient() {
    let x = Var::new(Tensor::vector(&[0.0, -0.0, 4.0]));
    let y = x.sqrt();
    y.sum().backward().unwrap();
    assert_eq!(
        x.grad().unwrap().to_vec(),
        [f64::INFINITY, f64::INFINITY, 0.25]
    );

    let z = Var::new(Tensor::vector(&[0.0]));
    z.sqrt().mul_scalar(0.0).sum().backward().unwrap();
    assert!(
        z.grad().unwrap().item().unwrap().is_nan(),
        "0 times infinity"
    );
}

#[test]
fn sqrt_of_a_negative_number_or_nan_gives_nan_value_and_gradient() {
    let x = Var::new(Tensor::vector(&[-1.0, f64::NAN]));
    let y = x.sqrt();
    assert!(y.value().iter().all(f64::is_nan));
    y.sum().backward().unwrap();
    assert!(x.grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn maximum_splits_a_tie_in_half_and_keeps_nan_visible() {
    let a = Var::new(Tensor::vector(&[1.0, 3.0, 2.0, f64::NAN]));
    let b = Var::new(Tensor::vector(&[2.0, 3.0, 1.0, 0.0]));
    let m = a.maximum(&b).unwrap();
    assert_eq!(m.value().get(&[1]), Ok(3.0));
    assert!(m.value().get(&[3]).unwrap().is_nan());
    m.sum().backward().unwrap();
    let (ga, gb) = (a.grad().unwrap().to_vec(), b.grad().unwrap().to_vec());
    assert_eq!(ga[..3], [0.0, 0.5, 1.0]);
    assert_eq!(gb[..3], [1.0, 0.5, 0.0]);
    assert!(ga[3].is_nan() && gb[3].is_nan());
}

#[test]
fn max_axis_shares_the_gradient_among_tied_maxima() {
    let x = Var::new(Tensor::from_vec(vec![4.0, 1.0, 4.0, 4.0, 2.0, 7.0], &[2, 3]).unwrap());
    let m = x.max_axis(1, false).unwrap();
    assert_eq!(m.value().to_vec(), [4.0, 7.0]);
    m.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.5, 0.0, 0.5, 0.0, 0.0, 1.0]);

    let lanes = Var::new(Tensor::from_vec(vec![3.0; 4], &[1, 4]).unwrap());
    lanes.max_axis(1, true).unwrap().sum().backward().unwrap();
    assert_eq!(lanes.grad().unwrap().to_vec(), [0.25; 4]);
}

#[test]
fn max_axis_with_nan_spoils_the_whole_lane_and_handles_infinities() {
    let x = Var::new(
        Tensor::from_vec(
            vec![
                1.0,
                f64::NAN,
                2.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
            ],
            &[3, 2],
        )
        .unwrap(),
    );
    let m = x.max_axis(1, false).unwrap();
    let values = m.value().to_vec();
    assert!(values[0].is_nan());
    assert_eq!(values[1..], [2.0, f64::INFINITY]);
    m.sum().backward().unwrap();
    let g = x.grad().unwrap().to_vec();
    assert!(g[0].is_nan() && g[1].is_nan(), "the whole NaN lane");
    assert_eq!(g[2..], [1.0, 0.0, 0.0, 1.0]);

    let lane = Var::new(Tensor::from_vec(vec![f64::NEG_INFINITY; 2], &[1, 2]).unwrap());
    lane.max_axis(1, false).unwrap().sum().backward().unwrap();
    assert_eq!(lane.grad().unwrap().to_vec(), [0.5, 0.5]);
}

#[test]
fn max_axis_rejects_an_empty_axis() {
    let x = Var::new(Tensor::zeros(&[2, 0]).unwrap());
    assert_eq!(
        x.max_axis(1, false).err(),
        Some(TensorError::EmptyReduction { op: "max" })
    );
}

#[test]
fn gather_accumulates_repeated_indices_and_leaves_unused_rows_at_zero() {
    let table = Var::new(Tensor::from_vec((0..8).map(f64::from).collect(), &[4, 2]).unwrap());
    let rows = table.gather(0, &[2, 0, 2]).unwrap();
    assert_eq!(rows.value().to_vec(), [4.0, 5.0, 0.0, 1.0, 4.0, 5.0]);
    let g = gradient_of(&table, &rows);
    // Weights 0.5, 1.0 | 1.5, 2.0 | 2.5, 3.0 for the three chosen rows.
    assert_eq!(g, [1.5, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
}

#[test]
fn gather_does_not_spread_a_nan_from_an_unchosen_row() {
    let table = Tensor::from_vec(vec![1.0, 2.0, f64::NAN, 4.0], &[2, 2]).unwrap();
    let chosen = Var::constant(table.clone()).gather(0, &[0, 0]).unwrap();
    assert_eq!(chosen.value().to_vec(), [1.0, 2.0, 1.0, 2.0]);
    // The one-hot product touches every row, and 0 * NaN is NaN.
    let one_hot = Var::constant(Tensor::from_vec(vec![1.0, 0.0, 1.0, 0.0], &[2, 2]).unwrap());
    let product = one_hot
        .matmul(&Var::constant(table))
        .unwrap()
        .value()
        .to_vec();
    assert!(product[0].is_nan() && product[2].is_nan());
    assert_eq!([product[1], product[3]], [2.0, 2.0]);
}

#[test]
fn gather_picks_the_same_numbers_as_a_one_hot_product() {
    let logits = Tensor::from_vec(vec![0.5, -1.25, 2.0, 3.0, 0.0, -0.5], &[2, 3]).unwrap();
    let labels = [2, 0];
    let flat = Var::new(logits.clone());
    let picked = flat
        .reshape(&[6])
        .unwrap()
        .gather(0, &[labels[0], 3 + labels[1]])
        .unwrap()
        .sum();
    let one_hot = Tensor::from_vec(vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0], &[2, 3]).unwrap();
    let product = Var::new(logits);
    let masked = product.try_mul(&Var::constant(one_hot)).unwrap().sum();
    assert_eq!(picked.value().item(), masked.value().item());
    picked.backward().unwrap();
    masked.backward().unwrap();
    assert_eq!(flat.grad(), product.grad());
}

#[test]
fn set_grad_replaces_a_gradient_of_the_same_shape_only() {
    let x = Var::new(Tensor::vector(&[3.0, 4.0]));
    x.try_mul(&x).unwrap().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [6.0, 8.0]);
    x.set_grad(Tensor::vector(&[0.6, 0.8])).unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.6, 0.8]);
    assert!(matches!(
        x.set_grad(Tensor::vector(&[1.0])),
        Err(TensorError::ShapeMismatch { op: "set_grad", .. })
    ));
    assert_eq!(x.grad().unwrap().to_vec(), [0.6, 0.8]);
}
```

:::

::: code-group

```rust [crates/deriva-tensor/examples/tensor_new_ops.rs]
//! The new operations of Part XII, with their values and gradients.
use deriva_tensor::{Tensor, TensorError, Var};

fn show(name: &str, values: &Tensor) {
    let numbers: Vec<String> = values.iter().map(|x| format!("{x}")).collect();
    println!("{name:<28} [{}]", numbers.join(", "));
}

fn main() -> Result<(), TensorError> {
    // sqrt: the slope 1 / (2 sqrt(x)) grows without bound near 0.
    let x = Var::new(Tensor::vector(&[4.0, 9.0, 0.25, 0.0]));
    let y = x.sqrt();
    y.sum().backward()?;
    show("sqrt(x)", &y.value());
    show("d/dx sum sqrt(x)", &x.grad().unwrap());

    // maximum: the larger side gets the gradient; a tie splits it.
    let a = Var::new(Tensor::vector(&[1.0, 3.0, 2.0]));
    let b = Var::new(Tensor::vector(&[2.0, 3.0, 1.0]));
    let m = a.maximum(&b)?;
    m.sum().backward()?;
    show("maximum(a, b)", &m.value());
    show("gradient to a", &a.grad().unwrap());
    show("gradient to b", &b.grad().unwrap());

    // max_axis: per row, the largest element; two tied 4s share.
    let rows = Var::new(Tensor::from_vec(
        vec![4.0, 1.0, 4.0, 0.5, 2.0, 7.0],
        &[2, 3],
    )?);
    let largest = rows.max_axis(1, false)?;
    largest.sum().backward()?;
    show("max_axis(rows, 1)", &largest.value());
    show("gradient to rows", &rows.grad().unwrap());

    // gather: rows 2, 0, 2 of a table; row 2's gradient adds up twice.
    let table = Var::new(Tensor::from_vec((0..8).map(f64::from).collect(), &[4, 2])?);
    let chosen = table.gather(0, &[2, 0, 2])?;
    chosen.sum().backward()?;
    show("gather(table, 0, [2, 0, 2])", &chosen.value());
    show("gradient to table", &table.grad().unwrap());

    // The cross-entropy pick, two ways: one entry per row.
    let logits = Tensor::from_vec(vec![0.5, -1.25, 2.0, 3.0, 0.0, -0.5], &[2, 3])?;
    let labels = [2, 0];
    let positions: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(row, &c)| row * 3 + c)
        .collect();
    let by_gather = Var::new(logits.clone())
        .reshape(&[6])?
        .gather(0, &positions)?;
    let mut mask = vec![0.0; 6];
    for &p in &positions {
        mask[p] = 1.0;
    }
    let one_hot = Var::constant(Tensor::from_vec(mask, &[2, 3])?);
    let by_product = Var::new(logits).try_mul(&one_hot)?.sum_axis(1, false)?;
    show("picked by gather", &by_gather.value());
    show("picked by one-hot product", &by_product.value());
    Ok(())
}
```

:::

Run the tests, then the example:

```bash
cargo test -p deriva-tensor --test new_operations
cargo run --quiet --example tensor_new_ops
```

The test command reports `test result: ok. 14 passed`.

::: code-group

```text [Output of: cargo run --quiet --example tensor_new_ops]
sqrt(x)                      [2, 3, 0.5, 0]
d/dx sum sqrt(x)             [0.25, 0.16666666666666666, 1, inf]
maximum(a, b)                [2, 3, 2]
gradient to a                [0, 0.5, 1]
gradient to b                [1, 0.5, 0]
max_axis(rows, 1)            [4, 7]
gradient to rows             [0.5, 0, 0.5, 0, 0, 1]
gather(table, 0, [2, 0, 2])  [4, 5, 0, 1, 4, 5]
gradient to table            [1, 1, 0, 0, 2, 2, 0, 0]
picked by gather             [2, 3]
picked by one-hot product    [2, 3]
```

:::

The last two lines are the [cross-entropy pick](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-pick), done both ways. Row 0 has label 2 and row 1 has label 0, so the flat positions are $0\cdot 3 + 2 = 2$ and $1\cdot 3 + 0 = 3$. The values agree exactly here. The test `gather_picks_the_same_numbers_as_a_one_hot_product` also checks that the gradients agree.

## Step 8 — Everything earlier still holds {#l1-recheck}

Run the whole workspace:

```bash
scripts/check.sh
```

Every earlier test passes unchanged, because no existing rule or line changed. The new variants only add arms to the `match`.

Why the earlier parts are safe:

- **Lessons and snapshots.** The course's verifier replays the lessons in order. Part III and Part VII still run against their own versions of these files, and only lessons from here on see the new ones.
- **Checkpoint exercises.** [Part III's debugging exercise](/course/part-3/practice/checkpoint) breaks lines in `backward.rs`. It is checked on the lessons through Part III, so it uses Part III's file. Part VII has no such exercise.
- **Recorded outputs.** Before this part was published, the outputs recorded in Parts VII to XI were run again on the code as it stands after this part. They matched. Among them were Part IX's translation experiment, Part X's language model and Part XI's command-line program.

## Experiments {#l1-experiments}

- **The NaN shortcut.** Replace the body of `larger` with `a.max(b)`. Predict which test fails, then run `cargo test -p deriva-tensor`.
- **First maximum only.** In `is_lane_maximum`, mark only the first maximum of each lane. Hint: that is not possible element by element, which is one reason the rule shares the gradient.
- **A missing rule.** Add a variant `Op::Abs(Tensor)` without a rule and read the compiler's message about the non-exhaustive `match`.

## Common mistakes and debugging {#l1-mistakes}

**Pasting Step 2 without Step 3.** The milestone version of `autograd.rs` uses `Op::Sqrt`, which only exists after Step 3. The compiler reports:

```text
error[E0599]: no variant, associated function, or constant named `Sqrt` found for enum `Op` in the current scope
```

and the same for `Maximum`. Paste both files, then build.

**Forgetting the `abs` in the sqrt rule.** With `g / (2.0 * y)`, the gradient at `-0.0` is `-inf`, and `sqrt_slope_at_zero_is_infinite_for_both_zeros_and_nan_for_a_zero_gradient` fails.

**Overwriting instead of adding in `scatter_add`.** With `*sum = extra`, a row chosen twice receives only the last gradient. `cargo test -p deriva-tensor` stops at the first failing test binary, the unit tests, where `ops::tests::gather_copies_slices_and_scatter_add_sums_them_back` fails. Run `cargo test -p deriva-tensor --test new_operations` (or add `--no-fail-fast`) to see that `gather_accumulates_repeated_indices_and_leaves_unused_rows_at_zero` and `gather_matches_finite_differences_with_repeated_indices` fail too; the first reports the table gradient.

## Completion criteria {#l1-completion}

- [ ] `cargo test -p deriva-tensor --test new_operations` passes all 14 tests.
- [ ] `scripts/check.sh` passes for the whole workspace.
- [ ] My `tensor_new_ops` output matches the one above.
- [ ] I can explain the gradient of each new operation at its corner.

## Next {#l1-next}

[Losses from the New Operations](/course/part-12/implementation/02-losses-from-the-new-operations) creates the crate `deriva-train` and uses `gather` for the cross-entropy pick.
