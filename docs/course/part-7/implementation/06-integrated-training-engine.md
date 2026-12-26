---
track: implementation
lesson: Part VII · Implementation lesson 6
status: available
prerequisites:
  - text: Kernel Selection
    link: /course/part-7/theory/06-kernel-selection
  - text: Training Loop
    link: /course/part-4/implementation/06-training-loop
  - text: Model Serialization
    link: /course/part-7/implementation/05-model-serialization
companions:
  - text: Systems Exercises
    link: /course/part-7/practice/exercises
  - text: Part VII Checkpoint
    link: /course/part-7/practice/checkpoint
---

# Integrated Training Engine

<script setup>
import { withBase } from 'vitepress'
</script>

<LessonMeta />

The training loop already gets logits from each layer, builds a loss and differentiates it. Give its existing matrix products a CPU kernel choice while leaving the optimizer, the graph walk and each derivative formula in place.

## Learning objective {#learning-objective}

Explain which three calls use the selected matrix kernel for $Y=AB$. Test that choosing a different implementation preserves both the weighted finite-difference gradients and the bits in a fixed training run.

## Before you start {#before-you-start}

| Prerequisite | What you use |
| --- | --- |
| [CPU training dispatch](/course/part-7/theory/01-execution-engines#cpu-training-dispatch) | The boundary between a forward plan and a recorded autograd operation. |
| [Kernel scope](/course/part-7/theory/01-execution-engines#kernel-scope) | Per-thread function selection, saved functions and restoration on scope exit. |
| [Training kernel selection](/course/part-7/theory/06-kernel-selection#training-kernel) | The CPU reference for forward products and the two backward products. |
| [Tensor differentiation](/course/part-3/theory/10-tensor-differentiation) | Saved operands, transposes and backward accumulation. |
| [Fresh optimizer state](/course/part-7/theory/08-serialization#fresh-optimizer) | A loaded model begins with the stored weights. A newly constructed optimizer begins with empty state. |

Start with the learner workspace from [Model Serialization](/course/part-7/implementation/05-model-serialization).

## The dispatch boundary {#dispatch-boundary}

For input $A$, weights $B$ and incoming gradient $G$, the forward matrix product is $AB$ and the products contributing to the gradients of $A$ and $B$ are $GB^\mathsf{T}$ and $A^\mathsf{T}G$. The superscript $\mathsf{T}$ denotes transpose. A matmul node retains both operands and the selected CPU function. Starting another kernel scope later cannot change the function an existing node uses in backward.

The default remains Part III's sequential `Tensor::matmul`. The explicit alternatives are the six Part V methods. They compute each output with increasing inner-index order and the same zero initialization. Scheduling changes which thread owns each output, while the arithmetic order within that output stays fixed. The bitwise test is specific to the given data and tested build. We compare NaNs by classification and make no promise about payload bits.

This path trains entirely on CPU `f64` tensors. The Metal backend continues to implement supported forward graph operations with CPU-side input checks and a tolerance against the CPU reference. Adding a GPU training path would require saved tensors on a device, a policy for placing tensors and transfers, and validated `f32` backward rules. [Precision boundary](/course/part-7/theory/07-mixed-precision#precision-boundary)

### What changes in earlier files {#training-replacements}

- **`crates/deriva-tensor/src/autograd.rs`.** `MatmulKernel` names the function pointer, `MATMUL_KERNEL` holds the current selection on the calling thread, and `with_matmul_kernel` installs it for one synchronous call. `RestoreKernel` resets the previous selection on exit. The forward operator saves the chosen function with both operands in `Op::MatMul(a, b, kernel)`.
- **`crates/deriva-tensor/src/backward.rs`.** The two backward calls now use that saved function for $GB^\mathsf{T}$ and $A^\mathsf{T}G$. The operand order and transposes stay the same.
- **`crates/deriva-cpu/src/matmul.rs`.** `METHOD_TRACE` and `capture_matmul_methods` expose the methods that actually arrive at the Part V entry point during the integration test. The existing computational kernels retain their arithmetic.

## Step 1 — Capture a selected function in each matmul node {#autograd-replacement}

Replace the learner's complete `autograd.rs` and `backward.rs` with the files in Steps 1 and 2. Apply both replacements before running tests because the matmul variant and its constructor change together.

| Primitive or library | Why here |
| --- | --- |
| A `fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>` pointer | Match the existing CPU shape-checked tensor contract. The tensor crate can call a selected function without depending on the Part V package that already depends on it. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `thread_local!`, `Cell::replace` and `Drop` | Change only the calling thread's current function. Restore the preceding selection on normal return, error return and unwinding, including nested scopes. · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| `FnOnce() -> R` | Let the synchronous scope return the existing closure result, including errors and mutable optimizer work, as a single call. |
| `Rc<Node>` and `RefCell` | Preserve the autograd graph's shared node handles and mutable value/gradient slots. The scope operates where these nodes are already constructed. |
| `Option<Tensor>` and `Vec<Var>` | Tell an unset gradient apart from a materialized zero. Preserve each operation's ordered parent edges for differentiation. |
| `Tensor::clone` and `Op::MatMul` | Snapshot the operands' storage handles and the current function when constructing a differentiable node. |

Passing a backend argument through every `Layer::forward` implementation would change callers that only apply activations, reshape or broadcast. A process-wide switch would couple concurrent training runs and could restore the wrong selection when scopes overlap. The thread-local scope fits the synchronous trainer. A spawned thread gets its own setting. A future polled later or on another thread can see a different setting. Part V may manage worker threads inside the selected tensor kernel; those workers receive tensors to compute and do not call `Var::matmul`. [Kernel scope](/course/part-7/theory/01-execution-engines#kernel-scope)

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

## Step 2 — Apply the same kernel to both backward products {#backward-replacement}

| Primitive or library | Why here |
| --- | --- |
| `Op::MatMul(a, b, kernel)` | Keep the backward rule tied to the exact operation selected at forward time, with the operands it used. |
| `transpose(0, 1)` and `?` | Create views for the two derivative products and propagate shape failures instead of substituting a result. |
| `HashSet` and `Rc::as_ptr` | Detect revisited graph nodes even if two different handles point to the same node. |
| `Vec` stack and `HashMap` | Walk in reverse dependency order and accumulate each pass's contributions separately from stored gradients. |
| `sum_to_shape` and `to_contiguous` | Fold contributions for broadcast operands and store them in the layout the optimizer expects. |

Looking up the current thread's function during backward would switch existing graph nodes to whichever scope happens to be active then. Using one captured function for forward and the default for backward would leave the matrix products in gradient propagation untested by backend comparisons. The rule calls the same stored function twice and keeps the tensor views and accumulation semantics from Part III. [Tensor differentiation](/course/part-3/theory/10-tensor-differentiation)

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
    })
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

### Milestone 1: the tensor crate still passes {#milestone-tensor-recheck}

With both replacements saved, the workspace builds again. Run the tensor autograd and gradient-check suites, which exercise matrix-product nodes through the new saved-kernel path; every test should pass, as it did before the change (the order of the `test` lines and the timings may differ):

```bash
cargo test -p deriva-tensor --test autograd --test gradient_check
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-tensor --test autograd --test gradient_check]

running 13 tests
test a_diamond_is_not_counted_twice ... ok
test a_variable_used_twice_receives_both_contributions ... ok
test detach_stops_the_gradient ... ok
test gradients_accumulate_across_passes_until_cleared ... ok
test backward_on_a_constant_does_nothing ... ok
test a_broadcast_operand_gets_a_gradient_of_its_own_shape ... ok
test an_old_graph_keeps_the_values_it_was_computed_with ... ok
test ln_does_not_hide_its_domain_in_the_backward_pass ... ok
test stored_gradients_are_contiguous ... ok
test relu_has_slope_zero_at_zero ... ok
test relu_does_not_hide_nan_in_the_backward_pass ... ok
test misuse_is_reported ... ok
test a_linear_layer_can_be_fitted_by_gradient_descent ... ok

test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.16s


running 7 tests
test inputs_that_are_views ... ok
test unary_operations ... ok
test shape_operations ... ok
test matrix_multiplication ... ok
test a_two_layer_network_with_softmax_and_cross_entropy ... ok
test reductions ... ok
test binary_operations_with_every_kind_of_broadcast ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

```

:::

## Step 3 — Expose a CPU-only training entry point {#training-entry}

The complete crate root keeps the forward, optimization and model APIs. It adds the small training wrapper in the next file.

| Primitive or library | Why here |
| --- | --- |
| `pub mod training` | Put the CPU trainer entry point on a distinct path from forward plans. |
| Existing module declarations and `pub use backend::CpuBackend` | Let callers keep selecting the same CPU matrix kernel type in either context. |

Placing training inside the graph module would suggest that training differentiates the forward plan. Moving `CpuBackend` to a new module would also change the earlier forward callers. The crate root keeps both locations explicit. [Modules and visibility](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation)

::: code-group

```rust [crates/deriva-engine/src/lib.rs]
//! A small forward execution engine.

pub mod backend;
pub mod fusion;
pub mod graph;
pub mod memory;
pub mod model;
pub mod training;

pub use backend::CpuBackend;
```

:::

| Primitive or library | Why here |
| --- | --- |
| `CpuBackend::kernel` | Translate a user choice to the CPU function accepted by autograd. This type cannot select Metal. |
| `&dyn Layer` and `&mut dyn Optimizer` | Reuse the Part IV model interface and mutably borrow the caller's optimizer state. · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `fit`, `FitSettings`, `Random` and `EpochRecord` | Keep batching, validation, early stopping, shuffling and recorded loss on the same path. |
| `Var::with_matmul_kernel` and a closure | Cover both training and validation with one scope. Return the original `Result<Vec<EpochRecord>, NnError>`. |

Copying the training loop would let the two runners drift in loss weighting or optimizer updates. A GPU-capable backend parameter would make unsupported training states expressible at this call site. The wrapper keeps the existing training behavior and restricts the new choice to CPU matrix products. [Training loop](/course/part-4/theory/07-training-and-evaluation#training-loop)

::: code-group

```rust [crates/deriva-engine/src/training.rs]
//! CPU-only training with a chosen matrix product.

use deriva_nn::{Dataset, EpochRecord, FitSettings, Layer, NnError, Optimizer, Random, fit};
use deriva_tensor::Var;

use crate::CpuBackend;

/// Runs the existing trainer with one CPU kernel for autograd matrix products.
///
/// This scope covers training and validation. Every matrix-product node
/// retains the chosen function for its two backward products.
///
/// # Errors
///
/// As fit.
pub fn fit_with_backend(
    backend: CpuBackend,
    model: &dyn Layer,
    optimizer: &mut dyn Optimizer,
    train: &Dataset,
    validation: &Dataset,
    settings: FitSettings,
    random: &mut Random,
) -> Result<Vec<EpochRecord>, NnError> {
    Var::with_matmul_kernel(backend.kernel(), || {
        fit(model, optimizer, train, validation, settings, random)
    })
}
```

:::

### Milestone 2: train with every CPU kernel {#milestone-train-every-kernel}

The trainer entry point already works with the Part V kernels you have. Save this short program as `crates/deriva-engine/examples/engine_training.rs`; it takes one training step from the same starting weights with the reference and each of the six Part V methods, and counts the methods whose loss and weights match the reference bit for bit. Step 7 replaces it with the complete example.

::: code-group

```rust [crates/deriva-engine/examples/engine_training.rs (milestone 2)]
//! Compares one CPU training step across every Part V matrix kernel.

use std::error::Error;

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random};
use deriva_tensor::Tensor;

fn main() -> Result<(), Box<dyn Error>> {
    let data = Dataset::new(
        Tensor::from_vec(vec![-1.0, 0.3, -0.2, -0.7, 0.5, 0.8, 0.1, -0.4], &[4, 2])?,
        vec![0, 0, 1, 1],
        2,
    )?;
    let settings = FitSettings {
        epochs: 1,
        batch_size: data.examples(),
        patience: None,
    };
    let mut results = Vec::new();
    for backend in std::iter::once(CpuBackend::Reference).chain(Method::ALL.map(CpuBackend::PartV))
    {
        let model = Model::new(
            &[2, 3, 2],
            HiddenActivation::Tanh,
            Init::Xavier,
            &mut Random::new(9),
        )?;
        let mut optimizer = Adam::new(model.parameters(), AdamSettings::default())?;
        let history = fit_with_backend(
            backend,
            &model,
            &mut optimizer,
            &data,
            &data,
            settings,
            &mut Random::new(31),
        )?;
        results.push((history[0].train_loss.to_bits(), model.to_bytes()?));
    }
    let agree = results[1..].iter().filter(|r| **r == results[0]).count();
    println!("Part V methods matching the CPU reference: {agree}");
    Ok(())
}
```

:::

Run it; all six methods should match:

```bash
cargo run --quiet -p deriva-engine --example engine_training
```

::: code-group

```text [Output of (milestone 2): cargo run --quiet -p deriva-engine --example engine_training]
Part V methods matching the CPU reference: 6
```

:::

## Step 4 — Add Part V call observation in `matmul.rs` {#observe-part-v-calls}

Replace the learner's Part V matrix multiplication file with this complete version. The new function returns the closure result and an ordered trace of methods received by `matmul_with` on the calling thread. The reference uses Part III directly, which leaves this trace empty. The trace observes selection at the CPU kernel entry point and does not measure worker scheduling.

| Primitive or library | Why here |
| --- | --- |
| `thread_local!` and `RefCell<Option<Vec<Method>>>` | Keep independent traces on concurrent calling threads. `None` makes tracing opt-in. The vector holds the actual method for each call in order. · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| `LocalKey::with_borrow_mut` | For a thread-local `RefCell`, borrow its value mutably for the length of one closure: `METHOD_TRACE.with_borrow_mut(\|trace\| ...)` pushes onto this thread's list. It is shorthand for `KEY.with(\|cell\| f(&mut cell.borrow_mut()))`, so a nested borrow of the same key would panic like any `RefCell`. · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| `LocalKey::replace`, `take` and the `Drop` guard | Suspend an outer trace for a nested capture and restore it even when the inner closure panics. Move out the result list without copying it. · [Thread-local access](/course/theory/08-rust-building-blocks#rust-thread-local) |
| `FnOnce() -> R` and a tuple | Run the original training call once and preserve its return value alongside the observations. |
| `match`, checked element counts and Rayon slice iterators | Keep the existing Part V shape and scheduling rules. Each selected method retains its allocation policy and per-output arithmetic order. |
| Slice chunking and packed panels | Keep the original contiguous reads and disjoint output writes described in the Part V matrix multiplication lesson. |

A counter alone would miss a wrong method with the same number of calls. Comparing function addresses would inspect a selected pointer instead of the method that reached the kernel entry point. Logging to stdout on every call would add I/O to normal execution and mix traces from concurrent tests. [Scoped selection](/course/part-7/theory/01-execution-engines#kernel-scope) · [Part V kernels](/course/part-5/implementation/04-optimized-matrix-multiplication)

::: code-group

```rust [crates/deriva-cpu/src/matmul.rs]
//! One matrix product, six ways to compute it.

use std::cell::RefCell;

use deriva_tensor::shape::element_count;
use deriva_tensor::{Tensor, TensorError};
use rayon::prelude::*;

use crate::layout::elements;
use crate::packing::{MR, NR, kernel, pack_columns, pack_rows};

/// Output rows per packed block. `blocked` also uses this for its column block width.
pub const MC: usize = 64;

/// Columns of `a`, and rows of `b`, handled at a time.
pub const KC: usize = 256;

/// Below this many multiplications [`matmul`] stays on the calling thread.
pub const PARALLEL_FROM: usize = 64 * 64 * 64;

/// How to compute a product. Each real output receives products in increasing
/// inner-index order. Finite test data agrees bitwise on the tested build;
/// NaN payloads and cross-platform equality are not promised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Loops i, j, p: the definition.
    Textbook,
    /// Loops i, p, j: consecutive memory. The sequential reference.
    Rows,
    /// Loops i, p, j inside tiles of `b`.
    Blocked,
    /// Packed panels and a small kernel.
    Packed,
    /// `Rows`, with the rows of the result shared between threads.
    ParallelRows,
    /// `Packed`, with blocks of rows shared between threads.
    ParallelPacked,
}

impl Method {
    /// Every method, from the simplest to the most elaborate.
    pub const ALL: [Method; 6] = [
        Method::Textbook,
        Method::Rows,
        Method::Blocked,
        Method::Packed,
        Method::ParallelRows,
        Method::ParallelPacked,
    ];
}

thread_local! {
    static METHOD_TRACE: RefCell<Option<Vec<Method>>> = const { RefCell::new(None) };
}

struct RestoreTrace(Option<Vec<Method>>);

impl Drop for RestoreTrace {
    fn drop(&mut self) {
        METHOD_TRACE.replace(self.0.take());
    }
}

/// Runs a closure and returns its result and the Part V matmul methods requested.
///
/// The trace records calls to [`matmul_with`] on the calling thread in order,
/// including calls that return an error. Nested captures keep separate lists.
/// The previous capture is restored if the closure unwinds.
pub fn capture_matmul_methods<R>(run: impl FnOnce() -> R) -> (R, Vec<Method>) {
    let _restore = RestoreTrace(METHOD_TRACE.replace(Some(Vec::new())));
    let result = run();
    let methods = METHOD_TRACE.take().unwrap_or_default();
    (result, methods)
}

/// The product of an `[m, k]` and a `[k, n]` tensor, with a method chosen
/// from the size.
///
/// # Errors
///
/// As [`matmul_with`].
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let (m, k, n) = sizes(a, b)?;
    // Saturating: only the comparison matters, so "too large to count" is fine.
    let work = m.saturating_mul(k).saturating_mul(n);
    let method = if work < PARALLEL_FROM {
        Method::Packed
    } else {
        Method::ParallelPacked
    };
    matmul_with(method, a, b)
}

/// The product of an `[m, k]` and a `[k, n]` tensor by a given method.
///
/// # Errors
///
/// [`TensorError::ShapeMismatch`] unless both tensors have rank 2 and the
/// inner sizes agree, or [`TensorError::SizeOverflow`].
pub fn matmul_with(method: Method, a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    METHOD_TRACE.with_borrow_mut(|trace| {
        if let Some(methods) = trace {
            methods.push(method);
        }
    });
    let (m, k, n) = sizes(a, b)?;
    let mut c = vec![0.0; element_count(&[m, n])?];
    if k > 0 && !c.is_empty() {
        let (a, b) = (a.to_contiguous(), b.to_contiguous());
        let (a, b) = (elements(&a), elements(&b));
        match method {
            Method::Textbook => textbook(a, b, &mut c, k, n),
            Method::Rows => rows(a, b, &mut c, k, n),
            Method::Blocked => blocked(a, b, &mut c, k, n),
            Method::Packed => packed(a, b, &mut c, k, n, false),
            Method::ParallelRows => parallel_rows(a, b, &mut c, k, n),
            Method::ParallelPacked => packed(a, b, &mut c, k, n, true),
        }
    }
    Tensor::from_vec(c, &[m, n])
}

fn sizes(a: &Tensor, b: &Tensor) -> Result<(usize, usize, usize), TensorError> {
    match (a.shape(), b.shape()) {
        (&[m, k], &[inner, n]) if k == inner => Ok((m, k, n)),
        _ => Err(TensorError::ShapeMismatch {
            op: "matmul",
            left: a.shape().to_vec(),
            right: b.shape().to_vec(),
        }),
    }
}

fn textbook(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (j, c_ij) in c_row.iter_mut().enumerate() {
            for (p, &a_ip) in a_row.iter().enumerate() {
                *c_ij += a_ip * b[p * n + j];
            }
        }
    }
}

/// Adds `scale` times a row of `b` to a row of the result.
fn add_scaled(c: &mut [f64], scale: f64, b: &[f64]) {
    for (c, &b) in c.iter_mut().zip(b) {
        *c += scale * b;
    }
}

fn row_times_matrix(a_row: &[f64], b: &[f64], c_row: &mut [f64], n: usize) {
    for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
        add_scaled(c_row, a_ip, b_row);
    }
}

fn rows(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        row_times_matrix(a_row, b, c_row, n);
    }
}

fn parallel_rows(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    a.par_chunks_exact(k)
        .zip(c.par_chunks_exact_mut(n))
        .for_each(|(a_row, c_row)| row_times_matrix(a_row, b, c_row, n));
}

/// Order i, p, j on tiles of `b` with at most [`KC`] rows and [`MC`] columns,
/// so that the same 128 KiB of `b` is reused for every row of `a`.
fn blocked(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize) {
    for p0 in (0..k).step_by(KC) {
        let p1 = k.min(p0 + KC);
        for j0 in (0..n).step_by(MC) {
            let j1 = n.min(j0 + MC);
            for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
                for p in p0..p1 {
                    add_scaled(&mut c_row[j0..j1], a_row[p], &b[p * n + j0..p * n + j1]);
                }
            }
        }
    }
}

/// Packs `b` block by block; blocks of rows of the result are then independent
/// tasks, run in parallel or one after the other.
fn packed(a: &[f64], b: &[f64], c: &mut [f64], k: usize, n: usize, parallel: bool) {
    let mut b_packed = Vec::new();
    // Columns p0..p1 of `a` must be finished before the next ones: that keeps
    // the additions into each element in order.
    for p0 in (0..k).step_by(KC) {
        let depth = KC.min(k - p0);
        pack_columns(&mut b_packed, &b[p0 * n..(p0 + depth) * n], depth, n);
        let task = |a_packed: &mut Vec<f64>, (block, c): (usize, &mut [f64])| {
            let rows = c.len() / n;
            pack_rows(a_packed, &a[block * MC * k + p0..], k, rows, depth);
            multiply_block(a_packed, &b_packed, c, depth, n);
        };
        if parallel {
            c.par_chunks_mut(MC * n)
                .enumerate()
                .for_each_init(Vec::new, task);
        } else {
            let mut a_packed = Vec::new();
            for block in c.chunks_mut(MC * n).enumerate() {
                task(&mut a_packed, block);
            }
        }
    }
}

/// Adds packed `a` times packed `b` to the rows of `c`, tile by tile.
fn multiply_block(a: &[f64], b: &[f64], c: &mut [f64], depth: usize, n: usize) {
    for (b_strip, j0) in b.chunks_exact(NR * depth).zip((0..n).step_by(NR)) {
        let width = NR.min(n - j0);
        for (a_strip, c_rows) in a.chunks_exact(MR * depth).zip(c.chunks_mut(MR * n)) {
            let mut tile = [[0.0; NR]; MR];
            for (t, row) in tile.iter_mut().zip(c_rows.chunks_exact(n)) {
                t[..width].copy_from_slice(&row[j0..j0 + width]);
            }
            kernel(&mut tile, a_strip, b_strip);
            for (t, row) in tile.iter().zip(c_rows.chunks_exact_mut(n)) {
                row[j0..j0 + width].copy_from_slice(&t[..width]);
            }
        }
    }
}
```

:::

## Step 5 — Recheck the earlier crates {#recheck-training-crates}

After the three replacements, run `cargo test -p deriva-tensor -p deriva-cpu -p deriva-nn` from the learner workspace root. Milestone 1 ran two of the tensor suites; this reruns all three crates now that `matmul.rs` has changed too. These suites cover the original tensor API, CPU kernels and neural-network behavior before the integration tests exercise the new entry point. Expect these summaries.

| Crate and test binary | Expected summary |
| --- | --- |
| `deriva-tensor` · `src/lib.rs` (unit tests) | `test result: ok. 43 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/autograd.rs` | `test result: ok. 13 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/broadcasting.rs` | `test result: ok. 4 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/gradient_check.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/indexing.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/matmul.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · `tests/operations.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-tensor` · Documentation tests | `test result: ok. 2 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `src/lib.rs` (unit tests) | `test result: ok. 19 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/boundaries.rs` | `test result: ok. 3 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/matmul.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/packing_contract.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/parallel.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/reductions.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-cpu` · Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `src/lib.rs` (unit tests) | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/activation.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/data.rs` | `test result: ok. 8 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/edge_cases.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/linear.rs` | `test result: ok. 6 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/loss.rs` | `test result: ok. 11 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/optimizer.rs` | `test result: ok. 10 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/sequential.rs` | `test result: ok. 7 passed; 0 failed; 0 ignored` |
| `deriva-nn` · `tests/training.rs` | `test result: ok. 12 passed; 0 failed; 0 ignored` |
| `deriva-nn` · Documentation tests | `test result: ok. 1 passed; 0 failed; 0 ignored` |

## Step 6 — Verify dispatch, numerics and continuation {#training-tests}

### Check the observed calls {#requested-method-test}

| Primitive or library | Why here |
| --- | --- |
| `Method::ALL`, fixed seeds and `f64::to_bits` | Compare train/validation losses, validation accuracy and final weights across every CPU choice. Use bit patterns so a signed-zero change would be visible. |
| Centered finite differences of a weighted scalar | Check both gradients against perturbed evaluations of a non-square product, where a misplaced transpose or reversed order is observable. |
| NaN, infinities and an empty batch fixture | Check numerical classifications through the recorded CPU path, including the fact that multiplying zero by infinity still forms NaN. |
| `capture_matmul_methods` and the one-batch fixture | Check the requested Part V method four times in order, covering training forward, both backward products and validation forward. Check the reference leaves the trace empty. |
| Per-test `Cell<usize>` counter | Prove dispatch happened even though every real kernel is supposed to give the same answers. Isolate the count between test threads. |
| `catch_unwind` and nested scopes | Check that an inner panic and an ordinary outer return each restore the right previous function. |
| `matmul`, `PARALLEL_FROM` and two products either side of it | Check where the automatic choice switches: a small product uses `Packed`, and a 64 × 64 product, exactly `PARALLEL_FROM` multiply-adds, uses `ParallelPacked`. Every method returns the same values, so only the recorded method shows the boundary. |
| Loaded weights, repeated batch seed and two Adam instances | Isolate optimizer-state loss when comparing continuation to uninterrupted training. |

Comparing only final accuracy would miss numerical drift and a branch that returns zeros on NaN. The counted hook checks all three autograd call sites, and the trainer scope test checks that fitting shadows and restores the previous selection. Bitwise equality alone would still allow a trainer hardwired to the reference. The trace test catches both that bypass and a substituted Part V method, even when the values agree. Testing a symmetric square derivative alone could hide a wrong transpose. The finite-difference fixture uses unequal dimensions and output weights so each entry's contribution matters. [Tensor differentiation](/course/part-3/theory/10-tensor-differentiation)

::: code-group

```rust [crates/deriva-engine/tests/training.rs]
//! CPU kernel integration, differentiation and training tests.

use std::cell::Cell;
use std::panic::catch_unwind;

use deriva_cpu::matmul::{Method, PARALLEL_FROM, capture_matmul_methods, matmul, matmul_with};
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, evaluate};
use deriva_tensor::{Tensor, TensorError, Var};

fn cpu_backends() -> impl Iterator<Item = CpuBackend> {
    std::iter::once(CpuBackend::Reference).chain(Method::ALL.into_iter().map(CpuBackend::PartV))
}

fn data() -> Dataset {
    Dataset::new(
        Tensor::from_vec(
            vec![-1.2, -0.2, -0.4, 0.7, 0.1, -0.9, 0.4, 1.3, 0.9, -0.8],
            &[5, 2],
        )
        .unwrap(),
        vec![0, 0, 1, 1, 1],
        2,
    )
    .unwrap()
}

fn weight_bits(model: &Model) -> Vec<u64> {
    model
        .parameters()
        .into_iter()
        .flat_map(|p| p.value().to_vec())
        .map(f64::to_bits)
        .collect()
}

fn run(backend: CpuBackend) -> (Vec<(u64, u64, u64)>, Vec<u64>) {
    let mut rng = Random::new(2027);
    let model = Model::new(&[2, 4, 2], HiddenActivation::Tanh, Init::Xavier, &mut rng).unwrap();
    let data = data();
    let mut opt = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let history = fit_with_backend(
        backend,
        &model,
        &mut opt,
        &data,
        &data,
        FitSettings {
            epochs: 5,
            batch_size: 3,
            patience: None,
        },
        &mut rng,
    )
    .unwrap();
    let bits = history
        .iter()
        .map(|e| {
            (
                e.train_loss.to_bits(),
                e.validation.loss.to_bits(),
                e.validation.accuracy.to_bits(),
            )
        })
        .collect();
    (bits, weight_bits(&model))
}

#[test]
fn all_cpu_backends_agree_bitwise_on_fixed_training() {
    let expected = run(CpuBackend::Reference);
    for backend in cpu_backends() {
        assert_eq!(run(backend), expected, "{backend:?}");
    }
}

fn objective(a: &Var, b: &Var) -> Var {
    let weights = Tensor::from_vec(vec![0.7, -0.4, 0.3, 1.1], &[2, 2]).unwrap();
    a.matmul(b)
        .unwrap()
        .try_mul(&Var::constant(weights))
        .unwrap()
        .sum()
}

#[test]
fn both_dispatched_gradients_match_centered_finite_differences() {
    let a_data = vec![0.31, -0.12, 0.7, -0.44, -0.9, 0.2];
    let b_data = vec![0.6, 0.17, -0.2, -0.3, 0.24, 1.2];
    let eps = 1e-6;
    for backend in cpu_backends() {
        Var::with_matmul_kernel(backend.kernel(), || {
            let a = Var::new(Tensor::from_vec(a_data.clone(), &[2, 3]).unwrap());
            let b = Var::new(Tensor::from_vec(b_data.clone(), &[3, 2]).unwrap());
            objective(&a, &b).backward().unwrap();
            for (leaf, values) in [(&a, &a_data), (&b, &b_data)] {
                let analytic = leaf.grad().unwrap();
                let shape = leaf.shape();
                for (i, expected) in analytic.iter().enumerate() {
                    let scalar = |delta: f64| {
                        let mut perturbed = values.clone();
                        perturbed[i] += delta;
                        leaf.set_value(Tensor::from_vec(perturbed, &shape).unwrap())
                            .unwrap();
                        objective(&a, &b).value().item().unwrap()
                    };
                    let centered = (scalar(eps) - scalar(-eps)) / (2.0 * eps);
                    leaf.set_value(Tensor::from_vec(values.clone(), &shape).unwrap())
                        .unwrap();
                    assert!(
                        (centered - expected).abs() < 1e-8,
                        "{backend:?}: {centered} != {expected}"
                    );
                }
            }
        });
    }
}

#[test]
fn nan_in_inputs_and_weights_stays_visible_in_backward() {
    for backend in cpu_backends() {
        for (a, b, a_nan, b_nan) in [(f64::NAN, 2.0, false, true), (2.0, f64::NAN, true, false)] {
            let a = Var::new(Tensor::full(&[1, 1], a).unwrap());
            let b = Var::new(Tensor::full(&[1, 1], b).unwrap());
            let y = Var::with_matmul_kernel(backend.kernel(), || a.matmul(&b).unwrap().sum());
            assert!(y.value().item().unwrap().is_nan());
            y.backward().unwrap();
            assert_eq!(
                a.grad().unwrap().item().unwrap().is_nan(),
                a_nan,
                "{backend:?}"
            );
            assert_eq!(
                b.grad().unwrap().item().unwrap().is_nan(),
                b_nan,
                "{backend:?}"
            );
        }
    }
}

std::thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

fn counted(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    CALLS.set(CALLS.get() + 1);
    a.matmul(b)
}

fn pair() -> (Var, Var) {
    let value = Tensor::full(&[1, 1], 2.0).unwrap();
    (Var::new(value.clone()), Var::new(value))
}

#[test]
fn backward_uses_both_captured_kernel_calls_outside_scope() {
    CALLS.set(0);
    let (a, b) = pair();
    let y = Var::with_matmul_kernel(counted, || a.matmul(&b).unwrap().sum());
    assert_eq!(CALLS.get(), 1);
    a.matmul(&b).unwrap();
    assert_eq!(CALLS.get(), 1);
    y.backward().unwrap();
    assert_eq!(CALLS.get(), 3);
}

#[test]
fn nested_scopes_and_panics_restore_previous_kernel() {
    CALLS.set(0);
    let (a, b) = pair();
    Var::with_matmul_kernel(counted, || {
        let failed =
            catch_unwind(|| Var::with_matmul_kernel(Tensor::matmul, || panic!("test scope")));
        assert!(failed.is_err());
        a.matmul(&b).unwrap();
    });
    a.matmul(&b).unwrap();
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn resumed_fresh_adam_is_different_even_with_same_next_batch() {
    let model = Model::new(
        &[2, 4, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(1),
    )
    .unwrap();
    let data = data();
    let settings = FitSettings {
        epochs: 1,
        batch_size: 5,
        patience: None,
    };
    let mut uninterrupted = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let step = |model: &Model, opt: &mut Adam| {
        fit_with_backend(
            CpuBackend::Reference,
            model,
            opt,
            &data,
            &data,
            settings,
            &mut Random::new(2),
        )
        .unwrap();
    };
    step(&model, &mut uninterrupted);
    let resumed = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
    assert_eq!(weight_bits(&model), weight_bits(&resumed));
    assert_eq!(
        evaluate(&model, &data).unwrap(),
        evaluate(&resumed, &data).unwrap()
    );
    step(&model, &mut uninterrupted);
    let mut fresh = Adam::new(resumed.parameters(), AdamSettings::default()).unwrap();
    step(&resumed, &mut fresh);
    assert_ne!(weight_bits(&model), weight_bits(&resumed));
}

#[test]
fn trainer_installs_and_restores_the_requested_scope() {
    CALLS.set(0);
    let model = Model::new(
        &[2, 2],
        HiddenActivation::Identity,
        Init::Xavier,
        &mut Random::new(2),
    )
    .unwrap();
    let mut optimizer = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
    let data = data();
    Var::with_matmul_kernel(counted, || {
        fit_with_backend(
            CpuBackend::PartV(Method::ParallelRows),
            &model,
            &mut optimizer,
            &data,
            &data,
            FitSettings {
                epochs: 1,
                batch_size: 3,
                patience: None,
            },
            &mut Random::new(1),
        )
        .unwrap();
        assert_eq!(CALLS.get(), 0);
        let (a, b) = pair();
        a.matmul(&b).unwrap();
        assert_eq!(CALLS.get(), 1);
    });
}

#[test]
fn empty_and_infinite_inputs_match_reference_classification() {
    for backend in cpu_backends() {
        Var::with_matmul_kernel(backend.kernel(), || {
            let a = Var::new(Tensor::zeros(&[0, 3]).unwrap());
            let b = Var::new(Tensor::ones(&[3, 2]).unwrap());
            let y = a.matmul(&b).unwrap().sum();
            assert_eq!(y.value().item().unwrap().to_bits(), 0.0_f64.to_bits());
            y.backward().unwrap();
            assert_eq!(a.grad().unwrap().shape(), &[0, 3]);
            assert_eq!(b.grad().unwrap(), Tensor::zeros(&[3, 2]).unwrap());

            for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
                let zero = Var::new(Tensor::zeros(&[1, 1]).unwrap());
                let at_infinity = Var::new(Tensor::full(&[1, 1], infinity).unwrap());
                let y = zero.matmul(&at_infinity).unwrap().sum();
                assert!(y.value().item().unwrap().is_nan());
                y.backward().unwrap();
                assert_eq!(zero.grad().unwrap().item().unwrap(), infinity);
                assert_eq!(
                    at_infinity.grad().unwrap().item().unwrap().to_bits(),
                    0.0_f64.to_bits()
                );
            }
        });
    }
}

#[test]
fn trainer_calls_the_requested_cpu_method_for_each_product() {
    let data = Dataset::new(
        Tensor::from_vec(
            vec![0.2, 0.5, -0.4, 1.3, 0.7, 0.2, 2.0, 1.0, 0.9, 1.7],
            &[5, 2],
        )
        .unwrap(),
        vec![0, 1, 2, 1, 0],
        3,
    )
    .unwrap();
    for backend in cpu_backends() {
        let model = Model::new(
            &[2, 3],
            HiddenActivation::Identity,
            Init::Xavier,
            &mut Random::new(7),
        )
        .unwrap();
        let mut optimizer = Adam::new(model.parameters(), AdamSettings::default()).unwrap();
        let (history, methods) = capture_matmul_methods(|| {
            fit_with_backend(
                backend,
                &model,
                &mut optimizer,
                &data,
                &data,
                FitSettings {
                    epochs: 1,
                    batch_size: 5,
                    patience: None,
                },
                &mut Random::new(9),
            )
        });
        assert_eq!(history.unwrap().len(), 1);
        let expected = match backend {
            CpuBackend::Reference => Vec::new(),
            CpuBackend::PartV(method) => vec![method; 4],
        };
        assert_eq!(methods, expected, "requested backend {backend:?}");
    }
}

#[test]
fn matmul_trace_is_nested_and_restored_on_unwind() {
    let value = Tensor::ones(&[1, 1]).unwrap();
    let call = |method| matmul_with(method, &value, &value).unwrap();
    let (_, outer) = capture_matmul_methods(|| {
        call(Method::Rows);
        let (_, inner) = capture_matmul_methods(|| call(Method::Packed));
        assert_eq!(inner, [Method::Packed]);
        let failed = catch_unwind(|| {
            capture_matmul_methods(|| {
                call(Method::Textbook);
                panic!("test trace restoration");
            });
        });
        assert!(failed.is_err());
        call(Method::ParallelRows);
    });
    assert_eq!(outer, [Method::Rows, Method::ParallelRows]);
    call(Method::Blocked);
    assert!(capture_matmul_methods(|| {}).1.is_empty());
    // A call that fails on its shapes is still recorded.
    let a = Tensor::zeros(&[2, 3]).unwrap();
    let (result, methods) = capture_matmul_methods(|| matmul_with(Method::Blocked, &a, &a));
    assert!(result.is_err());
    assert_eq!(methods, [Method::Blocked]);
}

#[test]
fn automatic_matmul_switches_to_parallel_at_the_threshold() {
    // 64 x 64 times 64 x 64 is exactly PARALLEL_FROM multiply-adds.
    assert_eq!(64 * 64 * 64, PARALLEL_FROM);
    let small = (
        Tensor::zeros(&[2, 3]).unwrap(),
        Tensor::zeros(&[3, 4]).unwrap(),
    );
    let (_, methods) = capture_matmul_methods(|| matmul(&small.0, &small.1).unwrap());
    assert_eq!(methods, [Method::Packed]);
    let square = Tensor::zeros(&[64, 64]).unwrap();
    let (_, methods) = capture_matmul_methods(|| matmul(&square, &square).unwrap());
    assert_eq!(methods, [Method::ParallelPacked]);
}
```

:::

Run `cargo test -p deriva-engine --test training`. Expect `test result: ok. 11 passed; 0 failed; 0 ignored` from `tests/training.rs`. The NaN test calls the differentiated matrix product directly. The Part IV trainer checks for a finite loss before taking a step, and the dataset constructor rejects non-finite features.

## Step 7 — Check the model-only resume boundary {#resume-example}

| Primitive or library | Why here |
| --- | --- |
| Fresh models from one `Random` seed | Compare methods from the same initial weights. |
| `Method::ALL` and bitwise loss tuples | Check every available Part V choice against the same sequential step. |
| `Model::to_bytes` and `Model::from_bytes` | Compare complete saved weight bits, then construct a second model with those exact weights. |
| `Adam::new` and the retained original Adam | Start the loaded model with zeroed moments and unit beta powers while the original retains its optimizer state after the previous update. |
| Fixed full-batch order and `evaluate` | Control the next input order and check that the original and loaded model evaluate alike before the next update. |

A file containing optimizer state would let both branches take the next Adam step with the same state. This archive contains the model only. Restarting both branches' optimizers would make them share the same missing history and conceal the effect. Starting the branches with different shuffle seeds would confound the comparison. The example gives both branches the same next batch and changes only the optimizer state. [Fresh optimizer state](/course/part-7/theory/08-serialization#fresh-optimizer)

::: code-group

```rust [crates/deriva-engine/examples/engine_training.rs]
//! Compares CPU training runs and shows model-only reload semantics.

use std::error::Error;

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random, evaluate};
use deriva_tensor::Tensor;

fn step(
    backend: CpuBackend,
    model: &Model,
    optimizer: &mut Adam,
    data: &Dataset,
) -> Result<Vec<(u64, u64)>, Box<dyn Error>> {
    let settings = FitSettings {
        epochs: 1,
        batch_size: data.examples(),
        patience: None,
    };
    let history = fit_with_backend(
        backend,
        model,
        optimizer,
        data,
        data,
        settings,
        &mut Random::new(31),
    )?;
    Ok(history
        .iter()
        .map(|e| (e.train_loss.to_bits(), e.validation.loss.to_bits()))
        .collect())
}

fn model() -> Result<Model, Box<dyn Error>> {
    Ok(Model::new(
        &[2, 3, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut Random::new(9),
    )?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let data = Dataset::new(
        Tensor::from_vec(vec![-1.0, 0.3, -0.2, -0.7, 0.5, 0.8, 0.1, -0.4], &[4, 2])?,
        vec![0, 0, 1, 1],
        2,
    )?;

    let original = model()?;
    let mut uninterrupted = Adam::new(original.parameters(), AdamSettings::default())?;
    let losses = step(CpuBackend::Reference, &original, &mut uninterrupted, &data)?;
    let archive = original.to_bytes()?;
    let mut agree = 0;
    for method in Method::ALL {
        let other = model()?;
        let mut optimizer = Adam::new(other.parameters(), AdamSettings::default())?;
        let other_losses = step(CpuBackend::PartV(method), &other, &mut optimizer, &data)?;
        agree += usize::from(other_losses == losses && other.to_bytes()? == archive);
    }

    let resumed = Model::from_bytes(&archive)?;
    let same_before =
        resumed.to_bytes()? == archive && evaluate(&resumed, &data)? == evaluate(&original, &data)?;
    let mut fresh = Adam::new(resumed.parameters(), AdamSettings::default())?;
    step(CpuBackend::Reference, &original, &mut uninterrupted, &data)?;
    step(CpuBackend::Reference, &resumed, &mut fresh, &data)?;
    println!("Part V methods matching the CPU reference: {agree}");
    println!("same model immediately after load: {same_before}");
    println!(
        "same weights after one further update: {}",
        resumed.to_bytes()? == original.to_bytes()?
    );
    Ok(())
}
```

:::

This complete file replaces the milestone 2 version. Run `cargo run --quiet -p deriva-engine --example engine_training`. A true comparison before the next update establishes that loading preserved the model. The false comparison after the update shows that the next Adam step depends on the state omitted by the archive.

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example engine_training]
Part V methods matching the CPU reference: 6
same model immediately after load: true
same weights after one further update: false
```

:::

## Step 8 — Training performance {#training-performance}

| Primitive or library | Why here |
| --- | --- |
| `Instant` and `Duration` | Measure host wall time around exactly the same training API on both paths, including validation, shuffling and optimizer updates. |
| Seeded feature generation and named shape constants | Hold workload and starting values steady across trials. Build the model and optimizer before starting the timer. |
| Explicit `Method::ParallelPacked` | Request the Part V parallel method directly, with enough rows to form multiple row blocks in these matrix products. |
| Warm-up and alternating order | Start both kernels before measurement and alternate which one runs first in each pair. |
| Loss bits and model bytes compared after timing | Keep equality checks outside the measured interval. A faster run with a different answer would not be a valid comparison. |

Timing just a matrix product would miss work the full trainer still does on one thread. Using an automatic kernel threshold would mix method choice with this study's dimensions. Timing only one invocation would leave scheduler and clock effects invisible. Here the same setup runs repeatedly, including forward, both backward matmuls and validation.

::: code-group

```rust [crates/deriva-engine/examples/engine_training_perf.rs]
//! Exploratory host-wall timing of the same CPU training run with two kernels.

use std::error::Error;
use std::time::{Duration, Instant};

use deriva_cpu::matmul::Method;
use deriva_engine::{
    CpuBackend,
    model::{HiddenActivation, Model},
    training::fit_with_backend,
};
use deriva_nn::{Adam, AdamSettings, Dataset, FitSettings, Init, Layer, Random};
use deriva_tensor::Tensor;

const ROWS: usize = 768;
const WIDTH: usize = 96;
const TRIALS: usize = 7;

#[derive(PartialEq, Eq)]
struct Check {
    history: Vec<(u64, u64, u64)>,
    model_bytes: Vec<u8>,
}

fn run(backend: CpuBackend, data: &Dataset) -> Result<(Duration, Check), Box<dyn Error>> {
    let mut rng = Random::new(13);
    let model = Model::new(
        &[WIDTH, WIDTH, 2],
        HiddenActivation::Tanh,
        Init::Xavier,
        &mut rng,
    )?;
    let mut opt = Adam::new(model.parameters(), AdamSettings::default())?;
    let settings = FitSettings {
        epochs: 2,
        batch_size: 192,
        patience: None,
    };

    let start = Instant::now();
    let records = fit_with_backend(backend, &model, &mut opt, data, data, settings, &mut rng)?;
    let elapsed = start.elapsed();

    let history = records
        .iter()
        .map(|r| {
            (
                r.train_loss.to_bits(),
                r.validation.loss.to_bits(),
                r.validation.accuracy.to_bits(),
            )
        })
        .collect();
    Ok((
        elapsed,
        Check {
            history,
            model_bytes: model.to_bytes()?,
        },
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = Random::new(17);
    let values: Vec<_> = (0..ROWS * WIDTH)
        .map(|_| 2.0 * rng.uniform() - 1.0)
        .collect();
    let labels = values
        .chunks_exact(WIDTH)
        .map(|row| usize::from(row[0] + row[1] > 0.0))
        .collect();
    let data = Dataset::new(Tensor::from_vec(values, &[ROWS, WIDTH])?, labels, 2)?;
    let reference = CpuBackend::Reference;
    let parallel = CpuBackend::PartV(Method::ParallelPacked);

    // Warm up both choices and save an independent CPU reference.
    let (_, expected) = run(reference, &data)?;
    assert!(run(parallel, &data)?.1 == expected);

    println!("trial,order,reference_ms,parallel_packed_ms");
    for trial in 0..TRIALS {
        let (a, b, order) = if trial % 2 == 0 {
            let a = run(reference, &data)?;
            let b = run(parallel, &data)?;
            (a, b, "reference first")
        } else {
            let b = run(parallel, &data)?;
            let a = run(reference, &data)?;
            (a, b, "parallel first")
        };
        assert!(a.1 == expected && b.1 == expected);
        println!(
            "{},{},{:.3},{:.3}",
            trial + 1,
            order,
            a.0.as_secs_f64() * 1e3,
            b.0.as_secs_f64() * 1e3
        );
    }
    Ok(())
}
```

:::

Run these separately so compilation is outside the sampling window. The command below sets `RAYON_NUM_THREADS=4` for this process before the first parallel operation initializes the global Rayon pool. If you have set `CARGO_TARGET_DIR`, the program is under that directory instead of `./target`.

```bash
cargo build --release -p deriva-engine --example engine_training_perf
RAYON_NUM_THREADS=4 ./target/release/examples/engine_training_perf
```

The workload is 768 rows with 96 features, one hidden layer of width 96, two logits, batches of 192 rows and two epochs. The example evaluates the same fixed data to hold the timing workload constant. This exercise does not measure generalization. Timings include the host execution of the whole training and evaluation call. They exclude data generation, model and optimizer creation, the equality checks, and the program's printing.

The recording used Apple M3, macOS 26.6.2, Rust 1.99.1 and four Rayon workers on 1 December 2026. Each of three processes warmed both paths and produced seven measured pairs, alternating which path ran first. The table pools all 21 pairs. <a :href="withBase('/measurements/part-7-training-performance.txt')">Read the raw output and build provenance.</a>

| CPU method | Measured intervals | Median (ms) | Minimum–maximum (ms) |
| --- | ---: | ---: | ---: |
| Sequential tensor reference | 21 | 15.627 | 14.051–24.589 |
| Part V ParallelPacked | 21 | 13.966 | 11.119–17.160 |

Every trial matched the CPU reference for loss and accuracy bits and for the saved model bytes. This build includes the Part V observation hook, with capture disabled during the run. `ParallelPacked` changes packing and traversal as well as worker use. These intervals therefore measure the combined choice for this model, build, worker limit and time boundary. Smaller shapes, other CPUs and the rest of the training stack can give different results.

## Investigate {#training-investigate}

Predict how smaller batches change how many row blocks the parallel kernel can give different workers. Change the batch size to 32 and the worker limit to 2 in separate runs. Keep the seeds and compare like with like. Report the range of timings as well as the median. For the resume example, predict what would change if both branches used an optimizer without persistent state.

## Completion criteria {#training-completion}

- [ ] Trace one function selection into the forward call and both backward calls.
- [ ] Explain why restoring a scope does not change a previously built graph.
- [ ] Run the earlier tensor, CPU and neural-network suites after replacing their files.
- [ ] Identify what the written model recovers and what the fresh optimizer reinitializes.
- [ ] Compare the same training workload with a sequential reference and a Part V kernel.

## Next {#training-next}

[Systems Exercises](/course/part-7/practice/exercises) asks you to reason about dispatch, when a buffer can be released, and what uninterrupted restart would require.
