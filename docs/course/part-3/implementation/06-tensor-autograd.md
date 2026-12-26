---
track: implementation
lesson: Part III · Implementation lesson 6
status: available
prerequisites:
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
  - text: Matrix Multiplication
    link: /course/part-3/implementation/05-matrix-multiplication
companions:
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
---

# Tensor Autograd

<LessonMeta />

You add reverse-mode differentiation over whole tensors, and check every rule against the finite differences you wrote in Part I.

## Learning objective

Build a graph while computing, walk it backward, and obtain for every variable a gradient of its own shape, including through broadcasting and matrix products.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The chain rule for tensors | [Theory 10 §2](/course/part-3/theory/10-tensor-differentiation#chain-rule) |
| All backward rules | [Theory 10 §4](/course/part-3/theory/10-tensor-differentiation#rules) |
| Leaves, constants, saved tensors, accumulation | [Theory 10 §6](/course/part-3/theory/10-tensor-differentiation#graph) |
| `Rc`, `RefCell`, pointer identity | [Theory 10 §7](/course/part-3/theory/10-tensor-differentiation#rust-graph) |
| Gradient checking | [Theory 10 §8](/course/part-3/theory/10-tensor-differentiation#gradient-checking) |

**Tools:** the crate from lesson 5 and `deriva-core` from Part I. This module does not depend on the scalar engine of Part II.

## What you will build

```text
crates/deriva-tensor/
├── src/autograd.rs                ← step 1
├── src/backward.rs                ← step 2
├── src/lib.rs                     ← milestone 1 (new version; final)
├── tests/autograd.rs              ← step 4
├── tests/gradient_check.rs        ← step 5
└── examples/tensor_autograd.rs    ← step 6
```

```rust
// Overview only.
Var::new(tensor)   Var::constant(tensor)   v.detach()
v.value()  v.grad()  v.shape()  v.is_leaf()  v.requires_grad()
v.try_add(&u)?  v.try_sub(&u)?  v.try_mul(&u)?  v.try_div(&u)?  v.matmul(&u)?
v.negate()  v.add_scalar(c)  v.mul_scalar(c)  v.exp()  v.ln()  v.tanh()  v.relu()
v.sum()  v.mean()?  v.sum_axis(axis, keep)?  v.reshape(&[..])?  v.transpose(a, b)?
loss.backward()?   v.zero_grad()   v.set_value(tensor)?
```

## Milestone 1 — A first graph you can run {#milestone-first-graph}

The complete `autograd.rs` and `backward.rs` are long and each needs the other to compile. Start with short versions that support only `try_add`, `try_mul` and `sum`, so you can see a backward pass work before reading every rule. Save each block under the path in its title, without the `(milestone 1)` suffix; steps 1, 2 and 6 replace these three files entirely.

::: code-group

```rust [crates/deriva-tensor/src/autograd.rs (milestone 1)]
//! Tensor variables that remember how they were computed (first version).
//!
//! Three operations are enough to build a graph and walk it backward. The
//! complete file later in the lesson replaces this one.

use std::cell::RefCell;
use std::rc::Rc;

use crate::backward::{Op, backward};
use crate::{Tensor, TensorError};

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
/// Cloning a `Var` gives a second handle to the *same* node.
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
            Self::constant(value)
        }
    }

    /// The current value.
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

    /// The sum of all elements, as a scalar.
    pub fn sum(&self) -> Var {
        let value = Tensor::scalar(self.value().sum());
        Self::computed(value, Op::Sum, vec![self.clone()])
    }

    /// The parent list of a two-input operation.
    fn and(&self, other: &Var) -> Vec<Var> {
        vec![self.clone(), other.clone()]
    }
}
```

:::

The backward pass, with one rule per operation above. Steps 1 and 2 explain the design; here, only notice that each rule receives the gradient `g` of the result and returns one gradient per parent.

::: code-group

```rust [crates/deriva-tensor/src/backward.rs (milestone 1)]
//! Reverse-mode differentiation over the graph built by [`Var`] operations
//! (first version: three rules).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::autograd::Node;
use crate::{Tensor, TensorError, Var};

/// How a node was computed, with the tensors its gradient rule needs.
pub(crate) enum Op {
    Leaf,
    Add,
    Mul(Tensor, Tensor),
    Sum,
}

/// The gradient each parent receives, given the gradient `g` of the result.
fn parent_gradients(node: &Node, g: &Tensor) -> Result<Vec<Tensor>, TensorError> {
    Ok(match &node.op {
        Op::Leaf => vec![],
        Op::Add => vec![g.clone(), g.clone()],
        Op::Mul(a, b) => vec![g.try_mul(b)?, g.try_mul(a)?],
        Op::Sum => vec![g.broadcast_to(&node.parents[0].shape())?],
    })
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
```

:::

The crate root exposes `Var`; step 3 explains it. This is the final version of the file, so you paste it only once.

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

A first version of the example, $L = \sum (a \odot b + a)$, whose gradients you can check by hand: $\partial L / \partial a = b + 1$ and $\partial L / \partial b = a$.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_autograd.rs (milestone 1)]
//! A first backward pass over tensors (first version of this example).
//!
//! Run with: `cargo run --example tensor_autograd`

use deriva_tensor::{Tensor, TensorError, Var};

fn main() -> Result<(), TensorError> {
    // L = sum(a * b + a), element by element: dL/da = b + 1 and dL/db = a.
    let a = Var::new(Tensor::vector(&[2.0, 1.0, -0.5]));
    let b = Var::new(Tensor::vector(&[3.0, -1.0, 4.0]));
    let loss = a.try_mul(&b)?.try_add(&a)?.sum();
    loss.backward()?;
    println!("L = {}", loss.value());
    if let (Some(grad_a), Some(grad_b)) = (a.grad(), b.grad()) {
        println!("dL/da = {grad_a}");
        println!("dL/db = {grad_b}");
    }
    Ok(())
}
```

:::

Run it. You should see the value $L = 5.5$ and one gradient per element of each input:

```bash
cargo run --quiet --example tensor_autograd
```

::: code-group

```text [Output of (milestone 1): cargo run --quiet --example tensor_autograd]
L = 5.5
dL/da = [4, 0, 5]
dL/db = [2, 1, -0.5]
```

:::

If this works, the graph, the topological order and the accumulation are in place. The rest of the lesson adds operations and tests to the same structure.

## Step 1 — Variables

**Why.** A `Var` is a handle to a graph node. Each operation computes its value immediately, and records how.

| Primitive | Why here |
| --- | --- |
| `Rc<Node>` | A node is shared by everything computed from it ([Theory 10 §7](/course/part-3/theory/10-tensor-differentiation#rust-graph)) |
| `RefCell<Tensor>`, `RefCell<Option<Tensor>>` | Values and gradients change behind a shared handle ([Theory 10](/course/part-3/theory/10-tensor-differentiation#refcell)) |
| `#[derive(Clone)]` on `Var` | A second handle to the *same* node |
| `matches!` | True if a value fits a pattern |
| `finish_non_exhaustive` | Prints `..` for the fields left out |

**Design notes.**

- **Saved tensors.** `Op::Mul(a, b)` keeps clones of its operands. `set_value` can then replace a parameter without changing graphs already built.
- **Constants drop their history.** When every operand has `requires_grad() == false`, the result is stored as a constant leaf. `is_leaf()` checks the stored operation, so it returns true for this result as well as for variables created directly with `Var::new` or `Var::constant`.
- **`negate` and `mean` are combinations** of existing operations. Fewer rules, fewer bugs.
- **Operations return `Result`** where shapes can disagree. There are no operators on `Var`: each `?` marks a place where shapes matter.
- **`set_value` is allowed only on leaves**; changing a computed value would contradict its history.

*Alternatives not chosen:* a tape (compared in [Theory 10 §7](/course/part-3/theory/10-tensor-differentiation#refcell)); differentiating `Tensor` itself, which would burden every plain tensor with a graph.

::: code-group

```rust [crates/deriva-tensor/src/autograd.rs]
//! Tensor variables that remember how they were computed.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use crate::backward::{Op, backward};
use crate::{Tensor, TensorError};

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

    /// Matrix product.
    ///
    /// # Errors
    ///
    /// As [`Tensor::matmul`].
    pub fn matmul(&self, other: &Var) -> Result<Var, TensorError> {
        let (a, b) = (self.value(), other.value());
        let value = a.matmul(&b)?;
        Ok(Self::computed(value, Op::MatMul(a, b), self.and(other)))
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

## Step 2 — The backward pass

**Why.** `parent_gradients` holds one rule per operation; compare it line by line with the [table](/course/part-3/theory/10-tensor-differentiation#rules). `backward` does the rest: order, accumulate, sum back, store.

| Primitive | Why here |
| --- | --- |
| `enum Op` with data | One variant per rule; `match` must cover them all ([Theory 10](/course/part-3/theory/10-tensor-differentiation#op-enum)) |
| `Rc::as_ptr` | Identity of a node ([Theory 10](/course/part-3/theory/10-tensor-differentiation#identity)) |
| `HashSet`, `HashMap` | Visited nodes; the gradients of this pass |
| `let … else` | Binds on a match, otherwise leaves (`continue`) · [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| A `Vec` as stack | Depth-first order without recursion |

**Design notes.**

- Each stack entry carries a flag. First visit: push the node again with `true`, then its parents. The second time, its parents are done, so it joins the order.
- `sum_to_shape` appears **once**, after every rule. For operations that do not broadcast it changes nothing.
- **`relu_slope` is NaN at NaN.** `NaN > 0.0` is false, so a rule without the check would return gradient 0: the value would show the failure and the gradient would hide it. Multiplying by the slope, instead of choosing between `g` and `0.0`, also keeps a NaN that *arrives* from later operations ([Theory 10 §4](/course/part-3/theory/10-tensor-differentiation#relu-nan)). Part II's engine makes the same choice.
- **`ln_domain` keeps ln's gradient NaN where its value is NaN.** For a negative element, `ln` gives NaN but `g / x` alone would give an ordinary number (−1 at −1), hiding the failure. Replacing negative elements by NaN before dividing changes nothing for positive elements: they still get exactly `g / x` ([Theory 10 §4](/course/part-3/theory/10-tensor-differentiation#relu-nan)). It also turns `-0.0` into `0.0`. Both are the same point, where the slope is $+\infty$; `g / -0.0` alone would give $-\infty$ for a positive `g`. Part II's `log` makes the same choice.
- The gradients of a pass live in their own map, and each node's total is added to its stored gradient when that node is visited. Adding straight into the stored gradients would let a second pass propagate the first pass's totals again.
- Stored gradients are made contiguous, so `as_slice` works for optimizers.

*Alternatives not chosen:* closures instead of an enum; recursion instead of a stack.

::: code-group

```rust [crates/deriva-tensor/src/backward.rs]
//! Reverse-mode differentiation over the graph built by [`Var`] operations.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::autograd::Node;
use crate::{Tensor, TensorError, Var};

/// How a node was computed, with the tensors its gradient rule needs.
pub(crate) enum Op {
    Leaf,
    Add,
    Sub,
    Mul(Tensor, Tensor),
    Div(Tensor, Tensor),
    MatMul(Tensor, Tensor),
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
        Op::MatMul(a, b) => vec![
            g.matmul(&b.transpose(0, 1)?)?,
            a.transpose(0, 1)?.matmul(g)?,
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

## Step 3 — The crate root

**Why.** Exposes `Var`. `backward` stays private: it is reached through `Var::backward`.

| Primitive | Why here |
| --- | --- |
| `mod backward;` without `pub` | `Op` and `Node` are implementation details |

*Alternative not chosen:* making `Op` public so that users can inspect graphs; add it when a tool needs it.

You already saved this file at [milestone 1](#milestone-first-graph), and it does not change: the crate root only names modules, and the complete `autograd.rs` and `backward.rs` keep the same module names.

### Milestone 2: run the backward unit tests {#milestone-backward-tests}

With the complete `autograd.rs` and `backward.rs` in place, run the two unit tests at the bottom of `backward.rs`. Both should pass; the other unit tests of the crate are filtered out, and the timings may differ:

```bash
cargo test -p deriva-tensor --lib backward::
```

::: code-group

```text [Output of (milestone 2): cargo test -p deriva-tensor --lib backward::]

running 2 tests
test backward::tests::constants_are_left_out_of_the_order ... ok
test backward::tests::order_lists_each_shared_node_once_after_its_parents ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 41 filtered out; finished in 0.00s

```

:::

The milestone 1 example still runs too (`cargo run --quiet --example tensor_autograd`), because the complete files only add operations.

## Step 4 — Behaviour tests

**Why.** Each rule of [Theory 10 §6](/course/part-3/theory/10-tensor-differentiation#graph) has a test: accumulation, constants, detaching, saved values, errors. The first uses $d = ab + a$, the running example of Part II.

| Primitive | Why here |
| --- | --- |
| `for p in [&w, &b]` | Treats both parameters the same way · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| Tolerance `1e-9` | Gradient descent approaches the answer, so `==` would be wrong |

*Alternative not chosen:* testing only final losses; a wrong gradient can still lower a loss.

::: code-group

```rust [crates/deriva-tensor/tests/autograd.rs]
//! Behaviour of the graph: accumulation, constants, leaves and errors.

use deriva_tensor::{Tensor, TensorError, Var};

fn scalar(x: f64) -> Var {
    Var::new(Tensor::scalar(x))
}

#[test]
fn a_variable_used_twice_receives_both_contributions() {
    // d = a*b + a, the running example of Part II: dd/da = b + 1.
    let (a, b) = (scalar(2.0), scalar(3.0));
    let d = a.try_mul(&b).unwrap().try_add(&a).unwrap();
    d.backward().unwrap();
    assert_eq!(d.value().item(), Some(8.0));
    assert_eq!(a.grad().unwrap().item(), Some(4.0));
    assert_eq!(b.grad().unwrap().item(), Some(2.0));
}

#[test]
fn a_diamond_is_not_counted_twice() {
    // y = x + x; z = y * y = 4x^2, so dz/dx = 8x.
    let x = scalar(3.0);
    let y = x.try_add(&x).unwrap();
    y.try_mul(&y).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(24.0));
}

#[test]
fn gradients_accumulate_across_passes_until_cleared() {
    let x = Var::new(Tensor::vector(&[1.0, 2.0]));
    let loss = x.mul_scalar(3.0).sum();
    loss.backward().unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [6.0, 6.0]);
    x.zero_grad();
    assert_eq!(x.grad(), None);
}

#[test]
fn a_broadcast_operand_gets_a_gradient_of_its_own_shape() {
    let x = Var::constant(Tensor::ones(&[4, 3]).unwrap());
    let bias = Var::new(Tensor::zeros(&[3]).unwrap());
    x.try_add(&bias).unwrap().sum().backward().unwrap();
    assert_eq!(bias.grad().unwrap(), Tensor::vector(&[4.0; 3]));
    assert_eq!(x.grad(), None);
}

#[test]
fn detach_stops_the_gradient() {
    let x = scalar(3.0);
    x.try_mul(&x.detach()).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(3.0));
}

#[test]
fn an_old_graph_keeps_the_values_it_was_computed_with() {
    let x = scalar(3.0);
    let y = x.try_mul(&x).unwrap();
    x.set_value(Tensor::scalar(100.0)).unwrap();
    y.backward().unwrap();
    assert_eq!(x.grad().unwrap().item(), Some(6.0));
}

#[test]
fn stored_gradients_are_contiguous() {
    let x = Var::new(Tensor::ones(&[2, 3]).unwrap());
    x.sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), Some(&[1.0; 6][..]));
}

#[test]
fn misuse_is_reported() {
    let x = Var::new(Tensor::ones(&[2]).unwrap());
    let y = x.exp();
    assert_eq!(
        y.backward(),
        Err(TensorError::NonScalarBackward { shape: vec![2] })
    );
    assert_eq!(
        y.set_value(Tensor::zeros(&[2]).unwrap()),
        Err(TensorError::NotALeaf)
    );
    assert!(x.set_value(Tensor::scalar(1.0)).is_err());
    let t = Tensor::vector(&[1.0, 2.0, 3.0, 6.0]);
    assert_eq!(
        Var::new(t.clone()).mean().unwrap().value().item(),
        t.mean().ok()
    );
    assert!(Var::new(Tensor::vector(&[])).mean().is_err());
}

#[test]
fn backward_on_a_constant_does_nothing() {
    let c = Var::constant(Tensor::scalar(1.0));
    let y = c.exp();
    y.backward().unwrap();
    assert!(!y.requires_grad());
    assert_eq!((c.grad(), y.grad()), (None, None));
}

#[test]
fn relu_has_slope_zero_at_zero() {
    let x = Var::new(Tensor::vector(&[-1.0, 0.0, 2.0]));
    x.relu().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [0.0, 0.0, 1.0]);
}

#[test]
fn relu_does_not_hide_nan_in_the_backward_pass() {
    // A NaN input, also when its value has the sign bit set.
    let x = Var::new(Tensor::vector(&[f64::NAN, -f64::NAN, 1.0, -1.0]));
    x.relu().sum().backward().unwrap();
    let grad = x.grad().unwrap().to_vec();
    assert!(grad[0].is_nan() && grad[1].is_nan(), "{grad:?}");
    assert_eq!(grad[2..], [1.0, 0.0]);

    // A NaN gradient arriving from a later operation, on both branches.
    let x = Var::new(Tensor::vector(&[-1.0, 1.0]));
    let nan = Var::constant(Tensor::scalar(f64::NAN));
    let y = x.relu().try_mul(&nan).unwrap();
    y.sum().backward().unwrap();
    assert!(x.grad().unwrap().iter().all(f64::is_nan));
}

#[test]
fn ln_does_not_hide_its_domain_in_the_backward_pass() {
    // ln is NaN for a negative input; g / x alone would give the finite -1 at -1.
    // At 0, ln is -inf and its slope +inf, which already shows the problem.
    let x = Var::new(Tensor::vector(&[-1.0, 0.0, 0.5, 2.0]));
    let y = x.ln();
    assert!(y.value().to_vec()[0].is_nan());
    y.sum().backward().unwrap();
    let grad = x.grad().unwrap().to_vec();
    assert!(grad[0].is_nan(), "{grad:?}");
    assert_eq!(grad[1..], [f64::INFINITY, 2.0, 0.5]);
    // -0.0 is the same point as 0.0, so it gets the same slope.
    let x = Var::new(Tensor::vector(&[-0.0, 0.0]));
    x.ln().sum().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), [f64::INFINITY, f64::INFINITY]);
}

#[test]
fn a_linear_layer_can_be_fitted_by_gradient_descent() {
    // Targets come from y = 2 x0 - x1 + 0.5, so the minimum loss is zero.
    let xs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let x = Var::constant(Tensor::from_vec(xs.to_vec(), &[4, 2]).unwrap());
    let ys = vec![0.5, 2.5, -0.5, 1.5];
    let y = Var::constant(Tensor::from_vec(ys, &[4, 1]).unwrap());
    let w = Var::new(Tensor::zeros(&[2, 1]).unwrap());
    let b = Var::new(Tensor::zeros(&[1]).unwrap());
    for _ in 0..500 {
        let error = x.matmul(&w).unwrap().try_add(&b).unwrap().try_sub(&y);
        let error = error.unwrap();
        error
            .try_mul(&error)
            .unwrap()
            .mean()
            .unwrap()
            .backward()
            .unwrap();
        for p in [&w, &b] {
            let step = p.grad().unwrap().mul_scalar(0.3);
            p.set_value(&p.value() - &step).unwrap();
            p.zero_grad();
        }
    }
    let close = |found: f64, wanted: f64| (found - wanted).abs() < 1e-9;
    let w = w.value().to_vec();
    assert!(close(w[0], 2.0) && close(w[1], -1.0), "w = {w:?}");
    assert!(close(b.value().item().unwrap(), 0.5));
}
```

:::

## Step 5 — Gradient checks

**Why.** Compares every element of every gradient with `central_difference` from Part I. A shared mistake is very unlikely, since the two methods have nothing in common but the forward pass.

| Primitive | Why here |
| --- | --- |
| `deriva_core::central_difference` | Independent numerical reference |
| `fn(&[Var]) -> Result<Var, TensorError>` | A function pointer type, so cases fit in arrays · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `weighted_sum` | Different weights keep mistakes from cancelling ([Theory 10 §8](/course/part-3/theory/10-tensor-differentiation#gradient-checking)) |

The step $h = 10^{-5}$ and the tolerance $10^{-7}$ (scaled by the larger of 1 and the magnitude of the finite-difference estimate) suit values of moderate size; see the [step-size experiment](/course/part-3/practice/experiments#gradient-check-step). Inputs avoid 0, where relu has no derivative.

*Alternative not chosen:* random inputs, which could land on a kink or pole.

::: code-group

```rust [crates/deriva-tensor/tests/gradient_check.rs]
//! Every gradient rule compared with the finite differences of Part I.

use deriva_core::central_difference;
use deriva_tensor::{Tensor, TensorError, Var};

/// Step and tolerance suit values and gradients of size about 0.1 to 10.
const H: f64 = 1e-5;
const TOLERANCE: f64 = 1e-7;

type Function = fn(&[Var]) -> Result<Var, TensorError>;

/// Turns any result into a scalar, weighting each element differently so that
/// gradients in the wrong position or order cannot cancel out.
fn weighted_sum(y: &Var) -> Result<Var, TensorError> {
    let weights = Tensor::arange(y.value().len()).add_scalar(1.0);
    let weights = weights.mul_scalar(0.5).reshape(&y.shape())?;
    Ok(y.try_mul(&Var::constant(weights))?.sum())
}

fn loss(f: Function, inputs: &[Tensor]) -> Result<Var, TensorError> {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars)?)
}

/// Checks every element of every input's gradient.
fn check(name: &str, f: Function, inputs: &[Tensor]) {
    let vars: Vec<Var> = inputs.iter().cloned().map(Var::new).collect();
    weighted_sum(&f(&vars).unwrap())
        .unwrap()
        .backward()
        .unwrap();

    for (which, input) in inputs.iter().enumerate() {
        let grad = vars[which].grad().expect("every input affects the loss");
        assert_eq!(grad.shape(), input.shape(), "{name}: input {which}");
        let grad = grad.to_vec();
        let values = input.to_vec();
        for (position, &computed) in grad.iter().enumerate() {
            let loss_at = |x: f64| {
                let mut changed = values.clone();
                changed[position] = x;
                let mut all = inputs.to_vec();
                all[which] = Tensor::from_vec(changed, input.shape()).unwrap();
                loss(f, &all).unwrap().value().item().unwrap()
            };
            let estimate = central_difference(loss_at, values[position], H).unwrap();
            let error = (computed - estimate).abs();
            assert!(
                error < TOLERANCE * estimate.abs().max(1.0),
                "{name}: input {which}, element {position}: \
                 autograd {computed}, finite difference {estimate}"
            );
        }
    }
}

/// A tensor of positive, irregular values away from every kink and pole.
fn positive(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    let values = (0..count).map(|i| 0.4 + (i * 7 % 11) as f64 * 0.17);
    Tensor::from_vec(values.collect(), shape).unwrap()
}

/// The same with alternating signs.
fn mixed(shape: &[usize]) -> Tensor {
    let values = positive(shape).to_vec();
    let signed = values
        .iter()
        .enumerate()
        .map(|(i, x)| if i % 2 == 0 { *x } else { -x });
    Tensor::from_vec(signed.collect(), shape).unwrap()
}

#[test]
fn binary_operations_with_every_kind_of_broadcast() {
    let operations: [(&str, Function); 4] = [
        ("add", |v| v[0].try_add(&v[1])),
        ("sub", |v| v[0].try_sub(&v[1])),
        ("mul", |v| v[0].try_mul(&v[1])),
        ("div", |v| v[0].try_div(&v[1])),
    ];
    let shapes: [(&[usize], &[usize]); 7] = [
        (&[2, 3], &[2, 3]),
        (&[2, 3], &[3]),
        (&[3], &[2, 3]),
        (&[2, 1], &[1, 3]),
        (&[2, 3], &[]),
        (&[], &[2, 3]),
        (&[2, 1, 3], &[4, 1]),
    ];
    for (name, f) in operations {
        for (a, b) in shapes {
            check(&format!("{name} {a:?} {b:?}"), f, &[mixed(a), positive(b)]);
        }
    }
}

#[test]
fn unary_operations() {
    check("exp", |v| Ok(v[0].exp()), &[mixed(&[2, 3])]);
    check("ln", |v| Ok(v[0].ln()), &[positive(&[2, 3])]);
    check("tanh", |v| Ok(v[0].tanh()), &[mixed(&[2, 3])]);
    check("relu", |v| Ok(v[0].relu()), &[mixed(&[2, 3])]);
    check("negate", |v| Ok(v[0].negate()), &[mixed(&[2, 3])]);
    check("add_scalar", |v| Ok(v[0].add_scalar(2.5)), &[mixed(&[3])]);
    check("mul_scalar", |v| Ok(v[0].mul_scalar(-1.5)), &[mixed(&[3])]);
    // A gradient check compares the backward pass with the same forward function,
    // so a wrong forward value would pass it. Pin one value exactly.
    let x = Var::new(Tensor::vector(&[2.0, -3.0]));
    assert_eq!(x.negate().value().to_vec(), [-2.0, 3.0]);
}

#[test]
fn matrix_multiplication() {
    for (m, k, n) in [(2, 3, 4), (1, 3, 1), (3, 1, 2), (2, 2, 2)] {
        check(
            &format!("matmul {m} {k} {n}"),
            |v| v[0].matmul(&v[1]),
            &[mixed(&[m, k]), mixed(&[k, n])],
        );
    }
}

#[test]
fn reductions() {
    check("sum", |v| Ok(v[0].sum()), &[mixed(&[2, 3])]);
    check("mean", |v| v[0].mean(), &[mixed(&[2, 3])]);
    let axes: [(&str, Function); 6] = [
        ("axis 0", |v| v[0].sum_axis(0, false)),
        ("axis 1", |v| v[0].sum_axis(1, false)),
        ("axis 2", |v| v[0].sum_axis(2, false)),
        ("axis 0 kept", |v| v[0].sum_axis(0, true)),
        ("axis 1 kept", |v| v[0].sum_axis(1, true)),
        ("axis 2 kept", |v| v[0].sum_axis(2, true)),
    ];
    for (name, f) in axes {
        check(name, f, &[mixed(&[2, 3, 4])]);
    }
}

#[test]
fn shape_operations() {
    check("reshape", |v| v[0].reshape(&[3, 2]), &[mixed(&[2, 3])]);
    check("transpose", |v| v[0].transpose(0, 2), &[mixed(&[2, 3, 4])]);
    check(
        "reshape of a transpose",
        |v| v[0].transpose(0, 1)?.reshape(&[6]),
        &[mixed(&[2, 3])],
    );
}

#[test]
fn inputs_that_are_views() {
    let view = mixed(&[3, 2]).transpose(0, 1).unwrap();
    check("view", |v| v[0].matmul(&v[1]), &[view, mixed(&[3, 2])]);
}

#[test]
fn a_two_layer_network_with_softmax_and_cross_entropy() {
    let network: Function = |v| {
        let hidden = v[0].matmul(&v[1])?.try_add(&v[2])?.tanh();
        let logits = hidden.matmul(&v[3])?;
        let exp = logits.exp();
        let probabilities = exp.try_div(&exp.sum_axis(1, true)?)?;
        Ok(probabilities.ln().negate())
    };
    check(
        "network",
        network,
        &[mixed(&[3, 2]), mixed(&[2, 4]), mixed(&[4]), mixed(&[4, 3])],
    );
}
```

:::

```bash
cargo test -p deriva-tensor
```

You should see 43 unit tests, 44 integration tests (13, 4, 7, 7, 6 and 7) and 2 doc tests pass.

::: info Do the tests really detect errors?
A test suite that passes proves little until you have seen it fail. While writing this lesson, 21 deliberate bugs were introduced one at a time, from a missing transpose to a wrong sign. Each made at least one test fail. That still proves nothing about bugs nobody thought of: an independent review found that relu's gradient at NaN was 0, which no test covered. The rule was corrected and `relu_does_not_hide_nan_in_the_backward_pass` added. Some of them are yours to find in the [checkpoint](/course/part-3/practice/checkpoint).
:::

## Step 6 — The example

**Why.** Fits a linear layer, and shows the gradient shapes.

| Primitive | Why here |
| --- | --- |
| `zero_grad` before each pass | Otherwise gradients accumulate across steps |
| `set_value` | The gradient-descent step |

*Alternative not chosen:* a deeper network; Part IV builds one.

::: code-group

```rust [crates/deriva-tensor/examples/tensor_autograd.rs]
//! Gradients of a linear layer, and a few steps of gradient descent.
//!
//! Theory: Part III theory lesson 10.
//! Run with: `cargo run --example tensor_autograd`
//! Experiment: change the learning rate, or initialise W differently.

use deriva_tensor::{Tensor, TensorError, Var};

/// Mean squared error of the linear layer X W + b.
fn loss(x: &Var, w: &Var, b: &Var, y: &Var) -> Result<Var, TensorError> {
    let error = x.matmul(w)?.try_add(b)?.try_sub(y)?;
    error.try_mul(&error)?.mean()
}

fn main() -> Result<(), TensorError> {
    // Three examples with two inputs; targets follow y = 2 x0 - x1 + 1.
    let x = Var::constant(Tensor::from_vec(
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        &[3, 2],
    )?);
    let y = Var::constant(Tensor::from_vec(vec![3.0, 0.0, 2.0], &[3, 1])?);
    let w = Var::new(Tensor::zeros(&[2, 1])?);
    let b = Var::new(Tensor::zeros(&[1])?);

    let first = loss(&x, &w, &b, &y)?;
    first.backward()?;
    println!("loss = {:.4}", first.value());
    for (name, var) in [("W", &w), ("b", &b)] {
        if let Some(grad) = var.grad() {
            println!("gradient of {name}, shape {:?} =\n{grad:.4}", grad.shape());
        }
    }
    println!("x needs a gradient: {}", x.requires_grad());

    println!("\nstep      loss");
    for step in 0..=200 {
        w.zero_grad();
        b.zero_grad();
        let current = loss(&x, &w, &b, &y)?;
        current.backward()?;
        if step % 40 == 0 {
            println!("{step:>4}  {:.6}", current.value());
        }
        for parameter in [&w, &b] {
            if let Some(grad) = parameter.grad() {
                parameter.set_value(&parameter.value() - &grad.mul_scalar(0.3))?;
            }
        }
    }
    println!("W =\n{:.3}", w.value());
    println!("b = {:.3}", b.value());

    if let Err(error) = x.matmul(&w)?.backward() {
        println!("\nbackward on a matrix: {error}");
    }
    Ok(())
}
```

:::

```bash
cargo run --example tensor_autograd
```

::: code-group

```text [Output of: cargo run --quiet --example tensor_autograd]
loss = 4.3333
gradient of W, shape [2, 1] =
[[-3.3333],
 [-1.3333]]
gradient of b, shape [1] =
[-3.3333]
x needs a gradient: false

step      loss
   0  4.333333
  40  0.000150
  80  0.000009
 120  0.000001
 160  0.000000
 200  0.000000
W =
[[2.000],
 [-1.000]]
b = [1.000]

backward on a matrix: backward needs a one-element value, got shape [3, 1]
```

:::

**How to read it.** The first gradients can be checked by hand. With $W = 0$ and $b = 0$ the errors are $E = -Y = [-3, 0, -2]^\top$, and the gradient of the mean square with respect to $E$ is $\frac{2}{3}E = [-2, 0, -\frac43]^\top$. Then

$$
\bar W = X^\top \bar E = [-2 - \tfrac43,\; 0 - \tfrac43]^\top = [-3.3333, -1.3333]^\top,
$$

and $\bar b$ is the sum, $-3.3333$. The parameters converge to the $2$, $-1$ and $1$ that produced the targets.

### Clearing gradients before a new pass {#tensor-gradient-reset}

Part II’s `Value::zero_grad()` clears reachable nodes. Here `Var::zero_grad()` clears one variable. `backward()` propagates contributions in a fresh pass map and adds each variable’s completed pass gradient to its stored gradient, including at intermediates. The training example clears its persistent weights and bias and then builds a fresh loss graph. See [Tensor Differentiation §6](/course/part-3/theory/10-tensor-differentiation#graph) for the two accumulation layers.

## Experiments

1. Remove `zero_grad` from the example. What happens to the loss?
2. Remove the `sum_to_shape` line in `backward`. Which tests fail?
3. Set the learning rate to 1.5. Explain what you see.

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| ``error[E0004]: non-exhaustive patterns: `&Op::Sqrt(_)` not covered`` | A new `Op` variant (here `Sqrt`) without a rule | Add its arm to `parent_gradients` · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| ``error[E0277]: `Rc<autograd::Node>` cannot be sent between threads safely`` | A `Var` was moved to another thread | Send `v.value()`, a `Tensor`, instead |
| `backward needs a one-element value, got shape [3, 1]` | `backward` on a non-scalar | Reduce with `sum` or `mean` |
| `grad()` is `None` | A constant, or not connected to the loss | Create it with `Var::new`; check for `detach` |
| Gradients grow every step | Missing `zero_grad` | Clear before each pass |
| Stack overflow when a graph is dropped | A chain of a great many operations | See the [deep-graph experiment](/course/part-3/practice/experiments#deep-graphs) |

## Completion criteria

- [ ] `scripts/check.sh` passes.
- [ ] You can explain each arm of `parent_gradients`.
- [ ] You can explain the two kinds of accumulation and where each happens in the code.
- [ ] You verified the example's first gradients by hand.

## Next

When you reach [Integrated Training Engine](/course/part-7/implementation/06-integrated-training-engine#training-replacements), Steps 1 and 2 replace this lesson’s `autograd.rs` and `backward.rs` together to save a selected CPU matmul function on each node. Work with the files shown here until then.

Practise with [Tensor Exercises](/course/part-3/practice/exercises), measure in [Memory Layout Experiments](/course/part-3/practice/experiments), then take the [Part III Checkpoint](/course/part-3/practice/checkpoint).
