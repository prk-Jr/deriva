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
