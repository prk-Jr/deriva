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
