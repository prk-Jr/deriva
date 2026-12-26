//! Reverse-mode differentiation: filling in every gradient in one sweep.
//!
//! Course: `docs/course/part-2/implementation/05-implementing-backward-propagation.md`.

use crate::graph::topological_order;
use crate::op::Op;
use crate::value::Value;

/// One event of a backward pass, in the order it happened.
#[derive(Debug, Clone)]
pub enum BackwardStep {
    /// The root received its starting gradient.
    Seed {
        /// The root of the backward pass.
        node: Value,
        /// The root's gradient after seeding.
        grad_after: f64,
    },
    /// A node sent a contribution along the edge to one of its inputs.
    Propagate {
        /// The node whose gradient is being distributed.
        node: Value,
        /// The input receiving the contribution.
        target: Value,
        /// The derivative of `node` with respect to this input.
        local_derivative: f64,
        /// What was added: the node's gradient times the local derivative.
        contribution: f64,
        /// The target's gradient before the contribution.
        grad_before: f64,
        /// The target's gradient after the contribution.
        grad_after: f64,
    },
}

impl Value {
    /// Computes the derivative of this value with respect to every node it
    /// depends on.
    ///
    /// Gradients of computed nodes are reset first. Gradients of **leaves
    /// accumulate** across calls; use [`Value::zero_grad`] to clear them.
    pub fn backward(&self) {
        self.run_backward(|_| {});
    }

    /// Like [`Value::backward`], and returns every step taken.
    pub fn backward_with_trace(&self) -> Vec<BackwardStep> {
        let mut steps = Vec::new();
        self.run_backward(|step| steps.push(step));
        steps
    }

    /// Sets the gradient of this node, and of every node it depends on, to zero.
    pub fn zero_grad(&self) {
        for value in topological_order(self) {
            value.set_grad(0.0);
        }
    }

    fn run_backward(&self, mut record: impl FnMut(BackwardStep)) {
        let order = topological_order(self);

        // A computed node's gradient belongs to one backward pass. Leaving an
        // old one in place would propagate it a second time.
        for value in order.iter().filter(|value| value.op() != Op::Input) {
            value.set_grad(0.0);
        }

        self.set_grad(self.grad() + 1.0);
        record(BackwardStep::Seed {
            node: self.clone(),
            grad_after: self.grad(),
        });

        for node in order.iter().rev() {
            let numbers: Vec<f64> = node.inputs().iter().map(Value::data).collect();
            let derivatives = node.op().local_derivatives(&numbers);
            for (target, local_derivative) in node.inputs().iter().zip(derivatives) {
                let contribution = node.grad() * local_derivative;
                let grad_before = target.grad();
                let grad_after = grad_before + contribution;
                target.set_grad(grad_after);
                record(BackwardStep::Propagate {
                    node: node.clone(),
                    target: target.clone(),
                    local_derivative,
                    contribution,
                    grad_before,
                    grad_after,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_running_example_has_the_gradients_worked_out_by_hand() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let n = &a * &b;
        let d = &n + &a;
        d.backward();
        assert_eq!(d.grad(), 1.0);
        assert_eq!(n.grad(), 1.0);
        assert_eq!(a.grad(), 4.0);
        assert_eq!(b.grad(), 2.0);
    }

    #[test]
    fn a_node_used_twice_by_one_operation_receives_both_contributions() {
        let a = Value::new(3.0);
        (&a * &a).backward();
        assert_eq!(a.grad(), 6.0); // d(a*a)/da = 2a
    }

    #[test]
    fn contributions_arrive_before_a_shared_node_sends_its_own() {
        // n feeds d directly and through m, so n must wait for m. Both operand
        // orders are tested: a wrong traversal can get one of them right by luck.
        for swap in [false, true] {
            let a = Value::new(2.0);
            let n = &a * 3.0;
            let m = &n * 5.0;
            let d = if swap { &m + &n } else { &n + &m };
            d.backward();
            assert_eq!(n.grad(), 6.0); // 1 + 5
            assert_eq!(a.grad(), 18.0); // 3 * 6
        }
    }

    #[test]
    fn calling_backward_twice_doubles_leaf_gradients() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let n = &a * &b;
        let d = &n + &a;
        d.backward();
        d.backward();
        assert_eq!(a.grad(), 8.0);
        assert_eq!(b.grad(), 4.0);
        assert_eq!(n.grad(), 1.0);
    }

    #[test]
    fn zero_grad_clears_the_whole_graph() {
        let a = Value::new(2.0);
        let d = &a * &a;
        d.backward();
        d.zero_grad();
        assert_eq!(a.grad(), 0.0);
        assert_eq!(d.grad(), 0.0);
        d.backward();
        assert_eq!(a.grad(), 4.0);
    }

    #[test]
    fn a_leaf_is_its_own_derivative() {
        let a = Value::new(7.0);
        a.backward();
        assert_eq!(a.grad(), 1.0);
    }

    #[test]
    fn a_leaf_root_accumulates_its_seed_across_calls() {
        // The root is also a leaf, so the second seed must add to the first.
        let a = Value::new(7.0);
        a.backward();
        a.backward();
        assert_eq!(a.grad(), 2.0);
    }

    #[test]
    fn nodes_the_root_does_not_depend_on_are_untouched() {
        let a = Value::new(2.0);
        let unrelated = &a * 10.0;
        (&a + 1.0).backward();
        assert_eq!(a.grad(), 1.0);
        assert_eq!(unrelated.grad(), 0.0);
    }

    #[test]
    fn the_trace_has_one_seed_and_one_step_per_edge() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let steps = (&a * &b + &a).backward_with_trace();
        assert_eq!(steps.len(), 5);
        assert!(matches!(steps[0], BackwardStep::Seed { grad_after, .. } if grad_after == 1.0));
    }
}
