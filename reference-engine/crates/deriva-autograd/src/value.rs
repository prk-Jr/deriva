//! The scalar value: a node holding a number, its gradient, and how the number
//! was computed.
//!
//! Course: `docs/course/part-2/implementation/02-representing-operations-as-nodes.md`.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::op::Op;

thread_local! {
    /// The serial number the next node on this thread will receive.
    static NEXT_ID: Cell<usize> = const { Cell::new(0) };
}

/// Returns a serial number that no other node on this thread has.
fn next_id() -> usize {
    NEXT_ID.with(|next| {
        let id = next.get();
        next.set(id + 1);
        id
    })
}

/// The shared contents behind one or more [`Value`] handles.
struct Node {
    id: usize,
    data: Cell<f64>,
    grad: Cell<f64>,
    op: Op,
    inputs: Vec<Value>,
    name: RefCell<Option<String>>,
}

/// A handle to one number and its gradient.
///
/// Cloning a `Value` copies the *handle*, not the number: every clone refers
/// to the same node and sees the same data and gradient.
#[derive(Clone)]
pub struct Value(Rc<Node>);

impl Value {
    /// Creates a leaf holding `data`, with gradient `0.0` and no name.
    pub fn new(data: f64) -> Self {
        Self::build(data, Op::Input, Vec::new())
    }

    /// Applies `op` to `inputs` and records the result as a new node.
    ///
    /// The new node keeps a handle to each input, so the inputs stay alive as
    /// long as the result does.
    ///
    /// # Panics
    ///
    /// Panics if `op` is [`Op::Input`] or the number of inputs is wrong. Both
    /// are programming mistakes, not conditions a caller can recover from.
    pub fn from_op(op: Op, inputs: &[&Value]) -> Self {
        assert!(op != Op::Input, "inputs are created with Value::new");
        let numbers: Vec<f64> = inputs.iter().map(|input| input.data()).collect();
        let data = op.forward(&numbers);
        let inputs = inputs.iter().map(|&input| input.clone()).collect();
        Self::build(data, op, inputs)
    }

    fn build(data: f64, op: Op, inputs: Vec<Value>) -> Self {
        Self(Rc::new(Node {
            id: next_id(),
            data: Cell::new(data),
            grad: Cell::new(0.0),
            op,
            inputs,
            name: RefCell::new(None),
        }))
    }

    /// Names the node and returns the handle, so calls can be chained.
    pub fn with_name(self, name: &str) -> Self {
        *self.0.name.borrow_mut() = Some(name.to_string());
        self
    }

    /// The node's serial number, unique on the thread that created it.
    pub fn id(&self) -> usize {
        self.0.id
    }

    /// The number stored in the node.
    pub fn data(&self) -> f64 {
        self.0.data.get()
    }

    /// The operation that produced this node.
    pub fn op(&self) -> Op {
        self.0.op
    }

    /// The nodes this one was computed from, in order.
    pub fn inputs(&self) -> &[Value] {
        &self.0.inputs
    }

    /// Replaces the number stored in a leaf.
    ///
    /// Nodes already computed from this leaf are **not** recomputed.
    ///
    /// # Panics
    ///
    /// Panics if the node is the result of an operation.
    pub fn set_data(&self, data: f64) {
        assert!(
            self.op() == Op::Input,
            "only an input's data can be replaced"
        );
        self.0.data.set(data);
    }

    /// The gradient stored in the node.
    pub fn grad(&self) -> f64 {
        self.0.grad.get()
    }

    /// Replaces the gradient stored in the node.
    pub fn set_grad(&self, grad: f64) {
        self.0.grad.set(grad);
    }

    /// The node's name, if it has one.
    pub fn name(&self) -> Option<String> {
        self.0.name.borrow().clone()
    }

    /// How many handles currently share this node.
    pub fn handle_count(&self) -> usize {
        Rc::strong_count(&self.0)
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.name().unwrap_or_else(|| "unnamed".to_string());
        write!(f, "{name}(data = {}, grad = {})", self.data(), self.grad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_value_has_zero_gradient_and_no_name() {
        let a = Value::new(2.0);
        assert_eq!(a.data(), 2.0);
        assert_eq!(a.grad(), 0.0);
        assert_eq!(a.name(), None);
    }

    #[test]
    fn clones_share_one_node() {
        let a = Value::new(2.0);
        let b = a.clone();
        b.set_data(5.0);
        b.set_grad(1.5);
        assert_eq!(a.data(), 5.0);
        assert_eq!(a.grad(), 1.5);
        assert_eq!(a.id(), b.id());
    }

    #[test]
    fn equal_numbers_are_still_different_nodes() {
        let a = Value::new(2.0);
        let b = Value::new(2.0);
        assert_ne!(a.id(), b.id());
        b.set_data(9.0);
        assert_eq!(a.data(), 2.0);
    }

    #[test]
    fn handle_count_follows_clones_and_drops() {
        let a = Value::new(2.0);
        assert_eq!(a.handle_count(), 1);
        let b = a.clone();
        assert_eq!(a.handle_count(), 2);
        drop(b);
        assert_eq!(a.handle_count(), 1);
    }

    #[test]
    fn debug_shows_name_data_and_gradient() {
        let a = Value::new(2.0).with_name("a");
        assert_eq!(format!("{a:?}"), "a(data = 2, grad = 0)");
        assert_eq!(
            format!("{:?}", Value::new(0.5)),
            "unnamed(data = 0.5, grad = 0)"
        );
    }

    #[test]
    fn from_op_records_the_operation_and_its_inputs() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let product = Value::from_op(Op::Mul, &[&a, &b]);
        assert_eq!(product.data(), 6.0);
        assert_eq!(product.op(), Op::Mul);
        assert_eq!(product.inputs()[0].id(), a.id());
        assert_eq!(product.inputs()[1].id(), b.id());
    }

    #[test]
    fn a_result_keeps_its_inputs_alive() {
        let a = Value::new(2.0);
        let square = Value::from_op(Op::Mul, &[&a, &a]);
        assert_eq!(a.handle_count(), 3);
        drop(square);
        assert_eq!(a.handle_count(), 1);
    }

    #[test]
    #[should_panic(expected = "inputs are created with Value::new")]
    fn input_is_not_an_operation() {
        Value::from_op(Op::Input, &[]);
    }

    #[test]
    #[should_panic(expected = "only an input's data can be replaced")]
    fn computed_data_cannot_be_replaced() {
        let a = Value::new(2.0);
        Value::from_op(Op::Add, &[&a, &a]).set_data(1.0);
    }
}
