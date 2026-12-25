//! Operators and functions: ordinary expressions that build graph nodes.
//!
//! Course: `docs/course/part-2/implementation/06-building-the-scalar-autograd-engine.md`.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::op::Op;
use crate::value::Value;

/// A plain number in an expression becomes an unnamed leaf.
impl From<f64> for Value {
    fn from(number: f64) -> Self {
        Value::new(number)
    }
}

/// A borrowed handle becomes another handle to the same node.
impl From<&Value> for Value {
    fn from(value: &Value) -> Self {
        value.clone()
    }
}

impl<R: Into<Value>> Add<R> for &Value {
    type Output = Value;

    fn add(self, right: R) -> Value {
        Value::from_op(Op::Add, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Add<R> for Value {
    type Output = Value;

    fn add(self, right: R) -> Value {
        &self + right
    }
}

impl Add<&Value> for f64 {
    type Output = Value;

    fn add(self, right: &Value) -> Value {
        Value::new(self) + right
    }
}

impl Add<Value> for f64 {
    type Output = Value;

    fn add(self, right: Value) -> Value {
        Value::new(self) + right
    }
}

impl<R: Into<Value>> Sub<R> for &Value {
    type Output = Value;

    fn sub(self, right: R) -> Value {
        Value::from_op(Op::Sub, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Sub<R> for Value {
    type Output = Value;

    fn sub(self, right: R) -> Value {
        &self - right
    }
}

impl Sub<&Value> for f64 {
    type Output = Value;

    fn sub(self, right: &Value) -> Value {
        Value::new(self) - right
    }
}

impl Sub<Value> for f64 {
    type Output = Value;

    fn sub(self, right: Value) -> Value {
        Value::new(self) - right
    }
}

impl<R: Into<Value>> Mul<R> for &Value {
    type Output = Value;

    fn mul(self, right: R) -> Value {
        Value::from_op(Op::Mul, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Mul<R> for Value {
    type Output = Value;

    fn mul(self, right: R) -> Value {
        &self * right
    }
}

impl Mul<&Value> for f64 {
    type Output = Value;

    fn mul(self, right: &Value) -> Value {
        Value::new(self) * right
    }
}

impl Mul<Value> for f64 {
    type Output = Value;

    fn mul(self, right: Value) -> Value {
        Value::new(self) * right
    }
}

impl<R: Into<Value>> Div<R> for &Value {
    type Output = Value;

    fn div(self, right: R) -> Value {
        Value::from_op(Op::Div, &[self, &right.into()])
    }
}

impl<R: Into<Value>> Div<R> for Value {
    type Output = Value;

    fn div(self, right: R) -> Value {
        &self / right
    }
}

impl Div<&Value> for f64 {
    type Output = Value;

    fn div(self, right: &Value) -> Value {
        Value::new(self) / right
    }
}

impl Div<Value> for f64 {
    type Output = Value;

    fn div(self, right: Value) -> Value {
        Value::new(self) / right
    }
}

impl Neg for &Value {
    type Output = Value;

    fn neg(self) -> Value {
        Value::from_op(Op::Neg, &[self])
    }
}

impl Neg for Value {
    type Output = Value;

    fn neg(self) -> Value {
        -&self
    }
}

impl Value {
    /// This value raised to a constant power.
    pub fn pow(&self, exponent: f64) -> Value {
        Value::from_op(Op::Pow(exponent), &[self])
    }

    /// `e` raised to this value.
    pub fn exp(&self) -> Value {
        Value::from_op(Op::Exp, &[self])
    }

    /// The natural logarithm of this value.
    pub fn log(&self) -> Value {
        Value::from_op(Op::Log, &[self])
    }

    /// The hyperbolic tangent of this value.
    pub fn tanh(&self) -> Value {
        Value::from_op(Op::Tanh, &[self])
    }

    /// This value if it is positive, otherwise zero.
    pub fn relu(&self) -> Value {
        Value::from_op(Op::Relu, &[self])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operators_accept_handles_references_and_numbers() {
        let a = Value::new(6.0);
        let b = Value::new(3.0);
        assert_eq!((&a + &b).data(), 9.0);
        assert_eq!((&a - b.clone()).data(), 3.0);
        assert_eq!((a.clone() * &b).data(), 18.0);
        assert_eq!((a.clone() / b.clone()).data(), 2.0);
        assert_eq!((&a * 10.0).data(), 60.0);
        assert_eq!((-&a).data(), -6.0);
        assert_eq!((-a.clone()).data(), -6.0);
    }

    #[test]
    fn numbers_can_come_first() {
        let a = Value::new(4.0);
        assert_eq!((1.0 + &a).data(), 5.0);
        assert_eq!((1.0 - &a).data(), -3.0);
        assert_eq!((2.0 * a.clone()).data(), 8.0);
        assert_eq!((2.0 / a.clone()).data(), 0.5);
        // Each operator has a version for an owned value and one for a reference.
        assert_eq!((1.0 + a.clone()).data(), 5.0);
        assert_eq!((1.0 - a.clone()).data(), -3.0);
        assert_eq!((2.0 * &a).data(), 8.0);
        assert_eq!((2.0 / &a).data(), 0.5);
    }

    #[test]
    fn precedence_is_the_usual_one() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a + &a * &b;
        assert_eq!(d.data(), 8.0);
        assert_eq!(d.op(), Op::Add);
    }

    #[test]
    fn borrowing_an_operand_shares_its_node() {
        let a = Value::new(2.0);
        let square = &a * &a;
        assert_eq!(square.inputs()[0].id(), a.id());
        assert_eq!(square.inputs()[1].id(), a.id());
    }

    #[test]
    fn functions_record_their_operation() {
        let a = Value::new(1.0);
        assert_eq!(a.pow(3.0).op(), Op::Pow(3.0));
        assert_eq!(a.exp().op(), Op::Exp);
        assert_eq!(a.log().op(), Op::Log);
        assert_eq!(a.tanh().op(), Op::Tanh);
        assert_eq!(a.relu().op(), Op::Relu);
    }
}
