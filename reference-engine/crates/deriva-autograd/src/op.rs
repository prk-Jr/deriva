//! Operations: how a node's value follows from its inputs, and how sensitive
//! it is to each of them.
//!
//! Course: `docs/course/part-2/implementation/06-building-the-scalar-autograd-engine.md`.

/// The operation that produced a node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// A leaf: a number supplied from outside, not computed.
    Input,
    /// `x + y`
    Add,
    /// `x - y`
    Sub,
    /// `x * y`
    Mul,
    /// `x / y`
    Div,
    /// `-x`
    Neg,
    /// `x` raised to a constant power.
    Pow(f64),
    /// `e` raised to the power `x`.
    Exp,
    /// The natural logarithm of `x`.
    Log,
    /// The hyperbolic tangent of `x`.
    Tanh,
    /// `x` if it is positive, otherwise `0`.
    Relu,
}

impl Op {
    /// How many inputs the operation takes.
    pub fn arity(self) -> usize {
        match self {
            Op::Input => 0,
            Op::Neg | Op::Pow(_) | Op::Exp | Op::Log | Op::Tanh | Op::Relu => 1,
            Op::Add | Op::Sub | Op::Mul | Op::Div => 2,
        }
    }

    /// The operation's name in lowercase, such as `"mul"`.
    pub fn name(self) -> &'static str {
        match self {
            Op::Input => "input",
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
            Op::Neg => "neg",
            Op::Pow(_) => "pow",
            Op::Exp => "exp",
            Op::Log => "log",
            Op::Tanh => "tanh",
            Op::Relu => "relu",
        }
    }

    /// A short display label, such as `"×"` or `"^2"`.
    pub fn symbol(self) -> String {
        match self {
            Op::Add => "+".to_string(),
            Op::Sub | Op::Neg => "−".to_string(),
            Op::Mul => "×".to_string(),
            Op::Div => "÷".to_string(),
            Op::Pow(exponent) => format!("^{exponent}"),
            Op::Input | Op::Exp | Op::Log | Op::Tanh | Op::Relu => self.name().to_string(),
        }
    }

    /// Computes the output from the inputs.
    ///
    /// Outside an operation's domain the result follows `f64` rules: the
    /// logarithm of a negative number is NaN, and `1 / 0` is infinity. A NaN
    /// input or exponent always gives NaN, so a problem stays visible.
    ///
    /// # Panics
    ///
    /// Panics if the number of inputs does not match the operation.
    pub fn forward(self, inputs: &[f64]) -> f64 {
        match (self, inputs) {
            (Op::Add, [x, y]) => x + y,
            (Op::Sub, [x, y]) => x - y,
            (Op::Mul, [x, y]) => x * y,
            (Op::Div, [x, y]) => x / y,
            (Op::Neg, [x]) => -x,
            // f64 defines NaN^0 and 1^NaN as 1, which would hide the NaN.
            (Op::Pow(exponent), [x]) if x.is_nan() || exponent.is_nan() => f64::NAN,
            (Op::Pow(exponent), [x]) => x.powf(exponent),
            (Op::Exp, [x]) => x.exp(),
            (Op::Log, [x]) => x.ln(),
            (Op::Tanh, [x]) => x.tanh(),
            // Not x.max(0.0): f64::max ignores NaN, so max(NaN, 0) is 0. `NaN <= 0.0`
            // is false, so NaN takes the else branch and is kept.
            (Op::Relu, [x]) => {
                if *x <= 0.0 {
                    0.0
                } else {
                    *x
                }
            }
            _ => panic!("{} cannot take {} input(s)", self.name(), inputs.len()),
        }
    }

    /// The derivative of the output with respect to each input, in order.
    ///
    /// `relu` has no derivative at `0`. The value used there is `0`, by
    /// convention. For a NaN input the derivative of `pow` and `relu` is NaN.
    ///
    /// # Panics
    ///
    /// Panics if the number of inputs does not match the operation.
    pub fn local_derivatives(self, inputs: &[f64]) -> Vec<f64> {
        match (self, inputs) {
            (Op::Input, []) => vec![],
            (Op::Add, [_, _]) => vec![1.0, 1.0],
            (Op::Sub, [_, _]) => vec![1.0, -1.0],
            (Op::Mul, [x, y]) => vec![*y, *x],
            // -x / y² as -(x / y) / y: y * y alone overflows or underflows for
            // |y| beyond about 1e154 or below about 1e-154, while the slope fits.
            (Op::Div, [x, y]) => vec![1.0 / y, -(x / y) / y],
            (Op::Neg, [_]) => vec![-1.0],
            (Op::Pow(exponent), [x]) if x.is_nan() || exponent.is_nan() => vec![f64::NAN],
            // x^0 is the constant 1. Without this arm, x = 0 would compute
            // 0 * 0^(-1) = 0 * infinity = NaN.
            (Op::Pow(0.0), [_]) => vec![0.0],
            (Op::Pow(exponent), [x]) => vec![exponent * x.powf(exponent - 1.0)],
            (Op::Exp, [x]) => vec![x.exp()],
            // ln is NaN below zero, so its slope is too; 1 / x would give -1 at -1.
            (Op::Log, [x]) if *x < 0.0 => vec![f64::NAN],
            // abs makes -0.0 into 0.0: the same point, with slope +inf, not -inf.
            (Op::Log, [x]) => vec![1.0 / x.abs()],
            (Op::Tanh, [x]) => vec![1.0 - x.tanh().powi(2)],
            (Op::Relu, [x]) if x.is_nan() => vec![f64::NAN],
            (Op::Relu, [x]) => vec![if *x > 0.0 { 1.0 } else { 0.0 }],
            _ => panic!("{} cannot take {} input(s)", self.name(), inputs.len()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Op; 11] = [
        Op::Input,
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Div,
        Op::Neg,
        Op::Pow(2.0),
        Op::Exp,
        Op::Log,
        Op::Tanh,
        Op::Relu,
    ];

    #[test]
    fn every_operation_has_one_local_derivative_per_input() {
        for op in ALL {
            let inputs = vec![0.5; op.arity()];
            assert_eq!(op.local_derivatives(&inputs).len(), op.arity(), "{op:?}");
        }
    }

    #[test]
    fn forward_computes_each_operation() {
        assert_eq!(Op::Add.forward(&[2.0, 3.0]), 5.0);
        assert_eq!(Op::Sub.forward(&[2.0, 3.0]), -1.0);
        assert_eq!(Op::Mul.forward(&[2.0, 3.0]), 6.0);
        assert_eq!(Op::Div.forward(&[3.0, 2.0]), 1.5);
        assert_eq!(Op::Neg.forward(&[2.0]), -2.0);
        assert_eq!(Op::Pow(3.0).forward(&[2.0]), 8.0);
        assert_eq!(Op::Exp.forward(&[0.0]), 1.0);
        assert_eq!(Op::Log.forward(&[1.0]), 0.0);
        assert_eq!(Op::Tanh.forward(&[0.0]), 0.0);
        assert_eq!(Op::Relu.forward(&[-2.0]), 0.0);
        assert_eq!(Op::Relu.forward(&[2.0]), 2.0);
    }

    #[test]
    fn local_derivatives_match_hand_calculations() {
        assert_eq!(Op::Sub.local_derivatives(&[2.0, 3.0]), [1.0, -1.0]);
        assert_eq!(Op::Mul.local_derivatives(&[2.0, 3.0]), [3.0, 2.0]);
        assert_eq!(Op::Div.local_derivatives(&[3.0, 2.0]), [0.5, -0.75]);
        // y * y would underflow here (1e-340 is below every f64), giving -inf.
        assert_eq!(
            Op::Div.local_derivatives(&[1e-200, 1e-170]),
            [1e170, -1e140]
        );
        assert_eq!(Op::Pow(3.0).local_derivatives(&[2.0]), [12.0]);
        assert_eq!(Op::Log.local_derivatives(&[4.0]), [0.25]);
        assert_eq!(Op::Tanh.local_derivatives(&[0.0]), [1.0]);
    }

    #[test]
    fn the_zero_power_is_constant_even_at_zero() {
        assert_eq!(Op::Pow(0.0).local_derivatives(&[0.0]), [0.0]);
    }

    #[test]
    fn relu_uses_zero_at_its_corner() {
        assert_eq!(Op::Relu.local_derivatives(&[0.0]), [0.0]);
    }

    #[test]
    fn leaving_the_domain_gives_f64_special_values() {
        assert!(Op::Log.forward(&[-1.0]).is_nan());
        assert!(Op::Div.forward(&[1.0, 0.0]).is_infinite());
        // The slope must be NaN where the value is: 1 / x alone gives -1 at -1.
        assert!(Op::Log.local_derivatives(&[-1.0])[0].is_nan());
        // At 0 the value is -inf and the slope 1 / 0 is +inf, which already shows it.
        assert_eq!(Op::Log.local_derivatives(&[0.0]), [f64::INFINITY]);
        // -0.0 is the same point, so its slope is +inf too, not 1 / -0.0 = -inf.
        assert_eq!(Op::Log.local_derivatives(&[-0.0]), [f64::INFINITY]);
    }

    #[test]
    #[should_panic(expected = "mul cannot take 1 input(s)")]
    fn wrong_number_of_inputs_panics() {
        Op::Mul.forward(&[2.0]);
    }

    #[test]
    fn a_nan_input_is_never_hidden_by_the_value() {
        for op in ALL.into_iter().chain([Op::Pow(0.0), Op::Pow(1.0)]) {
            for position in 0..op.arity() {
                let mut inputs = vec![0.5; op.arity()];
                inputs[position] = f64::NAN;
                assert!(op.forward(&inputs).is_nan(), "{op:?}, input {position}");
            }
        }
        assert!(Op::Pow(f64::NAN).forward(&[1.0]).is_nan());
    }

    #[test]
    fn relu_and_pow_have_a_nan_derivative_at_nan() {
        for op in [Op::Relu, Op::Pow(0.0), Op::Pow(1.0), Op::Pow(2.0)] {
            assert!(op.local_derivatives(&[f64::NAN])[0].is_nan(), "{op:?}");
        }
        assert!(Op::Pow(f64::NAN).local_derivatives(&[1.0])[0].is_nan());
    }
}
