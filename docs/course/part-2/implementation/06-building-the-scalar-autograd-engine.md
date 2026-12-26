---
track: implementation
lesson: Part II · Implementation lesson 6
status: available
prerequisites:
  - text: "Numerical vs Symbolic vs Automatic Differentiation"
    link: /course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation
  - text: "The Chain Rule in Computational Graphs"
    link: /course/part-2/theory/06-the-chain-rule-in-computational-graphs
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
companions:
  - text: "The Chain Rule in Computational Graphs"
    link: /course/part-2/theory/06-the-chain-rule-in-computational-graphs
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
---

# Building the Scalar Autograd Engine

<LessonMeta />

Two operations prove the idea. This lesson completes the engine: every operation, numbers on either side, a gradient check of everything, and an export format for other tools.

## Learning objective

Add eight operations with verified derivatives, and export a graph as versioned JSON.

## Before you start

| You need | Where it is explained |
| --- | --- |
| The table of local derivatives | [Chain Rule §4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table) |
| Where log, div and tanh come from | [§4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#derivations) |
| Gradient checking and its limits | [Three Methods §6](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |
| Graph snapshots | [Backpropagation §5](/course/part-2/theory/07-backpropagation) |
| NaN and infinity | [Numbers §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values) |

Finish [Implementing Backward Propagation](/course/part-2/implementation/05-implementing-backward-propagation) first.

## What you will build

```text
crates/deriva-autograd/
├── src/
│   ├── lib.rs                  ← step 4 (new version)
│   ├── op.rs                   ← step 1 (new version)
│   ├── ops.rs                  ← step 2 (new version)
│   └── snapshot.rs             ← step 3
├── tests/
│   └── gradient_check.rs       ← step 5 (new version)
└── examples/
    └── graph_snapshot.rs       ← step 6
```

```rust
// Overview only
a - b; a / b; -a; 2.0 * a; a.pow(2.0); a.exp(); a.log(); a.tanh(); a.relu();
snapshot::to_json(&root, "name", Stage::Backward(&steps))?;
```

## Step 1 — All the operations

**Why.** Each new operation is one enum variant, a forward rule and a local derivative. Nothing else in the engine changes. `backward.rs` and `graph.rs` are untouched.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `Op::Pow(f64)` | A variant carrying its constant exponent | [Chain Rule §4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table) |
| `Op::Pow(0.0)` as a pattern | Avoids $0 \times \infty = \text{NaN}$ at $x = 0$ | [§4](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#derivations) |
| `if *x <= 0.0 { 0.0 } else { *x }`; `is_nan` guards | Keep NaN visible in relu and pow | [Below](#nan-visible) |
| `powf`, `exp`, `ln`, `tanh` | Standard `f64` methods | [Numbers](/course/theory/06-numbers-inside-a-computer) |
| A test over `ALL` operations | Catches a missing derivative rule | [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests) |

### Keeping NaN visible {#nan-visible}

NaN means "something went wrong", and it must reach the place where you look. Two standard functions swallow it (both observed):

- **`f64::max` returns the other operand when one is NaN**, so `f64::NAN.max(0.0)` is `0`. A relu written as `x.max(0.0)` would turn a broken network into one that looks merely inactive: value 0, and gradient 0 too, because `NaN > 0.0` is false. We write the comparison so that NaN takes the branch that keeps `x`.
- **`f64::powf` defines `NaN.powf(0.0)` and `1.0.powf(NaN)` as `1`.** `pow` therefore checks for NaN first. Its derivative needs the same check, because `1 * x.powf(0.0)` is 1 even at NaN.

The order of operations matters too. The slope of $x / y$ with respect to $y$ is $-x/y^2$, but computing `y * y` first overflows to infinity once $|y|$ exceeds about $10^{154}$, and underflows to 0 below about $10^{-154}$, even when the slope itself is an ordinary number: at $x = 10^{-200}$, $y = 10^{-170}$ it is $-10^{140}$, yet `-x / (y * y)` gives $-\infty$. Writing it as `-(x / y) / y` keeps every intermediate within range whenever the result is.

The opposite failure is a derivative formula that stays finite where the value is NaN. `(-1.0_f64).ln()` is NaN, but $1/x$ at $-1$ is $-1$, so the backward pass would report an ordinary gradient for a broken value. `log` therefore returns a NaN slope for negative inputs. At $0$ the value is $-\infty$ and $1/x$ is infinite too, which already shows the problem. The slope uses $1/|x|$, so that `-0.0`, which is the same point as `0.0`, also gets $+\infty$ and not $-\infty$.

What should the *derivative* be at NaN? No number is right. Returning 0 would silently stop learning, so we choose NaN. The other operations already produce a NaN value for a NaN input, and a test covers all of them. Addition, subtraction and negation keep constant local derivatives ($1$ or $-1$), which are correct whatever the input. Their NaN shows in the value.

*Alternatives not chosen:*

- **`x.max(0.0)`:** shorter, and hides NaN.
- **A differentiable exponent.** $\frac{\partial}{\partial n} x^n = x^n \ln x$ is NaN for negative $x$, so even a squared error $(o - t)^2$ with $o < t$ would produce NaN. When you need a variable exponent of a positive base, write `(a.log() * b).exp()`.
- **Building `sub` and `div` from `add`, `mul` and `pow`,** as micrograd does: fewer rules, but more nodes and less readable graphs.
- **Returning `Result` outside the domain:** it would prevent `&a / &b`. The engine follows `f64`, and the exporter refuses non-finite numbers.

::: code-group

```rust [crates/deriva-autograd/src/op.rs]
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
```

:::

### Milestone 1: run the operation tests {#milestone-operation-tests}

No code outside `op.rs` matches on every `Op` variant (the rest of the engine builds, compares and inspects particular variants), so the crate already compiles with the new variants. Run the unit tests of `op.rs`; all nine pass (the `test` lines may appear in a different order, and the timing may differ):

```bash
cargo test -p deriva-autograd --lib op::tests
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-autograd --lib op::tests]

running 9 tests
test op::tests::every_operation_has_one_local_derivative_per_input ... ok
test op::tests::a_nan_input_is_never_hidden_by_the_value ... ok
test op::tests::forward_computes_each_operation ... ok
test op::tests::leaving_the_domain_gives_f64_special_values ... ok
test op::tests::relu_and_pow_have_a_nan_derivative_at_nan ... ok
test op::tests::local_derivatives_match_hand_calculations ... ok
test op::tests::the_zero_power_is_constant_even_at_zero ... ok
test op::tests::relu_uses_zero_at_its_corner ... ok
test op::tests::wrong_number_of_inputs_panics - should panic ... ok

test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 29 filtered out; finished in 0.00s

```

:::

## Step 2 — All the operators

**Why.** Subtraction and division are not symmetric, so `1.0 - &a` needs its own implementation.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `impl Sub<&Value> for f64` | A number on the left. Allowed because `Value` is our type | [Graphs §6](/course/part-2/theory/03-computational-graphs#operators) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `impl Neg` | Unary minus | [§6](/course/part-2/theory/03-computational-graphs#operators) |
| Inherent methods `pow`, `exp`, … | Functions have no operator syntax | Below |

Rust’s **orphan rules** allow this implementation of the foreign trait `Sub` for the foreign type `f64` because the right-hand operand uses our local type `Value` and there are no uncovered type parameters before it.

*Alternative not chosen:* a macro generating the sixteen binary implementations. It would be shorter. Written out, every one can be read and found by search.

::: code-group

```rust [crates/deriva-autograd/src/ops.rs]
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
```

:::

### Milestone 2: use the new operators {#milestone-new-operators}

Save this short program as `crates/deriva-autograd/examples/graph_snapshot.rs` (the `(milestone 2)` in the tab title only marks it as a first version). It builds one expression from the new operators, with a number on the left of `/`, and runs the backward pass; step 6 replaces the whole file with the snapshot exporter.

::: code-group

```rust [crates/deriva-autograd/examples/graph_snapshot.rs (milestone 2)]
//! # Example: the new operations (first version)
//!
//! **Demonstrates:** subtraction, division, powers, relu and a number on
//! the left of an operator, with gradients from one backward pass.
//!
//! **Run:** `cargo run --example graph_snapshot`
//!
//! The complete example later in the lesson replaces this file.

use deriva_autograd::Value;

fn main() {
    let a = Value::new(4.0).with_name("a");
    let b = Value::new(2.0).with_name("b");
    // e = (a - b) / b + a² - relu(-a) + 1 / a
    let e = (&a - &b) / &b + a.pow(2.0) - (-&a).relu() + 1.0 / &a;
    e.backward();
    println!("e      = {}", e.data());
    println!("de/da  = {}", a.grad());
    println!("de/db  = {}", b.grad());
}
```

:::

With $a = 4$ and $b = 2$: $e = 1 + 16 - 0 + 0.25$; $\partial e/\partial a = 1/b + 2a - 0 - 1/a^2 = 8.4375$ (relu contributes 0 because $-a < 0$); $\partial e/\partial b = -a/b^2 = -1$. Every number is exact in binary, so you should see exactly:

```bash
cargo run --quiet --example graph_snapshot
```

::: code-group

```text [Output of (milestone 2): cargo run --quiet --example graph_snapshot]
e      = 17.25
de/da  = 8.4375
de/db  = -1
```

:::

## Step 3 — Snapshots

**Why.** A viewer should not need to know Rust. JSON is a text format almost every language reads. The document carries a `format` name and a `version`, so a reader can reject what it does not understand.

### Technology decision: JSON by hand or `serde`? {#json-by-hand}

**JSON** (JavaScript Object Notation) has objects `{}`, arrays `[]`, strings, numbers, booleans and `null`. **`serde`** is Rust's standard serialization framework: a derive macro generates code describing your types, and `serde_json` turns that into text.

| Aspect | By hand | `serde` + `serde_json` |
| --- | --- | --- |
| Dependencies | None | Two crates, plus those they need (macro crates among them) |
| Reading JSON | Not supported | Supported |
| Correct escaping and numbers | Our job, tested | Done for you |
| Right when | Writing one small, fixed format | Reading, or many types |

We only **write** one format, so by hand wins. If the engine ever has to *read* snapshots, revisit this.

Two things are easy to get wrong:

- **Strings.** Quotes, backslashes and control characters must be escaped.
- **Numbers.** `{:?}` prints the shortest decimal that reads back to the same `f64`. JSON has no NaN or infinity, so those are errors.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `enum Stage<'a>` holding `&'a [BackwardStep]` | Steps exist only in the backward stage, so a wrong combination cannot be written. The lifetime keeps the stage tied to the source of those steps. | [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `HashMap<usize, String>` | From serial numbers to readable ids | [Topological Sorting §4](/course/part-2/theory/08-topological-sorting#hash-set) |
| `HashMap::insert` and `.copied()` | Install a step’s new total and compare the returned previous value against the recorded before-value. At the end, copy each replayed total out for comparison. | [Collections and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `String::as_str` and `ok_or` | Borrow the readable id without copying its string. A missing id becomes a `SnapshotError` with the unknown serial number. | [Collections and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `fmt::Display` and `impl std::error::Error` | Render a useful message at the export boundary. The failure is a leaf error with no underlying cause to expose. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `Result<_, SnapshotError>` and `?` | Unusable data is a run-time fact, not a bug | [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| A closure `claim` that mutates | Counts unnamed nodes and records taken ids | [Rust Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do) |

**Constant exponents.** The format gives `pow` two inputs. Our exponent is not a node, so the exporter adds an input node for it. No gradient is computed for it, so its `grad` of `0.0` is a **placeholder**, not a derivative, and you can recognise it in two ways: its label ends in "(constant)", as in `2 (constant)`, and `metadata.constant_exponents` lists its id.

**Consistency.** A reader can replay the steps from zero. The exporter does the same first, and refuses a trace recorded on top of old gradients.

*Alternatives not chosen:* building text with no checks (produces invalid or misleading files), and naming nodes by memory address (different on every run).

::: code-group

```rust [crates/deriva-autograd/src/snapshot.rs]
//! Exporting a graph as JSON, for tools that draw or check it.
//!
//! The format is versioned and knows nothing about any particular viewer.
//!
//! Course: `docs/course/part-2/implementation/06-building-the-scalar-autograd-engine.md`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::backward::BackwardStep;
use crate::graph::topological_order;
use crate::op::Op;
use crate::value::Value;

/// How much of the computation a snapshot shows.
#[derive(Debug, Clone, Copy)]
pub enum Stage<'a> {
    /// Values only. Gradients are `null`.
    Forward,
    /// Values, and gradients shown as zero: the moment before the backward pass.
    Gradients,
    /// Values, final gradients, and the steps that produced them.
    Backward(&'a [BackwardStep]),
}

/// Why a snapshot could not be produced.
#[derive(Debug, Clone, PartialEq)]
pub enum SnapshotError {
    /// JSON has no NaN or infinity.
    NonFinite {
        /// The node or field with the unusable number.
        place: String,
        /// The number itself.
        value: f64,
    },
    /// Two nodes would have the same id, so references would be ambiguous.
    DuplicateId(String),
    /// A step refers to a node that is not part of the graph.
    UnknownNode(usize),
    /// Replaying the steps from zero does not give this node's gradient.
    ///
    /// Usually the gradients were not cleared before the backward pass.
    Inconsistent(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { place, value } => {
                write!(f, "{place} is {value}, which JSON cannot represent")
            }
            Self::DuplicateId(id) => write!(f, "two nodes share the id {id:?}"),
            Self::UnknownNode(id) => write!(f, "a step refers to unknown node #{id}"),
            Self::Inconsistent(id) => write!(
                f,
                "the steps do not explain the gradient of {id:?}; call zero_grad before backward"
            ),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Describes the graph that ends at `root` as a JSON document.
///
/// Named nodes use their name as id. Unnamed nodes are called `n0`, `n1`, … in
/// topological order.
///
/// In the format, `pow` has two inputs. The engine's exponent is a constant and
/// not a node, so it is exported as an extra input node. No gradient is
/// computed for it: its `grad` of `0.0` is a placeholder, and `metadata` lists
/// its id under `constant_exponents`, and its label ends in "(constant)".
///
/// # Errors
///
/// Returns a [`SnapshotError`] if a number is not finite, two nodes would have
/// the same id, a step belongs to a different graph, or the steps do not add up
/// to the final gradients.
pub fn to_json(root: &Value, graph_id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    let order = topological_order(root);
    let ids = assign_ids(&order)?;

    let (stage_name, steps): (&str, &[BackwardStep]) = match stage {
        Stage::Forward => ("forward", &[]),
        Stage::Gradients => ("gradients", &[]),
        Stage::Backward(steps) => ("backward", steps),
    };

    if let Stage::Backward(steps) = stage {
        check_replay(&order, steps, &ids)?;
    }

    let mut nodes = Vec::new();
    let mut constants = Vec::new();
    for value in &order {
        if let (Op::Pow(exponent), Some(id)) = (value.op(), ids.exponents.get(&value.id())) {
            nodes.push(exponent_json(exponent, id, stage)?);
            constants.push(string(id));
        }
        nodes.push(node_json(value, &ids, stage)?);
    }
    let mut step_lines = Vec::new();
    for step in steps {
        step_lines.push(step_json(step, &ids)?);
    }
    let metadata = if constants.is_empty() {
        "{}".to_string()
    } else {
        format!("{{ \"constant_exponents\": [{}] }}", constants.join(", "))
    };

    Ok(format!(
        "{{\n  \"format\": \"deriva-graph-snapshot\",\n  \"version\": 1,\n  \"graph_id\": {},\n  \"stage\": \"{stage_name}\",\n  \"nodes\": {},\n  \"steps\": {},\n  \"metadata\": {metadata}\n}}",
        string(graph_id),
        array(&nodes),
        array(&step_lines),
    ))
}

/// The ids used in the document.
struct Ids {
    /// From a node's serial number to its id.
    nodes: HashMap<usize, String>,
    /// From a `pow` node's serial number to the id of its exponent.
    exponents: HashMap<usize, String>,
}

fn assign_ids(order: &[Value]) -> Result<Ids, SnapshotError> {
    let mut ids = Ids {
        nodes: HashMap::new(),
        exponents: HashMap::new(),
    };
    let mut taken = HashSet::new();
    let mut unnamed = 0;
    let mut claim = |name: Option<String>| {
        let id = name.unwrap_or_else(|| {
            unnamed += 1;
            format!("n{}", unnamed - 1)
        });
        if taken.insert(id.clone()) {
            Ok(id)
        } else {
            Err(SnapshotError::DuplicateId(id))
        }
    };
    for value in order {
        if matches!(value.op(), Op::Pow(_)) {
            ids.exponents.insert(value.id(), claim(None)?);
        }
        ids.nodes.insert(value.id(), claim(value.name())?);
    }
    Ok(ids)
}

fn id_of<'a>(value: &Value, ids: &'a Ids) -> Result<&'a str, SnapshotError> {
    ids.nodes
        .get(&value.id())
        .map(String::as_str)
        .ok_or(SnapshotError::UnknownNode(value.id()))
}

/// Replays the steps from zero and compares the result with the real gradients.
fn check_replay(order: &[Value], steps: &[BackwardStep], ids: &Ids) -> Result<(), SnapshotError> {
    let mut replayed: HashMap<usize, f64> = HashMap::new();
    for step in steps {
        let (receiver, before, after) = match step {
            BackwardStep::Seed { node, grad_after } => (node, grad_after - 1.0, *grad_after),
            BackwardStep::Propagate {
                target,
                grad_before,
                grad_after,
                ..
            } => (target, *grad_before, *grad_after),
        };
        let id = id_of(receiver, ids)?;
        // NaN is reported as NonFinite later, so only compare real numbers.
        let so_far = replayed.insert(receiver.id(), after).unwrap_or(0.0);
        if so_far != before && !before.is_nan() {
            return Err(SnapshotError::Inconsistent(id.to_string()));
        }
    }
    for value in order {
        let expected = replayed.get(&value.id()).copied().unwrap_or(0.0);
        if value.grad() != expected && !value.grad().is_nan() {
            return Err(SnapshotError::Inconsistent(id_of(value, ids)?.to_string()));
        }
    }
    Ok(())
}

/// Formats a node's gradient for the given stage.
fn gradient(grad: f64, id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    match stage {
        Stage::Forward => Ok("null".to_string()),
        Stage::Gradients => number(0.0, id),
        Stage::Backward(_) => number(grad, id),
    }
}

fn exponent_json(exponent: f64, id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    Ok(format!(
        "{{ \"id\": {}, \"op\": \"input\", \"label\": {}, \"inputs\": [], \"value\": {}, \"grad\": {} }}",
        string(id),
        string(&format!("{exponent} (constant)")),
        number(exponent, id)?,
        gradient(0.0, id, stage)?,
    ))
}

fn node_json(value: &Value, ids: &Ids, stage: Stage<'_>) -> Result<String, SnapshotError> {
    let id = id_of(value, ids)?;
    let label = match value.op() {
        Op::Input => value.name().unwrap_or_else(|| value.data().to_string()),
        op => op.symbol(),
    };
    let mut inputs = Vec::new();
    for input in value.inputs() {
        inputs.push(string(id_of(input, ids)?));
    }
    if let Some(exponent) = ids.exponents.get(&value.id()) {
        inputs.push(string(exponent));
    }
    Ok(format!(
        "{{ \"id\": {}, \"op\": \"{}\", \"label\": {}, \"inputs\": [{}], \"value\": {}, \"grad\": {} }}",
        string(id),
        value.op().name(),
        string(&label),
        inputs.join(", "),
        number(value.data(), id)?,
        gradient(value.grad(), id, stage)?,
    ))
}

fn step_json(step: &BackwardStep, ids: &Ids) -> Result<String, SnapshotError> {
    match step {
        BackwardStep::Seed { node, grad_after } => {
            let id = id_of(node, ids)?;
            Ok(format!(
                "{{ \"kind\": \"seed\", \"node\": {}, \"grad_after\": {}, \"note\": {} }}",
                string(id),
                number(*grad_after, id)?,
                string(&format!("d{id}/d{id} = 1")),
            ))
        }
        BackwardStep::Propagate {
            node,
            target,
            local_derivative,
            contribution,
            grad_before,
            grad_after,
        } => {
            let from = id_of(node, ids)?;
            let to = id_of(target, ids)?;
            let edge = format!("{from} -> {to}");
            let note = if *grad_before == 0.0 {
                String::new()
            } else {
                let text = format!("accumulates: {grad_before} + {contribution}");
                format!(", \"note\": {}", string(&text))
            };
            Ok(format!(
                "{{ \"kind\": \"propagate\", \"node\": {}, \"target\": {}, \"local_derivative\": {}, \"contribution\": {}, \"grad_after\": {}{note} }}",
                string(from),
                string(to),
                number(*local_derivative, &edge)?,
                number(*contribution, &edge)?,
                number(*grad_after, &edge)?,
            ))
        }
    }
}

/// Formats a number so that reading it back gives exactly the same `f64`.
fn number(value: f64, place: &str) -> Result<String, SnapshotError> {
    if value.is_finite() {
        Ok(format!("{value:?}"))
    } else {
        Err(SnapshotError::NonFinite {
            place: place.to_string(),
            value,
        })
    }
}

/// Quotes a string, escaping the characters JSON does not allow inside one.
fn string(text: &str) -> String {
    let mut quoted = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            c if c < ' ' => quoted.push_str(&format!("\\u{:04x}", c as u32)),
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

fn array(lines: &[String]) -> String {
    if lines.is_empty() {
        "[]".to_string()
    } else {
        format!("[\n    {}\n  ]", lines.join(",\n    "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn running_example() -> Value {
        let a = Value::new(2.0).with_name("a");
        let b = Value::new(3.0).with_name("b");
        (&a * &b + &a).with_name("d")
    }

    #[test]
    fn the_forward_stage_has_no_gradients_and_no_steps() {
        let json = to_json(&running_example(), "g", Stage::Forward).unwrap();
        assert_eq!(json.matches("\"grad\": null").count(), 4);
        assert!(json.contains("\"steps\": []"));
    }

    #[test]
    fn the_gradients_stage_shows_zeros() {
        let json = to_json(&running_example(), "g", Stage::Gradients).unwrap();
        assert_eq!(json.matches("\"grad\": 0.0").count(), 4);
    }

    #[test]
    fn the_backward_stage_records_accumulation() {
        let d = running_example();
        let steps = d.backward_with_trace();
        let json = to_json(&d, "g", Stage::Backward(&steps)).unwrap();
        assert!(json.contains("\"value\": 8.0, \"grad\": 1.0"));
        assert!(json.contains("\"note\": \"accumulates: 1 + 3\""));
    }

    #[test]
    fn text_is_escaped() {
        assert_eq!(string("a\"b\\c\n"), r#""a\"b\\c\u000a""#);
        assert_eq!(string("×"), "\"×\"");
    }

    #[test]
    fn numbers_survive_a_round_trip() {
        for value in [0.1, -2.5, 1e-300, 1e300, 1.0 / 3.0] {
            let text = number(value, "test").unwrap();
            assert_eq!(text.parse::<f64>().unwrap(), value);
        }
    }

    #[test]
    fn non_finite_values_are_refused() {
        let bad = Value::new(-1.0).log().with_name("bad");
        assert!(matches!(
            to_json(&bad, "g", Stage::Forward),
            Err(SnapshotError::NonFinite { place, .. }) if place == "bad"
        ));
    }

    #[test]
    fn duplicate_names_are_refused() {
        let x = Value::new(1.0).with_name("x");
        let y = Value::new(2.0).with_name("x");
        assert_eq!(
            to_json(&(x + y), "g", Stage::Forward),
            Err(SnapshotError::DuplicateId("x".to_string()))
        );
    }

    #[test]
    fn steps_from_another_graph_are_refused() {
        let steps = Value::new(1.0).backward_with_trace();
        assert!(matches!(
            to_json(&running_example(), "g", Stage::Backward(&steps)),
            Err(SnapshotError::UnknownNode(_))
        ));
    }

    #[test]
    fn a_constant_exponent_becomes_an_input_node() {
        let x = Value::new(-3.0).with_name("x");
        let y = x.pow(2.0).with_name("y");
        let steps = y.backward_with_trace();
        let json = to_json(&y, "y", Stage::Backward(&steps)).unwrap();
        assert!(json.contains("\"op\": \"pow\", \"label\": \"^2\", \"inputs\": [\"x\", \"n0\"]"));
        assert!(json.contains("\"id\": \"n0\", \"op\": \"input\", \"label\": \"2 (constant)\""));
        assert!(json.contains("\"constant_exponents\": [\"n0\"]"));
    }

    #[test]
    fn steps_recorded_on_top_of_old_gradients_are_refused() {
        let d = running_example();
        d.backward();
        let steps = d.backward_with_trace();
        assert!(matches!(
            to_json(&d, "g", Stage::Backward(&steps)),
            Err(SnapshotError::Inconsistent(_))
        ));

        // A gradient that no recorded step explains is refused too: here d keeps
        // the 1 from an earlier pass, and the new steps start at c.
        let a = Value::new(2.0).with_name("a");
        let b = Value::new(3.0).with_name("b");
        let c = (&a * &b).with_name("c");
        let d = (&c + &a).with_name("d");
        d.backward();
        c.zero_grad();
        let steps = c.backward_with_trace();
        assert!(matches!(
            to_json(&d, "g", Stage::Backward(&steps)),
            Err(SnapshotError::Inconsistent(id)) if id == "d"
        ));
    }
}
```

:::

## Step 4 — The crate root

**Why.** It declares and re-exports the new module.

| Primitive | Why here | Theory |
| --- | --- | --- |
| `pub use snapshot::{…}` | Short paths for the types | [Rust Building Blocks §7](/course/theory/08-rust-building-blocks#_7-visibility-and-documentation) |

*Alternative not chosen:* a method `value.to_json()`. A graph format is not a property of a number.

::: code-group

```rust [crates/deriva-autograd/src/lib.rs]
//! # deriva-autograd
//!
//! A scalar automatic-differentiation engine.
//!
//! ```
//! use deriva_autograd::Value;
//!
//! // d/dx tanh(x²) = 2x (1 - tanh²(x²))
//! let x = Value::new(0.5);
//! let y = x.pow(2.0).tanh();
//! y.backward();
//! assert!((x.grad() - (1.0 - 0.25_f64.tanh().powi(2))).abs() < 1e-12);
//! ```

pub mod backward;
pub mod graph;
pub mod op;
pub mod ops;
pub mod snapshot;
pub mod value;

pub use backward::BackwardStep;
pub use op::Op;
pub use snapshot::{SnapshotError, Stage};
pub use value::Value;
```

:::

```bash
cargo test -p deriva-autograd --lib
```

50 unit tests pass.

## Step 5 — Check every operation

**Why.** Every rule is compared with Part I's finite differences, alone and combined.

| Primitive | Why here | Theory |
| --- | --- | --- |
| The `check` helper from the last lesson | Adding a case takes one line | [Three Methods §6](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |
| `at_the_corner_of_relu_…` | Documents a disagreement instead of hiding it | [Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist) |

*Alternative not chosen:* random expressions. They would cover more, but failures would be harder to read.

::: code-group

```rust [crates/deriva-autograd/tests/gradient_check.rs]
//! Compares backward-pass gradients with Part I's finite differences.
//!
//! Theory: docs/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation.md

use deriva_autograd::Value;
use deriva_core::central_difference;

/// Differentiates `f` with respect to each input by both methods and compares.
fn check(name: &str, f: impl Fn(&[Value]) -> Value, point: &[f64]) {
    let leaves: Vec<Value> = point.iter().map(|&x| Value::new(x)).collect();
    f(&leaves).backward();

    for (index, leaf) in leaves.iter().enumerate() {
        let along_one_input = |x: f64| {
            let moved: Vec<Value> = point
                .iter()
                .enumerate()
                .map(|(i, &p)| Value::new(if i == index { x } else { p }))
                .collect();
            f(&moved).data()
        };
        let numerical = central_difference(along_one_input, point[index], 1e-5).unwrap();
        let automatic = leaf.grad();
        // f64::max ignores NaN, but a NaN gradient still fails: it makes `error`
        // NaN, and `NaN < 1e-8` is false.
        let scale = automatic.abs().max(numerical.abs()).max(1.0);
        let error = (automatic - numerical).abs() / scale;
        assert!(
            error < 1e-8,
            "{name}, input {index}: automatic {automatic}, numerical {numerical}"
        );
    }
}

#[test]
fn addition_and_multiplication() {
    check("a + b", |v| &v[0] + &v[1], &[2.0, 3.0]);
    check("a * b", |v| &v[0] * &v[1], &[2.0, 3.0]);
}

#[test]
fn shared_inputs_accumulate() {
    check("(a * b) + a", |v| &v[0] * &v[1] + &v[0], &[2.0, 3.0]);
    check("a * a * a", |v| &v[0] * &v[0] * &v[0], &[-1.5]);
}

#[test]
fn several_paths_of_different_lengths() {
    let f = |v: &[Value]| {
        let n = &v[0] * &v[1];
        let m = &n + &v[2];
        &n * &m + &v[0]
    };
    check("n = a*b, n * (n + c) + a", f, &[0.5, -2.0, 1.25]);
}

#[test]
fn subtraction_division_and_negation() {
    check("a - b", |v| &v[0] - &v[1], &[2.0, 3.0]);
    check("a / b", |v| &v[0] / &v[1], &[2.0, -3.0]);
    check("-a", |v| -&v[0], &[2.0]);
    check("1 / (a - 2b)", |v| 1.0 / (&v[0] - 2.0 * &v[1]), &[1.0, 3.0]);
}

#[test]
fn powers() {
    check("a^3", |v| v[0].pow(3.0), &[-1.5]);
    check("a^0.5", |v| v[0].pow(0.5), &[2.0]);
    check("a^-2", |v| v[0].pow(-2.0), &[1.5]);
    check("a^0", |v| v[0].pow(0.0), &[1.5]);
}

#[test]
fn exponential_logarithm_and_tanh() {
    for x in [0.25, 1.0, 2.0] {
        check("exp", |v| v[0].exp(), &[x]);
        check("log", |v| v[0].log(), &[x]);
        check("tanh", |v| v[0].tanh(), &[x]);
    }
}

#[test]
fn relu_away_from_its_corner() {
    check("relu on", |v| v[0].relu(), &[1.5]);
    check("relu off", |v| v[0].relu(), &[-1.5]);
}

#[test]
fn every_operation_in_one_expression() {
    let f = |v: &[Value]| {
        let (a, b, c) = (&v[0], &v[1], &v[2]);
        let top = (a * b - c).tanh() + (-a).exp();
        let bottom = c.pow(2.0) + b.relu() + 1.0;
        (&top / &bottom + 3.0).log() * a
    };
    check("mixed", f, &[0.7, 1.3, -0.4]);
}

#[test]
fn at_the_corner_of_relu_the_two_methods_disagree() {
    let x = Value::new(0.0);
    x.relu().backward();
    assert_eq!(x.grad(), 0.0); // our convention
    let numerical = central_difference(|x| if x <= 0.0 { 0.0 } else { x }, 0.0, 1e-5).unwrap();
    assert_eq!(numerical, 0.5); // the average of the two one-sided slopes
}
```

:::

```bash
cargo test -p deriva-autograd --test gradient_check
```

9 tests pass.

## Step 6 — Export the running example

**Why.** This document is what the visual laboratory reads. *Alternative not chosen:* writing to a file. Printing lets you redirect wherever you like: `cargo run --quiet --example graph_snapshot > my-graph.json`.

| Primitive | Why here |
| --- | --- |
| `fn main() -> Result<(), SnapshotError>` | Lets `main` use `?` |

::: code-group

```rust [crates/deriva-autograd/examples/graph_snapshot.rs]
//! # Example: exporting a graph as JSON
//!
//! **Demonstrates:** the snapshot of `d = (a * b) + a` after its backward pass.
//!
//! **Theory:** `docs/course/part-2/theory/07-backpropagation.md`
//!
//! **Run:** `cargo run --example graph_snapshot`
//!
//! **Experiment:** replace the stage with `Stage::Forward`, then
//! `Stage::Gradients`. Predict which parts of the document change.

use deriva_autograd::snapshot::to_json;
use deriva_autograd::{SnapshotError, Stage, Value};

fn main() -> Result<(), SnapshotError> {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let d = (&a * &b + &a).with_name("d");

    let steps = d.backward_with_trace();
    println!(
        "{}",
        to_json(&d, "d = (a * b) + a", Stage::Backward(&steps))?
    );
    Ok(())
}
```

:::

```bash
cargo run --example graph_snapshot
```

::: code-group

```text [Output of: cargo run --quiet --example graph_snapshot]
{
  "format": "deriva-graph-snapshot",
  "version": 1,
  "graph_id": "d = (a * b) + a",
  "stage": "backward",
  "nodes": [
    { "id": "a", "op": "input", "label": "a", "inputs": [], "value": 2.0, "grad": 4.0 },
    { "id": "b", "op": "input", "label": "b", "inputs": [], "value": 3.0, "grad": 2.0 },
    { "id": "n0", "op": "mul", "label": "×", "inputs": ["a", "b"], "value": 6.0, "grad": 1.0 },
    { "id": "d", "op": "add", "label": "+", "inputs": ["n0", "a"], "value": 8.0, "grad": 1.0 }
  ],
  "steps": [
    { "kind": "seed", "node": "d", "grad_after": 1.0, "note": "dd/dd = 1" },
    { "kind": "propagate", "node": "d", "target": "n0", "local_derivative": 1.0, "contribution": 1.0, "grad_after": 1.0 },
    { "kind": "propagate", "node": "d", "target": "a", "local_derivative": 1.0, "contribution": 1.0, "grad_after": 1.0 },
    { "kind": "propagate", "node": "n0", "target": "a", "local_derivative": 3.0, "contribution": 3.0, "grad_after": 4.0, "note": "accumulates: 1 + 3" },
    { "kind": "propagate", "node": "n0", "target": "b", "local_derivative": 2.0, "contribution": 2.0, "grad_after": 2.0 }
  ],
  "metadata": {}
}
```

:::

Nodes are in topological order and steps in execution order. The fourth step's note shows the accumulation $1 + 3$. Run `cargo run --quiet --example graph_snapshot > my-graph.json`, then choose **Or open a snapshot file** in the [Backpropagation Animator](/visual-lab/backpropagation-animator) to replay the backward steps.

## Experiments

1. Change the stage to `Stage::Forward`, then `Stage::Gradients`. What changes?
2. Name both inputs `a`. What error do you get?
3. Export `(&a - &b).pow(2.0)` and find the exponent node by its label.
4. Write relu as `x.max(0.0)` and run the tests. Which one notices?
5. Change one sign in `local_derivatives`. Which tests notice?

## Common mistakes and debugging

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Inconsistent` error | `backward` ran before without `zero_grad` | Clear first |
| `DuplicateId` error | Two nodes with the same name, or a node named like `n0` | Rename |
| `NonFinite` error | `log` of a negative number, or division by zero | Check the domain |
| NaN gradients | A non-integer power of a negative number, or the log of a negative number | Use an integer exponent or a positive base; keep log inputs positive |

## Completion criteria

- [ ] All 60 tests pass (50 unit, 9 integration, 1 doc) and the output matches.
- [ ] I can add an operation and list every place it touches.
- [ ] I can justify writing JSON by hand here, and say when not to.

## Next

[Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments).
