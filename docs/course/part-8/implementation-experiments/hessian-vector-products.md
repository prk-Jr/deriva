---
track: implementation
lesson: Part VIII · Implementation experiment
status: available
prerequisites:
  - text: Higher-Order Differentiation
    link: /course/part-8/advanced-theory/higher-order-differentiation
  - text: Floating-Point Precision
    link: /course/theory/07-floating-point-precision
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
companions:
  - text: Higher-Order Differentiation
    link: /course/part-8/advanced-theory/higher-order-differentiation
  - text: Tensor Autograd
    link: /course/part-3/implementation/06-tensor-autograd
---

# Hessian-Vector Products

<LessonMeta />

[Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation) defined the Hessian-vector product $Hv$ and explained why Deriva's autograd cannot differentiate its own backward pass. This experiment computes $Hv$ anyway, with the tools the engine has: two ordinary reverse-mode gradients and a central difference between them. It compares the result with exact products on two functions whose Hessians are known, and measures how the error depends on the step size.

Be clear about what this is. It is a **finite difference of reverse-mode gradients**, an approximation with a step size to choose. It is *not* forward-over-reverse differentiation, which would compute $Hv$ exactly (up to rounding) by pushing a directional derivative through the backward pass; Deriva has no operation that could do that. [Choose a differentiation strategy](/course/part-8/advanced-theory/higher-order-differentiation#differentiate-the-backward-pass)

The experiment adds no dependency and changes no existing file. It adds one shared module, one example and one integration test to `crates/deriva-engine`.

## Learning objective {#hvp-objective}

Approximate $Hv$ from two gradients, check it against exact products, and explain from the measured errors why a step that is too large and a step that is too small both fail.

## Question and prediction {#hvp-question}

**Question.** How close is the central difference

$$
\frac{g(x+hv) - g(x-hv)}{2h}
$$

to the exact $H(x)v$, as the step $h$ goes from $1$ to $10^{-12}$?

Two fixtures, both built from `Var` additions and multiplications only:

- the theory page's $f(a,b) = a^2b + b^3$ at $(2, 1)$ with $v = (1, -1)$, where $Hv = (-2, -2)$ ([worked example](/course/part-8/advanced-theory/higher-order-differentiation#hessian-vector-product));
- a quartic in three variables, $f(x) = \tfrac14\sum_i x_i^4$ plus $\tfrac12 x^\top A x$, with a fixed symmetric $A$, gradient $g_i = x_i^3 + (Ax)_i$ and Hessian $H = \operatorname{diag}(3x_i^2) + A$.

**Prediction.** Work these out from the theory before you run the example; the recorded run below checks them.

- *The cubic has no truncation error.* Its gradient $(2ab,\ a^2 + 3b^2)$ is a quadratic polynomial, and a central difference of a quadratic is exact in real arithmetic. Its error should come only from rounding, and grow as $h$ shrinks: the two gradients agree in more leading digits, so their difference keeps fewer correct ones ([catastrophic cancellation](/course/theory/07-floating-point-precision#_1-catastrophic-cancellation)).
- *The quartic has a known truncation error.* $(x+hv)^3 - (x-hv)^3$ equals $6x^2hv + 2h^3v^3$, so component $i$ of the central difference is $3x_i^2v_i + (Av)_i + h^2v_i^3$: the error is exactly $h^2 v_i^3$ in real arithmetic. With $\max_i |v_i| = 1$ it should be $h^2$ for large $h$.
- *The best step.* Rounding error in each gradient is about $\varepsilon |g|$ with $\varepsilon \approx 2.2\times10^{-16}$, and dividing by $2h$ gives an error of order $\varepsilon |g| / h$. Here $|g|$ is about 10. Balancing $h^2$ against $10^{-15}/h$ gives $h \approx 10^{-5}$ and a smallest error near $10^{-10}$. Order of magnitude only. [Why the best step is where it is](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)

## Method {#hvp-method}

Fixed in the code, and not tuned after looking at the results:

1. Each gradient is a fresh `Var` leaf, one forward pass and one `backward`, so no gradient can accumulate into another evaluation ([check the derivative product](/course/part-8/advanced-theory/higher-order-differentiation#check-curvature)).
2. Exact products come from the hand-derived Hessians, computed in plain `f64`, not from the engine.
3. Steps $h = 10^0, 10^{-1}, \dots, 10^{-12}$; error is the largest absolute difference over the components.
4. Before the sweep, the example also shows the two things that are *not* a second derivative in Deriva: calling `backward` twice, and differentiating through a new leaf made from a gradient.
5. Only `+`, `−`, `×` and `/` are used, which IEEE 754 rounds the same way everywhere, so the printed errors are the same on every platform.

## What you will build {#hvp-build}

```text
crates/deriva-engine/
  examples/support/hvp.rs      gradients, the central difference, exact fixtures (shared)
  examples/hessian_vector.rs   the comparison and the step sweep
  tests/hessian_vector.rs      exactness, error formula, argument checks
```

**Overview only:**

```rust
pub type Function = fn(&Var) -> Result<Var, TensorError>;
pub fn gradient(f: Function, x: &[f64]) -> Result<Vec<f64>, HvpError>;
pub fn central_hvp(f: Function, x: &[f64], v: &[f64], h: f64) -> Result<Vec<f64>, HvpError>;
pub fn theory_cubic(x: &Var) -> Result<Var, TensorError>;
pub fn theory_cubic_hessian(a: f64, b: f64) -> [[f64; 2]; 2];
pub fn quartic(x: &Var) -> Result<Var, TensorError>;
pub fn quartic_hvp(x: &[f64; 3], v: &[f64; 3]) -> [f64; 3];
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64;
```

## Step 1 — Two gradients and a difference {#hvp-support}

`gradient` wraps one reverse-mode pass. `central_hvp` calls it at $x + hv$ and $x - hv$ and divides the difference by $2h$. Everything else in the module is a fixture: a function written with `Var` operations, and its exact Hessian or Hessian-vector product written by hand.

`Var` has no indexing operation, so `theory_cubic` picks $a$ and $b$ out of the row $[a, b]$ by multiplying with a constant column of the identity matrix. Part III's matrix-product backward rule then sends each gradient back to the right entry ([the gradients of a product](/course/part-3/theory/08-matrix-multiplication#gradients)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `type Function = fn(&Var) -> Result<Var, TensorError>` | A plain function pointer: the fixtures capture nothing, so no closure or generic is needed, and the tests can pass small functions of their own. | [Function pointer](/glossary/d-f#function-pointer) |
| `Var::new`, `backward`, `grad` | One reverse-mode gradient on a fresh leaf. A function that ignores `x` leaves `grad()` as `None`, which means a zero gradient. | [Tensor autograd](/course/part-3/implementation/06-tensor-autograd) |
| `try_mul`, `matmul`, `sum`, `mul_scalar` on `Var` | The fixtures, built from operations whose backward rules Part III tested. | [The backward rules](/course/part-3/theory/10-tensor-differentiation#rules) |
| `enum HvpError` with `From<TensorError>` | A bad step, mismatched lengths and a non-scalar output are separate, testable errors; `?` converts tensor errors. | [Handling failure](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `std::array::from_fn` | Builds the three components of the exact quartic product from one formula. | [Rust building blocks](/course/theory/08-rust-building-blocks) |
| A NaN check in `max_abs_diff` | `f64::max` returns the other argument when one is NaN, so a plain fold would report a NaN error as small. | [NaN](/glossary/n-r#nan) |

**Alternatives not chosen.**

- *Forward-over-reverse.* The exact method, but it needs dual numbers flowing through every backward rule, which means a second autograd engine. The theory page explains why the current one stops at first order.
- *A forward difference $(g(x+hv) - g(x))/h$.* One gradient fewer, but its truncation error is of order $h$ instead of $h^2$, so the best achievable error is much larger. [Order of accuracy](/glossary/n-r#order-of-accuracy)
- *Building the full Hessian column by column.* $n$ products of this kind give $H$. The point of $Hv$ is to avoid the $n^2$ matrix; the fixtures here are small enough that comparing whole matrices would hide that.
- *A loss with `exp` or `tanh`.* A real network loss is the motivating case, but its digits come from the platform's maths library, so the sweep could not be a checked output. Experiment 3 does it as an observation.

::: code-group

```rust [crates/deriva-engine/examples/support/hvp.rs]
//! Hessian–vector products from two reverse-mode gradients, and exact
//! products for functions whose Hessian is known.
//!
//! Shared by the `hessian_vector` example and `tests/hessian_vector.rs`.

use std::error::Error;
use std::fmt;

use deriva_tensor::{Tensor, TensorError, Var};

/// A scalar function of a `[1, n]` row, built from `Var` operations.
pub type Function = fn(&Var) -> Result<Var, TensorError>;

/// Why a gradient or a product could not be computed.
#[derive(Debug, PartialEq)]
pub enum HvpError {
    /// The step is not a finite positive number.
    Step(f64),
    /// The point and the direction have different lengths, or are empty.
    Length {
        /// Entries of the point.
        point: usize,
        /// Entries of the direction.
        direction: usize,
    },
    /// The function returned more than one number.
    NotScalar(Vec<usize>),
    /// A tensor operation failed.
    Tensor(TensorError),
}

impl fmt::Display for HvpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Step(h) => write!(f, "the step must be finite and positive, not {h}"),
            Self::Length { point, direction } => {
                write!(f, "point has {point} entries, direction {direction}")
            }
            Self::NotScalar(shape) => write!(f, "the function returned shape {shape:?}"),
            Self::Tensor(error) => write!(f, "{error}"),
        }
    }
}

impl Error for HvpError {}

impl From<TensorError> for HvpError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// The gradient of `f` at `x`, from one forward and one backward pass on a
/// fresh leaf, so no earlier gradient can accumulate into it.
///
/// # Errors
///
/// If `x` is empty, `f` fails or does not return a single number.
pub fn gradient(f: Function, x: &[f64]) -> Result<Vec<f64>, HvpError> {
    if x.is_empty() {
        return Err(HvpError::Length {
            point: 0,
            direction: 0,
        });
    }
    let leaf = Var::new(Tensor::from_vec(x.to_vec(), &[1, x.len()])?);
    let y = f(&leaf)?;
    if y.value().len() != 1 {
        return Err(HvpError::NotScalar(y.shape()));
    }
    y.backward()?;
    // A function that ignores `x` leaves no gradient on it: the gradient is 0.
    Ok(leaf
        .grad()
        .map_or_else(|| vec![0.0; x.len()], |g| g.to_vec()))
}

/// The central difference `(g(x + h v) - g(x - h v)) / (2 h)` of the
/// gradient `g` of `f`: an approximation of the Hessian–vector product
/// `H(x) v` that uses only first-order reverse mode.
///
/// # Errors
///
/// If `h` is not finite and positive, the lengths differ, or a gradient fails.
pub fn central_hvp(f: Function, x: &[f64], v: &[f64], h: f64) -> Result<Vec<f64>, HvpError> {
    if !(h.is_finite() && h > 0.0) {
        return Err(HvpError::Step(h));
    }
    if x.len() != v.len() || x.is_empty() {
        return Err(HvpError::Length {
            point: x.len(),
            direction: v.len(),
        });
    }
    let shifted =
        |sign: f64| -> Vec<f64> { x.iter().zip(v).map(|(x, v)| x + sign * h * v).collect() };
    let forward = gradient(f, &shifted(1.0))?;
    let backward = gradient(f, &shifted(-1.0))?;
    Ok(forward
        .iter()
        .zip(&backward)
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect())
}

/// Column `index` of the 2 × 2 identity, used to pick one entry of a `[1, 2]`
/// row with a matrix product (`Var` has no indexing operation).
fn pick(x: &Var, index: usize) -> Result<Var, TensorError> {
    let mut column = vec![0.0, 0.0];
    column[index] = 1.0;
    x.matmul(&Var::constant(Tensor::from_vec(column, &[2, 1])?))
}

/// The theory page's example `f(a, b) = a² b + b³` for `x = [a, b]`.
///
/// # Errors
///
/// If `x` is not a `[1, 2]` row.
pub fn theory_cubic(x: &Var) -> Result<Var, TensorError> {
    let (a, b) = (pick(x, 0)?, pick(x, 1)?);
    let a2b = a.try_mul(&a)?.try_mul(&b)?;
    let b3 = b.try_mul(&b)?.try_mul(&b)?;
    Ok(a2b.try_add(&b3)?.sum())
}

/// The exact Hessian of [`theory_cubic`]: `[[2b, 2a], [2a, 6b]]`.
pub fn theory_cubic_hessian(a: f64, b: f64) -> [[f64; 2]; 2] {
    [[2.0 * b, 2.0 * a], [2.0 * a, 6.0 * b]]
}

/// The symmetric matrix `A` of [`quartic`].
pub const COUPLING: [[f64; 3]; 3] = [[2.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 1.0]];

/// `f(x) = ¼ Σ xᵢ⁴ + ½ xᵀ A x` for a `[1, 3]` row, with `A` = [`COUPLING`].
/// Its gradient is `xᵢ³ + (A x)ᵢ` and its Hessian `diag(3 xᵢ²) + A`.
///
/// # Errors
///
/// If `x` is not a `[1, 3]` row.
pub fn quartic(x: &Var) -> Result<Var, TensorError> {
    let squares = x.try_mul(x)?;
    let fourth = squares.try_mul(&squares)?.sum().mul_scalar(0.25);
    let a = Tensor::from_vec(COUPLING.concat(), &[3, 3])?;
    let quadratic = x
        .matmul(&Var::constant(a))?
        .try_mul(x)?
        .sum()
        .mul_scalar(0.5);
    fourth.try_add(&quadratic)
}

/// The exact product `(diag(3 xᵢ²) + A) v` for [`quartic`].
pub fn quartic_hvp(x: &[f64; 3], v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        let coupled: f64 = (0..3).map(|j| COUPLING[i][j] * v[j]).sum();
        3.0 * x[i] * x[i] * v[i] + coupled
    })
}

/// The largest absolute difference between two equally long lists.
/// NaN anywhere gives NaN.
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lists of different lengths");
    a.iter().zip(b).fold(0.0, |worst, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() || worst.is_nan() {
            f64::NAN
        } else {
            worst.max(d)
        }
    })
}
```

:::

## Step 2 — Test exactness and the error formula {#hvp-tests}

The strongest tests use steps where the arithmetic is exact. With $h = 0.5$ and the chosen points, every intermediate value is a short binary fraction, so:

- the cubic's central difference equals $(-2, -2)$ and $(4, 6)$ exactly, because its truncation error is zero;
- the quartic's error equals $h^2v_i^3$, that is $(0.25,$ $-0.03125,$ $0.00390625)$, exactly, which checks the formula in the prediction component by component.

Other tests check the gradients against the hand derivatives, every column of the quartic Hessian, that a moderate step beats both extremes, that repeated gradients start from fresh state, and that bad steps, mismatched or empty inputs, a non-scalar function and NaN are handled visibly.

::: code-group

```rust [crates/deriva-engine/tests/hessian_vector.rs]
//! Hessian–vector products: exact fixtures, the central-difference
//! approximation and its argument checks.

#[path = "../examples/support/hvp.rs"]
mod hvp;

use deriva_tensor::{Tensor, TensorError, Var};
use hvp::{HvpError, central_hvp, gradient, max_abs_diff, quartic, quartic_hvp, theory_cubic};

#[test]
fn gradients_match_the_hand_derivatives() {
    // g(a, b) = (2ab, a² + 3b²) and gᵢ = xᵢ³ + (A x)ᵢ.
    assert_eq!(gradient(theory_cubic, &[2.0, 1.0]).unwrap(), [4.0, 7.0]);
    assert_eq!(gradient(theory_cubic, &[-1.0, 3.0]).unwrap(), [-6.0, 28.0]);
    let x = [0.5, -1.0, 2.0];
    let expected = [0.125 + 0.0, -1.0 - 4.5, 8.0 + 3.0];
    assert_eq!(gradient(quartic, &x).unwrap(), expected);
}

#[test]
fn the_theory_example_gives_the_products_on_the_page() {
    let h = hvp::theory_cubic_hessian(2.0, 1.0);
    assert_eq!(h, [[2.0, 4.0], [4.0, 6.0]]);
    assert_eq!(
        hvp::theory_cubic_hessian(-1.0, 3.0),
        [[6.0, -2.0], [-2.0, 18.0]]
    );
    // A quadratic gradient has no truncation error, so h = 0.5 is exact.
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0, -1.0], 0.5).unwrap();
    assert_eq!(product, [-2.0, -2.0]);
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[0.0, 1.0], 0.5).unwrap();
    assert_eq!(product, [4.0, 6.0]);
}

#[test]
fn the_quartic_truncation_error_is_h_squared_v_cubed() {
    // (x + hv)³ - (x - hv)³ = 6x²hv + 2h³v³, so the error is h² vᵢ³ exactly
    // in real arithmetic; with h = 0.5 and these values, also in f64.
    let (x, v) = ([0.5, -1.0, 2.0], [1.0, -0.5, 0.25]);
    let exact = quartic_hvp(&x, &v);
    assert_eq!(exact, [2.25, -2.25, 3.75]);
    let approx = central_hvp(quartic, &x, &v, 0.5).unwrap();
    let errors: Vec<f64> = approx.iter().zip(exact).map(|(a, e)| a - e).collect();
    assert_eq!(errors, [0.25, -0.03125, 0.00390625]);
}

#[test]
fn a_moderate_step_is_accurate_and_extreme_steps_are_not() {
    let (x, v) = ([0.5, -1.0, 2.0], [1.0, -0.5, 0.25]);
    let exact = quartic_hvp(&x, &v);
    let error = |h| max_abs_diff(&central_hvp(quartic, &x, &v, h).unwrap(), &exact);
    assert!(error(1e-5) < 1e-9);
    assert!(error(1e-1) > 1e-3);
    assert!(error(1e-12) > 1e-6);
}

#[test]
fn quartic_hvp_uses_the_whole_hessian() {
    // Unit directions return the Hessian's columns: diag(3xᵢ²) + A.
    let x = [1.0, 2.0, -1.0];
    assert_eq!(quartic_hvp(&x, &[1.0, 0.0, 0.0]), [5.0, 1.0, 0.0]);
    assert_eq!(quartic_hvp(&x, &[0.0, 1.0, 0.0]), [1.0, 15.0, -1.0]);
    assert_eq!(quartic_hvp(&x, &[0.0, 0.0, 1.0]), [0.0, -1.0, 4.0]);
}

#[test]
fn each_gradient_starts_from_fresh_state() {
    let first = gradient(theory_cubic, &[2.0, 1.0]).unwrap();
    let second = gradient(theory_cubic, &[2.0, 1.0]).unwrap();
    assert_eq!(first, second);
}

#[test]
fn rejects_bad_steps_and_lengths() {
    for h in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
        let result = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0, 0.0], h);
        assert!(matches!(result, Err(HvpError::Step(_))), "{h}");
    }
    let result = central_hvp(theory_cubic, &[2.0, 1.0], &[1.0], 1e-3);
    let expected = HvpError::Length {
        point: 2,
        direction: 1,
    };
    assert_eq!(result.unwrap_err(), expected);
    let empty = central_hvp(theory_cubic, &[], &[], 1e-3).unwrap_err();
    let expected = HvpError::Length {
        point: 0,
        direction: 0,
    };
    assert_eq!(empty, expected);
    assert_eq!(gradient(theory_cubic, &[]).unwrap_err(), expected);
    // The wrong width reaches the matrix product, which reports it.
    let wrong = gradient(theory_cubic, &[1.0, 2.0, 3.0]).unwrap_err();
    assert!(matches!(
        wrong,
        HvpError::Tensor(TensorError::ShapeMismatch { .. })
    ));
}

fn not_scalar(x: &Var) -> Result<Var, TensorError> {
    Ok(x.mul_scalar(2.0))
}

fn constant(_: &Var) -> Result<Var, TensorError> {
    Ok(Var::constant(Tensor::scalar(3.0)))
}

#[test]
fn rejects_a_vector_output_and_handles_a_constant_one() {
    assert_eq!(
        gradient(not_scalar, &[1.0, 2.0]).unwrap_err(),
        HvpError::NotScalar(vec![1, 2])
    );
    assert_eq!(gradient(constant, &[1.0, 2.0]).unwrap(), [0.0, 0.0]);
}

#[test]
fn nan_stays_visible() {
    let gradient = gradient(theory_cubic, &[f64::NAN, 1.0]).unwrap();
    assert!(gradient[0].is_nan());
    let product = central_hvp(theory_cubic, &[2.0, 1.0], &[f64::NAN, 0.0], 1e-3).unwrap();
    assert!(product.iter().all(|p| p.is_nan()));
    assert!(max_abs_diff(&[f64::NAN, 0.0], &[0.0, 0.0]).is_nan());
    assert!(max_abs_diff(&[0.0, f64::NAN], &[0.0, 0.0]).is_nan());
    assert!(max_abs_diff(&[f64::NAN, 5.0], &[0.0, 0.0]).is_nan());
    assert_eq!(max_abs_diff(&[1.0, -3.0], &[0.5, 0.0]), 3.0);
}

#[test]
fn errors_explain_themselves() {
    assert_eq!(
        HvpError::Step(0.0).to_string(),
        "the step must be finite and positive, not 0"
    );
    let length = HvpError::Length {
        point: 2,
        direction: 1,
    };
    assert_eq!(length.to_string(), "point has 2 entries, direction 1");
    assert_eq!(
        HvpError::NotScalar(vec![1, 2]).to_string(),
        "the function returned shape [1, 2]"
    );
}
```

:::

```bash
cargo test -p deriva-engine --test hessian_vector
```

All 10 tests pass.

## Step 3 — Compare and sweep the step {#hvp-run}

::: code-group

```rust [crates/deriva-engine/examples/hessian_vector.rs]
//! Hessian–vector products by central differences of reverse-mode gradients,
//! compared with exact products, and how the error depends on the step.

#[path = "support/hvp.rs"]
mod hvp;

use std::error::Error;

use deriva_tensor::{Tensor, Var};
use hvp::{central_hvp, gradient, max_abs_diff, quartic, quartic_hvp, theory_cubic};

const STEPS: [f64; 13] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12,
];

fn show(values: &[f64]) -> String {
    let parts: Vec<String> = values.iter().map(|v| format!("{v:.6}")).collect();
    format!("({})", parts.join(", "))
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. The theory page's example at (a, b) = (2, 1).
    let point = [2.0, 1.0];
    let hessian = hvp::theory_cubic_hessian(2.0, 1.0);
    println!("f(a, b) = a^2 b + b^3 at (2, 1)");
    println!(
        "gradient (reverse mode): {}",
        show(&gradient(theory_cubic, &point)?)
    );
    println!("exact Hessian: {hessian:?}");
    for v in [[1.0, -1.0], [0.0, 1.0]] {
        let exact: Vec<f64> = hessian
            .iter()
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect();
        let approx = central_hvp(theory_cubic, &point, &v, 1e-3)?;
        let curvature: f64 = v.iter().zip(&exact).map(|(v, hv)| v * hv).sum();
        println!(
            "v = {v:?}: exact Hv {}, central difference (h = 1e-3) {}, v.Hv = {curvature}",
            show(&exact),
            show(&approx)
        );
    }

    // 2. Why a second backward pass is not a second derivative.
    let x = Var::new(Tensor::from_vec(point.to_vec(), &[1, 2])?);
    let y = theory_cubic(&x)?;
    y.backward()?;
    let once = x.grad().expect("backward sets a gradient").to_vec();
    y.backward()?;
    let twice = x.grad().expect("backward sets a gradient").to_vec();
    println!(
        "backward once: {}, twice without zero_grad: {}",
        show(&once),
        show(&twice)
    );
    let g = Var::new(Tensor::from_vec(once, &[1, 2])?);
    let direction = Var::constant(Tensor::from_vec(vec![1.0, -1.0], &[1, 2])?);
    g.try_mul(&direction)?.sum().backward()?;
    let through_leaf = g.grad().expect("backward sets a gradient").to_vec();
    println!(
        "gradient of g.v with g as a new leaf: {} (that is v, not Hv)",
        show(&through_leaf)
    );

    // 3. Step size: the cubic has a quadratic gradient, the quartic does not.
    let cubic_v = [1.0, -1.0];
    let cubic_exact = [-2.0, -2.0];
    let x3 = [0.5, -1.0, 2.0];
    let v3 = [1.0, -0.5, 0.25];
    let quartic_exact = quartic_hvp(&x3, &v3);
    println!(
        "quartic at x = {x3:?}, v = {v3:?}: exact Hv {}",
        show(&quartic_exact)
    );
    let largest = v3.iter().map(|v: &f64| v.abs().powi(3)).fold(0.0, f64::max);
    println!("step h   cubic error  quartic error  h^2 max|v|^3");
    for h in STEPS {
        let cubic = central_hvp(theory_cubic, &point, &cubic_v, h)?;
        let quart = central_hvp(quartic, &x3, &v3, h)?;
        println!(
            "{h:>7.0e}  {:>11.1e}  {:>13.1e}  {:>12.1e}",
            max_abs_diff(&cubic, &cubic_exact),
            max_abs_diff(&quart, &quartic_exact),
            h * h * largest
        );
    }
    Ok(())
}
```

:::

```bash
cargo run --quiet -p deriva-engine --example hessian_vector
```

::: code-group

```text [Output of: cargo run --quiet -p deriva-engine --example hessian_vector]
f(a, b) = a^2 b + b^3 at (2, 1)
gradient (reverse mode): (4.000000, 7.000000)
exact Hessian: [[2.0, 4.0], [4.0, 6.0]]
v = [1.0, -1.0]: exact Hv (-2.000000, -2.000000), central difference (h = 1e-3) (-2.000000, -2.000000), v.Hv = 0
v = [0.0, 1.0]: exact Hv (4.000000, 6.000000), central difference (h = 1e-3) (4.000000, 6.000000), v.Hv = 6
backward once: (4.000000, 7.000000), twice without zero_grad: (8.000000, 14.000000)
gradient of g.v with g as a new leaf: (1.000000, -1.000000) (that is v, not Hv)
quartic at x = [0.5, -1.0, 2.0], v = [1.0, -0.5, 0.25]: exact Hv (2.250000, -2.250000, 3.750000)
step h   cubic error  quartic error  h^2 max|v|^3
    1e0        0.0e0          1.0e0         1.0e0
   1e-1      7.1e-15         1.0e-2        1.0e-2
   1e-2      4.6e-14         1.0e-4        1.0e-4
   1e-3      2.2e-13         1.0e-6        1.0e-6
   1e-4      4.7e-12         1.0e-8        1.0e-8
   1e-5      1.3e-11        1.4e-10       1.0e-10
   1e-6      2.8e-10         2.4e-9       1.0e-12
   1e-7       5.6e-9         9.5e-9       1.0e-14
   1e-8       1.2e-8         4.4e-8       1.0e-16
   1e-9       1.7e-7         5.8e-7       1.0e-18
  1e-10       1.7e-7         1.4e-5       1.0e-20
  1e-11       1.7e-7         1.1e-4       1.0e-22
  1e-12       1.8e-4         2.4e-4       1.0e-24
```

:::

## Read the result {#hvp-read}

- **The theory example.** The reverse-mode gradient at $(2, 1)$ is $(4, 7)$, the exact $Hv$ is $(-2, -2)$ for $v = (1, -1)$ and $(4, 6)$ for $v = (0, 1)$, and $v^\top Hv$ is $0$ and $6$: the numbers from the theory page. At $h = 10^{-3}$ the central difference agrees to the six printed decimals.
- **Backward twice.** A second `backward` without `zero_grad` doubled the gradient to $(8, 14)$: accumulation, not a second derivative.
- **A gradient as a new leaf.** Differentiating $g \cdot v$ with respect to a leaf holding $g$ gave $v$ itself. The new leaf has no history connecting it to $x$, so the result knows nothing about $H$.
- **The cubic.** Error 0 at $h = 1$, then growing as $h$ shrinks: $7.1\times10^{-15}$ at $h = 0.1$, $1.2\times10^{-8}$ at $10^{-8}$, $1.8\times10^{-4}$ at $10^{-12}$. All of it is rounding, as the theory predicts. The flat stretch at $1.7\times10^{-7}$ for $h$ from $10^{-9}$ to $10^{-11}$ shows that the rounding side is not a smooth curve: individual rounding events, in the shifted points $x \pm hv$ and in the gradients, decide each value.
- **The quartic.** For $h \ge 10^{-4}$ the measured error is exactly the predicted $h^2$ to the printed digits. At $10^{-5}$ the two error sources meet ($1.4\times10^{-10}$ against $10^{-10}$ predicted truncation), and below that rounding takes over. The best step was $10^{-5}$ with error $1.4\times10^{-10}$, matching the order-of-magnitude prediction.

One fixture is not evidence that the same step suits a network loss: the best $h$ depends on the size of the third derivatives and of the gradient, which differ from problem to problem.

## Threats to validity {#hvp-threats}

- **Polynomials are special.** Their higher derivatives are constant or zero, which is what made the error formula exact. Smooth non-polynomial functions have truncation errors that vary with $x$ and $v$.
- **Rounding errors depend on the point.** The rounding side of the curve scales with $|g|$ and with how the gradient is computed; a different point or summation order moves it.
- **Kinks.** A ReLU boundary between $x - hv$ and $x + hv$ makes the difference measure the jump, not a curvature ([the theory page](/course/part-8/advanced-theory/higher-order-differentiation#check-curvature)). These fixtures have none.
- **Cost.** Each product costs two forward and two backward passes, and the result is still approximate. That is the price of not having higher-order autograd.

## Experiments {#hvp-experiments}

1. **Forward difference.** Replace the central difference with $(g(x+hv) - g(x))/h$. Predict the slope of the truncation side and the best step, then run the sweep.
2. **Richardson extrapolation.** Combine two central differences, $\frac{4D(h/2) - D(h)}{3}$, which cancels the $h^2$ term. On the quartic, what happens to the error at large $h$? Why?
3. **A network loss (observation only).** Make a fixture from `deriva_nn::cross_entropy` applied to `x.matmul(W)` for a fixed $W$ and labels. You have no exact $Hv$, so plot the difference between successive steps instead. Its digits depend on `exp` and `ln` from your platform's maths library: record the platform with the numbers.
4. **Symmetry.** For $u = (1, 0, 0)$ and $v = (0, 1, 0)$ compare $u^\top(Hv)$ with $v^\top(Hu)$ using the central difference. How close are they at $h = 10^{-5}$, and why are they not exactly equal?

## Common mistakes {#hvp-mistakes}

| Mistake | What you see | Fix |
| --- | --- | --- |
| Reusing one leaf for both gradients | The second gradient includes the first, so the difference is wrong by about $g/(2h)$: the error grows as $h$ shrinks | A fresh `Var` per gradient, or `zero_grad` between them. |
| Dividing by $h$ instead of $2h$ | Every product twice the exact one | The two points are $2h$ apart. |
| Choosing $h = 10^{-12}$ "for accuracy" | Errors around $10^{-4}$ | Sweep $h$; smaller is not more accurate below the balance point. |
| Folding errors with `f64::max` alone | A NaN product reported as a small error | Check for NaN before `max`, as `max_abs_diff` does. |

## Completion criteria {#hvp-completion}

- [ ] `cargo test -p deriva-engine --test hessian_vector` passes all 10 tests.
- [ ] My run prints the output above.
- [ ] I can explain why the cubic's error is pure rounding and the quartic's is $h^2v_i^3$ plus rounding.
- [ ] I can say why this is a finite difference and not forward-over-reverse differentiation, and what the engine would need for the latter.
- [ ] I can estimate a good step for a new function from its gradient size and third derivatives.

## Next {#hvp-next}

Return to [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation) and answer its investigation question with your sweep, or continue with [Capstone: Iris Classifier](/course/part-8/implementation-experiments/iris-capstone).
