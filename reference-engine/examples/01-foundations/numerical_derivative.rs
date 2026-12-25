//! # Example: numerical derivatives and the step-size trade-off
//!
//! **Demonstrates:** estimating the derivative of `sin(x)` at `x = 1` with the
//! forward and central finite-difference formulas, and how the error changes
//! as the step `h` shrinks.
//!
//! **Theory:** `docs/course/theory/02-derivatives.md`,
//! `docs/course/theory/07-floating-point-precision.md`
//!
//! **Implementation lesson:** `docs/course/implementation/01-numerical-derivatives.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example numerical_derivative
//! ```
//!
//! **Experiment:** change `function`, `derivative` or `x` below (try `f64::exp`
//! with `f64::exp`, or `x = 100.0`) and watch where the best step moves.

use deriva_core::{DerivativeError, central_difference, forward_difference};

fn main() -> Result<(), DerivativeError> {
    let function = f64::sin;
    let derivative = f64::cos; // the exact answer, known from calculus
    let x = 1.0;
    let exact = derivative(x);

    println!("Estimating d/dx sin(x) at x = {x}");
    println!("Exact value cos({x}) = {exact:.15}");
    println!();
    println!(
        "{:>8}  {:>18}  {:>10}  {:>18}  {:>10}",
        "h", "forward", "|error|", "central", "|error|"
    );

    for exponent in 1..=12 {
        let h = 10f64.powi(-exponent);
        let forward = forward_difference(function, x, h)?;
        let central = central_difference(function, x, h)?;
        println!(
            "{:>8.0e}  {:>18.15}  {:>10.2e}  {:>18.15}  {:>10.2e}",
            h,
            forward,
            (forward - exact).abs(),
            central,
            (central - exact).abs()
        );
    }

    println!();
    println!("Reading the table:");
    println!("  - Forward error falls ~10x per row at first (error ~ h).");
    println!("  - Central error falls ~100x per row at first (error ~ h^2).");
    println!("  - Both eventually get worse: rounding error grows as h shrinks.");
    println!();

    // Validation in action: a step that cannot change x is refused rather than
    // silently producing a slope of zero.
    match forward_difference(function, x, 1e-17) {
        Ok(value) => println!("Unexpectedly accepted h = 1e-17: {value}"),
        Err(error) => println!("h = 1e-17 is rejected: {error}"),
    }

    Ok(())
}
