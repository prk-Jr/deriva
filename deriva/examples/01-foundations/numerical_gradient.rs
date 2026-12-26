//! # Example: numerical gradients
//!
//! **Demonstrates:** estimating the gradient of `f(x, y) = x²y + y³` at
//! `(1, 2)`, how the error of each scheme changes with the step `h`, what the
//! gradient's direction means, and how errors name a coordinate.
//!
//! **Theory:** `docs/course/theory/04-partial-derivatives.md`,
//! `docs/course/theory/05-gradients.md`
//!
//! **Implementation lesson:** `docs/course/implementation/02-numerical-gradients.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example numerical_gradient
//! ```
//!
//! **Experiment:** change `f` (and `exact`), or the point, and predict which
//! scheme's error changes.

use deriva_core::{GradientError, central_gradient, forward_gradient, norm};

/// f(x, y) = x²y + y³.
fn f(p: &[f64]) -> f64 {
    let (x, y) = (p[0], p[1]);
    x * x * y + y * y * y
}

/// Its gradient, worked out by hand: (2xy, x² + 3y²).
fn exact(p: &[f64]) -> Vec<f64> {
    let (x, y) = (p[0], p[1]);
    vec![2.0 * x * y, x * x + 3.0 * y * y]
}

/// Length of `estimate - truth`.
fn error(estimate: &[f64], truth: &[f64]) -> f64 {
    let difference: Vec<f64> = estimate.iter().zip(truth).map(|(a, b)| a - b).collect();
    norm(&difference)
}

/// Moves `point` by `distance` along the unit vector in `direction`.
fn moved(point: &[f64], direction: &[f64], distance: f64) -> Vec<f64> {
    let length = norm(direction);
    point
        .iter()
        .zip(direction)
        .map(|(p, d)| p + distance * d / length)
        .collect()
}

fn main() -> Result<(), GradientError> {
    let point = [1.0, 2.0];
    let truth = exact(&point);

    println!("f(x, y) = x^2 y + y^3 at (1, 2): value {}", f(&point));
    println!("Exact gradient: ({}, {})", truth[0], truth[1]);
    println!();

    println!(
        "{:>6}  {:>25}  {:>8}  {:>25}  {:>8}",
        "h", "forward gradient", "error", "central gradient", "error"
    );
    for exponent in [1, 2, 3, 4, 5, 6, 8, 10, 12] {
        let h = 10f64.powi(-exponent);
        let forward = forward_gradient(f, &point, h)?;
        let central = central_gradient(f, &point, h)?;
        println!(
            "{:>6.0e}  ({:>10.7}, {:>11.7})  {:>8.2e}  ({:>10.7}, {:>11.7})  {:>8.2e}",
            h,
            forward[0],
            forward[1],
            error(&forward, &truth),
            central[0],
            central[1],
            error(&central, &truth),
        );
    }
    println!();

    // The gradient points uphill. Compare a small move in three directions.
    let gradient = central_gradient(f, &point, 1e-5)?;
    let distance = 0.01;
    println!("Steepness |gradient| = {:.6}", norm(&gradient));
    println!("Moving {distance} from (1, 2) changes f by:");
    let downhill: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let sideways = [gradient[1], -gradient[0]];
    for (label, direction) in [
        ("along the gradient", &gradient[..]),
        ("along x only", &[1.0, 0.0][..]),
        ("along y only", &[0.0, 1.0][..]),
        ("at a right angle to it", &sideways[..]),
        ("against the gradient", &downhill[..]),
    ] {
        let change = f(&moved(&point, direction, distance)) - f(&point);
        println!("  {label:<24} {change:>+10.6}");
    }
    println!();

    // Errors say which coordinate failed, and why.
    let root = |p: &[f64]| p[0] + p[1].sqrt();
    match central_gradient(root, &[1.0, 0.0], 1e-5) {
        Ok(gradient) => println!("Unexpectedly succeeded: {gradient:?}"),
        Err(error) => println!("x + sqrt(y) at (1, 0): {error}"),
    }
    match central_gradient(f, &[], 1e-5) {
        Ok(gradient) => println!("Unexpectedly succeeded: {gradient:?}"),
        Err(error) => println!("Empty point: {error}"),
    }

    Ok(())
}
