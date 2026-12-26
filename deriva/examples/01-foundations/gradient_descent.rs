//! # Example: gradient descent and the learning rate
//!
//! **Demonstrates:** minimising a quadratic bowl with several learning rates,
//! minimising the Rosenbrock function, and how divergence reaches you with a
//! hand-written gradient and with a numerical one.
//!
//! **Theory:** `docs/course/theory/05-gradients.md`
//!
//! **Implementation lesson:** `docs/course/implementation/03-gradient-descent.md`
//!
//! **Run (from the repository root):**
//!
//! ```text
//! cargo run --example gradient_descent
//! ```
//!
//! **Experiment:** change the learning rates and predict, before running,
//! which will converge.

use deriva_core::{
    DescentError, DescentSettings, GradientError, StopReason, central_gradient, descent_step,
    gradient_descent,
};

/// f(x, y) = x² + 10y²: a bowl, ten times steeper in y than in x.
fn bowl(p: &[f64]) -> f64 {
    p[0] * p[0] + 10.0 * p[1] * p[1]
}

fn bowl_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    Ok(vec![2.0 * p[0], 20.0 * p[1]])
}

/// f(x, y) = (1 - x)² + 100(y - x²)²: a curved, nearly flat valley.
///
/// Only `*`, `+` and `-` are used, so every platform prints the same digits.
fn rosenbrock(p: &[f64]) -> f64 {
    let along = 1.0 - p[0];
    let across = p[1] - p[0] * p[0];
    along * along + 100.0 * across * across
}

fn rosenbrock_gradient(p: &[f64]) -> Result<Vec<f64>, GradientError> {
    let across = p[1] - p[0] * p[0];
    Ok(vec![
        -2.0 * (1.0 - p[0]) - 400.0 * p[0] * across,
        200.0 * across,
    ])
}

fn name(stop: StopReason) -> &'static str {
    match stop {
        StopReason::Converged => "converged",
        StopReason::StepLimit => "step limit",
        StopReason::Diverged => "diverged",
    }
}

fn main() -> Result<(), DescentError> {
    first_steps();
    learning_rates()?;
    valley()?;
    failure_modes()
}

/// Prints y over the first steps for three learning rates.
fn first_steps() {
    println!("1. Bowl x^2 + 10y^2 from (10, 1): the first values of y");
    for learning_rate in [0.04, 0.09, 0.11] {
        let mut point = vec![10.0, 1.0];
        print!("   rate {learning_rate:<5}");
        for _ in 0..6 {
            print!(" {:>8.4}", point[1]);
            let gradient = [2.0 * point[0], 20.0 * point[1]];
            descent_step(&mut point, &gradient, learning_rate);
        }
        println!();
    }
    println!();
}

/// Runs the bowl to completion for a range of learning rates.
fn learning_rates() -> Result<(), DescentError> {
    println!("2. The same bowl, run until |gradient| <= 1e-6 (at most 5000 steps)");
    println!(
        "   {:>6}  {:<10}  {:>5}  {:>10}",
        "rate", "stopped", "steps", "final f"
    );
    for learning_rate in [0.001, 0.01, 0.05, 0.09, 0.099, 0.1, 0.11, 0.2] {
        let settings = DescentSettings {
            learning_rate,
            max_steps: 5000,
            tolerance: 1e-6,
        };
        let report = gradient_descent(bowl, bowl_gradient, &[10.0, 1.0], settings)?;
        println!(
            "   {:>6}  {:<10}  {:>5}  {:>10.2e}",
            learning_rate,
            name(report.stop),
            report.steps(),
            report.value()
        );
    }
    println!();
    Ok(())
}

/// Follows the Rosenbrock valley, sampling the recorded history.
fn valley() -> Result<(), DescentError> {
    println!("3. Rosenbrock from (-1.2, 1), |gradient| <= 1e-6 (at most 100000 steps)");
    for learning_rate in [0.0005, 0.001, 0.002, 0.005] {
        let settings = DescentSettings {
            learning_rate,
            max_steps: 100_000,
            tolerance: 1e-6,
        };
        let report = gradient_descent(rosenbrock, rosenbrock_gradient, &[-1.2, 1.0], settings)?;
        println!(
            "   rate {:<6}  {:<10} after {:>6} steps, f = {:.3e}",
            learning_rate,
            name(report.stop),
            report.steps(),
            report.value()
        );
        if learning_rate == 0.001 {
            for step in [0, 10, 100, 1000, 10_000, report.steps()] {
                println!("      step {:>6}  f = {:.6e}", step, report.history[step]);
            }
            println!(
                "      final point ({:.9}, {:.9})",
                report.point[0], report.point[1]
            );
        }
    }
    println!();
    Ok(())
}

/// Shows the same divergence through two kinds of gradient.
fn failure_modes() -> Result<(), DescentError> {
    println!("4. Rate 0.2 on the bowl, seen through two gradients");
    let settings = DescentSettings {
        learning_rate: 0.2,
        max_steps: 5000,
        tolerance: 1e-6,
    };
    let report = gradient_descent(bowl, bowl_gradient, &[10.0, 1.0], settings)?;
    println!(
        "   by hand:   {} after {} steps, f = {}",
        name(report.stop),
        report.steps(),
        report.value()
    );
    let numerical = |p: &[f64]| central_gradient(bowl, p, 1e-5);
    match gradient_descent(bowl, numerical, &[10.0, 1.0], settings) {
        Ok(report) => println!("   numerical: {}", name(report.stop)),
        Err(error) => println!("   numerical: {error}"),
    }
    Ok(())
}
