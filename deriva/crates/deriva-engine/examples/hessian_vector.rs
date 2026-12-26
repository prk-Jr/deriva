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
