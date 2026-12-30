//! Learning-rate multipliers of four schedules, then a scheduled, clipped
//! SGD run on a two-number problem.
use deriva_nn::{NnError, Optimizer, Sgd, SgdSettings};
use deriva_tensor::{Tensor, Var};
use deriva_train::{LrSchedule, Schedule, Scheduled, clip_gradient_norm};

fn main() -> Result<(), NnError> {
    let schedules = [
        ("constant", LrSchedule::constant()),
        (
            "step 3, x0.5",
            LrSchedule::new(
                0,
                Schedule::Step {
                    every: 3,
                    gamma: 0.5,
                },
            )?,
        ),
        (
            "cosine 10",
            LrSchedule::new(
                0,
                Schedule::Cosine {
                    total: 10,
                    floor: 0.0,
                },
            )?,
        ),
        (
            "warmup 3 + cosine 8",
            LrSchedule::new(
                3,
                Schedule::Cosine {
                    total: 8,
                    floor: 0.0,
                },
            )?,
        ),
    ];
    print!("{:<20}", "step");
    for t in 0..=10 {
        print!("{t:>7}");
    }
    println!();
    for (name, schedule) in &schedules {
        print!("{name:<20}");
        for t in 0..=10 {
            print!("{:>7.4}", schedule.factor(t));
        }
        println!();
    }

    // Clipping on its own: the gradient [3, 4] has norm 5.
    let p = Var::new(Tensor::vector(&[0.0, 0.0]));
    p.set_grad(Tensor::vector(&[3.0, 4.0]))
        .map_err(NnError::from)?;
    let norm = clip_gradient_norm(std::slice::from_ref(&p), 1.0)?;
    println!(
        "clip [3, 4] to norm 1: norm was {norm}, gradient now {:?}",
        p.grad().unwrap().to_vec()
    );

    // Minimize (x^2 + y^2) / 2 from (3, 4): the gradient is the point itself.
    let p = Var::new(Tensor::vector(&[3.0, 4.0]));
    let settings = SgdSettings {
        learning_rate: 1.0,
        momentum: 0.0,
        weight_decay: 0.0,
    };
    let schedule = LrSchedule::new(
        2,
        Schedule::Step {
            every: 2,
            gamma: 0.5,
        },
    )?;
    let mut sgd =
        Scheduled::new(Sgd::new(vec![p.clone()], settings)?, schedule).with_clipping(1.0)?;
    println!("scheduled SGD with clipping at 1, base rate 1:");
    for step in 0..6 {
        sgd.zero_grad();
        p.try_mul(&p)?.sum().mul_scalar(0.5).backward()?;
        sgd.step()?;
        let point = p.value().to_vec();
        println!(
            "  step {step}: factor {:.4}, norm before {:.4}, point ({:.4}, {:.4})",
            sgd.last_factor().unwrap(),
            sgd.last_gradient_norm().unwrap(),
            point[0],
            point[1]
        );
    }
    Ok(())
}
