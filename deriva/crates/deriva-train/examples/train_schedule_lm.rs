//! Experiment E3: learning-rate schedules on Part X's character model, and
//! clipping it at ten times its learning rate. Same text, model, batches
//! and seeds as Part X lesson 5.

use std::error::Error;

use deriva_attention::{Transformer, TransformerConfig, Vocabulary, next_token_window};
use deriva_nn::{Adam, AdamSettings, NnError, Optimizer, Random};
use deriva_train::{LrSchedule, Schedule, Scheduled, gradient_norm};

const CONTEXT: usize = 32;
const STEPS: usize = 800;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// One arm: a name, the base rate, the schedule and an optional clip.
struct Arm {
    name: &'static str,
    rate: f64,
    schedule: LrSchedule,
    clip: Option<f64>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../deriva-attention/data/declaration.txt"
    );
    let file = std::fs::read_to_string(path)?;
    let text = file.trim_end();
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    let split = ids.len() * 9 / 10;
    let (train, validation) = (&ids[..split], &ids[split..]);
    let windows: Batch = (0..(validation.len() - 1) / CONTEXT)
        .map(|i| next_token_window(validation, i * CONTEXT, CONTEXT))
        .collect::<Result<_, NnError>>()?;
    let config = TransformerConfig {
        vocab: vocab.len(),
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let arms = [
        Arm {
            name: "constant 0.003",
            rate: 0.003,
            schedule: LrSchedule::constant(),
            clip: None,
        },
        Arm {
            name: "warmup 80 + cosine",
            rate: 0.003,
            schedule: LrSchedule::new(
                80,
                Schedule::Cosine {
                    total: STEPS - 80,
                    floor: 0.0,
                },
            )?,
            clip: None,
        },
        Arm {
            name: "step 300, x0.5",
            rate: 0.003,
            schedule: LrSchedule::new(
                0,
                Schedule::Step {
                    every: 300,
                    gamma: 0.5,
                },
            )?,
            clip: None,
        },
        Arm {
            name: "warmup 80 + constant",
            rate: 0.003,
            schedule: LrSchedule::new(80, Schedule::Constant)?,
            clip: None,
        },
        Arm {
            name: "constant 0.03",
            rate: 0.03,
            schedule: LrSchedule::constant(),
            clip: None,
        },
        Arm {
            name: "0.03, clip 1",
            rate: 0.03,
            schedule: LrSchedule::constant(),
            clip: Some(1.0),
        },
    ];
    // Three arms by default (about 12 s each in release on an Apple M3);
    // `-- all` adds warmup alone and the two runs at ten times the rate.
    let all = std::env::args().nth(1).as_deref() == Some("all");
    let chosen: Vec<Arm> = arms
        .into_iter()
        .enumerate()
        .filter(|(i, _)| all || *i < 3)
        .map(|(_, arm)| arm)
        .collect();
    println!("validation loss at steps 200, 400, 600, 800 (Part X: 2.4545 at step 800)");
    for arm in chosen {
        let model = Transformer::new(config, &mut Random::new(1))?;
        let settings = AdamSettings {
            learning_rate: arm.rate,
            ..AdamSettings::default()
        };
        let mut optimizer = Scheduled::new(Adam::new(model.parameters(), settings)?, arm.schedule);
        if let Some(max_norm) = arm.clip {
            optimizer = optimizer.with_clipping(max_norm)?;
        }
        let mut random = Random::new(2);
        let mut losses = Vec::new();
        let mut norms = Vec::new();
        for step in 1..=STEPS {
            let batch: Batch = (0..BATCH)
                .map(|_| next_token_window(train, random.below(train.len() - CONTEXT), CONTEXT))
                .collect::<Result<_, NnError>>()?;
            model.train_step(&mut optimizer, &batch, 0)?;
            if step <= 100 {
                // The step leaves the (clipped) gradients in place; the norm
                // before clipping comes from the optimizer when it clips.
                let norm = match optimizer.last_gradient_norm() {
                    Some(norm) => norm,
                    None => gradient_norm(optimizer.parameters())?,
                };
                norms.push(norm);
            }
            if step % 200 == 0 {
                losses.push(format!("{:.4}", model.mean_loss(&windows, 0)?));
            }
        }
        norms.sort_by(f64::total_cmp);
        println!(
            "{:<22} {}  (gradient norm, first 100 steps: median {:.3}, max {:.3})",
            arm.name,
            losses.join(" "),
            norms[norms.len() / 2],
            norms[norms.len() - 1]
        );
    }
    Ok(())
}
