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
