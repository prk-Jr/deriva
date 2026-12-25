//! # Example: one node per operation
//!
//! **Demonstrates:** `d = (a * b) + a`, built one operation at a time.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example operation_nodes`
//!
//! **Experiment:** swap the inputs of `Op::Mul`. Which printed numbers change?

use deriva_autograd::{Op, Value};

fn describe(value: &Value) {
    let inputs: Vec<String> = value.inputs().iter().filter_map(Value::name).collect();
    let numbers: Vec<f64> = value.inputs().iter().map(Value::data).collect();
    println!(
        "{:<2} {:<6} data = {}  inputs = {:?}  local derivatives = {:?}",
        value.name().unwrap_or_default(),
        value.op().name(),
        value.data(),
        inputs,
        value.op().local_derivatives(&numbers),
    );
}

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let n = Value::from_op(Op::Mul, &[&a, &b]).with_name("n");
    let d = Value::from_op(Op::Add, &[&n, &a]).with_name("d");

    for value in [&a, &b, &n, &d] {
        describe(value);
    }

    println!("handles to a: {}", a.handle_count());
    drop(d);
    println!("handles to a after dropping d: {}", a.handle_count());
}
