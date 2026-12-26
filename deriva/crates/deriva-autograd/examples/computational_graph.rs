//! # Example: expressions that build graphs
//!
//! **Demonstrates:** nodes, edges, sharing, and when graph memory is freed.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example computational_graph`
//!
//! **Experiment:** double `x` 24 times instead of 20. Predict all three columns.

use deriva_autograd::Value;
use deriva_autograd::graph::{edge_count, reachable, tree_size};

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let d = (&a * &b + &a).with_name("d");
    println!("d = (a * b) + a = {}", d.data());
    println!(
        "nodes = {}, edges = {}, as a tree = {}",
        reachable(&d).len(),
        edge_count(&d),
        tree_size(&d)
    );

    println!();
    println!("doublings  nodes  as a tree");
    let mut x = Value::new(1.0);
    for step in 1..=20 {
        x = &x + &x;
        if step % 5 == 0 {
            println!(
                "{step:>9}  {:>5}  {:>9}",
                reachable(&x).len(),
                tree_size(&x)
            );
        }
    }

    println!();
    println!("handles to a while d exists: {}", a.handle_count());
    drop(d);
    println!("handles to a after d is dropped: {}", a.handle_count());
    println!("a is still usable: {a:?}");
}
