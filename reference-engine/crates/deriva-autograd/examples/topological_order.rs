//! # Example: an order in which inputs always come first
//!
//! **Demonstrates:** root-first traversal is not a valid backward order;
//! reversed topological order is.
//!
//! **Theory:** `docs/course/part-2/theory/08-topological-sorting.md`
//!
//! **Run:** `cargo run --example topological_order`
//!
//! **Experiment:** write `&c + &e` instead of `&e + &c`. Is the root-first
//! listing now a usable backward order? Was that skill or luck?

use deriva_autograd::Value;
use deriva_autograd::graph::{reachable, topological_order};

fn names(values: &[Value]) -> String {
    let names: Vec<String> = values.iter().filter_map(Value::name).collect();
    names.join(" ")
}

fn main() {
    let a = Value::new(2.0).with_name("a");
    let b = Value::new(3.0).with_name("b");
    let c = (&a * &b).with_name("c");
    let e = (&c + &b).with_name("e");
    let d = (&e + &c).with_name("d");

    let order = topological_order(&d);
    let mut backward = order.clone();
    backward.reverse();
    println!("topological order:  {}", names(&order));
    println!("backward order:     {}", names(&backward));
    println!("reachable (root first): {}", names(&reachable(&d)));
}
