//! # Example: handles that share one node
//!
//! **Demonstrates:** cloning a `Value` copies the handle, not the number.
//!
//! **Theory:** `docs/course/part-2/theory/03-computational-graphs.md`
//!
//! **Run:** `cargo run --example scalar_value`
//!
//! **Experiment:** replace `a.clone()` with `Value::new(a.data())` and predict
//! which lines change.

use deriva_autograd::Value;

fn main() {
    let a = Value::new(2.0).with_name("a");
    println!("created        {a:?}, handles = {}", a.handle_count());

    let same = a.clone();
    println!("after clone    {a:?}, handles = {}", a.handle_count());

    same.set_data(5.0);
    same.set_grad(1.5);
    println!("edit via clone {a:?}");

    drop(same);
    println!("clone dropped  {a:?}, handles = {}", a.handle_count());

    let other = Value::new(5.0).with_name("other");
    println!("same number?   {}", a.data() == other.data());
    println!("same node?     {}", a.id() == other.id());
}
