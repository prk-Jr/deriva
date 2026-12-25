//! Walking a computational graph.
//!
//! Course: `docs/course/part-2/implementation/04-implementing-topological-traversal.md`.

use std::collections::HashSet;

use crate::value::Value;

/// Every node reachable from `root`, each listed once, root first.
pub fn reachable(root: &Value) -> Vec<Value> {
    let mut visited = HashSet::new();
    let mut found = Vec::new();
    let mut pending = vec![root.clone()];
    while let Some(value) = pending.pop() {
        if visited.insert(value.id()) {
            pending.extend(value.inputs().iter().cloned());
            found.push(value);
        }
    }
    found
}

/// The number of edges: one for every input of every reachable node.
pub fn edge_count(root: &Value) -> usize {
    reachable(root).iter().map(|v| v.inputs().len()).sum()
}

/// The size the graph would have if shared nodes were copied at each use.
///
/// This takes time proportional to its answer, which can grow exponentially
/// with the number of nodes. It exists to show why sharing matters.
pub fn tree_size(root: &Value) -> usize {
    1 + root.inputs().iter().map(tree_size).sum::<usize>()
}

/// Every node reachable from `root`, with inputs always before the nodes that
/// use them. The root comes last.
///
/// The algorithm is a depth-first search that lists a node after all its
/// inputs (post-order). It calls itself once per level of the graph, so an
/// extremely deep graph can exhaust the call stack.
pub fn topological_order(root: &Value) -> Vec<Value> {
    let mut visited = HashSet::new();
    let mut order = Vec::new();
    visit(root, &mut visited, &mut order);
    order
}

fn visit(value: &Value, visited: &mut HashSet<usize>, order: &mut Vec<Value>) {
    if !visited.insert(value.id()) {
        return;
    }
    for input in value.inputs() {
        visit(input, visited, order);
    }
    order.push(value.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_input_is_listed_once() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a * &b + &a;
        assert_eq!(reachable(&d).len(), 4);
        assert_eq!(edge_count(&d), 4);
        assert_eq!(tree_size(&d), 5);
    }

    #[test]
    fn both_edges_of_a_square_are_counted() {
        let a = Value::new(2.0);
        let square = &a * &a;
        assert_eq!(reachable(&square).len(), 2);
        assert_eq!(edge_count(&square), 2);
    }

    #[test]
    fn doubling_grows_the_tree_exponentially_and_the_graph_linearly() {
        let mut x = Value::new(1.0);
        for _ in 0..10 {
            x = &x + &x;
        }
        assert_eq!(reachable(&x).len(), 11);
        assert_eq!(tree_size(&x), 2047); // 2^11 - 1
    }

    /// Checks the defining property on every edge, not one particular order.
    fn assert_inputs_come_first(order: &[Value]) {
        for (position, value) in order.iter().enumerate() {
            for input in value.inputs() {
                let before = order[..position].iter().any(|v| v.id() == input.id());
                assert!(before, "{input:?} must come before {value:?}");
            }
        }
    }

    #[test]
    fn inputs_come_before_their_users() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let d = &a * &b + &a;
        let order = topological_order(&d);
        assert_eq!(order.len(), 4);
        assert_eq!(order[3].id(), d.id());
        assert_inputs_come_first(&order);
    }

    #[test]
    fn a_node_reached_by_short_and_long_paths_comes_after_its_inputs() {
        let a = Value::new(2.0);
        let long = (&a + 1.0) * 3.0 + 4.0;
        let d = &a * &long + &long;
        assert_inputs_come_first(&topological_order(&d));
    }

    #[test]
    fn a_leaf_is_its_own_order() {
        let a = Value::new(2.0);
        assert_eq!(topological_order(&a).len(), 1);
    }

    #[test]
    fn it_visits_the_same_nodes_as_reachable() {
        let a = Value::new(2.0);
        let d = (&a + &a) * (&a * 3.0);
        let mut left: Vec<usize> = topological_order(&d).iter().map(Value::id).collect();
        let mut right: Vec<usize> = reachable(&d).iter().map(Value::id).collect();
        left.sort();
        right.sort();
        assert_eq!(left, right);
    }

    #[test]
    fn operand_order_does_not_break_the_order() {
        let a = Value::new(2.0);
        let n = &a * 3.0;
        let m = &n * 5.0;
        assert_inputs_come_first(&topological_order(&(&n + &m)));
        assert_inputs_come_first(&topological_order(&(&m + &n)));
    }
}
