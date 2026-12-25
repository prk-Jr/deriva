//! Exporting a graph as JSON, for tools that draw or check it.
//!
//! The format is versioned and knows nothing about any particular viewer.
//!
//! Course: `docs/course/part-2/implementation/06-building-the-scalar-autograd-engine.md`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::backward::BackwardStep;
use crate::graph::topological_order;
use crate::op::Op;
use crate::value::Value;

/// How much of the computation a snapshot shows.
#[derive(Debug, Clone, Copy)]
pub enum Stage<'a> {
    /// Values only. Gradients are `null`.
    Forward,
    /// Values, and gradients shown as zero: the moment before the backward pass.
    Gradients,
    /// Values, final gradients, and the steps that produced them.
    Backward(&'a [BackwardStep]),
}

/// Why a snapshot could not be produced.
#[derive(Debug, Clone, PartialEq)]
pub enum SnapshotError {
    /// JSON has no NaN or infinity.
    NonFinite {
        /// The node or field with the unusable number.
        place: String,
        /// The number itself.
        value: f64,
    },
    /// Two nodes would have the same id, so references would be ambiguous.
    DuplicateId(String),
    /// A step refers to a node that is not part of the graph.
    UnknownNode(usize),
    /// Replaying the steps from zero does not give this node's gradient.
    ///
    /// Usually the gradients were not cleared before the backward pass.
    Inconsistent(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { place, value } => {
                write!(f, "{place} is {value}, which JSON cannot represent")
            }
            Self::DuplicateId(id) => write!(f, "two nodes share the id {id:?}"),
            Self::UnknownNode(id) => write!(f, "a step refers to unknown node #{id}"),
            Self::Inconsistent(id) => write!(
                f,
                "the steps do not explain the gradient of {id:?}; call zero_grad before backward"
            ),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Describes the graph that ends at `root` as a JSON document.
///
/// Named nodes use their name as id. Unnamed nodes are called `n0`, `n1`, … in
/// topological order.
///
/// In the format, `pow` has two inputs. The engine's exponent is a constant and
/// not a node, so it is exported as an extra input node. No gradient is
/// computed for it: its `grad` of `0.0` is a placeholder, and `metadata` lists
/// its id under `constant_exponents`, and its label ends in "(constant)".
///
/// # Errors
///
/// Returns a [`SnapshotError`] if a number is not finite, two nodes would have
/// the same id, a step belongs to a different graph, or the steps do not add up
/// to the final gradients.
pub fn to_json(root: &Value, graph_id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    let order = topological_order(root);
    let ids = assign_ids(&order)?;

    let (stage_name, steps): (&str, &[BackwardStep]) = match stage {
        Stage::Forward => ("forward", &[]),
        Stage::Gradients => ("gradients", &[]),
        Stage::Backward(steps) => ("backward", steps),
    };

    if let Stage::Backward(steps) = stage {
        check_replay(&order, steps, &ids)?;
    }

    let mut nodes = Vec::new();
    let mut constants = Vec::new();
    for value in &order {
        if let (Op::Pow(exponent), Some(id)) = (value.op(), ids.exponents.get(&value.id())) {
            nodes.push(exponent_json(exponent, id, stage)?);
            constants.push(string(id));
        }
        nodes.push(node_json(value, &ids, stage)?);
    }
    let mut step_lines = Vec::new();
    for step in steps {
        step_lines.push(step_json(step, &ids)?);
    }
    let metadata = if constants.is_empty() {
        "{}".to_string()
    } else {
        format!("{{ \"constant_exponents\": [{}] }}", constants.join(", "))
    };

    Ok(format!(
        "{{\n  \"format\": \"deriva-graph-snapshot\",\n  \"version\": 1,\n  \"graph_id\": {},\n  \"stage\": \"{stage_name}\",\n  \"nodes\": {},\n  \"steps\": {},\n  \"metadata\": {metadata}\n}}",
        string(graph_id),
        array(&nodes),
        array(&step_lines),
    ))
}

/// The ids used in the document.
struct Ids {
    /// From a node's serial number to its id.
    nodes: HashMap<usize, String>,
    /// From a `pow` node's serial number to the id of its exponent.
    exponents: HashMap<usize, String>,
}

fn assign_ids(order: &[Value]) -> Result<Ids, SnapshotError> {
    let mut ids = Ids {
        nodes: HashMap::new(),
        exponents: HashMap::new(),
    };
    let mut taken = HashSet::new();
    let mut unnamed = 0;
    let mut claim = |name: Option<String>| {
        let id = name.unwrap_or_else(|| {
            unnamed += 1;
            format!("n{}", unnamed - 1)
        });
        if taken.insert(id.clone()) {
            Ok(id)
        } else {
            Err(SnapshotError::DuplicateId(id))
        }
    };
    for value in order {
        if matches!(value.op(), Op::Pow(_)) {
            ids.exponents.insert(value.id(), claim(None)?);
        }
        ids.nodes.insert(value.id(), claim(value.name())?);
    }
    Ok(ids)
}

fn id_of<'a>(value: &Value, ids: &'a Ids) -> Result<&'a str, SnapshotError> {
    ids.nodes
        .get(&value.id())
        .map(String::as_str)
        .ok_or(SnapshotError::UnknownNode(value.id()))
}

/// Replays the steps from zero and compares the result with the real gradients.
fn check_replay(order: &[Value], steps: &[BackwardStep], ids: &Ids) -> Result<(), SnapshotError> {
    let mut replayed: HashMap<usize, f64> = HashMap::new();
    for step in steps {
        let (receiver, before, after) = match step {
            BackwardStep::Seed { node, grad_after } => (node, grad_after - 1.0, *grad_after),
            BackwardStep::Propagate {
                target,
                grad_before,
                grad_after,
                ..
            } => (target, *grad_before, *grad_after),
        };
        let id = id_of(receiver, ids)?;
        // NaN is reported as NonFinite later, so only compare real numbers.
        let so_far = replayed.insert(receiver.id(), after).unwrap_or(0.0);
        if so_far != before && !before.is_nan() {
            return Err(SnapshotError::Inconsistent(id.to_string()));
        }
    }
    for value in order {
        let expected = replayed.get(&value.id()).copied().unwrap_or(0.0);
        if value.grad() != expected && !value.grad().is_nan() {
            return Err(SnapshotError::Inconsistent(id_of(value, ids)?.to_string()));
        }
    }
    Ok(())
}

/// Formats a node's gradient for the given stage.
fn gradient(grad: f64, id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    match stage {
        Stage::Forward => Ok("null".to_string()),
        Stage::Gradients => number(0.0, id),
        Stage::Backward(_) => number(grad, id),
    }
}

fn exponent_json(exponent: f64, id: &str, stage: Stage<'_>) -> Result<String, SnapshotError> {
    Ok(format!(
        "{{ \"id\": {}, \"op\": \"input\", \"label\": {}, \"inputs\": [], \"value\": {}, \"grad\": {} }}",
        string(id),
        string(&format!("{exponent} (constant)")),
        number(exponent, id)?,
        gradient(0.0, id, stage)?,
    ))
}

fn node_json(value: &Value, ids: &Ids, stage: Stage<'_>) -> Result<String, SnapshotError> {
    let id = id_of(value, ids)?;
    let label = match value.op() {
        Op::Input => value.name().unwrap_or_else(|| value.data().to_string()),
        op => op.symbol(),
    };
    let mut inputs = Vec::new();
    for input in value.inputs() {
        inputs.push(string(id_of(input, ids)?));
    }
    if let Some(exponent) = ids.exponents.get(&value.id()) {
        inputs.push(string(exponent));
    }
    Ok(format!(
        "{{ \"id\": {}, \"op\": \"{}\", \"label\": {}, \"inputs\": [{}], \"value\": {}, \"grad\": {} }}",
        string(id),
        value.op().name(),
        string(&label),
        inputs.join(", "),
        number(value.data(), id)?,
        gradient(value.grad(), id, stage)?,
    ))
}

fn step_json(step: &BackwardStep, ids: &Ids) -> Result<String, SnapshotError> {
    match step {
        BackwardStep::Seed { node, grad_after } => {
            let id = id_of(node, ids)?;
            Ok(format!(
                "{{ \"kind\": \"seed\", \"node\": {}, \"grad_after\": {}, \"note\": {} }}",
                string(id),
                number(*grad_after, id)?,
                string(&format!("d{id}/d{id} = 1")),
            ))
        }
        BackwardStep::Propagate {
            node,
            target,
            local_derivative,
            contribution,
            grad_before,
            grad_after,
        } => {
            let from = id_of(node, ids)?;
            let to = id_of(target, ids)?;
            let edge = format!("{from} -> {to}");
            let note = if *grad_before == 0.0 {
                String::new()
            } else {
                let text = format!("accumulates: {grad_before} + {contribution}");
                format!(", \"note\": {}", string(&text))
            };
            Ok(format!(
                "{{ \"kind\": \"propagate\", \"node\": {}, \"target\": {}, \"local_derivative\": {}, \"contribution\": {}, \"grad_after\": {}{note} }}",
                string(from),
                string(to),
                number(*local_derivative, &edge)?,
                number(*contribution, &edge)?,
                number(*grad_after, &edge)?,
            ))
        }
    }
}

/// Formats a number so that reading it back gives exactly the same `f64`.
fn number(value: f64, place: &str) -> Result<String, SnapshotError> {
    if value.is_finite() {
        Ok(format!("{value:?}"))
    } else {
        Err(SnapshotError::NonFinite {
            place: place.to_string(),
            value,
        })
    }
}

/// Quotes a string, escaping the characters JSON does not allow inside one.
fn string(text: &str) -> String {
    let mut quoted = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            c if c < ' ' => quoted.push_str(&format!("\\u{:04x}", c as u32)),
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

fn array(lines: &[String]) -> String {
    if lines.is_empty() {
        "[]".to_string()
    } else {
        format!("[\n    {}\n  ]", lines.join(",\n    "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn running_example() -> Value {
        let a = Value::new(2.0).with_name("a");
        let b = Value::new(3.0).with_name("b");
        (&a * &b + &a).with_name("d")
    }

    #[test]
    fn the_forward_stage_has_no_gradients_and_no_steps() {
        let json = to_json(&running_example(), "g", Stage::Forward).unwrap();
        assert_eq!(json.matches("\"grad\": null").count(), 4);
        assert!(json.contains("\"steps\": []"));
    }

    #[test]
    fn the_gradients_stage_shows_zeros() {
        let json = to_json(&running_example(), "g", Stage::Gradients).unwrap();
        assert_eq!(json.matches("\"grad\": 0.0").count(), 4);
    }

    #[test]
    fn the_backward_stage_records_accumulation() {
        let d = running_example();
        let steps = d.backward_with_trace();
        let json = to_json(&d, "g", Stage::Backward(&steps)).unwrap();
        assert!(json.contains("\"value\": 8.0, \"grad\": 1.0"));
        assert!(json.contains("\"note\": \"accumulates: 1 + 3\""));
    }

    #[test]
    fn text_is_escaped() {
        assert_eq!(string("a\"b\\c\n"), r#""a\"b\\c\u000a""#);
        assert_eq!(string("×"), "\"×\"");
    }

    #[test]
    fn numbers_survive_a_round_trip() {
        for value in [0.1, -2.5, 1e-300, 1e300, 1.0 / 3.0] {
            let text = number(value, "test").unwrap();
            assert_eq!(text.parse::<f64>().unwrap(), value);
        }
    }

    #[test]
    fn non_finite_values_are_refused() {
        let bad = Value::new(-1.0).log().with_name("bad");
        assert!(matches!(
            to_json(&bad, "g", Stage::Forward),
            Err(SnapshotError::NonFinite { place, .. }) if place == "bad"
        ));
    }

    #[test]
    fn duplicate_names_are_refused() {
        let x = Value::new(1.0).with_name("x");
        let y = Value::new(2.0).with_name("x");
        assert_eq!(
            to_json(&(x + y), "g", Stage::Forward),
            Err(SnapshotError::DuplicateId("x".to_string()))
        );
    }

    #[test]
    fn steps_from_another_graph_are_refused() {
        let steps = Value::new(1.0).backward_with_trace();
        assert!(matches!(
            to_json(&running_example(), "g", Stage::Backward(&steps)),
            Err(SnapshotError::UnknownNode(_))
        ));
    }

    #[test]
    fn a_constant_exponent_becomes_an_input_node() {
        let x = Value::new(-3.0).with_name("x");
        let y = x.pow(2.0).with_name("y");
        let steps = y.backward_with_trace();
        let json = to_json(&y, "y", Stage::Backward(&steps)).unwrap();
        assert!(json.contains("\"op\": \"pow\", \"label\": \"^2\", \"inputs\": [\"x\", \"n0\"]"));
        assert!(json.contains("\"id\": \"n0\", \"op\": \"input\", \"label\": \"2 (constant)\""));
        assert!(json.contains("\"constant_exponents\": [\"n0\"]"));
    }

    #[test]
    fn steps_recorded_on_top_of_old_gradients_are_refused() {
        let d = running_example();
        d.backward();
        let steps = d.backward_with_trace();
        assert!(matches!(
            to_json(&d, "g", Stage::Backward(&steps)),
            Err(SnapshotError::Inconsistent(_))
        ));

        // A gradient that no recorded step explains is refused too: here d keeps
        // the 1 from an earlier pass, and the new steps start at c.
        let a = Value::new(2.0).with_name("a");
        let b = Value::new(3.0).with_name("b");
        let c = (&a * &b).with_name("c");
        let d = (&c + &a).with_name("d");
        d.backward();
        c.zero_grad();
        let steps = c.backward_with_trace();
        assert!(matches!(
            to_json(&d, "g", Stage::Backward(&steps)),
            Err(SnapshotError::Inconsistent(id)) if id == "d"
        ));
    }
}
