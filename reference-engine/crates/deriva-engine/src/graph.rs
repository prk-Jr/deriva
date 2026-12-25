//! Ordered forward graphs and structure validation.

use std::{error::Error, fmt};

use deriva_tensor::Tensor;

use crate::backend::{ForwardBackend, ForwardError};

/// One instruction in an ordered graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// The host input at this argument index.
    Input(usize),
    /// Sum of the two named predecessor values.
    Add(usize, usize),
    /// Element-wise product of the named predecessor values.
    Mul(usize, usize),
    /// Rectification of one predecessor.
    Relu(usize),
    /// Matrix product of a left predecessor and a right predecessor.
    MatMul(usize, usize),
}

impl Op {
    pub(crate) fn operands(self) -> impl Iterator<Item = usize> {
        match self {
            Self::Input(_) => [None, None],
            Self::Relu(x) => [Some(x), None],
            Self::Add(a, b) | Self::Mul(a, b) | Self::MatMul(a, b) => [Some(a), Some(b)],
        }
        .into_iter()
        .flatten()
    }
}

/// Why a graph could not be built or executed.
#[derive(Debug)]
pub enum GraphError {
    /// The requested result index is outside the instruction list.
    BadOutput(usize),
    /// An operand is not a strict predecessor.
    BadOperand {
        /// The index being validated.
        node: usize,
        /// The referenced operand.
        operand: usize,
    },
    /// An input instruction names a missing host argument.
    MissingInput(usize),
    /// The selected backend returned a failure.
    Backend(ForwardError),
}

impl From<ForwardError> for GraphError {
    fn from(error: ForwardError) -> Self {
        Self::Backend(error)
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadOutput(i) => write!(f, "no graph output at index {i}"),
            Self::BadOperand { node, operand } => {
                write!(
                    f,
                    "node {node} must reference an earlier node, got {operand}"
                )
            }
            Self::MissingInput(i) => write!(f, "no host input at index {i}"),
            Self::Backend(e) => e.fmt(f),
        }
    }
}

impl Error for GraphError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Backend(e) => Some(e),
            _ => None,
        }
    }
}

/// A validated, forward-only sequence with one selected result.
pub struct Graph {
    pub(crate) nodes: Vec<Op>,
    pub(crate) output: usize,
}

impl Graph {
    /// Validates the result and the predecessor rule.
    ///
    /// # Errors
    ///
    /// A selected result must exist and an operand must precede its user.
    pub fn new(nodes: Vec<Op>, output: usize) -> Result<Self, GraphError> {
        if output >= nodes.len() {
            return Err(GraphError::BadOutput(output));
        }
        for (node, op) in nodes.iter().enumerate() {
            for operand in op.operands() {
                if operand >= node {
                    return Err(GraphError::BadOperand { node, operand });
                }
            }
        }
        Ok(Self { nodes, output })
    }

    /// Executes every instruction in index order and retains all its results.
    ///
    /// # Errors
    ///
    /// An input can be absent or the backend can reject an operation.
    pub fn execute<B: ForwardBackend>(
        &self,
        backend: &mut B,
        inputs: &[Tensor],
    ) -> Result<Tensor, GraphError> {
        let mut values = Vec::with_capacity(self.nodes.len());
        for &op in &self.nodes {
            let next = evaluate(backend, inputs, op, |i| &values[i])?;
            values.push(next);
        }
        Ok(backend.finish(values.swap_remove(self.output))?)
    }
}

pub(crate) fn evaluate<'a, B: ForwardBackend>(
    backend: &mut B,
    inputs: &[Tensor],
    op: Op,
    value: impl Fn(usize) -> &'a B::Value,
) -> Result<B::Value, GraphError>
where
    B::Value: 'a,
{
    Ok(match op {
        Op::Input(i) => backend.load(inputs.get(i).ok_or(GraphError::MissingInput(i))?)?,
        Op::Add(a, b) => backend.add(value(a), value(b))?,
        Op::Mul(a, b) => backend.mul(value(a), value(b))?,
        Op::Relu(x) => backend.relu(value(x))?,
        Op::MatMul(a, b) => backend.matmul(value(a), value(b))?,
    })
}
