//! Last-use release and logical live-value accounting.

use deriva_tensor::Tensor;

use crate::backend::ForwardBackend;
use crate::graph::{Graph, GraphError, evaluate};

/// Measurements of this execution's owned result handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStats {
    /// Largest number of occupied slots after inserting a result and before
    /// releasing exhausted operands. This is not a byte or allocator metric.
    pub peak_live_values: usize,
}

impl Graph {
    /// Executes in index order and releases values after their last consumer.
    ///
    /// # Errors
    ///
    /// An input can be absent or the backend can reject an operation.
    pub fn execute_planned<B: ForwardBackend>(
        &self,
        backend: &mut B,
        inputs: &[Tensor],
    ) -> Result<(Tensor, MemoryStats), GraphError> {
        let mut remaining = self.use_counts();
        remaining[self.output] += 1; // one additional lease until finish
        let mut slots: Vec<Option<B::Value>> = (0..self.nodes.len()).map(|_| None).collect();
        let (mut live, mut peak) = (0, 0);
        for (i, &op) in self.nodes.iter().enumerate() {
            let next = evaluate(backend, inputs, op, |id| {
                slots[id].as_ref().expect("an unread operand is still live")
            })?;
            slots[i] = Some(next);
            live += 1;
            peak = peak.max(live);
            for used in op.operands() {
                remaining[used] -= 1;
                if remaining[used] == 0 {
                    drop(slots[used].take());
                    live -= 1;
                }
            }
            if remaining[i] == 0 {
                drop(slots[i].take());
                live -= 1;
            }
        }
        let output = slots[self.output]
            .take()
            .expect("the selected output has a lease");
        Ok((
            backend.finish(output)?,
            MemoryStats {
                peak_live_values: peak,
            },
        ))
    }
}
