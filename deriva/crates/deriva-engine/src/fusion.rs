//! A local CPU loop fusion that preserves the original two rounding points.

use deriva_tensor::Tensor;

use crate::backend::{CpuBackend, ForwardError, same_shape};
use crate::graph::{Graph, GraphError, Op, evaluate};

#[derive(Clone, Copy)]
struct Pair {
    product_inputs: (usize, usize),
    residual: usize,
    product_first: bool,
}

impl Graph {
    pub(crate) fn use_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.nodes.len()];
        for &op in &self.nodes {
            for operand in op.operands() {
                counts[operand] += 1;
            }
        }
        counts
    }

    fn pair_at(&self, i: usize, counts: &[usize]) -> Option<Pair> {
        let Op::Mul(a, b) = self.nodes[i] else {
            return None;
        };
        if counts[i] != 1 || i == self.output {
            return None;
        }
        let &Op::Add(left, right) = self.nodes.get(i + 1)? else {
            return None;
        };
        let (residual, product_first) = if left == i {
            (right, true)
        } else if right == i {
            (left, false)
        } else {
            return None;
        };
        Some(Pair {
            product_inputs: (a, b),
            residual,
            product_first,
        })
    }

    /// Counts the adjacent, single-use products eligible for fusion.
    pub fn fusion_count(&self) -> usize {
        let counts = self.use_counts();
        (0..self.nodes.len())
            .filter(|&i| self.pair_at(i, &counts).is_some())
            .count()
    }

    /// Executes the graph on the CPU, fusing eligible multiply-then-add loops.
    ///
    /// # Errors
    ///
    /// Returns the same input and operation errors as ordinary CPU evaluation.
    pub fn execute_fused_cpu(
        &self,
        mut backend: CpuBackend,
        inputs: &[Tensor],
    ) -> Result<Tensor, GraphError> {
        let counts = self.use_counts();
        let mut values: Vec<Option<Tensor>> = Vec::with_capacity(self.nodes.len());
        let mut i = 0;
        while i < self.nodes.len() {
            let value = |id: usize| values[id].as_ref().expect("validated use of a result");
            if let Some(pair) = self.pair_at(i, &counts) {
                let (a, b) = pair.product_inputs;
                let next =
                    multiply_add(value(a), value(b), value(pair.residual), pair.product_first)?;
                values.push(None);
                values.push(Some(next));
                i += 2;
            } else {
                let next = evaluate(&mut backend, inputs, self.nodes[i], value)?;
                values.push(Some(next));
                i += 1;
            }
        }
        Ok(values[self.output]
            .take()
            .expect("the selected output is retained"))
    }
}

fn multiply_add(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    product_first: bool,
) -> Result<Tensor, ForwardError> {
    same_shape(a, b, "forward multiply")?;
    if product_first {
        same_shape(a, c, "forward add")?;
    } else {
        same_shape(c, a, "forward add")?;
    }
    let values = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| {
            let product = x * y;
            let (left, right) = if product_first {
                (product, z)
            } else {
                (z, product)
            };
            left + right
        })
        .collect();
    Tensor::from_vec(values, a.shape()).map_err(ForwardError::Tensor)
}
