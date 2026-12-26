//! Last-use plans and logical live-value accounting.

use std::{cell::Cell, rc::Rc};

use deriva_engine::{
    CpuBackend,
    backend::{ForwardBackend, ForwardError},
    graph::{Graph, Op},
};
use deriva_gpu::Gpu;
use deriva_tensor::Tensor;

#[test]
fn chain_drops_previous_values_only_after_consumer_finishes() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Relu(0),
            Op::Relu(1),
            Op::Relu(2),
            Op::Relu(3),
        ],
        4,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0])];
    let (got, stats) = g
        .execute_planned(&mut CpuBackend::Reference, &inputs)
        .unwrap();
    assert_eq!(got.to_vec(), [0.0, 2.0]);
    assert_eq!(stats.peak_live_values, 2);
}

#[test]
fn repeated_operands_and_old_output_are_kept() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Add(2, 2),
            Op::Relu(3),
            Op::Relu(4),
        ],
        0,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-2.0, 3.0]), Tensor::vector(&[0.5, 2.0])];
    let (got, stats) = g
        .execute_planned(&mut CpuBackend::Reference, &inputs)
        .unwrap();
    assert_eq!(got.to_vec(), [-2.0, 3.0]);
    assert_eq!(stats.peak_live_values, 3);
}

#[test]
fn unused_results_are_dropped_and_unused_errors_are_kept() {
    let g = Graph::new(vec![Op::Input(0), Op::Relu(0), Op::Relu(0), Op::Relu(0)], 0).unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0])];
    let mut measured = Metered::default();
    let (got, stats) = g.execute_planned(&mut measured, &inputs).unwrap();
    assert_eq!(got.to_vec(), [-1.0, 2.0]);
    assert_eq!(stats.peak_live_values, 2);
    assert_eq!(measured.0.peak.get(), 2);
    assert_eq!(measured.0.live.get(), 0);
    let g = Graph::new(vec![Op::Input(0), Op::MatMul(0, 0)], 0).unwrap();
    assert!(
        g.execute_planned(&mut CpuBackend::Reference, &inputs)
            .is_err()
    );
}

#[test]
#[ignore = "requires a GPU adapter (Metal, Vulkan or DX12); run the documented hardware command"]
fn metal_last_use_preserves_public_gpu_result() {
    let g = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::MatMul(0, 1),
            Op::Add(2, 1),
            Op::Mul(3, 0),
            Op::Relu(4),
        ],
        5,
    )
    .unwrap();
    let inputs = [
        Tensor::from_vec(vec![0.1, -0.5, 0.125, 0.875], &[2, 2]).unwrap(),
        Tensor::from_vec(vec![0.2, 0.75, -0.25, -0.375], &[2, 2]).unwrap(),
    ];
    let mut gpu = Gpu::new().expect("a physical GPU adapter is required");
    let (got, stats) = g.execute_planned(&mut gpu, &inputs).unwrap();
    let cpu = g.execute(&mut CpuBackend::Reference, &inputs).unwrap();
    assert_eq!(stats.peak_live_values, 4);
    assert_eq!(got.shape(), cpu.shape());
    for (got, want) in got.iter().zip(cpu.iter()) {
        assert!((got - want).abs() <= 2.0e-6, "{got} differs from {want}");
    }
}

#[derive(Default)]
struct Meter {
    live: Cell<usize>,
    peak: Cell<usize>,
}

#[derive(Default)]
struct Metered(Rc<Meter>);

struct Held {
    tensor: Tensor,
    meter: Rc<Meter>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.meter.live.set(self.meter.live.get() - 1);
    }
}

impl Metered {
    fn hold(&self, tensor: Tensor) -> Held {
        let next = self.0.live.get() + 1;
        self.0.live.set(next);
        self.0.peak.set(self.0.peak.get().max(next));
        Held {
            tensor,
            meter: Rc::clone(&self.0),
        }
    }
}

impl ForwardBackend for Metered {
    type Value = Held;

    fn load(&mut self, host: &Tensor) -> Result<Held, ForwardError> {
        Ok(self.hold(host.clone()))
    }

    fn finish(&mut self, value: Held) -> Result<Tensor, ForwardError> {
        Ok(value.tensor.clone())
    }

    fn add(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .add(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn mul(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .mul(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn relu(&mut self, x: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .relu(&x.tensor)
            .map(|tensor| self.hold(tensor))
    }

    fn matmul(&mut self, a: &Held, b: &Held) -> Result<Held, ForwardError> {
        CpuBackend::Reference
            .matmul(&a.tensor, &b.tensor)
            .map(|tensor| self.hold(tensor))
    }
}

#[test]
fn actual_handle_drops_match_slot_bookkeeping() {
    let graph = Graph::new(
        vec![
            Op::Input(0),
            Op::Input(1),
            Op::Mul(0, 1),
            Op::Relu(0),
            Op::Add(2, 2),
            Op::Relu(4),
            Op::Relu(5),
        ],
        6,
    )
    .unwrap();
    let inputs = [Tensor::vector(&[-1.0, 2.0]), Tensor::vector(&[2.0, 3.0])];
    let mut backend = Metered::default();
    let (value, stats) = graph.execute_planned(&mut backend, &inputs).unwrap();
    assert_eq!(value.to_vec(), [0.0, 12.0]);
    assert_eq!(stats.peak_live_values, 3);
    assert_eq!(backend.0.peak.get(), 3);
    assert_eq!(backend.0.live.get(), 0);
}
