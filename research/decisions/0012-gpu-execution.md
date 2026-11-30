## 0012: Native GPU compute and a bounded single-precision tensor boundary

- **Status:** Accepted within the Part VI teaching scope
- **Date:** 2026-11-30
- **Release:** Part VI

### Context

Part VI teaches the stages of scheduling, data transfer, shader evaluation and observation. The existing CPU tensor implementation is a view-aware double-precision correctness reference. The archived shader probe reproduces several runtime behaviors on Apple M3 Metal that make shader-side NaN detection and unbounded expressions unsuitable as the teaching backend's numeric policy.

### Decision

Use headless wgpu and WGSL with the native Metal backend for this milestone. Use pollster for one-future initialization from a synchronous application. Make upload and readback explicit, convert logical elements to compact row-major binary32, reject non-finite or excessive host inputs, and carry conservative arithmetic magnitudes. Use a nonpositive exponential in the tanh formula. Keep resident buffers private and scoped to their creating device. The logical element cap is $2^{20}$, the upload magnitude cap is $2^{100}$ and the operand guard for add, multiply, sum and matrix multiplication is $2^{49}$. An accepted output can carry a larger magnitude estimate than any later arithmetic operand may have. The explicit error makes the tradeoff visible.

Start with one guarded invocation per map output, then add group-local reduction and tiled matrix multiplication using uniform barriers. Verify the GPU path separately on suitable hardware. Report host end-to-end and resident timing boundaries separately.

### Alternatives

| Alternative | Tradeoff |
| --- | --- |
| Direct Metal or another native API | More control and separate platform-specific host and shader obligations |
| Enable and claim other wgpu backends now | Requires compatible hardware, drivers and dedicated numerical and execution verification |
| Introduce a shared backend trait | Would commit to a cross-device shape, precision and failure contract before its requirements are established |
| Validate in the shader | WGSL does not require runtime NaN and infinity propagation under finite-math assumptions |
| General-purpose async runtime | Supports broader scheduling and I/O than this synchronous CLI uses |
| Host wait between each reduction pass | Adds round trips that are unnecessary when dependent commands share a queue |

### Consequences

The learner sees the transfer and device boundaries and can compare values without treating the CPU and GPU paths as equivalent-precision hardware benchmarks. Supported shapes, logical sizes and magnitudes are deliberately bounded. Additional backends, differentiation on the GPU and a shared training/backend interface require further milestones.
