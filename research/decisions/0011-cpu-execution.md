## 0011: Inspectable CPU kernels and controlled parallel comparisons

- **Status:** Accepted within the Part V teaching scope
- **Date:** 2026-11-30
- **Release:** Part V

### Context

Parts III and IV supply immutable `f64` tensors and a single-threaded autograd graph. Part V must explain CPU execution and measure parallel alternatives without adding engine crates to the course repository or silently changing earlier numerical/autograd behavior.

### Decision

The lessons create `deriva-cpu` depending on the existing `deriva-tensor` API. Slice kernels isolate reusable buffers from allocating tensor wrappers. Wrappers preserve logical input order by materializing views when needed. Standard-library scoped threads teach borrowing, disjoint mutable slices and joins; exact Rayon `=1.12.0` then supplies reusable pools and indexed data-parallel operations. Only plain immutable tensors cross thread boundaries; this milestone does not parallelize or replace the autograd graph.

Sequential and parallel reductions share fixed chunk boundaries and the same pairwise chunk/final-combine algorithm. Arithmetic grouping is independent of worker count for a fixed input/build/platform. Closure equivalence requires pure deterministic callables in addition to `Fn + Sync`. Public empty mean/maximum are errors and empty sum is zero. Maximum propagates NaN classification and preserves the first equal value, including a signed-zero tie, using ordered partials. No NaN-payload identity or universal cross-platform bit guarantee is promised.

Six rank-two matrix methods vary loop order, blocking, packing and row parallelism while retaining increasing shared-depth additions into each valid output. Packed tiles have explicit padding, remainder writeback and checked storage arithmetic. Safe scalar source permits compiler optimization without claiming that particular SIMD instructions ran. No BLAS linkage, unsafe code, explicit vector intrinsics or fast-math changes are introduced.

Exact Criterion `=0.7.0` is a dev-only dependency with defaults disabled. Benchmark reports distinguish reusable slice kernels, allocating wrappers, fixed-tree sums, end-to-end matrix calls and separate packing costs. Controlled repeated measurements record machine/toolchain, settings and spread. Fixed thresholds and tile sizes remain teaching policies, not universal speed claims.

### Alternatives considered

| Alternative | Why not in this milestone |
| --- | --- |
| Parallel mutation of shared graph gradients | Requires a separate synchronization and graph-execution design |
| One locked output or shared floating total | Adds contention and schedule-dependent arithmetic where disjoint outputs/private partials suffice |
| Scheduler-defined floating reduction | Does not preserve the reference tree across worker choices |
| Hand-written persistent worker pool | Queue management and shutdown distract from numerical partitioning |
| Native BLAS | Adds linking, backend selection and nested-thread policy before mechanisms are understood |
| Explicit SIMD and target-specific intrinsics | Adds feature dispatch and safety obligations; safe loops remain inspectable |
| Universal tuned dispatch constants | Not established by one workload on one machine |

### Consequences

The learner can compare independently testable execution strategies and understand the boundary between language safety, numerical policy and measured performance. Allocation, materialization, packing and fixed final combines remain visible costs. Results are CPU-only `f64`; this crate is not yet a backend integrated into the neural-network training path. GPU execution and engine/backend integration remain later milestones. Prior owner-pending decisions are unchanged.
