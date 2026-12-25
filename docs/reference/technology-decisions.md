# Technology Decisions

Every technology the course uses or has considered, its status, and the reason. The PRD requires that nothing be adopted before the course explains why it is needed. The full reasoning for adopted choices is in the [decision records](/architecture/decisions).

## Adopted

| Technology | Used for | Why | Record |
| --- | --- | --- | --- |
| Rust (stable, edition 2024) | The engine | The project’s language. The course records the toolchain used for verification. | [0001](/architecture/decisions#_0001-workspace-layout-and-initial-crate-set) |
| Rust standard library only | `deriva-core` | Finite differences need only `f64` arithmetic | [0002](/architecture/decisions#_0002-numerical-differentiation-api) |
| VitePress 1.6.4, Vue 3.5.45 | Course website and interactive components | Markdown-first static site with Vue components | [0003](/architecture/decisions#_0003-documentation-and-visualization-stack) |
| `markdown-it-mathjax3` 4.3.2 | Mathematical notation rendered at build time | VitePress 1.6.4 uses it when Markdown math support is enabled | [0003](/architecture/decisions#_0003-documentation-and-visualization-stack) |
| Hand-written SVG | Visual laboratory plots | A curve, three lines and two points need no charting library | [0003](/architecture/decisions#_0003-documentation-and-visualization-stack) |
| Node's built-in test runner | Visualization maths tests | No test framework dependency needed | [0003](/architecture/decisions#_0003-documentation-and-visualization-stack) |
| Contour tracing (marching squares) and a seeded generator (Mulberry32) | Visual laboratory only: contour lines; repeatable playground runs | Short enough to write by hand; no dependency | No decision record; see the [Visual Lab](/visual-lab/) instruments |
| Rayon 1.12.0 | Reusable CPU worker pools and parallel iterators | Introduced after scoped-thread ownership and numerical references | [0011](/architecture/decisions#_0011-inspectable-cpu-kernels-and-controlled-parallel-comparisons) |
| Criterion 0.7.0 (dev-only, defaults disabled) | Repeated benchmark sampling and analysis | Timing boundaries, setup costs and uncertainty remain explicit | [0011](/architecture/decisions#_0011-inspectable-cpu-kernels-and-controlled-parallel-comparisons) |

## Considered and not adopted (yet)

| Technology | Would provide | Status | When to revisit |
| --- | --- | --- | --- |
| `thiserror` | Generated error boilerplate | Not needed: about 20 lines written by hand, which also teaches what the macro generates | If error types multiply |
| `approx` | Float comparison macros | Not needed: `(a - b).abs() < tol` is clearer while learning | — |
| `proptest` | Property-based testing | Not adopted in Part III: a small seeded generator covers small shapes | If shape bugs escape the seeded tests |
| `num-traits` | Code generic over `f32`/`f64` | Deferred. Part VII uses explicit CPU and Metal precision boundaries | A later generic precision experiment |
| Mermaid | Static diagrams in docs | Not adopted: Part VI's static diagrams are hand-written inline SVG | If diagrams become frequent enough to justify a renderer |
| `ndarray` | Multidimensional arrays | Not adopted: building the tensor is the goal of Part III | For application code outside the course |
| BLAS | Optimized linear algebra | Not linked in Part V; safe inspectable methods teach the mechanisms first | A separately controlled native-library comparison |
| CUDA ecosystem | NVIDIA GPU computing | Discussed in Part VI | A separate NVIDIA implementation and hardware verification |
| VitePress 2 | Newer site generator | Waiting: alpha when this was decided | When stable |

## Part II decisions

Adopted: Rust standard library only for `deriva-autograd`; `deriva-core` as a dev-dependency (gradient checks).

| Technology | Would provide | Status | When to revisit |
| --- | --- | --- | --- |
| `serde` + `serde_json` | JSON reading and writing | Not adopted: one small write-only format | If the engine must read snapshots |
| Arena / tape | Contiguous nodes, free ordering | Not adopted for Part II (decision record) | Part III |
| `rand` | Better randomness | Not adopted: a one-line seeded generator is deterministic | Part IV initialisation |
| `proptest` | Random expressions | Deferred | Tensor autograd |

## Part III decisions

| Technology | Status | Reason |
| --- | --- | --- |
| Standard library only | Adopted for `deriva-tensor` | No dependency was needed; `deriva-core` is a dev-dependency |
| `ndarray` | Not adopted | Building the array is the goal; right for applications |
| BLAS | Discussed in Part V | No native BLAS dependency was added. |
| `proptest`, `rand` | Not adopted | A small seeded generator covers small shapes |
| Criterion | Deferred to Part V | Measured differences were large enough for `Instant` |

## Part IV decisions

| Technology or design | Status | Reason and limits |
| --- | --- | --- |
| `deriva-tensor` | Local dependency of `deriva-nn` | Reuse verified tensor values, broadcasting, matrix products and reverse-mode rules; no second neural-network graph |
| `deriva-core` | Test-only local dependency | Finite-difference gradient checking from Part I; no application-time numerical dependency |
| Standard-library traits, boxes and enums | Adopted | `Layer` permits custom layer implementations; boxed trait objects own heterogeneous sequences; activation enum keeps fixed rules explicit |
| Explicit small seeded generator | Adopted for teaching | Exposes state and repeatability without another crate; finite-bit shuffle has small bias, normal samples depend on platform transcendental arithmetic; use a maintained RNG for stronger sampling requirements |
| `rand`, neural-network libraries, dataset downloads | Not introduced | This bounded synthetic-data milestone can teach the mechanisms directly; adding a production sampler or real dataset needs a separate justification |
| Plain tensor optimizer state | Adopted | First-order updates do not retain differentiation graphs through training history; higher-order optimization remains future work |
| Stable shifted log probabilities | Adopted | Reuses existing differentiable operations with a constant row shift, rejects non-finite shifted logits and checks against finite differences |

## Part V decisions

| Choice | Why here | Alternatives and cost | Source lesson |
| --- | --- | --- | --- |
| Safe Rust sequential references before parallel variants | Keep arithmetic, logical layout and errors inspectable | Raw pointer kernels and direct SIMD introduce safety/target dispatch obligations before correctness | [CPU kernels](/course/part-5/theory/01-how-a-cpu-works#rust-kernels) |
| Standard-library scoped threads as a teaching stage | Explain borrowing and joins without a scheduler dependency | Ordinary spawned threads require sufficient owned/shared lifetimes; per-call scopes pay startup | [Threads](/course/part-5/theory/02-cores-and-threads#scoped-threads) |
| Exact Rayon `=1.12.0` | Persistent work-stealing pools and safe parallel iterators | Manual pools require queue/shutdown machinery; async executors solve a different problem | [Rayon](/course/part-5/theory/10-rayon#work-stealing) |
| Exact Criterion `=0.7.0`, dev-only, defaults disabled | Repeated statistical timing with explicit configurations; avoids optional plotters and harness statistical Rayon use | One-shot timers miss variability; a custom harness must implement repetition and analysis honestly | [Benchmarking](/workshop/benchmarking#criterion) |
| Fixed chunk and combine tree | Keep numerical grouping independent of worker count | Scheduler-defined float reductions can change rounding; exact accumulators add complexity and different costs | [Reductions](/course/part-5/theory/07-data-parallelism#reductions) |
| No native BLAS link or explicit SIMD intrinsics | Expose packing, tiles and ownership using safe portable source | Native libraries add linking/thread policies; explicit intrinsics add target/safety rules | [BLAS](/course/part-5/theory/11-blas#blas-levels), [SIMD](/course/part-5/theory/05-simd#alternatives) |
| Teaching constants are policies | Chunk 4096, map threshold 65536, matmul work threshold 64³, MR4/NR8/MC64/KC256 make experiments explicit | None is a universally tuned crossover or measured cache specification | [Grain size](/course/part-5/theory/08-work-partitioning#grain-size) |

## Part VI decisions

| Choice | Why here | Alternatives and cost | Lesson |
| --- | --- | --- | --- |
| wgpu `=30.0.2`, native Metal and WGSL | Use a safe Rust compute interface and reproduce the numerical investigation on its measured backend | Raw Metal, Vulkan and CUDA expose platform-specific interfaces and different deployment costs | [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#wgpu-stack) |
| pollster `=1.0.1` | Drive adapter and device initialization from a small synchronous CLI | Propagating async or using a full executor suits concurrent host applications | [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#rust-async) |
| Explicit resident `f32` tensor and checked CPU transfer | Preserve the existing CPU tensor API and make conversion, device binding and numerical guards visible | A common device interface would first need shared layout, precision and error policy | [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors) |
| Bounded arithmetic and stable tanh | WGSL permits finite-math assumptions. The host rejects non-finite inputs before packing and reserves arithmetic headroom. | In-shader NaN detection cannot replace host validation. Broader domain support needs separate numerical evidence. | [GPU Kernels](/course/part-6/theory/06-gpu-kernels#range-validation) |
| Native staging buffer with callback and poll | A synchronous readback keeps CPU ownership and the completion event observable | Reused pools or an async service API require additional lifetime and completion machinery | [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#host-synchronization) |

## Part VII decisions

| Choice | Why here | Alternatives and cost | Lesson |
| --- | --- | --- | --- |
| Forward backend with an associated value type | Keep CPU and Metal representations private while sharing a graph executor | An erased common value type would move representation checks to runtime | [Execution Engines](/course/part-7/theory/01-execution-engines#dispatch-in-rust) |
| Matmul kernel capture on CPU autograd nodes | Apply the chosen f64 routine to the forward and both backward products | A device-aware gradient system would require placement and precision contracts for saved values and gradients | [Kernel Selection](/course/part-7/theory/06-kernel-selection#training-kernel) |
| Versioned model-only bytes | Save finite f64 parameters and model description for inference and fresh training | Full optimizer checkpoints need more versioned state and continuity tests | [Serialization](/course/part-7/theory/08-serialization#model-only) |

Candidates are not commitments. Each will get its own theory section explaining what it does, how it works, what it costs and what the alternatives are, before any lesson depends on it.
