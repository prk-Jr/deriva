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
| `clap` | Generated argument parsing, help text, typo suggestions, shell completions | Not adopted in Part XI: a standard-library parser (`args.rs`, 519 lines, about 400 of code) covers 8 subcommands, and every rule has a test ([Command-Line Programs §8](/course/part-11/theory/02-command-line-programs#clap)) | If the program grows many more options, or needs completions |
| `csv` | Full RFC 4180 reading (quoting), streaming, Serde rows | Not adopted: tables are small unquoted numbers with a label; quotes are refused with a clear error ([Loading Data](/course/part-11/implementation/01-loading-data#l1-why-not-csv)) | If quoted fields or files larger than memory are needed |
| `serde` with `bincode` (or similar) | Derived binary serialization | Not adopted: earlier crates' types do not derive it, the layout is documented by hand, and validation would still be written ([Saving and Loading Models, step 2](/course/part-11/implementation/02-saving-and-loading-models#l2-archive)) | If many more model kinds or fields appear |
| A checksum (CRC-32) in model files | Detection of accidental corruption that keeps sizes valid | Not adopted ([File Formats and Versioning §5](/course/part-11/theory/03-file-formats-and-versioning#untrusted)) | Together with a format version 2 |
| Cargo features in the umbrella crate | Optional parts, such as building without the GPU | Not adopted: the engine, needed for model files, always depends on the GPU crate | If the engine is split |
| A public custom-operation trait in `deriva-tensor` | Operations added by other crates without reprinting the tensor files | Not adopted in Part XII. The closed `Op` enum keeps every rule in one exhaustive `match` ([Theory 1 §1](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-why)) | If later parts need many more operations |
| Rate setters on Part IV's optimizers | Bit-exact scheduled rates | Not adopted. They would reprint three Part IV files, and step rescaling is exact up to rounding ([Theory 2 §4](/course/part-12/theory/02-learning-rate-schedules#t2-rescale)) | If an optimizer's state comes to depend on its rate |
| Storing running statistics in model files | Saving batch-normalized models with `deriva-io` | Not adopted. Part XI's format stores parameters only ([Theory 5 §8](/course/part-12/theory/05-batch-normalization#t5-state)) | Together with a model-file format version 2 |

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

## Part IX decisions

| Choice | Why here | Alternatives and cost | Lesson |
| --- | --- | --- | --- |
| New crate `deriva-vision`, no existing crate or lesson changed | Depends on `deriva-tensor` and `deriva-nn` (`deriva-core` for tests only); dense-layer users do not compile convolution code | Adding the layers to `deriva-nn` would avoid a crate, but Part IV's lessons would no longer describe all of it; an image or array library would bring ready-made convolution routines | [Patches as a Matrix](/course/part-9/implementation/01-patches-as-a-matrix#patches-step-manifest), [0022](/architecture/decisions#_0022-build-convolution-from-constant-selection-matrices-without-new-autograd-operations) |
| No new autograd operation: patches by a constant selection matrix | Every step is `matmul`, `reshape`, `transpose` or `try_add`, so every gradient comes from Part III's verified rules | A convolution operation, or gather/scatter (im2col by copying), changes the engine and needs new backward rules. Cost: $S$ has $HW \cdot P k^2$ entries; measured 4 to 97 times slower than a copying loop for sides 8 to 32, about 181 GB for $224 \times 224$; a discarded gradient for $S$ | [Convolution as Matrix Multiplication §6](/course/part-9/theory/04-convolution-as-matrix-multiplication#cost), [Backpropagation Through Convolution §5](/course/part-9/theory/05-backpropagation-through-convolution#no-new-op), [0022](/architecture/decisions#_0022-build-convolution-from-constant-selection-matrices-without-new-autograd-operations) |
| One selection matrix for every channel, channels-first rows | `reshape([B·C, H·W])` puts each channel in its own row without copying | A matrix over all channels is $C^2$ times larger; channels-last rows would need a transpose and a copy in every layer | [Images as Tensors §2](/course/part-9/theory/01-images-as-tensors#layout), [Convolution as Matrix Multiplication §3](/course/part-9/theory/04-convolution-as-matrix-multiplication#shared-selection) |
| Rank-2 batches and Part IV's `Layer` contract | `Sequential`, the losses, `fit` and the optimizers work unchanged | Rank-4 `[B, C, H, W]` tensors would be rejected by `Linear`, `cross_entropy` and `Dataset` | [Images as Tensors §2](/course/part-9/theory/01-images-as-tensors#layout) |
| Average pooling, not max pooling | One constant matrix, so the network stays a composition of verified linear operations and `relu`; a simplicity choice with no accuracy claim | Max pooling needs a data-dependent mask; the checkpoint builds it from existing operations | [Pooling and CNN Architecture §2](/course/part-9/theory/06-pooling-and-cnn-architecture#max-pooling), [0022](/architecture/decisions#_0022-build-convolution-from-constant-selection-matrices-without-new-autograd-operations) |
| Seeded synthetic $8 \times 8$ shape images | Generated in code: no download, no licence, and shape positions controlled for the unseen-position test | A real image dataset needs a download, a file format and a licence, and does not control positions | [Synthetic Shape Images](/course/part-9/implementation/04-synthetic-shape-images), [0022](/architecture/decisions#_0022-build-convolution-from-constant-selection-matrices-without-new-autograd-operations) |
| No standardization in the capstone | Per-pixel scaling would give the same ink different values at different positions | Part IV's `Standardizer` would also divide the unseen columns by the small spread they had in training | [Pooling and CNN Architecture §5](/course/part-9/theory/06-pooling-and-cnn-architecture#fair-comparison) |

## Part X decisions

| Choice | Why here | Alternatives and cost | Lesson |
| --- | --- | --- | --- |
| New crate `deriva-attention`, no new differentiable operation | Part III's tested backward rules stay the only differentiation code; every layer is gradient-checkable; `deriva-tensor` and `deriva-nn` are unchanged | Gather/scatter-add, `sqrt`, concatenation or 3-D products would change an earlier crate and add backward rules to verify; the cost is extra multiplications by zero and extra graph nodes | [Embeddings](/course/part-10/theory/02-embeddings#decision), [0021](/architecture/decisions#_0021-attention-and-transformers-from-existing-operations-part-x) |
| One-hot embeddings (`select_rows`) | The gradient is the existing, gradient-checked matmul rule; the same function selects scored rows of the logits | A gather costs $Td$ copies against $TVd$ multiply-adds (61,440 per sequence in the language model, against 327,680 for its block) | [Embeddings §4](/course/part-10/theory/02-embeddings#cost) |
| Softmax shift by a detached row maximum | Shift invariance makes the gradient exact with the maximum held constant, and the maximum's missing derivative at ties is never needed | — | [Softmax Stability and Masking §2](/course/part-10/theory/04-softmax-stability-and-masking#constant-shift) |
| Masking by multiplying before and after `exp` | No infinities and no magic constant; masked weights and gradients are exactly 0; a row with nothing allowed is an error | Additive $-\infty$ gives NaN for an empty row and risks $0 \cdot \infty$; $-10^9$ fails silently for large scores; masking only after `exp` gives NaN for large masked scores | [Softmax Stability and Masking §5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods), [0021](/architecture/decisions#_0021-attention-and-transformers-from-existing-operations-part-x) |
| Sinusoidal position codes, switchable | No parameters and no length limit, exact testable identities, a constant in the graph, and `positions: false` for experiments | Learned position tables need a maximum length and parameters; kept as an experiment. Cost: a fixed code, and last bits from the platform's `powf`, `sin` and `cos` | [Positional Information §7](/course/part-10/theory/05-positional-information#decision), [Experiments](/course/part-10/practice/experiments#learned-positions), [0021](/architecture/decisions#_0021-attention-and-transformers-from-existing-operations-part-x) |
| Square root from `exp` and `ln` | `Var` has no square root; the composition's gradient is $-\tfrac12 u^{-3/2}$ from existing rules | Two transcendental functions per row instead of one correctly rounded `sqrt`; agrees with the direct formula to $10^{-14}$ in the test | [The Transformer Block §4](/course/part-10/theory/06-the-transformer-block#sqrt) |
| Multi-head attention by adding projected heads | `Var` has no concatenation; the sum is the same function with the same parameters | — | [Attention §5](/course/part-10/theory/03-attention#multi-head) |
| Pre-norm blocks | The residual path stays a plain sum; Xiong et al. report it trains without learning-rate warm-up | Post-norm is harder to train without warm-up | [The Transformer Block §7](/course/part-10/theory/06-the-transformer-block#pre-norm), [0021](/architecture/decisions#_0021-attention-and-transformers-from-existing-operations-part-x) |
| One sequence at a time, gradients accumulated | Part III's matrix product is two-dimensional; no 3-D tensors needed | Slower than a batched product, with one graph per sequence; Part IV's `fit` shuffles rows of one matrix, while an example here is a whole sequence | [Training Language Models §2](/course/part-10/theory/07-training-language-models#batches), [0021](/architecture/decisions#_0021-attention-and-transformers-from-existing-operations-part-x) |
| Character tokens | A tiny printable vocabulary (60 characters) and no tokenizer to train or explain | Sequences are longer, and attention's cost grows with the square of the length | [Sequences and Tokens §3](/course/part-10/theory/01-sequences-and-tokens#choosing-tokens) |
| Public-domain text: an excerpt of the Declaration of Independence | Published in 1776; the Cornell University Library chart lists works published in the United States before 1931 as in the public domain | The excerpt stops before the final grievance, which contains a slur, and before the closing paragraphs; a shorter file also trains faster | [A Character Language Model](/course/part-10/implementation/05-character-language-model#lm-text) |

Candidates are not commitments. Each will get its own theory section explaining what it does, how it works, what it costs and what the alternatives are, before any lesson depends on it.
