---
title: Glossary S–Z
prev:
  text: "Glossary N–R"
  link: /glossary/n-r
next: false
---

# Glossary: S–Z

[All sections](/glossary/) · [A–C](/glossary/a-c) · [D–F](/glossary/d-f) · [G–M](/glossary/g-m) · [N–R](/glossary/n-r) · **S–Z**

### Saddle point

- **Definition.** A critical point that is neither a minimum nor a maximum.
- **Intuition.** A mountain pass.
- **Mathematics.** The origin for $x^2 - y^2$.
- **Related.** [Critical point](/glossary/a-c#critical-point).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Sample

- **Definition.** One collected timing observation, potentially containing many iterations.
- **Intuition.** A batch measurement used by analysis.
- **Mathematics.** Sample count differs from total kernel-call count.
- **Programming.** Criterion can batch iterations to amortize timer overhead.
- **Related.** [Confidence interval](/glossary/a-c#confidence-interval).
- **Introduced in.** [Part V](/workshop/benchmarking#sampling).

### Saturation

- **Definition.** An activation region in which output changes very little as input changes.
- **Intuition.** The function is nearly flat.
- **Mathematics.** Tanh and sigmoid derivatives approach zero in their tails.
- **Programming.** Small local slopes multiply into gradients flowing to earlier layers.
- **Related.** [Vanishing gradient](#vanishing-gradient).
- **Introduced in.** [Part IV theory](/course/part-4/theory/03-activation-functions#saturation).

### Saved tensor

- **Definition.** A value kept from the forward pass because a backward rule needs it.
- **Intuition.** A note to your later self.
- **Programming.** The fields of `Op::Mul(a, b)`.
- **Related.** [Vector-Jacobian product](#vector-jacobian-product).
- **Introduced in.** [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation#graph).

### Scalar

- **Definition.** A single number, as opposed to a vector.
- **Intuition.** One value.
- **Programming.** `f64`.
- **Related.** [Vector](#vector).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Scaled dot-product attention

- **Definition.** Attention whose scores are query-key dot products divided by $\sqrt{d_k}$.
- **Intuition.** The division keeps initial scores near unit size so softmax does not saturate.
- **Related.** [Attention](/glossary/a-c#attention).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#scaling).

### Scatter-add

- **Definition.** The operation that adds slices of one tensor into chosen positions of a zero tensor, accumulating where positions repeat. It is the backward pass of gather.
- **Intuition.** Send each gradient back to the row it was copied from, adding where several copies came from one row.
- **Mathematics.** $\partial L/\partial X_r = \sum_{k: \text{idx}_k = r} G_k$.
- **Programming.** `Tensor::scatter_add(axis, &indices, &shape)`, used by `Op::Gather`'s rule.
- **Related.** [Gather](/glossary/g-m#gather).
- **Introduced in.** [Part XII theory](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather).

### Scoped kernel selection

- **Definition.** A temporary choice of kernel confined to a Rust call scope.
- **Intuition.** Remember the previous choice while evaluating one training call.
- **Programming.** A thread-local cell holds the current pointer. A guard restores its previous value on exit.
- **Related.** [Kernel selection](/glossary/g-m#kernel-selection).
- **Introduced in.** [Part VII theory](/course/part-7/theory/01-execution-engines#kernel-scope).

### Scoped thread

- **Definition.** A thread whose lifetime is bounded by a scope that joins it.
- **Intuition.** A worker allowed to borrow the caller's local buffers.
- **Mathematics.** Borrowed data remains alive through the computation.
- **Programming.** `thread::scope` joins scoped workers before returning.
- **Related.** [Join](/glossary/g-m#join).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#scoped-threads).

### Scratch buffer

- **Definition.** Temporary storage reused while processing jobs.
- **Intuition.** A reusable work area instead of a fresh allocation each item.
- **Mathematics.** Axis lanes or packed panels need temporary values.
- **Programming.** Rayon initialization adapters provide state per work grouping, not stable thread identity.
- **Related.** [Vec](#vec).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#scratch-buffers).

### Secant line

- **Definition.** A straight line through two points of a curve.
- **Mathematics.** Through $(x, f(x))$ and $(x+h, f(x+h))$ it has slope $\frac{f(x+h) - f(x)}{h}$.
- **Related.** [Tangent line](#tangent-line), [forward difference](/glossary/d-f#forward-difference).
- **Introduced in.** [Understanding Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness).

### Second moment

- **Definition.** The expectation of a random variable's square.
- **Intuition.** Measure average squared magnitude without centering first.
- **Mathematics.** $\mathbb E[U^2]=\operatorname{Var}(U)+(\mathbb E[U])^2$.
- **Programming.** Adam tracks squared gradients; ReLU initialization arguments use second moments.
- **Related.** [Variance](#variance).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#variance).

### Seed

- **Definition.** The starting derivative of a sweep.
- **Intuition.** The question being asked.
- **Mathematics.** $\dot a = 1$ or $\bar d = 1$.
- **Related.** [Tangent](#tangent), [Adjoint](/glossary/a-c#adjoint).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Selection matrix

- **Definition.** A constant 0/1 matrix that copies chosen entries of a row into new positions when the row is multiplied by it.
- **Intuition.** A matrix that only moves numbers.
- **Mathematics.** For patches: one row per pixel, one column per window entry per position, a single 1 per column or none for padding.
- **Programming.** `selection_matrix`; stored by `Conv2d` as a `Var::constant`. Grows with the square of the pixel count.
- **Related.** [im2col](/glossary/g-m#im2col), [transposed selection](#transposed-selection).
- **Introduced in.** [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection).

### Self-attention

- **Definition.** Attention in which queries, keys and values all come from the same sequence.
- **Related.** [Attention](/glossary/a-c#attention).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#soft-lookup).

### Semantic versioning

- **Definition.** A versioning scheme MAJOR.MINOR.PATCH in which MAJOR changes for incompatible API changes, MINOR for compatible additions and PATCH for compatible fixes.
- **Intuition.** The version number tells you whether upgrading can break your code.
- **Programming.** Cargo treats the left-most non-zero component as major, so `0.1` → `0.2` is breaking.
- **Related.** [Breaking change](/glossary/a-c#breaking-change).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#semver).

### Send

- **Definition.** A Rust auto trait indicating safe transfer of ownership between threads.
- **Intuition.** Permission for a value to cross a thread boundary.
- **Mathematics.** No numerical determinism follows from the trait.
- **Programming.** The compiler determines it from a type's contents and implementations.
- **Related.** [Sync](#sync).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#thread-safety).

### Sequence

- **Definition.** An ordered list whose order carries meaning, of varying length.
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#sequence).

### Serialization

- **Definition.** Encodes a value using a specified byte representation.
- **Intuition.** Save enough information to rebuild the value later.
- **Programming.** The dense model format uses a version, architecture fields and little-endian f64 parameters.
- **Related.** [Wire format](#wire-format).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#model-only).

### Shader

- **Definition.** A program for GPU execution.
- **Programming.** A compute shader exposes an entry point that processes invocation IDs and resources.
- **Related.** [WGSL](#wgsl), [kernel](/glossary/g-m#kernel).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#wgsl-primitives).

### Shape

- **Definition.** The ordered list of a tensor's axis sizes.
- **Intuition.** The outline of the box.
- **Mathematics.** $(d_0, \dots, d_{r-1})$
- **Programming.** `Tensor::shape`.
- **Related.** [Axis](/glossary/a-c#axis), [rank](/glossary/n-r#rank).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#shape).

### Shift invariance

- **Definition.** Softmax is unchanged when the same constant is added to every score of a row.
- **Mathematics.** $e^{s_j+c}/\sum_me^{s_m+c}=e^{s_j}/\sum_me^{s_m}$.
- **Programming.** Why the row maximum can be subtracted as a `Var::constant`.
- **Related.** [Softmax](#softmax).
- **Introduced in.** [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking#shift).

### Sigmoid

- **Definition.** The smooth function mapping real scores between 0 and 1.
- **Intuition.** Turn one score into a bounded binary probability parameter.
- **Mathematics.** $\sigma(z)=1/(1+e^{-z})$; derivative $\sigma(z)(1-\sigma(z))$.
- **Programming.** Activation::Sigmoid uses a tanh identity; finite tails can round to endpoints.
- **Related.** [Activation function](/glossary/a-c#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/03-activation-functions#saturation).

### Significand

- **Definition.** The part of a floating-point number that holds its significant digits (also called the *mantissa*).
- **Mathematics.** In $1.b_1 b_2 \dots \times 2^e$, the significand is $1.b_1 b_2 \dots$. `f64` has 53 bits of precision for normal values, equivalent to about 16 decimal digits. Fifteen digits are guaranteed to survive decimal-to-binary-to-decimal conversion within the normal range.
- **Related.** [Floating-point number](/glossary/d-f#floating-point-number).
- **Introduced in.** [Numbers Inside a Computer §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary).

### SIMD

- **Definition.** Single instruction, multiple data: one instruction acts on several data lanes.
- **Intuition.** One instruction applies a rule to a group of values.
- **Mathematics.** A hypothetical width-four instruction handles four elements.
- **Programming.** SIMD width is independent of Rayon worker count.
- **Related.** [Lane](/glossary/g-m#lane).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#lanes).

### Simultaneous multithreading

- **Definition.** Hardware support for multiple thread contexts sharing a core's resources.
- **Intuition.** Multiple streams sharing one execution resource.
- **Mathematics.** Two contexts do not imply twice the arithmetic throughput.
- **Programming.** Reported logical parallelism does not uniquely specify core topology.
- **Related.** [Core](/glossary/a-c#core).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#cores).

### Single-consumer intermediate

- **Definition.** A result read by one later operation.
- **Intuition.** Only one operation depends on keeping the temporary available.
- **Programming.** Part VII additionally counts operand occurrences and requires one edge before removing the temporary.
- **Related.** [Use count](#use-count).
- **Introduced in.** [Part VII theory](/course/part-7/theory/04-operator-fusion#single-consumer).

### Sinusoidal positional encoding

- **Definition.** Fixed position codes: column pair $i$ is $(\sin\omega_ip,\cos\omega_ip)$ with $\omega_i=10000^{-2i/d}$.
- **Mathematics.** $\mathrm{PE}(p)\cdot\mathrm{PE}(p+k)=\sum_i\cos\omega_ik$ depends only on $k$.
- **Programming.** `sinusoidal_positions`.
- **Introduced in.** [Positional Information](/course/part-10/theory/05-positional-information#sinusoidal).

### Slice

- **Definition.** A borrowed view of consecutive elements.
- **Intuition.** A window onto a list somebody else owns.
- **Programming.** `&[f64]` and `&mut [f64]`: an address and a length.
- **Related.** [Vec](#vec), [borrow](/glossary/a-c#borrow).
- **Introduced in.** [Gradients](/course/theory/05-gradients#slices).

### Slope

- **Definition.** The steepness of a straight line: rise divided by run, $\frac{y_2 - y_1}{x_2 - x_1}$.
- **Intuition.** How much the output goes up for each step to the right.
- **Related.** [Rate of change](/glossary/n-r#rate-of-change), [derivative](/glossary/d-f#derivative).
- **Introduced in.** [Understanding Derivatives §1](/course/theory/02-derivatives#_1-slope-how-steep-is-a-line).

### Smart pointer

- **Definition.** A type that points to a value and manages its memory.
- **Intuition.** A pointer with responsibilities.
- **Programming.** `Box`, `Rc`, `Weak`.
- **Related.** [Rc](/glossary/n-r#rc), [Box](/glossary/a-c#box).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#ownership).

### Softmax

- **Definition.** A function turning scores into positive numbers that add to 1.
- **Intuition.** Sharing one pie according to scores.
- **Mathematics.** $p_i = e^{z_i}/\sum_j e^{z_j}$
- **Programming.** Subtract the maximum first to avoid overflow.
- **Related.** [Reduction](/glossary/n-r#reduction).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#softmax).

### Software adapter

- **Definition.** An adapter whose graphics API is implemented on the CPU; wgpu reports it as `DeviceType::Cpu`. Mesa's lavapipe, a Vulkan driver, is an example.
- **Intuition.** A GPU-shaped program running on ordinary CPU cores: useful to check that GPU code selects a device and computes correct values without GPU hardware, useless for judging GPU speed.
- **Programming.** The course's Linux CI job runs the opt-in GPU tests on lavapipe.
- **Related.** [Adapter](/glossary/a-c#adapter), [Power preference](/glossary/n-r#power-preference).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#portability).

### Spacing

- **Definition.** The gap between a floating-point number and the next representable one. Also called the *ulp* (unit in the last place).
- **Intuition.** The resolution of the number line near a value.
- **Mathematics.** For normal numbers, spacing scales in steps as the magnitude crosses powers of two: about $2.2 \times 10^{-16}$ near 1, and about $1.5 \times 10^{-8}$ near $10^8$. It changes at powers of two, so it can differ on the two sides of a number.
- **Programming.** If `h` is below half the spacing at `x`, then `x + h == x`.
- **Related.** [Machine epsilon](/glossary/g-m#machine-epsilon), [step size](#step-size).
- **Introduced in.** [Numbers Inside a Computer §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon).

### Sparsity

- **Definition.** The presence and pattern of entries that can be represented implicitly, often zeros.
- **Intuition.** When few slots need explicit values, an index can replace many stored zeros.
- **Programming.** Storage and execution depend on both the number of entries and where they occur.
- **Related.** [Compressed sparse row](/glossary/a-c#compressed-sparse-row).
- **Introduced in.** [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors#sparse-structure).

### Spatial locality

- **Definition.** The tendency of a program to use neighbouring memory soon after.
- **Intuition.** Shopping aisle by aisle.
- **Programming.** Why row-by-row loops suit row-major data.
- **Related.** [Cache line](/glossary/a-c#cache-line).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#cache).

### Specialization

- **Definition.** Preparing a program version under restricted execution assumptions.
- **Intuition.** A plan can use facts it knows in advance about a workload.
- **Programming.** A specialized plan needs guards for facts such as shape, data type or device.
- **Related.** [Intermediate representation](/glossary/g-m#intermediate-representation), [Lowering](/glossary/g-m#lowering).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#specialization).

### Speedup

- **Definition.** The ratio of comparable baseline time to candidate time.
- **Intuition.** How many baseline durations fit in the candidate duration.
- **Mathematics.** S=T_baseline/T_candidate; below 1 means slower.
- **Programming.** The timing boundary and workload must match.
- **Related.** [Parallel efficiency](/glossary/n-r#parallel-efficiency).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Stack overflow

- **Definition.** Exhausting the call stack, usually by deep recursion.
- **Intuition.** A tower of unfinished tasks that falls over.
- **Programming.** Very deep graphs, when sorted or dropped.
- **Related.** [Depth-first search](/glossary/d-f#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#recursion-limit).

### Staging buffer

- **Definition.** An intermediate buffer for moving bytes across an access boundary.
- **Programming.** A GPU copy into readable staging precedes a CPU readback.
- **Related.** [Buffer mapping](/glossary/a-c#buffer-mapping), [command queue](/glossary/a-c#command-queue).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#transfer-steps).

### Stale value

- **Definition.** A computed value whose inputs have changed since.
- **Intuition.** Yesterday's newspaper.
- **Programming.** `set_data` does not recompute users.
- **Related.** [Zero grad](#zero-grad).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#stale).

### Standard deviation

- **Definition.** The non-negative square root of variance.
- **Intuition.** Describe spread in the original units.
- **Mathematics.** $s=\sqrt{\operatorname{Var}(U)}$.
- **Programming.** Init::Normal accepts a standard deviation, not a variance.
- **Related.** [Variance](#variance).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#variance).

### Standard error

- **Definition.** The typical spread of an estimate around the quantity it estimates.
- **Intuition.** How far one measurement could plausibly be from the true value.
- **Mathematics.** For an accuracy $p$ measured on $n$ independent rows, approximately $\sqrt{p(1-p)/n}$.
- **Programming.** Computed by hand from the printed correct count; the course code does not report it.
- **Related.** [Accuracy](/glossary/a-c#accuracy), [Held-out data](/glossary/g-m#held-out-data).
- **Introduced in.** [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation#heldout-granularity).

### Standard error stream

- **Definition.** Stream 2 of a process (often just "standard error"; not the statistical [standard error](/glossary/s-z#standard-error)), for messages about the run such as errors and summaries.
- **Intuition.** The channel for people, kept apart from the results.
- **Programming.** `deriva` writes errors and prediction summaries there; Rust's `stderr` is not buffered.
- **Related.** [Standard output stream](/glossary/s-z#standard-output-stream), [Redirection](/glossary/n-r#redirection).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#streams).

### Standard output stream

- **Definition.** Stream 1 of a process, for its results.
- **Intuition.** What you would save to a file or pipe to the next program.
- **Programming.** `predict-tabular` writes one class per line there and nothing else.
- **Related.** [Standard error stream](/glossary/s-z#standard-error-stream), [Broken pipe](/glossary/a-c#broken-pipe).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#streams).

### Standardization

- **Definition.** Centering and scaling features using statistics fitted on training data.
- **Intuition.** Put features on more comparable scales without consulting held-out answers.
- **Mathematics.** $x_j^\prime=(x_j-\mu_j)/s_j$, with a constant-feature policy.
- **Programming.** Fit Standardizer once on training data and apply it unchanged to other splits.
- **Related.** [Data leakage](/glossary/d-f#data-leakage).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#standardization).

### Static graph

- **Definition.** A graph whose operation structure is described before it executes on given data.
- **Intuition.** Keep the plan and change the supplied values.
- **Programming.** Part VII can validate a list of operations before inspecting operand contents.
- **Related.** [Ordered execution plan](/glossary/n-r#ordered-execution-plan).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan).

### Steepest ascent

- **Definition.** The direction in which a function increases fastest from a point.
- **Intuition.** Straight uphill.
- **Mathematics.** For a nonzero Euclidean gradient, its unit direction gives the maximum directional derivative $\lVert\nabla f\rVert$. At a zero gradient every directional derivative vanishes for differentiable $f$.
- **Related.** [Gradient](/glossary/g-m#gradient), [directional derivative](/glossary/d-f#directional-derivative).
- **Introduced in.** [Gradients](/course/theory/05-gradients#steepest-ascent).

### Step decay

- **Definition.** A learning-rate schedule that multiplies the rate by a fixed factor after every block of steps.
- **Intuition.** Downshift at regular intervals.
- **Mathematics.** $f(t) = \gamma^{\lfloor t/s\rfloor}$.
- **Programming.** `Schedule::Step { every, gamma }`.
- **Related.** [Learning-rate schedule](/glossary/g-m#learning-rate-schedule), [Cosine annealing](/glossary/a-c#cosine-annealing).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-formulas).

### Step size

- **Definition.** The distance $h$ between the sample points used by a finite difference.
- **Intuition.** How far you move to measure a change. Too far is inaccurate; too close is noisy.
- **Programming.** The `h` argument. It must be finite, positive, and large enough to change `x` in `f64` arithmetic.
- **Related.** [Truncation error](#truncation-error), [rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Understanding Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness).

### Stochastic gradient descent

- **Definition.** Gradient descent using sampled examples or mini-batches for each update.
- **Intuition.** Use partial data to choose the next downhill step.
- **Mathematics.** $\theta\leftarrow\theta-\eta g$ for the current batch gradient $g$.
- **Programming.** Sgd can also take full-dataset gradients; sampling happens in the training loop.
- **Related.** [Momentum](/glossary/g-m#momentum).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#sgd).

### Storage buffer

- **Definition.** A GPU buffer binding used as shader-accessible data storage.
- **Programming.** A storage binding may declare read-only data or read/write output.
- **Related.** [Address space](/glossary/a-c#address-space), [uniform buffer](#uniform-buffer).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Stratified split

- **Definition.** A split that takes the same fraction of each class separately.
- **Intuition.** Keep every species represented in proportion on both sides.
- **Mathematics.** Removes class-count variation between splits; other variation remains.
- **Programming.** Shuffle each class's row indices separately, then take a fixed number from each.
- **Related.** [Held-out data](/glossary/g-m#held-out-data), [Cross-validation](/glossary/a-c#cross-validation).
- **Introduced in.** [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation#heldout-stratification).

### Strict validation

- **Definition.** Accepting exactly what a format allows and rejecting everything else, instead of skipping or repairing input.
- **Intuition.** A wrong row is reported, never quietly dropped or guessed.
- **Programming.** `parse_table` refuses NaN, quotes, wrong field counts and blank lines between rows, naming the line and field.
- **Related.** [Fail fast](/glossary/d-f#fail-fast), [Untrusted input](/glossary/s-z#untrusted-input).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#strict).

### Stride

- **Definition.** The storage distance, in elements, between neighbours along an axis.
- **Intuition.** The length of one step.
- **Mathematics.** $s_k$ in $o + \sum_k i_k s_k$.
- **Programming.** `Tensor::strides`.
- **Related.** [Offset](/glossary/n-r#offset), [memory layout](/glossary/g-m#memory-layout).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#strides).

### Strong scaling {#strong-scaling}

- **Definition.** How execution time changes as workers are added while total work stays fixed.
- **Intuition.** Give the same job to more workers and measure whether it finishes sooner.
- **Related.** [Weak scaling](#weak-scaling), [Amdahl’s law](/glossary/a-c#amdahls-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### Struct update syntax

- **Definition.** Rust syntax that takes the remaining fields of a struct from another value.
- **Intuition.** "The same as that one, except …"
- **Programming.** `DescentSettings { max_steps: 10, ..base }`.
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-2-—-the-implementation-descent-rs).

### Subcommand

- **Definition.** The first argument of a program that does several related things, selecting which one.
- **Intuition.** The verb: `cargo build`, `deriva train-text`.
- **Programming.** `deriva` has eight subcommands, each with its own grammar of positionals and options.
- **Related.** [Command-line argument](/glossary/a-c#command-line-argument).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#vocabulary).

### Subgradient

- **Definition.** A slope chosen at a corner from between the one-sided slopes.
- **Intuition.** A reasonable answer where none is unique.
- **Mathematics.** Any number in $[0, 1]$ for ReLU at $0$.
- **Related.** [ReLU](/glossary/n-r#relu).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#derivations).

### Subgroup

- **Definition.** A subset of shader invocations with a hardware-dependent grouping.
- **Programming.** Subgroup operations can exchange values within this set when the feature is available.
- **Related.** [Lane](/glossary/g-m#lane), [workgroup](#workgroup).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Subnormal

- **Definition.** A nonzero floating-point value smaller in magnitude than the smallest positive normal.
- **Mathematics.** Positive binary32 subnormals are multiples of $2^{-149}$ below $2^{-126}$.
- **Programming.** Subnormals allow gradual underflow. Some shader operations can flush them to zero.
- **Related.** [Floating-point number](/glossary/d-f#floating-point-number).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#float-contract).

### Subscript

- **Definition.** A small lowered label that selects one item of a family.
- **Intuition.** An index.
- **Mathematics.** $x_1, x_2$.
- **Programming.** `x[0]`, `x[1]`: Rust counts from 0.
- **Related.** [Vector](#vector).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs).

### Surface

- **Definition.** The graph of a function of two inputs.
- **Intuition.** A landscape: position in, altitude out.
- **Mathematics.** $z = f(x, y)$.
- **Related.** [Contour line](/glossary/a-c#contour-line), [graph](/glossary/g-m#graph).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs).

### Symbolic differentiation

- **Definition.** Rewriting a formula into the formula of its derivative.
- **Intuition.** Calculus on paper.
- **Related.** [Expression swell](/glossary/d-f#expression-swell).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation).

### Symmetric quantization

- **Definition.** Quantization with zero point 0 and a code range symmetric about zero, such as -127..=127 for 8-bit codes.
- **Intuition.** One scale maps the largest magnitude to the largest code; `q` and `-q` reconstruct `x` and `-x`.
- **Mathematics.** $s = \max_i |x_i| / 127$, $q = \operatorname{sat}(\operatorname{round}_{\text{even}}(x/s))$, $\hat x = s q$.
- **Programming.** `symmetric_scale` and `quantize` in the int8 experiment's `examples/support/quantize.rs`.
- **Related.** [Affine quantization](/glossary/a-c#affine-quantization), [Quantization scale](/glossary/n-r#quantization-scale), [Zero point](/glossary/s-z#zero-point).
- **Introduced in.** [Int8 Quantization of the Iris Model](/course/part-8/implementation-experiments/iris-int8-quantization#int8-method).

### Sync

- **Definition.** A Rust auto trait indicating safe sharing of references between threads.
- **Intuition.** Permission to share readers safely.
- **Mathematics.** No ordering or purity guarantee follows.
- **Programming.** `T: Sync` means `&T: Send`.
- **Related.** [Send](#send).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#thread-safety).

### Synchronization

- **Definition.** Coordination establishing permitted access or completion relationships between workers.
- **Intuition.** Agree when data can be accessed.
- **Mathematics.** Partial results must finish before combination.
- **Programming.** Joins, mutexes and atomics provide different guarantees.
- **Related.** [Join](/glossary/g-m#join).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Tangent

- **Definition.** The derivative of a value with respect to one chosen input, carried forward.
- **Intuition.** The value's speed.
- **Mathematics.** $\dot v$.
- **Related.** [Dual number](/glossary/d-f#dual-number), [Adjoint](/glossary/a-c#adjoint).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Tangent line

- **Definition.** The straight line that touches a curve at a point and has the curve's slope there.
- **Mathematics.** Through $(x, f(x))$ with slope $f'(x)$.
- **Related.** [Secant line](#secant-line), [derivative](/glossary/d-f#derivative).
- **Introduced in.** [Understanding Derivatives §3](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line).

### Tape

- **Definition.** A recorded list of operations, replayed in reverse.
- **Intuition.** A recording.
- **Programming.** A `Vec` of entries addressed by index.
- **Related.** [Arena](/glossary/a-c#arena), [Evaluation trace](/glossary/d-f#evaluation-trace).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#design-decision).

### Target

- **Definition.** The desired answer supplied with a supervised example.
- **Intuition.** The answer the model should learn to predict.
- **Mathematics.** It may be a real value or a class index, depending on the task.
- **Programming.** Targets remain constants in the model's gradient graph.
- **Related.** [Loss](/glossary/g-m#loss).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#objective).

### Task parallelism

- **Definition.** Parallel execution of different activities.
- **Intuition.** Different jobs progress together.
- **Mathematics.** Tasks can have different costs and dependencies.
- **Programming.** Loading a batch and processing another is distinct from mapping one buffer.
- **Related.** [Data parallelism](/glossary/d-f#data-parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

### Temperature

- **Definition.** A positive number dividing the logits before sampling; below 1 sharpens, above 1 flattens the distribution.
- **Programming.** `Decoding::Sample { temperature, .. }`.
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#generation).

### Temporal locality

- **Definition.** Reusing the same memory location close together in time.
- **Intuition.** Use a retained value again before eviction.
- **Mathematics.** Repeated use can reduce transfers.
- **Programming.** Blocking seeks reuse of active panels.
- **Related.** [Spatial locality](#spatial-locality).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#hierarchy).

### Tensor

- **Definition.** In deep learning, an n-dimensional array of numbers.
- **Intuition.** A block of numbers with any number of directions.
- **Mathematics.** $T \in \mathbb{R}^{d_0 \times \dots \times d_{r-1}}$
- **Programming.** `deriva_tensor::Tensor`.
- **Related.** [Shape](#shape), [rank](/glossary/n-r#rank).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Test filter

- **Definition.** Text given to `cargo test` that selects the tests whose path contains it.
- **Intuition.** A search box for tests.
- **Programming.** `cargo test --lib gradient::`.
- **Related.** [Unit test](#unit-test).
- **Introduced in.** [Numerical Gradients](/course/implementation/02-numerical-gradients#step-2-—-the-implementation-gradient-rs).

### Test set

- **Definition.** Held-out examples reserved for final evaluation after model choices are fixed.
- **Intuition.** A final assessment that was not used to choose the model.
- **Mathematics.** Repeatedly selecting on test results undermines its evaluation role.
- **Programming.** Keep it outside fit and early-stopping decisions.
- **Related.** [Validation set](#validation-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Text normalization

- **Definition.** Rewriting text into a canonical form before use so that equivalent inputs give identical results.
- **Intuition.** The same text saved by two editors should give the same tokens.
- **Programming.** `Corpus::from_bytes` turns `\r\n` into `\n` and removes trailing whitespace.
- **Related.** [Tokenization](/glossary/s-z#tokenization), [Vocabulary](/glossary/s-z#vocabulary).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#corpus).

### Thread

- **Definition.** A schedulable sequence of execution with its own execution state.
- **Intuition.** One stream of work sharing its process memory.
- **Mathematics.** Multiple threads can divide independent work.
- **Programming.** An OS thread is not necessarily a distinct physical core.
- **Related.** [Core](/glossary/a-c#core).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#cores).

### Thread pool

- **Definition.** A retained set of workers executing many jobs.
- **Intuition.** Reuse workers instead of starting each one for each loop.
- **Mathematics.** Pool startup is a separate timing cost.
- **Programming.** `ThreadPoolBuilder` builds one; `install` selects its execution context.
- **Related.** [Work stealing](#work-stealing).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#pools).

### Thread-local variable

- **Definition.** A static variable with a separate copy per thread.
- **Intuition.** A private notepad for each worker.
- **Programming.** `thread_local!`.
- **Related.** [Cell](/glossary/a-c#cell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#identity).

### Throughput

- **Definition.** Completed useful work per unit time.
- **Intuition.** How much gets done per second.
- **Mathematics.** N elements in t seconds gives N/t elements per second.
- **Programming.** Declare whether work means elements, logical bytes or flops.
- **Related.** [Memory bandwidth](/glossary/g-m#memory-bandwidth).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#bandwidth).

### Tile

- **Definition.** A rectangular region of a matrix processed as a unit.
- **Mathematics.** A full $8\times8$ workgroup tile has 64 entries.
- **Programming.** A workgroup computes an output tile by sharing smaller input regions.
- **Related.** [Blocking](/glossary/a-c#blocking), [workgroup](#workgroup).
- **Introduced in.** [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#tile).

### Timestamp query

- **Definition.** A request to capture a device clock reading at a command boundary.
- **Mathematics.** With start $q_0$, end $q_1$ and period $p$ nanoseconds per tick, elapsed device time is $(q_1-q_0)p$ nanoseconds.
- **Programming.** Resolve two GPU timestamps and subtract their counts to estimate a pass interval.
- **Related.** [Profiling](/glossary/n-r#profiling), [compute pass](/glossary/a-c#compute-pass).
- **Introduced in.** [GPU Profiling](/course/part-6/theory/10-gpu-profiling#timestamps).

### Token

- **Definition.** The unit of text a model reads, identified by a token id.
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#tokens).

### Tokenization

- **Definition.** Cutting text into tokens.
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#tokens).

### Topological order

- **Definition.** An order in which every node comes after its inputs.
- **Intuition.** Socks before shoes.
- **Programming.** `graph::topological_order`.
- **Related.** [Post-order](/glossary/n-r#post-order), [Directed acyclic graph](/glossary/d-f#directed-acyclic-graph).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#definition).

### Training checkpoint

- **Definition.** Saved state intended to continue a training process from a particular point.
- **Intuition.** Resuming the same update sequence needs more than model parameters.
- **Programming.** A faithful continuation may require optimizer buffers, current step and randomness or data-order state.
- **Related.** [Model-only file](/glossary/g-m#model-only-file).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#fresh-optimizer).

### Training mode

- **Definition.** The phase in which mode-dependent layers behave as for training: dropout drops elements, and batch normalization uses and updates batch statistics.
- **Intuition.** The model is learning, so noise and batch effects are allowed.
- **Programming.** `Phase::Train`, entered with `Mode::training(f)`. Part IV's `fit` cannot switch it, so `deriva_train::fit_with_mode` does.
- **Related.** [Evaluation mode](/glossary/d-f#evaluation-mode), [Drop guard](/glossary/d-f#drop-guard).
- **Introduced in.** [Part XII theory](/course/part-12/theory/04-dropout-and-training-modes#t4-mode).

### Training set

- **Definition.** Examples used to compute gradients and fit parameters.
- **Intuition.** The examples learning is allowed to study.
- **Mathematics.** The training objective aggregates their prediction errors.
- **Programming.** Fit preprocessing statistics here before transforming held-out sets.
- **Related.** [Validation set](#validation-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Training–serving skew {#training-serving-skew}

- **Definition.** A difference between how data is prepared for training and how it is prepared when the model is used.
- **Intuition.** The model learned centimetres and is shown millimetres.
- **Programming.** A tabular model file stores the scaler's statistics so `predict` scales raw rows exactly as in training; the Part XI experiments measure the effect of a units change.
- **Related.** [Standardization](/glossary/s-z#standardization), [Data leakage](/glossary/d-f#data-leakage).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#statistics-travel).

### Trait

- **Definition.** A named set of abilities that types can implement.
- **Intuition.** An interface: "anything that can do X".
- **Programming.** `Fn(f64) -> f64`, `Debug`, `Display` and `std::error::Error` are traits.
- **Related.** [Trait bound](#trait-bound), [derive](/glossary/d-f#derive), [trait object](#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### Trait bound

- **Definition.** In Rust, a requirement that a generic type implements a trait, written `F: Fn(f64) -> f64`.
- **Intuition.** "Any type is accepted, as long as it can do this."
- **Programming.** Lets `forward_difference` accept closures, named functions and function pointers.
- **Related.** [Closure](/glossary/a-c#closure), [trait](#trait), [generic](/glossary/g-m#generic).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### Trait object

- **Definition.** A value of type `dyn Trait` behind a pointer (`&dyn Fn(f64) -> f64`, `Box<dyn Fn(f64) -> f64>`), whose methods are found at run time through a vtable.
- **Intuition.** "Some type that implements this trait, decided at run time."
- **Programming.** Allows different closures to be stored in one collection, at the cost of an indirect call. This is called dynamic dispatch.
- **Related.** [Generic](/glossary/g-m#generic), [monomorphization](/glossary/g-m#monomorphization).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#the-alternative-trait-objects-dyn-fn).

### Transformer

- **Definition.** A network built from attention and position-wise MLPs with residual connections and normalization, without recurrence.
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#history).

### Transformer block

- **Definition.** One layer of a transformer: attention and an MLP, each with a layer norm and a residual connection.
- **Programming.** `TransformerBlock`.
- **Introduced in.** [The Transformer Block](/course/part-10/theory/06-the-transformer-block#block).

### Translation equivariance

- **Definition.** Shifting the input shifts the output correspondingly: $f(TX) = T'f(X)$.
- **Intuition.** The pattern moves, the response moves with it.
- **Mathematics.** Holds exactly for a step-1 convolution away from the border; steps above 1 and pooling with a step break it.
- **Programming.** `tests/translation.rs`, `shifting_the_image_shifts_every_feature_map`.
- **Related.** [Translation invariance](#translation-invariance), [parameter sharing](/glossary/n-r#parameter-sharing).
- **Introduced in.** [Channels, Filters and Parameter Sharing](/course/part-9/theory/03-channels-filters-and-sharing#equivariance).

### Translation invariance

- **Definition.** Shifting the input leaves the output unchanged: $f(TX) = f(X)$.
- **Intuition.** The answer does not depend on where the object is.
- **Mathematics.** The mean over all positions of an equivariant map is invariant, away from the border.
- **Programming.** Global average pooling; `global_averaging_forgets_the_position`.
- **Related.** [Global average pooling](/glossary/g-m#global-average-pooling).
- **Introduced in.** [Channels, Filters and Parameter Sharing](/course/part-9/theory/03-channels-filters-and-sharing#invariance).

### Transpose

- **Definition.** A tensor with two axes exchanged.
- **Intuition.** Flipping a table over its diagonal.
- **Mathematics.** $(A^\top)_{ij} = A_{ji}$
- **Programming.** `Tensor::transpose`, a view.
- **Related.** [Permutation](/glossary/n-r#permutation), [view](#view).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#laws).

### Transposed convolution

- **Definition.** The operation that maps a convolution's output gradient back to its input: a full convolution with the filter, with zeros inserted between outputs when the step is above 1.
- **Intuition.** Running the convolution's wiring backwards.
- **Mathematics.** Equals multiplication by the transposed selection after multiplying by the transposed filter matrix.
- **Programming.** Not implemented as an operation; it appears in `Conv2d`'s backward pass.
- **Related.** [Transposed selection](#transposed-selection).
- **Introduced in.** [Backpropagation Through Convolution](/course/part-9/theory/05-backpropagation-through-convolution#full-convolution).

### Transposed selection

- **Definition.** The transpose $S^\top$ of a selection matrix: it adds each copied value back to the position it was copied from.
- **Intuition.** A scatter with addition.
- **Mathematics.** $(gS^\top)_i = \sum_{j \text{ selecting } i} g_j$.
- **Programming.** Computed by `Var::matmul`'s backward rule; tested by `the_transpose_adds_patches_back_onto_their_pixels`.
- **Related.** [col2im](/glossary/a-c#col2im), [selection matrix](#selection-matrix).
- **Introduced in.** [Backpropagation Through Convolution](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection).

### Truncation error

- **Definition.** Error caused by replacing an exact mathematical process (here, a limit) with a finite approximation.
- **Intuition.** The error you would still have even with perfect arithmetic.
- **Mathematics.** For sufficiently smooth functions, the forward and central differences have truncation errors of $O(h)$ and $O(h^2)$ respectively. The leading term can vanish.
- **Related.** [Order of accuracy](/glossary/n-r#order-of-accuracy), [rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better).

### Type alias

- **Definition.** A new name for an existing type, written `type Name = ...;`.
- **Programming.** `type Method = fn(fn(f64) -> f64, f64, f64) -> Result<f64, DerivativeError>;` in the integration tests.
- **Introduced in.** [Numerical Derivatives in Rust, step 5](/course/implementation/01-numerical-derivatives#step-5-—-integration-tests).

### Umbrella crate

- **Definition.** A crate with no code of its own that depends on several crates and re-exports them under one name.
- **Intuition.** One dependency that brings the whole family.
- **Programming.** `deriva` re-exports every course crate as a module and provides `deriva::prelude`.
- **Related.** [Re-export](/glossary/n-r#re-export), [Prelude](/glossary/n-r#prelude).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#umbrella).

### Underfitting

- **Definition.** Failure to capture relevant training structure.
- **Intuition.** The model has not learned enough even about seen data.
- **Mathematics.** High training loss can arise from limited capacity, poor optimization or inadequate features.
- **Programming.** Investigate implementation and training settings before merely increasing width.
- **Related.** [Overfitting](/glossary/n-r#overfitting).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Unified memory

- **Definition.** A physical memory architecture with common memory for host and GPU.
- **Programming.** Resource use and mapping still determine when code can access a particular buffer.
- **Related.** [Device memory](/glossary/d-f#device-memory).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Uniform buffer

- **Definition.** A read-only GPU buffer binding for shader parameters.
- **Mathematics.** Four consecutive 32-bit components occupy 16 bytes.
- **Programming.** A small uniform can hold a logical count or matrix dimensions.
- **Related.** [Storage buffer](#storage-buffer), [bind group](/glossary/a-c#bind-group).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Uniform control flow

- **Definition.** Control flow in which all invocations in a required scope reach the same collective operation.
- **Programming.** All lanes reach a workgroup barrier even when only some lanes update scratch.
- **Related.** [Barrier](/glossary/a-c#barrier), [workgroup](#workgroup).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#uniformity).

### Unigram model

- **Definition.** A predictor that gives each token its overall frequency, ignoring context.
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#perplexity).

### Unit roundoff

- **Definition.** An upper bound on the relative error from rounding a result to nearest under the usual model, which excludes overflow and underflow.
- **Intuition.** Half a tick of the ruler.
- **Mathematics.** $u = \varepsilon/2 \approx 1.1 \times 10^{-16}$ for `f64`.
- **Related.** [Machine epsilon](/glossary/g-m#machine-epsilon), [rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#_1-every-addition-rounds).

### Unit test

- **Definition.** A test of one small piece of code, written next to it, which can access private items.
- **Programming.** In Rust, functions marked `#[test]` inside a `#[cfg(test)] mod tests` block.
- **Related.** [Integration test](/glossary/g-m#integration-test), [doc test](/glossary/d-f#doc-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Unit vector

- **Definition.** A vector of length 1.
- **Intuition.** A pure direction.
- **Mathematics.** $\mathbf{a}/\lVert\mathbf{a}\rVert$.
- **Related.** [Vector](#vector), [norm](/glossary/n-r#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Untrusted input

- **Definition.** Data whose origin or integrity cannot be relied on, so that a program must check it before acting on it.
- **Intuition.** A file may be cut short, corrupted or crafted.
- **Programming.** Deriva's loaders check the header, bound every size, compare claimed sizes with the bytes present and only then build a model.
- **Related.** [Length prefix](/glossary/g-m#length-prefix), [Strict validation](/glossary/s-z#strict-validation).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#untrusted).

### Upstream gradient

- **Definition.** The derivative of the final output with respect to a node, as received from its users.
- **Intuition.** Everything above, summarised in one number.
- **Related.** [Adjoint](/glossary/a-c#adjoint).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#local-derivative).

### Usage error

- **Definition.** A mistake in a command line itself, such as an unknown option, a missing value or a wrong number of arguments.
- **Intuition.** The program was called wrongly, so it does nothing.
- **Programming.** `deriva` finds usage errors while parsing, before reading any file, and exits with status 2.
- **Related.** [Exit status](/glossary/d-f#exit-status).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#usage-errors).

### Use count

- **Definition.** The number of operand edges that read a value, optionally tracked as a remaining number during execution.
- **Intuition.** Count the reads rather than the number of distinct readers.
- **Programming.** The expression $q=p+p$ contributes two uses of $p$.
- **Related.** [Value liveness](#value-liveness).
- **Introduced in.** [Part VII theory](/course/part-7/theory/03-graph-optimization#use-counts).

### Validation set

- **Definition.** Held-out examples used for model selection rather than gradient updates.
- **Intuition.** Choose settings and stopping time without using the final test.
- **Mathematics.** It influences the selected model even without a backward call.
- **Programming.** fit measures validation loss after each epoch.
- **Related.** [Test set](#test-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Value liveness

- **Definition.** The interval in which an execution still needs a value.
- **Intuition.** A result stays available for a future consumer or return.
- **Programming.** Track remaining operand uses and protect the selected output.
- **Related.** [Use count](#use-count).
- **Introduced in.** [Part VII theory](/course/part-7/theory/05-memory-planning#last-use).

### Value vector

- **Definition.** In attention, the projected vector a position hands over when attended to.
- **Mathematics.** $V=XW_V$; outputs are weighted averages of value rows.
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#qkv).

### Vanishing gradient

- **Definition.** Decay of a gradient through a long product of local derivatives smaller than 1.
- **Intuition.** A whisper lost along a chain of messengers.
- **Mathematics.** $0.5^{50} \approx 8.9 \times 10^{-16}$.
- **Related.** [Exploding gradient](/glossary/d-f#exploding-gradient), [chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#when-chains-misbehave).

### Variance

- **Definition.** The expected squared distance from a variable's mean.
- **Intuition.** Describe spread around the center.
- **Mathematics.** $\operatorname{Var}(U)=\mathbb E[(U-\mathbb E[U])^2]$.
- **Programming.** Initialization variance determines the square of its standard deviation.
- **Related.** [Second moment](#second-moment).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#variance).

### Vec

- **Definition.** Rust's growable, heap-allocated list that owns its elements.
- **Intuition.** A list that can grow.
- **Programming.** `Vec<f64>`; borrow it as `&[f64]`.
- **Related.** [Slice](#slice).
- **Introduced in.** [Gradients](/course/theory/05-gradients#slices).

### Vector

- **Definition.** An ordered list of numbers.
- **Intuition.** A position, or an arrow.
- **Mathematics.** $\mathbf{v} = (v_1, \dots, v_n)$.
- **Programming.** `Vec<f64>` or `&[f64]`.
- **Related.** [Scalar](#scalar), [norm](/glossary/n-r#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Vector-Jacobian product

- **Definition.** The product of an output gradient with a Jacobian, computed without building it.
- **Intuition.** The answer without the table.
- **Mathematics.** $\bar X_i = \sum_j \bar Y_j \frac{\partial Y_j}{\partial X_i}$
- **Programming.** `parent_gradients` computes one per operation.
- **Related.** [Jacobian](/glossary/g-m#jacobian).
- **Introduced in.** [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation#vjp).

### View

- **Definition.** A tensor that uses another tensor's storage with its own shape, strides and offset.
- **Intuition.** The same scene through another window.
- **Programming.** `transpose`, `select`, `narrow`, `broadcast_to`.
- **Related.** [Contiguous](/glossary/a-c#contiguous), [aliasing](/glossary/a-c#aliasing).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view).

### Virtual manifest

- **Definition.** A workspace `Cargo.toml` that has a `[workspace]` section but no `[package]`, so it builds nothing itself.
- **Programming.** The root `Cargo.toml` after step 1 of the implementation lesson.
- **Related.** [Workspace](#workspace).
- **Introduced in.** [Numerical Derivatives in Rust, step 1](/course/implementation/01-numerical-derivatives#step-1-—-turn-the-repository-into-a-workspace).

### Vocabulary

- **Definition.** The set of distinct tokens a model knows; its size is $V$.
- **Programming.** `deriva_attention::Vocabulary`.
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#tokens).

### Warm-up

- **Definition.** Preliminary execution before collecting steady-state timing samples.
- **Intuition.** Let lazy setup happen before the chosen measurement phase.
- **Mathematics.** It does not eliminate every source of variability.
- **Programming.** First-call latency needs a separately labelled experiment.
- **Related.** [Benchmark](/glossary/a-c#benchmark).
- **Introduced in.** [Part V](/workshop/benchmarking#sampling).

### Weak

- **Definition.** A handle to a counted value that does not keep it alive.
- **Intuition.** A forwarding address that may be out of date.
- **Programming.** `Rc::downgrade`, `upgrade`.
- **Related.** [Rc](/glossary/n-r#rc), [Reference cycle](/glossary/n-r#reference-cycle).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#weak).

### Weak scaling {#weak-scaling}

- **Definition.** How execution time changes as workers are added and total work grows to keep work per worker fixed.
- **Intuition.** Give each worker the same share and measure whether adding more workers keeps completion time constant.
- **Related.** [Strong scaling](#strong-scaling), [Gustafson’s law](/glossary/g-m#gustafsons-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### WebGPU

- **Definition.** An API specification for access to GPU compute and graphics resources.
- **Programming.** The native Rust wgpu crate provides an API based on WebGPU.
- **Related.** [WGSL](#wgsl), [device](/glossary/d-f#device).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#wgpu-stack).

### Weight

- **Definition.** A number multiplying a neuron's input.
- **Intuition.** How much an input matters.
- **Mathematics.** The $w$ in $xw + b$.
- **Related.** [Neuron](/glossary/n-r#neuron), [Bias](/glossary/a-c#bias).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Weight decay

- **Definition.** An update mechanism that discourages large weight values.
- **Intuition.** Pull weights toward zero while learning from data.
- **Mathematics.** Plain SGD with L2 adds $\lambda W$ to the gradient.
- **Programming.** Part IV couples this term into SGD momentum for rank-2-or-higher parameters only.
- **Related.** [L2 penalty](/glossary/g-m#l2-penalty).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#weight-decay).

### WGSL

- **Definition.** WebGPU Shading Language, a language for GPU programs.
- **Programming.** A WGSL module can define one or more entry points.
- **Related.** [Shader](#shader), [WebGPU](#webgpu).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#wgpu-stack).

### Wire format

- **Definition.** A shared interpretation of the fields and byte encodings used to exchange data.
- **Intuition.** The writer and reader agree on the order and width of each field.
- **Programming.** The model payload uses widths to derive the number and shape of fixed-size floating-point words.
- **Related.** [Serialization](#serialization).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#wire-format).

### Work partitioning

- **Definition.** Dividing a workload into assigned regions or tasks.
- **Intuition.** Everyone knows which outputs belong to them.
- **Mathematics.** Output intervals must cover all positions without overlap.
- **Programming.** Balanced partitions and ceiling-sized chunks are different valid policies.
- **Related.** [Grain size](/glossary/g-m#grain-size).
- **Introduced in.** [Part V](/course/part-5/theory/08-work-partitioning#partitions).

### Work stealing

- **Definition.** Scheduling that lets idle workers take pending work associated with other workers.
- **Intuition.** A worker helps when another has spare queued work.
- **Mathematics.** It can improve balance but does not guarantee speedup.
- **Programming.** Do not depend on a fixed chunk-to-thread mapping.
- **Related.** [Load balance](/glossary/g-m#load-balance).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#work-stealing).

### Workgroup

- **Definition.** A programmer-defined group of GPU invocations with shared scratch and collective barriers.
- **Programming.** A workgroup can compute one tile or one reduction partial.
- **Related.** [Invocation](/glossary/g-m#invocation), [barrier](/glossary/a-c#barrier).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids).

### Working set

- **Definition.** The data actively reused in a phase of computation.
- **Intuition.** What should stay nearby while a block is processed.
- **Mathematics.** An `f64` tile of r by c values has 8rc payload bytes.
- **Programming.** A payload count alone does not prove cache residency.
- **Related.** [Cache](/glossary/a-c#cache).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#working-set).

### Workspace

- **Definition.** Several packages built together, sharing one `Cargo.lock` and one `target/` folder.
- **Programming.** The root of your learner project, created outside the course clone in [Numerical Derivatives, Step 0](/course/implementation/01-numerical-derivatives#create-learner-project). New crates under `crates/` join through the `crates/*` pattern in `members`.
- **Related.** [Package](/glossary/n-r#package), [virtual manifest](#virtual-manifest).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Xavier initialization

- **Definition.** An initialization balancing approximate forward and backward signal scales.
- **Intuition.** Adjust spread for both input and output width.
- **Mathematics.** The normal variant here has variance $2/(I+O)$.
- **Programming.** Init::Xavier uses a normal sampler with this scale; the cited original uses uniform sampling.
- **Related.** [Initialization](/glossary/g-m#initialization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#xavier-he).

### XOR

- **Definition.** Exclusive OR: true when two binary inputs differ.
- **Intuition.** Opposite bits give true; matching bits give false.
- **Mathematics.** The two positive corners of a square are not separable from the other two by one affine threshold.
- **Programming.** The XOR experiment trains a nonlinear hidden layer with two output logits.
- **Related.** [Multilayer perceptron](/glossary/g-m#multilayer-perceptron).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#xor).

### Zero grad

- **Definition.** Resetting gradients before the next backward pass.
- **Intuition.** Clearing the calculator.
- **Programming.** `value.zero_grad()`.
- **Related.** [Gradient accumulation](/glossary/g-m#gradient-accumulation).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#zero-grad).

### Zero padding

- **Definition.** Rows and columns of zeros added around an image before a window slides over it.
- **Intuition.** A dark frame that lets the window reach the border.
- **Mathematics.** $p$ in $O = \lfloor (N + 2p - k)/s \rfloor + 1$; $p = (k-1)/2$ keeps the size for odd $k$ and step 1.
- **Programming.** `Window`'s `padding`; a zero column of the selection matrix. Different from layout [padding](/glossary/n-r#padding).
- **Related.** [Convolution stride](/glossary/a-c#convolution-stride).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#padding).

### Zero point

- **Definition.** The integer code that reconstructs zero in an affine quantization scheme.
- **Intuition.** Move the zero of the code grid to fit an asymmetric range.
- **Mathematics.** Substituting $q=z$ into $s(q-z)$ yields zero.
- **Related.** [Affine quantization](/glossary/a-c#affine-quantization), [Quantization scale](/glossary/n-r#quantization-scale).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Zero stride

- **Definition.** A stride of 0, used for repeated axes.
- **Intuition.** Walking on the spot.
- **Mathematics.** $i_k \cdot 0 = 0$
- **Programming.** `broadcast_to` produces it.
- **Related.** [Broadcasting](/glossary/a-c#broadcasting), [stride](#stride).
- **Introduced in.** [Broadcasting](/course/part-3/theory/05-broadcasting#stride-zero).
