# Glossary

Terms used in the course, in alphabetical order. Each entry gives a definition, an intuition, and, where relevant, the mathematical and programming meaning, plus the lesson that introduces it.

## A–C

### Absolute tolerance

- **Definition.** A fixed allowance on the magnitude of a numerical difference.
- **Intuition.** A comparison near zero still has some room for rounding.
- **Programming.** The test $|g-r|\le a+b|r|$ uses absolute allowance $a$.
- **Related.** [Relative tolerance](#relative-tolerance).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#gpu-tolerance).

### Absorption

- **Definition.** A small addend having no effect because it is below the spacing of the large one.
- **Intuition.** A drop in the ocean that the measuring stick cannot see.
- **Mathematics.** $10^{16} + 1 \to 10^{16}$ in `f64`.
- **Programming.** Why long sums lose small terms.
- **Related.** [Naive summation](#naive-summation), [spacing](#spacing).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive).

### Accumulator

- **Definition.** A running partial result updated as inputs are processed.
- **Intuition.** A subtotal retained for more additions.
- **Mathematics.** a becomes a+x on each assigned input.
- **Programming.** Several independent accumulators change the sum grouping.
- **Related.** [Pairwise summation](#pairwise-summation).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#accumulators).

### Accuracy

- **Definition.** The fraction of examples whose predicted class equals the target class.
- **Intuition.** Count correct decisions, then divide by examples.
- **Mathematics.** $a=\text{correct}/N$.
- **Programming.** Computed from finite logits after argmax, outside the training graph.
- **Related.** [Classification](#classification).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#evaluation).

### Activation function

- **Definition.** A scalar function applied to a neuron's weighted sum.
- **Intuition.** Decide how a weighted signal passes to the next stage.
- **Mathematics.** $a=\phi(z)$.
- **Programming.** Activation implements Layer and applies the same rule element-wise.
- **Related.** [ReLU](#relu).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#activation).

### Adam

- **Definition.** An optimizer using moving averages of gradients and squared gradients with bias correction.
- **Intuition.** Scale each parameter update using its own recent gradient history.
- **Mathematics.** $\theta\leftarrow\theta-\eta\widehat m/(\sqrt{\widehat v}+\varepsilon)$.
- **Programming.** Adam stores two plain Tensor buffers per parameter and running beta powers.
- **Related.** [Optimizer](#optimizer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Adapter

- **Definition.** A candidate execution device with reported capabilities and limits.
- **Programming.** Use the adapter to request a logical device with selected features.
- **Related.** [Device](#device).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#device-setup).

### Address space

- **Definition.** A shader memory category determining variable visibility and access rules.
- **Programming.** Each workgroup has its own workgroup array. Storage bindings can be accessible from many workgroups.
- **Related.** [Workgroup](#workgroup), [storage buffer](#storage-buffer).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Adjoint

- **Definition.** The derivative of the final output with respect to a node.
- **Intuition.** How strongly the output reacts to this node.
- **Mathematics.** $\bar v = \partial d / \partial v$.
- **Programming.** `value.grad()`.
- **Related.** [Tangent](#tangent), [Seed](#seed).
- **Introduced in.** [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation#adjoint).

### Affine function

- **Definition.** A linear map followed by an additive shift.
- **Intuition.** A weighted sum with an adjustable offset.
- **Mathematics.** $z=xW+b$; a nonzero $b$ makes the map affine rather than strictly linear.
- **Programming.** Linear computes an affine map, following library naming convention.
- **Related.** [Bias](#bias).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#weighted-sum).

### Affine quantization

- **Definition.** Encoding values with a finite integer grid set by a scale and zero point.
- **Intuition.** Each code marks an evenly spaced step and one code marks zero.
- **Mathematics.** The code $q$ reconstructs as $s(q-z)$ for scale $s$ and zero point $z$.
- **Programming.** Specify range, rounding and clipping before narrowing.
- **Related.** [Quantization scale](#quantization-scale), [Zero point](#zero-point).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Aliasing

- **Definition.** Two values that read the same memory.
- **Intuition.** Two names for one thing.
- **Programming.** Safe in Deriva because tensors are immutable.
- **Related.** [View](#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#aliasing).

### Alignment

- **Definition.** A constraint requiring an address or offset to be a multiple of a specified unit.
- **Mathematics.** An offset $o$ with alignment $a$ satisfies $o \bmod a=0$.
- **Programming.** Layout rules can require padding between fields or allocations.
- **Related.** [Padding](#padding).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout).

### All-reduce

- **Definition.** A collective that reduces corresponding inputs across a group and returns the result to every participant.
- **Intuition.** Everyone provides a local subtotal and receives the group total.
- **Programming.** Synchronous data-parallel ranks can use a sum all-reduce on gradient sums and counts.
- **Related.** [Collective](#collective), [Data parallelism](#data-parallelism).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#distributed-step).

### Amdahl’s law {#amdahls-law}

- **Definition.** With fixed work and a serial fraction $s$, ideal speedup on $P$ workers is $1/(s+(1-s)/P)$.
- **Intuition.** Adding workers leaves the work that must run alone.
- **Related.** [Strong scaling](#strong-scaling), [Gustafson’s law](#gustafsons-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Arc

- **Definition.** A thread-safe, reference-counted pointer: "atomically reference counted".
- **Intuition.** A library book with a counter that several people can update safely at once.
- **Programming.** `Arc<[f64]>` is a tensor's storage.
- **Related.** [Reference counting](#reference-counting), [fat pointer](#fat-pointer).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc).

### Arena

- **Definition.** A region of memory whose contents are freed together, addressed by index or reference.
- **Intuition.** One big box instead of many small ones.
- **Programming.** The design Deriva compared with `Rc` nodes.
- **Related.** [Tape](#tape), [Rc](#rc).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#design-decision).

### Argmax

- **Definition.** The index of a largest value, under a declared tie policy.
- **Intuition.** Ask which entry wins, not how large it is.
- **Mathematics.** $\operatorname{argmax}_j z_j$.
- **Programming.** Prediction selects a class index; it is not the differentiable loss.
- **Related.** [Logit](#logit).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#softmax).

### Arithmetic intensity

- **Definition.** Arithmetic work divided by data movement at a specified level.
- **Intuition.** How much calculation each byte enables.
- **Mathematics.** I=F/Q in flops per byte.
- **Programming.** A logical map traffic model differs from observed memory traffic.
- **Related.** [Flop](#flop).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#intensity).

### Associated type

- **Definition.** A type that each implementation of a trait chooses.
- **Intuition.** A blank in the trait for the implementer to fill in.
- **Programming.** `Iterator::Item`, `Add::Output`.
- **Related.** [Trait](#trait), [iterator](#iterator).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#iterators).

### Associative

- **Definition.** An operation whose grouping does not affect the result.
- **Intuition.** It does not matter which pair you combine first.
- **Mathematics.** $(a + b) + c = a + (b + c)$ for real numbers, not for floating point.
- **Programming.** Why summation order changes the last digits.
- **Related.** [Reduction](#reduction).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#_5-order-and-associativity).

### Atomic operation

- **Definition.** An operation observed indivisibly with respect to relevant concurrent accesses.
- **Intuition.** One update cannot be torn into conflicting pieces.
- **Mathematics.** Integer fetch-add is not floating-point addition on its bits.
- **Programming.** Memory ordering additionally governs relationships with other accesses.
- **Related.** [Memory ordering](#memory-ordering).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#atomics).

### Auto-vectorization

- **Definition.** A compiler transformation introducing vector operations from suitable scalar code.
- **Intuition.** The compiler discovers legal grouped work.
- **Mathematics.** Floating-point dependencies constrain regrouping.
- **Programming.** Source structure and release builds do not guarantee SIMD instructions.
- **Related.** [SIMD](#simd).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#auto-vectorization).

### Automatic differentiation

- **Definition.** Computing derivatives of a program by applying the chain rule to the operations it performs, using numbers.
- **Intuition.** Differentiate every small step, then combine.
- **Programming.** `value.backward()`.
- **Related.** [Forward mode](#forward-mode), [Reverse mode](#reverse-mode).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Axis

- **Definition.** One direction of a tensor, numbered from 0.
- **Intuition.** Rows are one direction, columns another.
- **Mathematics.** Index position $k$ of $T_{i_0 i_1 \dots}$.
- **Programming.** `t.sum_axis(0, false)` removes axis 0.
- **Related.** [Rank](#rank), [shape](#shape).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Backend

- **Definition.** An implementation of operations for a particular execution environment.
- **Programming.** Part VI has a separate device tensor type for its GPU backend.
- **Related.** [Tensor](#tensor), [resident tensor](#resident-tensor).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#backend-boundary).

### Backpropagation

- **Definition.** Reverse-mode differentiation applied to a loss.
- **Intuition.** Responsibility for the result flows backwards.
- **Programming.** `Value::backward`.
- **Related.** [Reverse mode](#reverse-mode), [Topological order](#topological-order).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#algorithm).

### Backward pass

- **Definition.** The sweep from output to inputs that fills in gradients.
- **Intuition.** The return journey.
- **Programming.** `run_backward`.
- **Related.** [Forward pass](#forward-pass).
- **Introduced in.** [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation).

### Bandwidth-bound

- **Definition.** Limited mainly by data supply in a stated workload and environment.
- **Intuition.** Arithmetic waits for bytes.
- **Mathematics.** A conditional rate ceiling is bandwidth times intensity.
- **Programming.** Adding workers may stop improving a cheap streaming map.
- **Related.** [Compute-bound](#compute-bound).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#model).

### Barrier

- **Definition.** A phase boundary that all participating workers must reach before proceeding.
- **Intuition.** Wait until the group is ready.
- **Mathematics.** Combining unfinished partials is invalid.
- **Programming.** Our CPU kernels use task completion instead of hand-written barriers.
- **Related.** [Synchronization](#synchronization).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#partials).

### Baseline

- **Definition.** The stated procedure or configuration against which a candidate is compared.
- **Intuition.** An improvement has meaning relative to a particular comparison.
- **Programming.** Keep the baseline's input, output contract and timing boundary comparable to the candidate's.
- **Related.** [Benchmark](#benchmark), [speedup](#speedup).
- **Introduced in.** [Reading Research Papers](/course/part-8/research-foundations/reading-research-papers#reading-for-a-decision).

### Batch

- **Definition.** A group of examples processed together.
- **Intuition.** Baking a tray of biscuits instead of one at a time.
- **Programming.** Usually the first axis.
- **Related.** [Axis](#axis).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Benchmark

- **Definition.** A controlled measurement experiment with a declared workload and timing boundary.
- **Intuition.** Ask one reproducible performance question.
- **Mathematics.** Compare equivalent work and repeated estimates.
- **Programming.** Passing timings do not establish correctness.
- **Related.** [Throughput](#throughput).
- **Introduced in.** [Part V](/workshop/benchmarking#question).

### Bias

- **Definition.** The constant a neuron adds to its weighted sum.
- **Intuition.** Moves the threshold.
- **Mathematics.** The $b$ in $xw + b$.
- **Related.** [Neuron](#neuron), [Weight](#weight).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Bias correction

- **Definition.** Dividing a zero-initialized moving average by its accumulated weight.
- **Intuition.** Correct the initial pull toward the zero starting value.
- **Mathematics.** $\widehat m_t=m_t/(1-\beta^t)$.
- **Programming.** Adam tracks beta powers and corrects both gradient moments.
- **Related.** [Moving average](#moving-average).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Bind group

- **Definition.** A set of numbered resources matching one group in a pipeline layout.
- **Programming.** An input buffer must be bound at the slot declared by the shader.
- **Related.** [Compute pipeline](#compute-pipeline), [storage buffer](#storage-buffer).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#bindings).

### BLAS

- **Definition.** Basic Linear Algebra Subprograms: standard vector and matrix operation interfaces.
- **Intuition.** A shared vocabulary for numerical library operations.
- **Mathematics.** Levels 1, 2 and 3 cover vector, matrix-vector and matrix-matrix families.
- **Programming.** This milestone explains BLAS without linking a native implementation.
- **Related.** [GEMM](#gemm).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Blocking

- **Definition.** Splitting a computation into tiles that fit in the cache.
- **Intuition.** Work at a desk in small piles instead of walking to the archive for each page.
- **Programming.** Implemented in [Optimized Matrix Multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication).
- **Related.** [Loop order](#loop-order), [cache line](#cache-line).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#loop-orders).

### Borrow

- **Definition.** Temporary access to a value in Rust without taking ownership of it.
- **Intuition.** Lending a book: the owner keeps it.
- **Programming.** `&x` may be shared many times; `&mut x` is exclusive.
- **Related.** [Slice](#slice).
- **Introduced in.** [Gradients](/course/theory/05-gradients#borrowing).

### Box

- **Definition.** An owning pointer. `Box::new` stores a nonzero-sized value on the heap.
- **Intuition.** A value in a box, held by one person.
- **Programming.** `Box::new(value)`.
- **Related.** [Smart pointer](#smart-pointer), [Rc](#rc).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#box).

### Branch divergence

- **Definition.** A condition in which invocations executing together take different paths.
- **Programming.** Different lane masks can leave some execution lanes idle while a path runs.
- **Related.** [Subgroup](#subgroup).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Broadcasting

- **Definition.** Combining tensors of different shapes by repeating along axes of size 1 or missing axes.
- **Intuition.** One sender, many receivers.
- **Mathematics.** $C_{ij} = A_{i0} + B_{0j}$ for shapes $[m, 1]$ and $[1, n]$.
- **Programming.** `broadcast_shapes`, `Tensor::broadcast_to`.
- **Related.** [Zero stride](#zero-stride), [shape](#shape).
- **Introduced in.** [Broadcasting](/course/part-3/theory/05-broadcasting#rule).

### Buffer mapping

- **Definition.** Requesting host access to a range of a GPU buffer.
- **Programming.** Read mapped bytes only after successful mapping and while the range view is valid.
- **Related.** [Staging buffer](#staging-buffer), [callback](#callback).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#readback).

### Cache

- **Definition.** Storage retaining copies of data to reduce access cost.
- **Intuition.** Nearby retained data that may be reused.
- **Mathematics.** Capacity and access pattern constrain effective reuse.
- **Programming.** A cache is a hardware mechanism, not tensor ownership.
- **Related.** [Cache line](#cache-line).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#hierarchy).

### Cache coherence

- **Definition.** A mechanism keeping participating cores' views of shared cached memory consistent.
- **Intuition.** Coordinate copies of shared memory.
- **Mathematics.** Cache-line transfers can cost time without changing mathematical results.
- **Programming.** It does not replace program synchronization.
- **Related.** [False sharing](#false-sharing).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#false-sharing).

### Cache hit

- **Definition.** A requested value being found in a cache.
- **Intuition.** The nearby copy is available.
- **Mathematics.** Hits change effective traffic and access costs.
- **Programming.** A hit is not a source-level guarantee.
- **Related.** [Cache miss](#cache-miss).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#hierarchy).

### Cache line

- **Definition.** The fixed-size block in which data moves between memory and cache.
- **Intuition.** You cannot borrow a page, only the whole chapter.
- **Programming.** On the test Mac, `sysctl hw.cachelinesize` reported 128 bytes, the size of 16 `f64` values.
- **Related.** [Spatial locality](#spatial-locality).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#cache).

### Cache miss

- **Definition.** A request not being satisfied by the cache level being examined.
- **Intuition.** Ask another level for the data.
- **Mathematics.** A miss can fetch neighboring bytes as a line.
- **Programming.** A miss is a performance event, not a correctness failure.
- **Related.** [Cache hit](#cache-hit).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#hierarchy).

### Callback

- **Definition.** A function or closure registered for invocation after an event.
- **Programming.** A map callback communicates a success or error to the host.
- **Related.** [Channel](#channel), [buffer mapping](#buffer-mapping).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency).

### Cargo

- **Definition.** Rust's build tool and package manager.
- **Intuition.** The command that compiles, tests, runs and documents Rust code, and downloads dependencies.
- **Programming.** `cargo build`, `cargo test`, `cargo run --example name`, `cargo doc --open`.
- **Related.** [Crate](#crate), [package](#package), [workspace](#workspace).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Catastrophic cancellation

- **Definition.** The loss of significant digits when two nearly equal floating-point numbers are subtracted.
- **Intuition.** If two numbers agree in their first 12 of 16 digits, their difference keeps only about 4 trustworthy digits.
- **Mathematics.** For $a \approx b$, the relative error of $a - b$ can be much larger than the relative errors of $a$ and $b$.
- **Programming.** The main cause of rounding error in `f(x + h) - f(x)` when `h` is tiny.
- **Related.** [Rounding error](#rounding-error), [floating-point number](#floating-point-number), [step size](#step-size).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-smaller-is-not-always-better).

### Cell

- **Definition.** Interior mutability by copying values in and out.
- **Intuition.** A slot you can swap, but never point into.
- **Programming.** `Cell<f64>` holds data and gradient.
- **Related.** [RefCell](#refcell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#cell).

### Central difference

- **Definition.** The derivative approximation $f'(x) \approx \dfrac{f(x+h) - f(x-h)}{2h}$.
- **Intuition.** The slope between two points placed symmetrically around $x$.
- **Mathematics.** Its truncation error is $O(h^2)$ when the third derivative is bounded near the point.
- **Programming.** `deriva_core::central_difference(f, x, h)`.
- **Related.** [Forward difference](#forward-difference), [order of accuracy](#order-of-accuracy).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Chain rule

- **Definition.** The rule for differentiating a composition: the outer slope at the inner value, times the inner slope.
- **Intuition.** Rates multiply along a chain of gears.
- **Mathematics.** $\frac{d}{dx} f(g(x)) = f'(g(x))\,g'(x)$.
- **Programming.** The basis of backpropagation.
- **Related.** [Function composition](#function-composition), [local derivative](#local-derivative).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#chain-rule-statement).

### Channel

- **Definition.** A message-passing connection with sending and receiving endpoints.
- **Programming.** A staging readback uses a channel to deliver a map result from a callback.
- **Related.** [Callback](#callback), [synchronization](#synchronization).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency).

### Checked arithmetic

- **Definition.** Arithmetic that reports overflow instead of wrapping.
- **Intuition.** A counter that says "full" instead of rolling over to 0.
- **Programming.** `a.checked_mul(b)` returns `Option`.
- **Related.** [Element count](#element-count), [overflow](#overflow).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#usize).

### Claim boundary

- **Definition.** The set of conditions for which the presented evidence supports a conclusion.
- **Intuition.** The result belongs to the comparison that produced it.
- **Programming.** Record relevant hardware, precision, input shape, layout, software and time boundary before generalizing performance.
- **Related.** [Baseline](#baseline), [benchmark](#benchmark).
- **Introduced in.** [Reading Research Papers](/course/part-8/research-foundations/reading-research-papers#write-the-claim-boundary).

### Classification

- **Definition.** Predicting which of a finite list of classes an example belongs to.
- **Intuition.** Choose a category rather than estimate a measurement.
- **Mathematics.** The target is a class index $y$ with $0\le y<C$.
- **Programming.** Dataset stores class labels in `Vec<usize>`.
- **Related.** [Regression](#regression).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#objective).

### Closure

- **Definition.** In Rust, an anonymous function that can capture variables from the scope where it is written.
- **Intuition.** A function you write inline, on the spot, which can "remember" nearby values.
- **Programming.** `let a = 4.0; let line = |x: f64| a * x;` creates a closure that captures `a`.
- **Related.** [Pure function](#pure-function), [trait bound](#trait-bound).
- **Introduced in.** [Rust Building Blocks §2](/course/theory/08-rust-building-blocks#_2-closures-functions-you-write-inline).

### Coalescing

- **Definition.** Combining nearby GPU memory accesses into fewer transactions when the hardware permits.
- **Mathematics.** In a compact binary32 array, consecutive indices start four bytes apart.
- **Programming.** Adjacent invocations reading adjacent entries can improve memory access efficiency.
- **Related.** [Lane](#lane), [spatial locality](#spatial-locality).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#memory-access).

### Codomain

- **Definition.** The set that a function's outputs are declared to belong to.
- **Intuition.** The "type" of the output, which is not necessarily every value the function actually produces.
- **Mathematics.** In $f : A \to B$, the codomain is $B$.
- **Programming.** Like a declared return type.
- **Related.** [Domain](#domain), [range](#range).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Collective

- **Definition.** A communication operation with group-wide semantics.
- **Intuition.** Each participant plays its role in a shared operation.
- **Programming.** Match call order, buffer counts and types according to the operation's contract.
- **Related.** [All-reduce](#all-reduce), [Gradient bucket](#gradient-bucket).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#distributed-step).

### Column-major order

- **Definition.** A layout in which the first index changes fastest.
- **Intuition.** Store the table column by column.
- **Mathematics.** $s_0 = 1$, $s_k = d_{k-1}s_{k-1}$.
- **Programming.** Fortran, MATLAB, Julia.
- **Related.** [Row-major order](#row-major-order).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#row-major).

### Command buffer

- **Definition.** A finished recording of GPU commands for submission.
- **Programming.** Finishing an encoder produces a command buffer. The queue executes submitted commands.
- **Related.** [Command queue](#command-queue).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#host-commands).

### Command queue

- **Definition.** The object through which a device receives and orders commands.
- **Programming.** Submit the producer before a dependent consumer on the same queue.
- **Related.** [Command buffer](#command-buffer).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#host-commands).

### Compressed sparse row

- **Definition.** A row-oriented storage format for sparse matrices, commonly abbreviated CSR.
- **Intuition.** Group stored values by row and keep a directory of row boundaries.
- **Mathematics.** With $m$ rows and $k$ stored elements, CSR uses $m+1$ row offsets and $k$ entries in each of the value and column-index arrays.
- **Programming.** An empty row has equal start and end offsets.
- **Related.** [Sparsity](#sparsity).
- **Introduced in.** [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors#sparse-structure).

### Computational graph

- **Definition.** Nodes for values and operations, joined by edges from inputs to results. Unrelated to the graph of a function.
- **Intuition.** A wiring diagram of a calculation.
- **Programming.** Linked `Value`s.
- **Related.** [Node](#node), [Edge](#edge), [Directed acyclic graph](#directed-acyclic-graph).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Compute pass

- **Definition.** An encoded command scope for compute operations.
- **Programming.** A pass sets the pipeline and resource bindings, then records one or more dispatches.
- **Related.** [Dispatch](#dispatch), [command buffer](#command-buffer).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#host-commands).

### Compute pipeline

- **Definition.** A reusable configuration for a compute entry point and its resource layout.
- **Programming.** Use the same pipeline to run one kernel over different input buffers.
- **Related.** [Compute pass](#compute-pass), [bind group](#bind-group).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#host-commands).

### Compute-bound

- **Definition.** Limited mainly by arithmetic execution in a stated workload and environment.
- **Intuition.** The calculation dominates the cost.
- **Mathematics.** Arithmetic throughput constrains completion rate.
- **Programming.** More expensive maps can have different scaling from cheap ones.
- **Related.** [Bandwidth-bound](#bandwidth-bound).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#model).

### Concurrency

- **Definition.** Organization of multiple activities whose progress can overlap.
- **Intuition.** Several activities remain in progress.
- **Mathematics.** Interleaving need not reduce total arithmetic work.
- **Programming.** A single core can run concurrent activities without simultaneous arithmetic.
- **Related.** [Parallelism](#parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

### Condition number

- **Definition.** For a quadratic bowl, the ratio of the largest to the smallest curvature.
- **Intuition.** How elongated the valley is.
- **Mathematics.** For the quadratic $x^2+10y^2$, the Hessian condition number in the Euclidean norm is $20/2=10$.
- **Programming.** Large values make plain gradient descent slow.
- **Related.** [Curvature](#curvature), [gradient descent](#gradient-descent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#two-curvatures).

### Confidence interval

- **Definition.** An interval constructed by a procedure intended to cover its target statistic at a stated long-run rate under assumptions.
- **Intuition.** Uncertainty in an estimate rather than a universal performance range.
- **Mathematics.** A 95% interval is not 95% of individual call times.
- **Programming.** Independent process repeats can expose variation missed within one run.
- **Related.** [Sample](#sample).
- **Introduced in.** [Part V](/workshop/benchmarking#sampling).

### Confounding factor

- **Definition.** A condition that varies with the comparison and supplies an alternative explanation for the observed effect.
- **Intuition.** If the schedule changes whenever the worker count changes, either can explain a timing difference.
- **Programming.** Hold worker count fixed when studying a CPU schedule at that count.
- **Related.** [Paired trial](#paired-trial), [claim boundary](#claim-boundary).
- **Introduced in.** [Designing Experiments](/course/part-8/research-foundations/designing-experiments#pair-observations).

### Contiguous

- **Definition.** Elements in row-major order occupy consecutive memory cells.
- **Intuition.** Seats side by side with no gaps.
- **Programming.** `Tensor::is_contiguous`, `Tensor::as_slice`.
- **Related.** [Stride](#stride), [view](#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#contiguous).

### Contour line

- **Definition.** A line joining inputs at which a function has the same value.
- **Intuition.** A line of equal altitude on a hiking map.
- **Mathematics.** The set of points with $f(x, y) = c$.
- **Related.** [Surface](#surface), [gradient](#gradient).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs).

### Contracted arithmetic

- **Definition.** Arithmetic that combines multiple source operations into a single operation with a different rounding sequence where permitted.
- **Mathematics.** Multiplication followed by addition can round twice. A fused multiply-add rounds the ideal product plus addend once.
- **Programming.** A multiply-add can round once where separate multiplication and addition round twice.
- **Related.** [Rounding error](#rounding-error).
- **Introduced in.** [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds).

### Convergence

- **Definition.** In an iterative method, meeting the stopping tolerance.
- **Intuition.** Progress has settled.
- **Mathematics.** Here: $\lVert\nabla f\rVert \le$ tolerance.
- **Programming.** `StopReason::Converged`. It does not prove that the minimum was found.
- **Related.** [Divergence](#divergence), [gradient descent](#gradient-descent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#stopping).

### Core

- **Definition.** A processor execution resource capable of running an instruction stream.
- **Intuition.** An execution resource, rather than a task list.
- **Mathematics.** Ideal independent work can divide across cores.
- **Programming.** A software thread is scheduled onto available resources.
- **Related.** [Thread](#thread).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#cores).

### Correctly rounded

- **Definition.** An operation whose result is the exact mathematical answer rounded to the nearest representable value.
- **Intuition.** The best answer a floating-point format can give.
- **Programming.** IEEE 754 requires correct rounding for basic arithmetic and square root. It lists correctly rounded sine and exponential among recommended operations. Rust specifies unspecified precision for `f64::sin` and `f64::exp`.
- **Related.** [IEEE 754](#ieee-754), [rounding error](#rounding-error).
- **Introduced in.** [Floating-Point Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits).

### CPU

- **Definition.** A central processing unit that executes machine instructions.
- **Intuition.** The processor running the numerical loops.
- **Mathematics.** Its running time depends on work and data supply.
- **Programming.** Rust compiles to instructions for its target ISA.
- **Related.** [Instruction](#instruction).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Crate

- **Definition.** The unit of code the Rust compiler builds at once: a library or a binary (program).
- **Intuition.** A box of code; roughly what other languages call a library.
- **Programming.** `deriva-core` is a library crate. In code, its name is written `deriva_core`.
- **Related.** [Package](#package), [crate root](#crate-root), [module](#module).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Crate root

- **Definition.** The source file the compiler starts from when building a crate: `src/lib.rs` for a library, `src/main.rs` for a binary.
- **Programming.** It declares modules (`pub mod differentiation;`) and re-exports the public API (`pub use`).
- **Related.** [Crate](#crate), [module](#module).
- **Introduced in.** [Numerical Derivatives in Rust, step 3](/course/implementation/01-numerical-derivatives#step-3-—-the-crate-root-lib-rs).

### Critical point

- **Definition.** A point where the gradient is zero.
- **Intuition.** Level ground: a valley floor, a peak or a pass.
- **Mathematics.** $\nabla f(\mathbf{x}) = \mathbf{0}$.
- **Related.** [Saddle point](#saddle-point), [gradient](#gradient).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Cross-entropy

- **Definition.** For these single-class targets, the mean negative log probability assigned to the correct class.
- **Intuition.** Penalize confident incorrect predictions strongly.
- **Mathematics.** $L=-\frac1B\sum_r\ln p_{r,y_r}$.
- **Programming.** cross_entropy accepts logits, not softmax probabilities.
- **Related.** [Softmax](#softmax).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#cross-entropy).

### Curvature

- **Definition.** The rate at which a slope itself changes.
- **Intuition.** How sharply the ground bends.
- **Mathematics.** For $\frac{c}{2}x^2$ the curvature is $c$.
- **Programming.** It limits the learning rate.
- **Related.** [Learning rate](#learning-rate), [condition number](#condition-number).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).

## D–F

### Data augmentation

- **Definition.** Creating task-appropriate altered examples for training.
- **Intuition.** Teach an intended invariance using transformed observations.
- **Mathematics.** The transformation should preserve the task's intended target or change it consistently.
- **Programming.** Discussed as an alternative; not implemented in Part IV.
- **Related.** [Regularization](#regularization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#alternatives).

### Data leakage

- **Definition.** Information unavailable under the intended learning protocol influencing fitting or selection.
- **Intuition.** Letting part of the answer enter through a side door.
- **Mathematics.** Statistics fitted on held-out examples can bias evaluation.
- **Programming.** Fit Standardizer on training data only; do not tune on the test set.
- **Related.** [Test set](#test-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Data parallelism

- **Definition.** Applying one computation to different regions of data.
- **Intuition.** Split the values while keeping the rule.
- **Mathematics.** A map computes y_i=f(x_i) independently.
- **Programming.** Disjoint outputs and immutable inputs avoid shared writes.
- **Related.** [Task parallelism](#task-parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/07-data-parallelism#map-and-zip).

### Data race

- **Definition.** Unsynchronized conflicting cross-thread accesses to the same memory location, with at least one write.
- **Intuition.** Two workers conflict without a safe access protocol.
- **Mathematics.** It is a memory-safety issue, distinct from rounded arithmetic.
- **Programming.** Safe Rust's ownership and synchronization rules prevent it.
- **Related.** [Logical race](#logical-race).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Dead-code elimination

- **Definition.** Removes work whose removal cannot change the promised observable behavior of a program.
- **Intuition.** A computed value can be unused while its error is observable.
- **Programming.** Part VII's forward runner preserves the errors of all declared nodes.
- **Related.** [Graph rewrite](#graph-rewrite).
- **Introduced in.** [Part VII theory](/course/part-7/theory/03-graph-optimization#safe-rewrite).

### Deadlock

- **Definition.** A waiting dependency cycle that prevents progress.
- **Intuition.** Each participant waits for someone who cannot advance.
- **Mathematics.** A cycle of lock dependencies can block forever.
- **Programming.** Joining while holding a lock needed by the joined worker can deadlock.
- **Related.** [Mutex](#mutex).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#partials).

### Dense layer

- **Definition.** An affine layer in which every input feature connects to every output unit.
- **Intuition.** Each output has its own weighted combination of all inputs.
- **Mathematics.** $Z=XW+b$.
- **Programming.** Linear stores a weight matrix and bias vector as Var leaves.
- **Related.** [Layer](#layer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#layer-preview).

### Depth-first search

- **Definition.** A traversal that follows one route as deep as possible before another.
- **Intuition.** Explore one corridor to its end.
- **Programming.** `graph::topological_order`.
- **Related.** [Post-order](#post-order).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#dfs).

### Derivative

- **Definition.** The instantaneous rate of change of a function: $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$, when the limit exists.
- **Intuition.** How steep the graph is at exactly one point; the slope of the tangent line.
- **Mathematics.** Written $f'(x)$, $\frac{df}{dx}$ or $\frac{dy}{dx}$.
- **Programming.** Approximated in Release 0.1 by finite differences. Computed exactly (up to rounding) by automatic differentiation from Release 0.4.
- **Related.** [Limit](#limit), [tangent line](#tangent-line), [differentiable](#differentiable).
- **Introduced in.** [Understanding Derivatives §4](/course/theory/02-derivatives#_4-the-derivative).

### Derive

- **Definition.** An attribute, `#[derive(...)]`, that asks the compiler to generate standard trait implementations.
- **Intuition.** Boilerplate written for you.
- **Programming.** `#[derive(Debug, Clone, Copy, PartialEq)]` on `DerivativeError`. `Eq` cannot be derived for types containing `f64`, because `NaN != NaN`.
- **Related.** [Trait](#trait).
- **Introduced in.** [Rust Building Blocks §6](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq).

### Deterministic reduction

- **Definition.** A reduction with an explicitly stable arithmetic grouping within a stated environment.
- **Intuition.** Fix the tree while workers may change.
- **Mathematics.** Fixed chunk sums followed by a fixed combine define the result.
- **Programming.** This is not exact real arithmetic or a NaN-payload guarantee.
- **Related.** [Reduction](#reduction).
- **Introduced in.** [Part V](/course/part-5/theory/07-data-parallelism#reductions).

### Device

- **Definition.** The logical GPU context used to create and own resources.
- **Programming.** Buffers and pipelines are associated with the device that made them.
- **Related.** [Adapter](#adapter), [device memory](#device-memory).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#device-setup).

### Device memory

- **Definition.** Memory accessible by the device under the resource's usage and access rules.
- **Programming.** Host and device may share physical memory while retaining separate synchronization requirements.
- **Related.** [Unified memory](#unified-memory), [host](#host).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Differentiable

- **Definition.** A function is differentiable at $x$ if its derivative exists there.
- **Intuition.** The graph is smooth at that point: no corner, break or vertical tangent.
- **Mathematics.** $|x|$ is not differentiable at $0$; the left and right limits are $-1$ and $1$.
- **Related.** [Derivative](#derivative).
- **Introduced in.** [Understanding Derivatives §5](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist).

### Directed acyclic graph

- **Definition.** A graph whose edges have a direction and never form a loop. Abbreviated DAG.
- **Intuition.** One-way streets with no way back.
- **Related.** [Computational graph](#computational-graph), [Topological order](#topological-order).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Directional derivative

- **Definition.** The slope of a function in a chosen direction.
- **Intuition.** How steep the ground is if you walk that way.
- **Mathematics.** $\nabla f \cdot \mathbf{u}$ for a unit vector $\mathbf{u}$.
- **Related.** [Gradient](#gradient), [dot product](#dot-product), [unit vector](#unit-vector).
- **Introduced in.** [Gradients](/course/theory/05-gradients#directional).

### Dispatch

- **Definition.** A command that runs a compute entry point across a grid of workgroups.
- **Mathematics.** With $n$ outputs and $s$ invocations per group, use $\lceil n/s\rceil$ groups.
- **Programming.** Round the group count up and guard the excess invocation positions.
- **Related.** [Invocation](#invocation), [compute pass](#compute-pass).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic).

### Dispatch instrumentation

- **Definition.** Observes which calls reach a particular implementation.
- **Intuition.** Measure whether the configured kernel was actually called.
- **Programming.** A test kernel records forward and both gradient products, independently of checking their values.
- **Related.** [Kernel selection](#kernel-selection).
- **Introduced in.** [Part VII theory](/course/part-7/theory/06-kernel-selection#training-kernel).

### Divergence

- **Definition.** In an iterative method, moving ever farther from a solution.
- **Intuition.** Each overshoot is bigger than the last.
- **Mathematics.** For $c>0$ and a nonzero starting point, gradient descent on $\frac{c}{2}x^2$ diverges when $\eta>2/c$. The update multiplies each point by $1-\eta c$, whose magnitude then exceeds one.
- **Programming.** `StopReason::Diverged` is reported once a number is no longer finite.
- **Related.** [Convergence](#convergence), [learning rate](#learning-rate).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).

### Doc test

- **Definition.** A code example inside Rust documentation comments that `cargo test` compiles and runs.
- **Intuition.** Documentation that fails the build if it stops being true.
- **Programming.** The examples in the `///` comments on `forward_difference` and `central_difference`.
- **Related.** [Unit test](#unit-test), [integration test](#integration-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Domain

- **Definition.** The set of inputs a function accepts.
- **Intuition.** Which values you are allowed to put into the machine.
- **Mathematics.** In $f : A \to B$, the domain is $A$. The domain of $\sqrt{x}$ (over the real numbers) is $x \ge 0$.
- **Programming.** Evaluating `f64::sqrt` outside its domain returns `NaN` rather than an error.
- **Related.** [Codomain](#codomain), [range](#range), [NaN](#nan).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Dot product

- **Definition.** The sum of the products of matching components of two vectors.
- **Intuition.** A measure of how much two arrows agree.
- **Mathematics.** $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$.
- **Programming.** `a.iter().zip(b).map(|(x, y)| x * y).sum()`, after checking the lengths.
- **Related.** [Vector](#vector), [norm](#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Dropout

- **Definition.** A regularization technique that randomly removes activation contributions during training.
- **Intuition.** Require a model to work with changing subsets of its signals.
- **Mathematics.** Training-time sampling needs a corresponding inference convention.
- **Programming.** Discussed only; this part has no train/eval mode for dropout.
- **Related.** [Regularization](#regularization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#alternatives).

### Dual number

- **Definition.** A pair of value and tangent with $\epsilon^2 = 0$.
- **Intuition.** A number that carries its own slope.
- **Mathematics.** $v + \dot v\,\epsilon$.
- **Programming.** A struct with overloaded operators.
- **Related.** [Forward mode](#forward-mode), [Tangent](#tangent).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation#dual-numbers).

### Dynamic dispatch

- **Definition.** Selecting a trait-method implementation at runtime through a trait object.
- **Intuition.** Call the appropriate layer behavior through one interface.
- **Mathematics.** No new mathematical operation is implied.
- **Programming.** `Vec<Box<dyn Layer>>` stores differently typed owned layers.
- **Related.** [Trait object](#trait-object).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#rust-layers).

### Eager execution

- **Definition.** Computes the result of an operation when the operation is called.
- **Intuition.** The caller immediately gets a value for the executed operation.
- **Programming.** Part III's Var operations compute values while constructing dynamic differentiation nodes.
- **Related.** [Computational graph](#computational-graph).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#dynamic-recording).

### Early stopping

- **Definition.** Selecting training duration using held-out validation behavior and restoring the best observed model.
- **Intuition.** Keep the best validation epoch instead of automatically keeping the last.
- **Mathematics.** This implementation minimizes validation loss with a strict-improvement rule.
- **Programming.** fit optionally uses patience and restores parameter values, not optimizer state.
- **Related.** [Patience](#patience).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#early-stopping).

### Edge

- **Definition.** A link from an input to an operation that uses it.
- **Intuition.** An arrow in the diagram.
- **Programming.** An entry of `inputs()`.
- **Related.** [Node](#node).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Edition

- **Definition.** A version of the Rust language rules (2015, 2018, 2021, 2024), chosen per crate.
- **Intuition.** Lets the language evolve without breaking old code. It is not the compiler version.
- **Programming.** `edition = "2024"` in `Cargo.toml`. It needs Rust 1.85 or newer.
- **Related.** [Cargo](#cargo).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Element count

- **Definition.** The number of elements of a tensor.
- **Intuition.** Rows times columns, continued.
- **Mathematics.** $N = \prod_k d_k$; 1 for the empty shape.
- **Programming.** `Tensor::len`.
- **Related.** [Shape](#shape).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#element-count).

### Element-wise operation

- **Definition.** An operation computing each output from the corresponding input elements. Broadcasting can map several output indices to the same input element.
- **Intuition.** Each position minds its own business.
- **Mathematics.** $C_i = f(A_i, B_i)$
- **Programming.** `Tensor::map`, `Tensor::zip_with`.
- **Related.** [Hadamard product](#hadamard-product).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#element-wise).

### Enum

- **Definition.** A type whose value is exactly one of a listed set of variants, each of which can carry data.
- **Intuition.** "One of these possibilities", with details attached.
- **Programming.** `DerivativeError` has six variants. `match` must handle every variant, so adding one makes the compiler find every place to update.
- **Related.** [Result](#result).
- **Introduced in.** [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and).

### Epoch

- **Definition.** One pass over the training examples.
- **Intuition.** Every training row gets a turn.
- **Mathematics.** With $N$ examples and batch size $B$, there are $\lceil N/B\rceil$ updates if the final short batch is kept.
- **Programming.** train_epoch shuffles row indices and consumes all chunks.
- **Related.** [Mini-batch](#mini-batch).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#training-loop).

### Error source

- **Definition.** The underlying error that caused another error.
- **Intuition.** "It failed, because …"
- **Programming.** `std::error::Error::source`.
- **Related.** [Result](#result).
- **Introduced in.** [Gradients](/course/theory/05-gradients#error-source).

### Evaluation trace

- **Definition.** The list of primitive operations a program performs, with values. Also called a Wengert list.
- **Intuition.** A log of the arithmetic.
- **Related.** [Primitive operation](#primitive-operation), [Tape](#tape).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Execution engine

- **Definition.** Organizes operations, dependencies and values into calls that produce a result.
- **Intuition.** Choose when an operation runs and which backend receives it.
- **Programming.** An ordered runner calls a backend for each node, then returns the selected value.
- **Related.** [Backend](#backend).
- **Introduced in.** [Part VII theory](/course/part-7/theory/01-execution-engines#engine-roles).

### Experiment artifact

- **Definition.** A retained source, binary, input, command, environment record or observation that supports rerunning or auditing an experiment.
- **Intuition.** Preserve the procedure and evidence from which others can reconstruct the result.
- **Programming.** Keep the actual source changes, dependency lockfile, launch command and trial rows, including undesirable results.
- **Related.** [Benchmark](#benchmark), [paired trial](#paired-trial).
- **Introduced in.** [Reproducible Measurements](/course/part-8/research-foundations/reproducible-measurements#record-what-ran).

### Exploding gradient

- **Definition.** Large growth in gradient magnitude, which can occur when successive local Jacobians amplify the propagated direction.
- **Intuition.** Small nudges amplified at every link.
- **Mathematics.** $1.5^{50} \approx 6.4 \times 10^8$.
- **Related.** [Vanishing gradient](#vanishing-gradient), [chain rule](#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#when-chains-misbehave).

### Expression swell

- **Definition.** The growth of symbolic derivatives far beyond the original formula.
- **Intuition.** The answer is correct but enormous.
- **Mathematics.** The fully expanded product rule has $n$ terms with $n$ factors each before simplification.
- **Related.** [Symbolic differentiation](#symbolic-differentiation).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#expression-swell).

### False sharing

- **Definition.** Contention caused by different workers accessing distinct mutable values on the same cache line.
- **Intuition.** Independent variables share a hardware transfer unit.
- **Mathematics.** Disjoint element intervals can intersect one physical line.
- **Programming.** Safe disjoint slices may still suffer this performance effect.
- **Related.** [Cache coherence](#cache-coherence).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#false-sharing).

### Fan-in

- **Definition.** The number of input connections to an output unit.
- **Intuition.** How many terms feed this weighted sum.
- **Mathematics.** For weights of shape $[I,O]$, fan-in is $I$.
- **Programming.** Init uses it to scale random weights.
- **Related.** [Fan-out](#fan-out).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#xavier-he).

### Fan-out

- **Definition.** The number of edges leaving a node.
- **Intuition.** How many places use it.
- **Related.** [Gradient accumulation](#gradient-accumulation).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Fat pointer

- **Definition.** A pointer that also carries extra information, such as a length.
- **Intuition.** An address with a size written next to it.
- **Programming.** `&[f64]`, `Arc<[f64]>`.
- **Related.** [Slice](#slice), [Arc](#arc).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc).

### Feature

- **Definition.** A numerical input supplied to a model, or a learned intermediate representation in a hidden layer.
- **Intuition.** A measurement or representation the next computation can use.
- **Mathematics.** A row $x$ has entries $x_1,\ldots,x_I$.
- **Programming.** Dataset features are rows of a Tensor; hidden activations become later-layer features.
- **Related.** [Input](#input).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#weighted-sum).

### Feedforward network

- **Definition.** A network whose forward computation moves from inputs toward outputs without feedback loops in that computation.
- **Intuition.** Pass a signal through successive stages.
- **Mathematics.** $f=f_n\circ\cdots\circ f_1$.
- **Programming.** Sequential evaluates its ordered layers.
- **Related.** [Multilayer perceptron](#multilayer-perceptron).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Finite difference

- **Definition.** An approximation of a derivative that uses function values at points a finite distance $h$ apart.
- **Intuition.** Replace "the limit as $h \to 0$" with "a small, fixed $h$".
- **Related.** [Forward difference](#forward-difference), [central difference](#central-difference), [step size](#step-size).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Finite math assumption

- **Definition.** WGSL permission to assume overflow, NaN and infinity do not occur during execution.
- **Programming.** Validate inputs and use numerically bounded expressions before relying on a shader result.
- **Related.** [NaN](#nan), [overflow](#overflow).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#float-contract).

### Floating-point number

- **Definition.** A number stored as a sign, a fixed number of significant binary digits and an exponent. Rust's `f64` follows the IEEE-754 double-precision standard.
- **Intuition.** Scientific notation in binary, with about 16 significant decimal digits.
- **Mathematics.** The finite values form a finite subset of the real numbers. For normal values, spacing increases at powers of two; subnormal values have constant spacing.
- **Programming.** `f64` in Rust; `number` in JavaScript.
- **Related.** [IEEE 754](#ieee-754), [significand](#significand), [spacing](#spacing), [machine epsilon](#machine-epsilon), [NaN](#nan).
- **Introduced in.** [Numbers Inside a Computer §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary).

### Flop

- **Definition.** One floating-point operation.
- **Intuition.** A unit of arithmetic work.
- **Mathematics.** A matrix product needs about $2mnk$.
- **Related.** [Matrix multiplication](#matrix-multiplication).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#cost).

### Forward difference

- **Definition.** The derivative approximation $f'(x) \approx \dfrac{f(x+h) - f(x)}{h}$.
- **Intuition.** The slope of the secant line from $x$ to a point a little to its right.
- **Mathematics.** For a smooth function its truncation error is $O(h)$. In exact arithmetic, applying the formula to $f(x)=x^2$ gives $2x+h$.
- **Programming.** `deriva_core::forward_difference(f, x, h)`.
- **Related.** [Central difference](#central-difference), [secant line](#secant-line).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Forward mode

- **Definition.** Automatic differentiation that carries derivatives from inputs to outputs.
- **Intuition.** If this input moves, what moves?
- **Mathematics.** One pass per input coordinate to materialize the full Jacobian using coordinate seeds. One directional derivative needs one seed.
- **Related.** [Reverse mode](#reverse-mode), [Dual number](#dual-number).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Forward pass

- **Definition.** Computing values from leaves to root.
- **Intuition.** Running the calculation.
- **Programming.** Evaluating an expression of `Value`s.
- **Related.** [Backward pass](#backward-pass).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#forward-pass).

### Function

- **Definition.** A rule that assigns to each allowed input exactly one output.
- **Intuition.** A consistent machine: same input in, same output out.
- **Mathematics.** Written $f : A \to B$ and $y = f(x)$.
- **Programming.** A *pure* program function behaves like a mathematical function.
- **Related.** [Domain](#domain), [graph](#graph), [pure function](#pure-function).
- **Introduced in.** [Understanding Functions §1](/course/theory/01-functions#_1-the-idea-a-rule-that-turns-each-input-into-exactly-one-output).

### Function composition

- **Definition.** Feeding one function's output into another.
- **Intuition.** A pipeline.
- **Mathematics.** $(f \circ g)(x) = f(g(x))$.
- **Programming.** `f(g(x))`.
- **Related.** [Function](#function), [chain rule](#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#_1-function-composition).

### Function pointer

- **Definition.** A value of type `fn(A) -> B` that refers to a function.
- **Intuition.** A function treated as data, with no captured environment.
- **Programming.** Non-capturing closures convert to function pointers automatically. The integration tests store them in a `Vec` of test cases.
- **Related.** [Closure](#closure), [trait object](#trait-object).
- **Introduced in.** [Numerical Derivatives in Rust, step 5](/course/implementation/01-numerical-derivatives#step-5-—-integration-tests).

### Fused multiply-add

- **Definition.** Computes a product plus an addend with one final rounding.
- **Intuition.** Round the whole expression once.
- **Programming.** Rust's f64::mul_add can differ from separately rounded multiplication and addition.
- **Related.** [Operator fusion](#operator-fusion).
- **Introduced in.** [Part VII theory](/course/part-7/theory/04-operator-fusion#rounding-order).

### Future

- **Definition.** A Rust value that can be polled to make progress toward an eventual result.
- **Programming.** A small synchronous app can poll an adapter request to completion using an executor.
- **Related.** [Adapter](#adapter).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#rust-async).

## G–M

### GEMM

- **Definition.** General matrix-matrix multiplication with scaling and optional transposition.
- **Intuition.** A standard generalized matrix product.
- **Mathematics.** C becomes alpha op(A)op(B)+beta C.
- **Programming.** The teaching crate implements the simpler ordinary rank-two product.
- **Related.** [BLAS](#blas).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Generalization

- **Definition.** Useful prediction behavior on examples outside model fitting and selection.
- **Intuition.** Work beyond the examples used to choose the model.
- **Mathematics.** Held-out performance estimates it under a stated data-sampling protocol.
- **Programming.** Reserve test data until model choices are fixed.
- **Related.** [Overfitting](#overfitting).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Generalization gap

- **Definition.** A difference between training and held-out performance for the same metric and fixed model.
- **Intuition.** Compare fitting with behavior on fresh examples.
- **Mathematics.** Use comparable losses or accuracies, not different reductions.
- **Programming.** Evaluate the final model on both sets; epoch trace loss uses changing parameters.
- **Related.** [Generalization](#generalization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Generic

- **Definition.** Code written once for any type that meets stated requirements, using type parameters such as `F`.
- **Intuition.** A placeholder for a type, just as a variable is a placeholder for a value.
- **Programming.** `fn forward_difference<F>(f: F, ...) where F: Fn(f64) -> f64`.
- **Related.** [Trait bound](#trait-bound), [monomorphization](#monomorphization), [trait object](#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### GPU

- **Definition.** Graphics processing unit, a processor organized to run many similar computations concurrently.
- **Programming.** One kernel can apply the same formula to many tensor entries.
- **Related.** [Lane](#lane), [throughput](#throughput).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Gradient

- **Definition.** The vector of all the partial derivatives of a function at a point.
- **Intuition.** An arrow pointing up the steepest slope.
- **Mathematics.** $\nabla f = (\partial f/\partial x_1, \dots, \partial f/\partial x_n)$.
- **Programming.** `central_gradient(f, &x, h)` returns a `Vec<f64>`.
- **Related.** [Partial derivative](#partial-derivative), [steepest ascent](#steepest-ascent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#the-gradient).

### Gradient accumulation

- **Definition.** Adding contributions to a gradient, within one pass or across passes.
- **Intuition.** Several payments into one account.
- **Mathematics.** $\sum_i \frac{\partial d}{\partial u_i}\frac{\partial u_i}{\partial x}$.
- **Programming.** `+=`, never `=`.
- **Related.** [Zero grad](#zero-grad), [Fan-out](#fan-out).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#within).

### Gradient bucket

- **Definition.** A buffer grouping gradients for one collective operation.
- **Intuition.** Combine small transfers to share the setup cost.
- **Programming.** Bucket size affects when communication can start and how much local computation can overlap it.
- **Related.** [Collective](#collective), [All-reduce](#all-reduce).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#communication-cost).

### Gradient checking

- **Definition.** Comparing a gradient with a numerical estimate of it.
- **Intuition.** A second opinion on your algebra or your code.
- **Mathematics.** One symmetric relative error is $\lVert a-n\rVert/(\lVert a\rVert+\lVert n\rVert)$ when the denominator is positive. Use an absolute check near zero.
- **Programming.** `tests/gradient_descent.rs` checks each hand-written gradient.
- **Related.** [Numerical gradient](#numerical-gradient).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-3-—-integration-tests).

### Gradient descent

- **Definition.** Minimising a function by repeatedly stepping against its gradient.
- **Intuition.** Walking downhill in fog, feeling the slope underfoot.
- **Mathematics.** $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$.
- **Programming.** `deriva_core::gradient_descent`.
- **Related.** [Gradient](#gradient), [learning rate](#learning-rate).
- **Introduced in.** [Gradients](/course/theory/05-gradients#gradient-descent).

### Grain size

- **Definition.** Useful work represented by a scheduled unit or splitting policy.
- **Intuition.** Choose how much work to hand out at a time.
- **Mathematics.** Too many tasks add overhead; too few can leave imbalance.
- **Programming.** A chunk length is not a worker count.
- **Related.** [Load balance](#load-balance).
- **Introduced in.** [Part V](/course/part-5/theory/08-work-partitioning#grain-size).

### Graph

- **Definition.** The set of all points $(x, f(x))$ of a function, usually drawn on a plane.
- **Intuition.** A picture of the function. The horizontal position is the input and the height is the output.
- **Related.** [Function](#function), [slope](#slope).
- **Introduced in.** [Understanding Functions §4](/course/theory/01-functions#_4-graphs-seeing-a-function).

### Graph rewrite

- **Definition.** Substitutes a new graph or execution instruction for an existing pattern under a stated contract.
- **Intuition.** Change the implementation while preserving the promised observations.
- **Programming.** A local match and global use counts support recognition of an eligible CPU fusion.
- **Related.** [Operator fusion](#operator-fusion).
- **Introduced in.** [Part VII theory](/course/part-7/theory/03-graph-optimization#safe-rewrite).

### Graph snapshot

- **Definition.** A JSON record of a computational graph, its values and gradients, and the steps of its backward pass.
- **Intuition.** A photograph of a calculation that another program can open.
- **Programming.** Format `deriva-graph-snapshot`, version 1. Nodes are listed in topological order and steps in execution order.
- **Related.** [Graph](#graph).
- **Introduced in.** [Computational Graph Inspector](/visual-lab/computational-graph-inspector#the-snapshot-format).

### Gustafson’s law {#gustafsons-law}

- **Definition.** With a workload scaled to the worker count, ideal scaled speedup is $s_P+P(1-s_P)$, where $s_P$ is the measured serial time fraction on $P$ workers.
- **Intuition.** More workers can finish a larger problem in the same time.
- **Related.** [Weak scaling](#weak-scaling), [Amdahl’s law](#amdahls-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### Hadamard product

- **Definition.** Element-by-element multiplication.
- **Intuition.** Multiply matching cells.
- **Mathematics.** $(A \odot B)_{ij} = A_{ij}B_{ij}$
- **Programming.** `&a * &b`, `try_mul`.
- **Related.** [Element-wise operation](#element-wise-operation), [matrix multiplication](#matrix-multiplication).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#hadamard).

### Hash set

- **Definition.** A collection of distinct items with fast membership tests.
- **Intuition.** A guest list you can check instantly.
- **Programming.** `HashSet<usize>` of visited ids.
- **Related.** [Depth-first search](#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#hash-set).

### He initialization

- **Definition.** A weight initialization scaled for rectifier signal propagation under approximate assumptions.
- **Intuition.** Compensate for the suppressed negative half of a symmetric signal.
- **Mathematics.** Fan-in normal variant has variance $2/I$ and standard deviation $\sqrt{2/I}$.
- **Programming.** Init::He samples zero-mean normal weights with this scale.
- **Related.** [Initialization](#initialization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#xavier-he).

### Hessian

- **Definition.** The matrix of second partial derivatives of a scalar-valued function.
- **Intuition.** Each entry says how one gradient component changes along one coordinate.
- **Mathematics.** For $g=\nabla f$, entry $H_{ij}$ is $\partial g_i/\partial x_j$.
- **Programming.** Dense storage grows quadratically with parameter count.
- **Related.** [Jacobian](#jacobian), [Hessian-vector product](#hessian-vector-product).
- **Introduced in.** [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation#differentiate-slope).

### Hessian-vector product

- **Definition.** The result of applying a Hessian matrix to a direction vector.
- **Intuition.** Follow the change in each gradient coordinate along one direction.
- **Mathematics.** $H(x)v$ is the derivative of $\nabla f(x+t v)$ with respect to $t$ at $t=0$.
- **Programming.** A derivative transformation can compute this vector without allocating the full Hessian.
- **Related.** [Hessian](#hessian), [Higher-order differentiation](#higher-order-differentiation).
- **Introduced in.** [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation#hessian-vector-product).

### Hidden layer

- **Definition.** An internal network stage whose output is neither original input nor final output.
- **Intuition.** Build intermediate features for later stages.
- **Mathematics.** Its activation can be written $h=\phi(xW+b)$.
- **Programming.** Sequential composes hidden affine maps and activations before final logits.
- **Related.** [Layer](#layer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Higher-order differentiation

- **Definition.** Computing derivatives of order two or higher.
- **Intuition.** Differentiate how the slope changes.
- **Programming.** A gradient represented as plain numbers needs a differentiable computation or another transformation before it can support differentiation again.
- **Related.** [Hessian](#hessian), [Gradient accumulation](#gradient-accumulation).
- **Introduced in.** [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation#differentiate-slope).

### Host

- **Definition.** The processor and program controlling device execution.
- **Programming.** The Rust application prepares tensors, submits commands and requests readback.
- **Related.** [Device](#device).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Hyperbolic tangent

- **Definition.** A smooth function squashing any number into $(-1, 1)$.
- **Intuition.** A soft switch.
- **Mathematics.** $\frac{e^x - e^{-x}}{e^x + e^{-x}}$.
- **Programming.** `value.tanh()`.
- **Related.** [ReLU](#relu).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table).

### Hyperparameter

- **Definition.** A setting chosen by a person rather than learned in training.
- **Intuition.** A dial you set before starting.
- **Programming.** The learning rate is one.
- **Related.** [Parameter](#parameter), [learning rate](#learning-rate).
- **Introduced in.** [Gradients](/course/theory/05-gradients#gradient-descent).

### Identity element

- **Definition.** The value that leaves an operation's other operand unchanged.
- **Intuition.** Adding nothing.
- **Mathematics.** $x + 0 = x$, $x \cdot 1 = x$, $\max(x, -\infty) = x$
- **Programming.** The start of a `fold`.
- **Related.** [Reduction](#reduction).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#empty).

### IEEE 754

- **Definition.** The international standard for floating-point arithmetic used by almost all hardware and languages.
- **Intuition.** The reason Rust, JavaScript, Python and C agree on what `0.1 + 0.2` is.
- **Programming.** Rust's `f64` is IEEE 754 double precision (binary64).
- **Related.** [Floating-point number](#floating-point-number), [correctly rounded](#correctly-rounded).
- **Introduced in.** [Numbers Inside a Computer §1](/course/theory/06-numbers-inside-a-computer#_1-a-computer-cannot-store-every-number).

### Indexed parallel iterator

- **Definition.** A parallel iterator with exact length and exact-position splitting.
- **Intuition.** Parallel work retains a logical sequence.
- **Mathematics.** Ordered collection preserves output positions, not completion order.
- **Programming.** Ranges and slice iterators support positional adapters.
- **Related.** [Iterator](#iterator).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#indexed-order).

### Initialization

- **Definition.** Choosing parameter values before the first training update.
- **Intuition.** Pick the starting point of optimization.
- **Mathematics.** Its scale affects initial signals and gradients.
- **Programming.** Init supports zeros, fixed normal scale, Xavier and He variants.
- **Related.** [Parameter](#parameter).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#symmetry).

### Input

- **Definition.** The value given to a function. Also called the *argument* or the *variable*.
- **Mathematics.** The $x$ in $f(x)$.
- **Related.** [Output](#output), [domain](#domain).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Instruction

- **Definition.** An operation encoded for an instruction set architecture.
- **Intuition.** One machine-level action, rather than one Rust source line.
- **Mathematics.** A mathematical operation can require several instructions.
- **Programming.** Loads, arithmetic and stores implement kernels.
- **Related.** [CPU](#cpu).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Instruction set architecture

- **Definition.** The machine-code contract implemented by a processor.
- **Intuition.** The vocabulary and rules machine programs target.
- **Mathematics.** Different instruction sequences can implement the same formula.
- **Programming.** Compiler targets choose an ISA and available features.
- **Related.** [Microarchitecture](#microarchitecture).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Integration test

- **Definition.** A Cargo test target under `tests/` compiles as a separate crate. It can call only the tested library’s public items.
- **Intuition.** Testing the library the way a user would.
- **Programming.** Files in `crates/<name>/tests/`.
- **Related.** [Unit test](#unit-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Interior mutability

- **Definition.** Modifying data through a shared (`&`) reference, using types such as `Cell` or `RefCell` that enforce safety themselves.
- **Intuition.** A controlled exception to "shared means read-only".
- **Programming.** It explains why `Fn` does not guarantee purity. The scalar and tensor autograd lessons use `RefCell` for state with runtime borrow checking.
- **Related.** [Closure](#closure), [pure function](#pure-function).
- **Introduced in.** [Rust Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do).

### Intermediate representation

- **Definition.** A program description used between stages of translation.
- **Intuition.** Describe the operation dependencies before choosing how to run them.
- **Programming.** A graph IR can express named values, shapes and uses that guide validation or rewriting.
- **Related.** [Lowering](#lowering), [Specialization](#specialization).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#graph-ir).

### Intermediate value

- **Definition.** A value computed on the way from input to output.
- **Intuition.** What flows between two stages of a pipeline.
- **Mathematics.** $u = g(x)$ in $f(g(x))$.
- **Related.** [Function composition](#function-composition).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#_1-function-composition).

### Invocation

- **Definition.** One execution of a GPU entry point.
- **Mathematics.** On one axis the global ID equals group ID times group width plus local ID.
- **Programming.** Its built-in coordinates identify the element or partial result it handles.
- **Related.** [Workgroup](#workgroup), [dispatch](#dispatch).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids).

### Iterator

- **Definition.** A Rust value that produces items one at a time when asked.
- **Intuition.** A lazy conveyor belt.
- **Programming.** `iter`, `iter_mut`, `map`, `zip` and `collect`.
- **Related.** [Slice](#slice), [closure](#closure).
- **Introduced in.** [Gradients](/course/theory/05-gradients#iterators).

### Jacobian

- **Definition.** The table of all partial derivatives of several outputs with respect to several inputs.
- **Intuition.** Every sensitivity at once.
- **Mathematics.** $m$ rows (outputs) by $n$ columns (inputs).
- **Related.** [Forward mode](#forward-mode), [Reverse mode](#reverse-mode).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Join

- **Definition.** Waiting for a worker to finish and observing its completion.
- **Intuition.** Do not consume unfinished work.
- **Mathematics.** Partial results must be ready before combination.
- **Programming.** Scoped workers join automatically; explicit join can inspect a panic.
- **Related.** [Synchronization](#synchronization).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#scoped-threads).

### Kahan summation

- **Definition.** Summation that measures each rounding error and corrects the next addition.
- **Intuition.** Keeping the change instead of dropping it.
- **Mathematics.** Error bound about $2u\sum\lvert x_i\rvert$.
- **Programming.** `summation::kahan_sum`.
- **Related.** [Naive summation](#naive-summation), [pairwise summation](#pairwise-summation).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#kahan).

### Kernel

- **Definition.** A focused numerical routine over input and output data.
- **Intuition.** The inner computation separated from shape and allocation work.
- **Mathematics.** A map kernel computes one scalar rule per element.
- **Programming.** CPU slice kernels are distinct from the operating-system kernel.
- **Related.** [Element-wise operation](#element-wise-operation).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#rust-kernels).

### Kernel selection

- **Definition.** Chooses a concrete arithmetic routine for an operation.
- **Intuition.** One matrix product can use a reference loop, packing or row parallelism.
- **Programming.** Match a CPU choice to a function pointer and retain the selection for backward.
- **Related.** [Backend](#backend).
- **Introduced in.** [Part VII theory](/course/part-7/theory/06-kernel-selection#cpu-selection).

### L2 penalty

- **Definition.** An objective term proportional to the squared Euclidean norm of chosen weights.
- **Intuition.** Discourage large weights.
- **Mathematics.** $\frac\lambda2\sum_kW_k^2$ contributes gradient $\lambda W$.
- **Programming.** Part IV SGD adds this term to matrix gradients before momentum.
- **Related.** [Weight decay](#weight-decay).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#weight-decay).

### Lane

- **Definition.** The elements met by moving along one axis with all other indices fixed.
- **Intuition.** One row, one column or one tube.
- **Programming.** The argument of the function in `reduce_axis`.
- **Related.** [Reduction](#reduction), [axis](#axis).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#axis).

### Last-use release

- **Definition.** Gives up the executor's ownership of a value after its final required read.
- **Intuition.** An empty slot can keep its index after its value is gone.
- **Programming.** Rust Option slots let the runner move out a handle and end its ownership.
- **Related.** [Memory planning](#memory-planning).
- **Introduced in.** [Part VII theory](/course/part-7/theory/05-memory-planning#rust-slots).

### Latency

- **Definition.** Delay before an individual operation or request completes.
- **Intuition.** How long one request waits.
- **Mathematics.** Delay differs from aggregate completed work per second.
- **Programming.** Overlapping requests can hide some latency.
- **Related.** [Throughput](#throughput).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#bandwidth).

### Layer

- **Definition.** A reusable transformation from one batch signal to another.
- **Intuition.** One stage of a network.
- **Mathematics.** Composition feeds one output into the next transformation.
- **Programming.** Layer is a trait with forward, parameters and describe methods.
- **Related.** [Dense layer](#dense-layer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Leading dimension

- **Definition.** Physical storage spacing between adjacent major matrix slices in a BLAS layout.
- **Intuition.** A storage stride, not necessarily a logical width.
- **Mathematics.** Its interpretation depends on the storage convention.
- **Programming.** GEMM arguments distinguish logical dimensions and storage spacing.
- **Related.** [Stride](#stride).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Leaf

- **Definition.** A node with no inputs.
- **Intuition.** Where data enters.
- **Programming.** `Value::new`.
- **Related.** [Root](#root), [Node](#node).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Leaky ReLU

- **Definition.** An activation with slope 1 for positive inputs and a configured slope on the negative side.
- **Intuition.** Keep a smaller gradient path for negative signals.
- **Mathematics.** $\phi(z)=z$ for $z>0$ and $\alpha z$ for $z<0$.
- **Programming.** The composition of two ReLUs chooses backward slope 0 at zero in this engine.
- **Related.** [Activation function](#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/03-activation-functions#relu).

### Learning rate

- **Definition.** The positive number that scales the gradient into a step.
- **Intuition.** How long your stride is.
- **Mathematics.** $\eta$; on $\frac{c}{2}x^2$ it converges for $0 < \eta < 2/c$.
- **Programming.** `DescentSettings::learning_rate`.
- **Related.** [Gradient descent](#gradient-descent), [curvature](#curvature).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).

### Leibniz notation

- **Definition.** Writing a derivative as $\frac{dy}{dx}$, naming both variables.
- **Intuition.** It says what changes with respect to what.
- **Mathematics.** $\frac{dy}{dx} = \frac{dy}{du}\frac{du}{dx}$.
- **Related.** [Derivative](#derivative), [chain rule](#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#leibniz-notation).

### Limit

- **Definition.** The value a quantity approaches as its input gets arbitrarily close to some point.
- **Intuition.** Where a sequence of values is heading, even if it never gets there.
- **Mathematics.** $\lim_{h \to 0} g(h) = L$ means $g(h)$ gets as close to $L$ as we like when $h$ is close enough to $0$ (but not equal to $0$).
- **Related.** [Derivative](#derivative).
- **Introduced in.** [Understanding Derivatives §3](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line).

### Load balance

- **Definition.** How evenly useful work is distributed over execution resources.
- **Intuition.** Avoid leaving one worker with the long tail.
- **Mathematics.** Equal element counts need not mean equal execution costs.
- **Programming.** Input-dependent closures may create imbalance in equal chunks.
- **Related.** [Work stealing](#work-stealing).
- **Introduced in.** [Part V](/course/part-5/theory/08-work-partitioning#grain-size).

### Local derivative

- **Definition.** The slope of one piece of a composition, at the value flowing into it.
- **Intuition.** What one gear does, ignoring the rest of the machine.
- **Mathematics.** $\frac{dv}{du} = 2u$ for $v = u^2$.
- **Programming.** The local rule supplies a derivative in the scalar engine or a vector–Jacobian product in the tensor engine.
- **Related.** [Chain rule](#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#chain-rule-statement).

### Logical race

- **Definition.** A protocol error whose outcome depends on scheduling despite race-free individual operations.
- **Intuition.** Safe accesses can still form the wrong algorithm.
- **Mathematics.** Separately locked read and write can lose an increment.
- **Programming.** Protect the whole read-modify-write protocol or redesign ownership.
- **Related.** [Data race](#data-race).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Logit

- **Definition.** An unrestricted real class score before probability normalization.
- **Intuition.** Evidence for one class relative to the other scores.
- **Mathematics.** $p_j=e^{z_j}/\sum_ke^{z_k}$.
- **Programming.** The final affine layer returns logits directly to cross_entropy.
- **Related.** [Softmax](#softmax).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#softmax).

### Loop order

- **Definition.** The nesting order of the loops of a computation.
- **Intuition.** The same walk taken in a different order.
- **Programming.** i, p, j in `Tensor::matmul`.
- **Related.** [Matrix multiplication](#matrix-multiplication), [spatial locality](#spatial-locality).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#loop-orders).

### Loss

- **Definition.** A single number measuring how wrong a model is.
- **Intuition.** A score to minimise.
- **Mathematics.** For example $L = (ax + b - t)^2$.
- **Related.** [Gradient descent](#gradient-descent), [parameter](#parameter).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Lowering

- **Definition.** Translating higher-level operations into forms supported at a lower abstraction level.
- **Intuition.** Replace a product operation with target-appropriate instructions or calls.
- **Programming.** Lowering can choose a library call, a loop or a shader dispatch with explicit buffers.
- **Related.** [Intermediate representation](#intermediate-representation), [Specialization](#specialization).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#lowering).

### Machine epsilon

- **Definition.** The gap between `1.0` and the next larger floating-point number. For `f64` it is $2^{-52} \approx 2.2 \times 10^{-16}$.
- **Intuition.** The finest detail an `f64` can resolve near `1.0`.
- **Programming.** `f64::EPSILON` in Rust. `1.0 + 1e-17 == 1.0` is `true`.
- **Related.** [Floating-point number](#floating-point-number), [rounding error](#rounding-error).
- **Introduced in.** [Numbers Inside a Computer §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon).

### Magic number

- **Definition.** A fixed signature identifying a file or message type.
- **Intuition.** Recognize the expected format before reading its fields.
- **Programming.** Check the initial bytes before decoding a version. A matching signature does not authenticate authorship.
- **Related.** [Wire format](#wire-format).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#wire-format).

### Master weights

- **Definition.** A retained higher-precision copy of model parameters used for updates in a mixed-precision system.
- **Intuition.** Keep more bits for successive optimizer updates.
- **Programming.** Part VII training uses only f64 and does not need a separate lower-precision parameter copy.
- **Related.** [Mixed precision](#mixed-precision).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#training-precision-policy).

### Matrix

- **Definition.** A rectangular table of numbers: a tensor of rank 2.
- **Intuition.** A spreadsheet.
- **Mathematics.** $A \in \mathbb{R}^{m \times n}$
- **Programming.** A `Tensor` of shape `[m, n]`.
- **Related.** [Vector](#vector), [tensor](#tensor).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#matrix).

### Matrix multiplication

- **Definition.** The operation whose element $(i, j)$ is the dot product of row $i$ and column $j$.
- **Intuition.** Every row meets every column.
- **Mathematics.** $C_{ij} = \sum_p A_{ip}B_{pj}$
- **Programming.** `Tensor::matmul`.
- **Related.** [Dot product](#dot-product), [Hadamard product](#hadamard-product).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#definition).

### Mean squared error

- **Definition.** The mean of squared differences between prediction and target entries.
- **Intuition.** Average how large the squared mistakes are.
- **Mathematics.** $L=\frac1N\sum_k(P_k-T_k)^2$.
- **Programming.** mean_squared_error requires identical shapes and averages all elements.
- **Related.** [Loss](#loss).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#mean-squared-error).

### Memory bandwidth

- **Definition.** A rate of data transfer along a specified memory path.
- **Intuition.** How many bytes can pass per second.
- **Mathematics.** A simple transfer-time model is bytes divided by sustained bandwidth.
- **Programming.** Logical bytes per second is not necessarily measured DRAM bandwidth.
- **Related.** [Latency](#latency).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#bandwidth).

### Memory layout

- **Definition.** The rule placing a tensor's elements in memory.
- **Intuition.** How a table is written onto one line.
- **Programming.** Described by strides and an offset.
- **Related.** [Stride](#stride), [row-major order](#row-major-order).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#row-major).

### Memory leak

- **Definition.** Memory that is never freed although nothing uses it.
- **Intuition.** A light left on in a locked room.
- **Related.** [Reference cycle](#reference-cycle).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#lifecycle).

### Memory ordering

- **Definition.** The synchronization constraints relating atomic operations and surrounding memory accesses.
- **Intuition.** Specify what publication and observation mean.
- **Mathematics.** Atomicity alone does not publish a separate buffer.
- **Programming.** Relaxed, acquire/release and sequentially consistent have different contracts.
- **Related.** [Atomic operation](#atomic-operation).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#atomics).

### Memory planning

- **Definition.** Decides which values and storage an execution keeps over its lifetime.
- **Intuition.** Keep a result through the steps that still need it.
- **Programming.** A forward plan can release owned slots after the final operand use.
- **Related.** [Value liveness](#value-liveness).
- **Introduced in.** [Part VII theory](/course/part-7/theory/05-memory-planning#last-use).

### Microarchitecture

- **Definition.** A particular internal implementation of an instruction set architecture.
- **Intuition.** How a processor carries out its instruction contract.
- **Mathematics.** Equal mathematical work need not imply equal time.
- **Programming.** Pipelines, execution resources and caches affect performance.
- **Related.** [Instruction set architecture](#instruction-set-architecture).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Microkernel

- **Definition.** A small computation updating a fixed output tile.
- **Intuition.** The innermost reusable tile calculation.
- **Mathematics.** The teaching 4 by 8 tile has 32 independent accumulators.
- **Programming.** Scalar source does not guarantee physical SIMD code.
- **Related.** [Accumulator](#accumulator).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#packing).

### Mini-batch

- **Definition.** A subset of training examples used together for one gradient update.
- **Intuition.** Learn from a few examples at a time.
- **Mathematics.** A mean batch loss scales each example's contribution by inverse batch size.
- **Programming.** The last chunk may be shorter and must be weighted by its actual size in reports.
- **Related.** [Batch](#batch).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#training-loop).

### Mixed precision

- **Definition.** Uses different numerical precisions in parts of one computation.
- **Intuition.** Decide which parts can work with narrower numbers and which retain more bits.
- **Programming.** Specify the stored representation, executed operations and accumulator precision separately.
- **Related.** [Rounding error](#rounding-error).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#precision-and-range).

### Model-only file

- **Definition.** Stores a model description and parameters for inference or fresh training.
- **Intuition.** The same predictions can be restored even when an optimizer starts its history again.
- **Programming.** The versioned Part VII file stores dense widths, activation and finite f64 parameters.
- **Related.** [Training checkpoint](#training-checkpoint).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#model-only).

### Module

- **Definition.** A named namespace inside a crate, usually one file.
- **Programming.** `differentiation` is a module of `deriva-core`, declared with `pub mod differentiation;`.
- **Related.** [Crate](#crate), [crate root](#crate-root).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Momentum

- **Definition.** An optimizer state that retains a weighted contribution from previous gradients.
- **Intuition.** Carry a persistent direction between batches.
- **Mathematics.** $v\leftarrow\mu v+g$, then $\theta\leftarrow\theta-\eta v$.
- **Programming.** Sgd stores one velocity Tensor per parameter.
- **Related.** [Stochastic gradient descent](#stochastic-gradient-descent).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#momentum).

### Monomorphization

- **Definition.** Compiling a separate, specialised copy of a generic function for each concrete type it is used with.
- **Intuition.** The compiler writes the type-specific versions for you.
- **Programming.** A concrete closure type can let the compiler inline calls from `forward_difference`. The compiler still decides whether to inline each call.
- **Related.** [Generic](#generic), [trait object](#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#how-generics-are-compiled-monomorphization).

### Moving average

- **Definition.** A running weighted combination of earlier values and the newest value.
- **Intuition.** Remember recent history without storing every observation.
- **Mathematics.** $m_t=\beta m_{t-1}+(1-\beta)g_t$.
- **Programming.** Adam uses averages of gradients and squared gradients.
- **Related.** [Bias correction](#bias-correction).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Multilayer perceptron

- **Definition.** A feedforward network of dense affine maps separated by nonlinear activations.
- **Intuition.** Compose learned features rather than only raw inputs.
- **Mathematics.** $z=\phi(xW_1+b_1)W_2+b_2$ is one hidden-layer example.
- **Programming.** Sequential::mlp inserts activations between its affine layers, not after the last.
- **Related.** [Feedforward network](#feedforward-network).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Multivariable chain rule

- **Definition.** The chain rule with several paths: multiply along each path and add across paths.
- **Intuition.** Every route contributes.
- **Mathematics.** $\frac{df}{dx} = \frac{\partial f}{\partial u}\frac{du}{dx} + \frac{\partial f}{\partial v}\frac{dv}{dx}$.
- **Programming.** The reason autograd accumulates gradients.
- **Related.** [Chain rule](#chain-rule), [partial derivative](#partial-derivative).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#many-paths).

### Mutex

- **Definition.** A mutual-exclusion synchronization primitive protecting access to a value.
- **Intuition.** Only one guard owns access at a time.
- **Mathematics.** A serialized sum can still have schedule-dependent rounding.
- **Programming.** `Mutex<T>::lock` yields a guard or poisoning error.
- **Related.** [Mutex guard](#mutex-guard).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#mutex).

### Mutex guard

- **Definition.** An owned access token whose lifetime holds a mutex lock.
- **Intuition.** The lock stays held while the guard lives.
- **Mathematics.** It does not copy the protected numerical value.
- **Programming.** Dropping `MutexGuard<T>` releases the lock.
- **Related.** [Poisoning](#poisoning).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#mutex).

## N–R

### Naive summation

- **Definition.** Adding values from first to last.
- **Intuition.** A running total.
- **Mathematics.** Error bound about $(n-1)u\sum\lvert x_i\rvert$.
- **Programming.** `summation::naive_sum`.
- **Related.** [Pairwise summation](#pairwise-summation), [Kahan summation](#kahan-summation).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive).

### NaN

- **Definition.** "Not a Number": a special floating-point value that results from undefined operations such as $\sqrt{-1}$ or $0/0$.
- **Intuition.** A silent marker for "this computation has no meaningful answer".
- **Programming.** `f64::NAN`. The standard equality and ordered comparisons with NaN return false, and `!=` returns true. Use `is_nan()` to detect NaN or `is_finite()` to reject both NaN and infinities.
- **Related.** [Domain](#domain), [floating-point number](#floating-point-number).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Neuron

- **Definition.** A weighted sum of inputs plus a bias, passed through a squashing function.
- **Intuition.** A small adjustable decision.
- **Mathematics.** $\tanh(x_1 w_1 + x_2 w_2 + b)$.
- **Related.** [Weight](#weight), [Bias](#bias).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Node

- **Definition.** One value in a computational graph, with the operation that produced it.
- **Intuition.** A knot where lines meet.
- **Programming.** `Value`.
- **Related.** [Edge](#edge), [Leaf](#leaf).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Norm

- **Definition.** The length of a vector. Here, the Euclidean length.
- **Intuition.** Pythagoras's theorem in any number of dimensions.
- **Mathematics.** $\lVert\mathbf{a}\rVert = \sqrt{\sum_i a_i^2}$.
- **Programming.** `deriva_core::norm(&v)`.
- **Related.** [Vector](#vector), [unit vector](#unit-vector).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Normal distribution

- **Definition.** The bell-shaped family of distributions specified by a mean and variance.
- **Intuition.** Most samples lie near the center, with values on both sides.
- **Mathematics.** $U\sim\mathcal N(0,s^2)$ means mean 0 and standard deviation $s$.
- **Programming.** Random::normal uses a Box–Muller transform with finite floating-point samples.
- **Related.** [Standard deviation](#standard-deviation).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#variance).

### Numerical differentiation

- **Definition.** Estimating a derivative from function values at nearby points.
- **Intuition.** Nudge and measure.
- **Programming.** `central_difference`.
- **Related.** [Automatic differentiation](#automatic-differentiation).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#numerical).

### Numerical gradient

- **Definition.** A gradient estimated with a finite difference for each input.
- **Intuition.** Nudge each input in turn and watch the output.
- **Programming.** Costs $2n$ evaluations in `deriva-core`.
- **Related.** [Gradient](#gradient), [finite difference](#finite-difference).
- **Introduced in.** [Numerical Gradients](/course/implementation/02-numerical-gradients#design-notes).

### Offset

- **Definition.** The storage position of a tensor's element $(0, \dots, 0)$.
- **Intuition.** Where to start reading.
- **Mathematics.** $o$ in $o + \sum_k i_k s_k$.
- **Programming.** `Tensor::offset`.
- **Related.** [Stride](#stride), [view](#view).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#strides).

### One-hot encoding

- **Definition.** A class index represented as one 1 among zeros.
- **Intuition.** Select one class using a mask.
- **Mathematics.** Class 1 among three classes is $[0,1,0]$.
- **Programming.** one_hot builds a target matrix to select finite log probabilities.
- **Related.** [Classification](#classification).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#cross-entropy).

### Operator fusion

- **Definition.** Combines work from multiple operations into one execution step.
- **Intuition.** Compute a temporary scalar when the next operation needs it.
- **Programming.** One CPU loop can evaluate an element-wise product and following add without a product tensor.
- **Related.** [Fused multiply-add](#fused-multiply-add).
- **Introduced in.** [Part VII theory](/course/part-7/theory/04-operator-fusion#intermediate-traffic).

### Operator overloading

- **Definition.** Defining what `+`, `*` and other operators mean for a type.
- **Intuition.** Teaching the language new arithmetic.
- **Programming.** `impl Mul for &Value`.
- **Related.** [Node](#node).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#operators).

### Optimizer

- **Definition.** An algorithm that adjusts parameters to reduce a loss.
- **Intuition.** The part that decides each step.
- **Programming.** `gradient_descent` is the simplest.
- **Related.** [Gradient descent](#gradient-descent).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent).

### Order of accuracy

- **Definition.** The power $p$ in an approximation's error behaviour $\text{error} \approx C h^p$.
- **Intuition.** How quickly the error falls when you shrink the step. Halving $h$ divides the error by $2^p$.
- **Mathematics.** Forward difference: $p = 1$. Central difference: $p = 2$.
- **Programming.** Checked by the `*_order_accurate` integration tests.
- **Related.** [Truncation error](#truncation-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better).

### Ordered execution plan

- **Definition.** A list in which each operation refers only to predecessor results.
- **Intuition.** List each producer before its consumers.
- **Programming.** A vector index identifies a node. For a use by node $i$ of node $j$, require $j<i$.
- **Related.** [Directed acyclic graph](#directed-acyclic-graph).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan).

### Output

- **Definition.** The value a function produces for a given input.
- **Mathematics.** $f(x)$, often named $y$.
- **Related.** [Input](#input), [range](#range).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Overfitting

- **Definition.** Fitting details of a training sample that do not transfer well to unseen examples.
- **Intuition.** Memorize sample peculiarities instead of useful structure.
- **Mathematics.** Falling training loss with worsening validation loss is evidence to investigate.
- **Programming.** Compare fixed-model training and held-out metrics.
- **Related.** [Generalization](#generalization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Overflow

- **Definition.** A result too large in magnitude for the number format.
- **Intuition.** Running off the end of the number line.
- **Programming.** In `f64`, overflow produces `inf` silently, for example `1e308 * 10.0`. The implementation rejects steps where `x + h` overflows (`StepTooLarge`).
- **Related.** [NaN](#nan), [floating-point number](#floating-point-number).
- **Introduced in.** [Numbers Inside a Computer §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values).

### Oversubscription

- **Definition.** More runnable workers competing for resources than the workload can effectively use.
- **Intuition.** Too many cooks contend for the same resources.
- **Mathematics.** More workers need not lower time.
- **Programming.** Nested independent pools or threaded libraries can cause it.
- **Related.** [Thread pool](#thread-pool).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#pools).

### Package

- **Definition.** A folder with a `Cargo.toml` manifest that builds one or more crates.
- **Programming.** `crates/deriva-core/` is a package containing one library crate.
- **Related.** [Crate](#crate), [workspace](#workspace).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Packing

- **Definition.** Copying a panel into a kernel-oriented contiguous layout.
- **Intuition.** Prepare data for predictable reuse.
- **Mathematics.** It adds movement before repeated arithmetic.
- **Programming.** End-to-end timing must include it when the public call performs it.
- **Related.** [Panel](#panel).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#packing).

### Padding

- **Definition.** Extra values filling unused positions of a fixed-size data layout.
- **Intuition.** Fill the short tile so one kernel shape still works.
- **Mathematics.** Unused zero slots can still produce NaN with infinity.
- **Programming.** Write back only valid outputs and isolate unused accumulators.
- **Related.** [Remainder](#remainder).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#packing).

### Paired trial

- **Definition.** A trial with an observation for each variant on the same fixture.
- **Intuition.** Having both measurements together permits a direct comparison within that trial.
- **Programming.** Keep the method order and raw per-variant durations for each pair.
- **Related.** [Confounding factor](#confounding-factor), [warm-up](#warm-up).
- **Introduced in.** [Designing Experiments](/course/part-8/research-foundations/designing-experiments#pair-observations).

### Pairwise summation

- **Definition.** Summing halves separately, then adding the results.
- **Intuition.** A knockout tournament instead of a queue.
- **Mathematics.** Error bound about $u\log_2 n\sum\lvert x_i\rvert$.
- **Programming.** `summation::pairwise_sum`, used by reductions.
- **Related.** [Naive summation](#naive-summation), [Kahan summation](#kahan-summation).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#pairwise).

### Panel

- **Definition.** A selected submatrix processed or packed as a unit.
- **Intuition.** A strip of a larger matrix.
- **Mathematics.** Its dimensions control payload and reuse.
- **Programming.** A and B panels are laid out for the microkernel.
- **Related.** [Packing](#packing).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#packing).

### Parallel efficiency

- **Definition.** Speedup divided by worker count.
- **Intuition.** Gain obtained per worker relative to ideal linear scaling.
- **Mathematics.** E=S/P.
- **Programming.** Efficiency is workload- and environment-specific.
- **Related.** [Speedup](#speedup).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Parallelism

- **Definition.** Execution of multiple pieces of work at the same time.
- **Intuition.** Several resources work simultaneously.
- **Mathematics.** Ideal independent work W on P workers takes W/P work-time units.
- **Programming.** Actual overhead and serial phases limit speedup.
- **Related.** [Concurrency](#concurrency).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

### Parameter

- **Definition.** An adjustable number inside a model.
- **Intuition.** A knob that training turns.
- **Mathematics.** $a$ and $b$ in $ax + b$.
- **Related.** [Loss](#loss), [hyperparameter](#hyperparameter).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#computing).

### Partial derivative

- **Definition.** The derivative with respect to one input, with the others held fixed.
- **Intuition.** Steepness due east, or due north.
- **Mathematics.** $\frac{\partial f}{\partial x} = \lim_{h\to 0}\frac{f(x+h, y) - f(x, y)}{h}$.
- **Programming.** A closure that captures the other inputs, passed to `central_difference`.
- **Related.** [Derivative](#derivative), [gradient](#gradient).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#definition).

### Partial sum

- **Definition.** A sum over some inputs in a larger reduction.
- **Mathematics.** With $n$ original values of magnitude at most $a$, an exact partial sum has magnitude at most $na$.
- **Programming.** A workgroup writes its own subtotal to a unique result slot.
- **Related.** [Reduction tree](#reduction-tree), [accumulator](#accumulator).
- **Introduced in.** [Parallel Reductions](/course/part-6/theory/07-parallel-reductions#tree).

### Patience

- **Definition.** The allowed number of consecutive non-improving validation epochs before early stopping.
- **Intuition.** Wait a configured number of epochs for a new best result.
- **Mathematics.** A tied loss is not a strict improvement here.
- **Programming.** FitSettings uses None to disable stopping or Some(n) with positive n.
- **Related.** [Early stopping](#early-stopping).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#early-stopping).

### Permutation

- **Definition.** A reordering of axes.
- **Intuition.** Turning the box.
- **Mathematics.** Shape and strides are reordered the same way.
- **Programming.** `Tensor::permute`.
- **Related.** [Transpose](#transpose), [view](#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view).

### Poisoning

- **Definition.** An advisory indication that a panic occurred while a mutex was held.
- **Intuition.** An invariant might have been interrupted.
- **Mathematics.** It is separate from the protected value's numeric validity.
- **Programming.** `lock` returns an error; the caller chooses recovery or propagation.
- **Related.** [Mutex](#mutex).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#mutex).

### Post-order

- **Definition.** Listing a node after everything below it.
- **Intuition.** Finish the parts, then the whole.
- **Programming.** `order.push` after the loop.
- **Related.** [Depth-first search](#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#dfs).

### Pre-activation

- **Definition.** The weighted sum before a neuron's activation function.
- **Intuition.** The signal before its nonlinear transformation.
- **Mathematics.** $z=\sum_iw_ix_i+b$.
- **Programming.** Linear returns pre-activations; a separate Activation transforms them.
- **Related.** [Activation function](#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#weighted-sum).

### Primitive operation

- **Definition.** An operation simple enough that its derivative is known.
- **Intuition.** An item on the menu.
- **Programming.** A variant of `Op`.
- **Related.** [Local derivative](#local-derivative).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Product rule

- **Definition.** The rule for differentiating a product.
- **Intuition.** Each factor takes its turn to change.
- **Mathematics.** $(ab)' = a'b + ab'$.
- **Related.** [Chain rule](#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#sums-and-products).

### Profiling

- **Definition.** Observing execution to attribute time or resource use to particular parts of a program.
- **Programming.** Separating resident and end-to-end timings helps identify host-boundary costs.
- **Related.** [Benchmark](#benchmark), [timestamp query](#timestamp-query).
- **Introduced in.** [GPU Profiling](/course/part-6/theory/10-gpu-profiling#measurement-boundaries).

### Pseudorandom generator

- **Definition.** A deterministic state machine producing a sequence intended to resemble random samples for a stated purpose.
- **Intuition.** A reproducible source of experimental choices.
- **Mathematics.** The seed fixes the initial state, not a probability theorem about a finite run.
- **Programming.** Random stores u64 state; the teaching generator is not cryptographic.
- **Related.** [Seed](#seed).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#randomness).

### Pure function

- **Definition.** A program function whose output depends only on its inputs and which has no side effects.
- **Intuition.** A program function that behaves like a mathematical function.
- **Programming.** Deriva's numerical methods assume pure functions. The `Fn` bound does not allow a closure to require mutable access to its captured environment. Side effects through shared references, such as through `Cell` or `RefCell`, and I/O are still possible. The caller must supply a pure function.
- **Related.** [Function](#function), [closure](#closure).
- **Introduced in.** [Understanding Functions §5](/course/theory/01-functions#_5-functions-in-programs-vs-functions-in-mathematics).

### Quantization scale

- **Definition.** The positive spacing between adjacent values represented by an affine integer quantizer.
- **Intuition.** A larger step gives broader range with coarser resolution.
- **Mathematics.** The distance between reconstructed values for $q$ and $q+1$ is $s$.
- **Related.** [Affine quantization](#affine-quantization), [Zero point](#zero-point).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Range

- **Definition.** The set of outputs a function actually produces. Also called the *image*.
- **Mathematics.** For $f(x) = x^2$ over the real numbers, the range is $[0, \infty)$.
- **Related.** [Codomain](#codomain), [domain](#domain).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Rank

- **Definition.** The number of axes of a tensor.
- **Intuition.** How many indices name one element.
- **Mathematics.** $r$ in $d_0 \times \dots \times d_{r-1}$. Not the rank of a matrix in linear algebra.
- **Programming.** `Tensor::rank`.
- **Related.** [Axis](#axis), [shape](#shape).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Rate of change

- **Definition.** How much a function's output changes per unit change in its input.
- **Intuition.** Speed is the rate of change of position with respect to time.
- **Mathematics.** Average: $\frac{f(x+h) - f(x)}{h}$. Instantaneous: the derivative $f'(x)$.
- **Related.** [Slope](#slope), [derivative](#derivative).
- **Introduced in.** [Understanding Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness).

### Raw pointer

- **Definition.** A plain memory address, such as `*const Node`.
- **Intuition.** A house number, without a key.
- **Programming.** Safe to compare and hash; reading through it needs `unsafe`.
- **Related.** [Reference counting](#reference-counting).
- **Introduced in.** [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation#identity).

### Rayon

- **Definition.** A Rust library for safe data-parallel computations over reusable worker pools.
- **Intuition.** Describe independent work; let a scheduler distribute it.
- **Mathematics.** Its generic reduction may regroup floating-point additions.
- **Programming.** Part V uses version 1.12.0 with explicit numerical policies.
- **Related.** [Thread pool](#thread-pool).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#work-stealing).

### Rc

- **Definition.** A smart pointer sharing ownership within one thread by counting handles.
- **Intuition.** The last one out turns off the light.
- **Programming.** `Rc<Node>` inside `Value`.
- **Related.** [Weak](#weak), [Smart pointer](#smart-pointer).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#rc).

### Real numbers

- **Definition.** All numbers on the continuous number line, including negatives, fractions and irrational numbers such as $\pi$. Written $\mathbb{R}$.
- **Programming.** `f64` approximates real numbers but can represent only finitely many of them.
- **Related.** [Floating-point number](#floating-point-number).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Reduction

- **Definition.** An operation combining many elements into fewer.
- **Intuition.** Boiling down.
- **Mathematics.** $\sum_i A_i$
- **Programming.** `Tensor::sum`, `sum_axis`, `mean`, `max`.
- **Related.** [Lane](#lane), [identity element](#identity-element).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#reduction).

### Reduction tree

- **Definition.** A tree in which each interior value combines inputs or previous partial results.
- **Mathematics.** A group of $2^k$ leaves can be summed in $k$ pairwise rounds.
- **Programming.** Halving active lanes in workgroup scratch builds a binary tree.
- **Related.** [Reduction](#reduction), [partial sum](#partial-sum).
- **Introduced in.** [Parallel Reductions](/course/part-6/theory/07-parallel-reductions#tree).

### RefCell

- **Definition.** Interior mutability with borrow rules checked at run time.
- **Intuition.** A library book with a sign-out sheet.
- **Programming.** Holds a node's optional name.
- **Related.** [Cell](#cell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#refcell).

### Reference counting

- **Definition.** Keeping a value alive by counting its owners and freeing it at zero.
- **Intuition.** The last one out turns off the light.
- **Programming.** `Rc<T>`, `Arc<T>`.
- **Related.** [Arc](#arc).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#rc).

### Reference cycle

- **Definition.** Counted pointers that form a loop and keep each other alive.
- **Intuition.** Two people each waiting for the other to leave.
- **Related.** [Weak](#weak), [Memory leak](#memory-leak).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#weak).

### Register

- **Definition.** Small processor storage used for instruction operands and results.
- **Intuition.** An immediate work area for executing arithmetic.
- **Mathematics.** A partial sum may remain in a register.
- **Programming.** Source variables are not guaranteed one dedicated register each.
- **Related.** [Accumulator](#accumulator).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Regression

- **Definition.** Predicting a real-valued target rather than a category index.
- **Intuition.** Estimate a measurement.
- **Mathematics.** A squared-error objective compares numerical predictions with targets.
- **Programming.** Use matching prediction and target tensor shapes for mean_squared_error.
- **Related.** [Classification](#classification).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#objective).

### Regularization

- **Definition.** Constraining fitting to favor useful behavior beyond the training sample.
- **Intuition.** Limit how freely the model adapts to seen examples.
- **Mathematics.** A penalty can modify the objective; early stopping selects a point on the training trajectory.
- **Programming.** Part IV provides coupled SGD weight decay and validation-based early stopping.
- **Related.** [Overfitting](#overfitting).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#alternatives).

### Relative tolerance

- **Definition.** An allowance that grows with the magnitude of a reference value.
- **Intuition.** Larger values can admit a larger absolute difference.
- **Programming.** The factor $b$ in $|g-r|\le a+b|r|$ scales the reference magnitude $|r|$.
- **Related.** [Absolute tolerance](#absolute-tolerance).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#gpu-tolerance).

### ReLU

- **Definition.** Rectified linear unit: a number if positive, otherwise zero.
- **Intuition.** A one-way valve.
- **Mathematics.** $\max(0, x)$.
- **Programming.** `value.relu()`.
- **Related.** [Subgradient](#subgradient).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table).

### Remainder

- **Definition.** The values left outside complete equal-sized groups.
- **Intuition.** The short final piece.
- **Mathematics.** 19 values grouped by 8 leave 3 values.
- **Programming.** `chunks_exact` excludes its remainder, which must be handled separately.
- **Related.** [Work partitioning](#work-partitioning).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#accumulators).

### Reshape

- **Definition.** Regrouping the same elements, in the same order, under another shape.
- **Intuition.** The same beads on a different frame.
- **Programming.** `Tensor::reshape`: a view if contiguous, otherwise a copy.
- **Related.** [Shape](#shape), [contiguous](#contiguous).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#reshape).

### Resident tensor

- **Definition.** A tensor whose values remain in device-accessible storage.
- **Programming.** Chaining kernels on resident tensors avoids reading every intermediate back to the host.
- **Related.** [Device memory](#device-memory).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Result

- **Definition.** Rust's standard type for an operation that can fail: `Result<T, E>` is either `Ok(T)` or `Err(E)`.
- **Intuition.** A return value that forces the caller to consider failure.
- **Programming.** `forward_difference` returns `Result<f64, DerivativeError>`. The `?` operator propagates an `Err`.
- **Introduced in.** [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and).

### Reverse mode

- **Definition.** Automatic differentiation that carries derivatives from an output back to all inputs.
- **Intuition.** What would make this output move?
- **Mathematics.** One backward sweep per output coordinate to materialize the full Jacobian using coordinate seeds. A single output cotangent gives one vector–Jacobian product.
- **Related.** [Forward mode](#forward-mode), [Adjoint](#adjoint).
- **Introduced in.** [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation).

### Root

- **Definition.** The node a backward pass starts from.
- **Intuition.** The final answer, usually the loss.
- **Programming.** The value `backward` is called on.
- **Related.** [Leaf](#leaf).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Rosenbrock function

- **Definition.** A standard optimization test function with a curved, nearly flat valley.
- **Intuition.** Easy to reach the valley, slow to walk along it.
- **Mathematics.** $(1 - x)^2 + 100(y - x^2)^2$.
- **Programming.** Minimum $0$ at $(1, 1)$.
- **Related.** [Gradient descent](#gradient-descent).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-3-—-integration-tests).

### Rounding error

- **Definition.** Error caused by representing numbers with limited precision.
- **Intuition.** Basic arithmetic can round the exact result to the nearest representable value. Subtraction of nearby rounded inputs can magnify earlier rounding errors relative to the small difference.
- **Mathematics.** With function values of order one, a common finite-difference model bounds a rounding contribution by a constant times $\varepsilon/h$. Actual errors depend on the evaluation and may fluctuate as $h$ changes.
- **Related.** [Catastrophic cancellation](#catastrophic-cancellation), [truncation error](#truncation-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-smaller-is-not-always-better).

### Row-major order

- **Definition.** A layout in which the last index changes fastest.
- **Intuition.** Reading a page, line by line.
- **Mathematics.** $s_{r-1} = 1$, $s_k = d_{k+1}s_{k+1}$
- **Programming.** Deriva's default.
- **Related.** [Column-major order](#column-major-order), [stride](#stride).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#row-major).

## S–Z

### Saddle point

- **Definition.** A critical point that is neither a minimum nor a maximum.
- **Intuition.** A mountain pass.
- **Mathematics.** The origin for $x^2 - y^2$.
- **Related.** [Critical point](#critical-point).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Sample

- **Definition.** One collected timing observation, potentially containing many iterations.
- **Intuition.** A batch measurement used by analysis.
- **Mathematics.** Sample count differs from total kernel-call count.
- **Programming.** Criterion can batch iterations to amortize timer overhead.
- **Related.** [Confidence interval](#confidence-interval).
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

### Scoped kernel selection

- **Definition.** A temporary choice of kernel confined to a Rust call scope.
- **Intuition.** Remember the previous choice while evaluating one training call.
- **Programming.** A thread-local cell holds the current pointer. A guard restores its previous value on exit.
- **Related.** [Kernel selection](#kernel-selection).
- **Introduced in.** [Part VII theory](/course/part-7/theory/01-execution-engines#kernel-scope).

### Scoped thread

- **Definition.** A thread whose lifetime is bounded by a scope that joins it.
- **Intuition.** A worker allowed to borrow the caller's local buffers.
- **Mathematics.** Borrowed data remains alive through the computation.
- **Programming.** `thread::scope` joins scoped workers before returning.
- **Related.** [Join](#join).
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
- **Related.** [Tangent line](#tangent-line), [forward difference](#forward-difference).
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
- **Related.** [Tangent](#tangent), [Adjoint](#adjoint).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Send

- **Definition.** A Rust auto trait indicating safe transfer of ownership between threads.
- **Intuition.** Permission for a value to cross a thread boundary.
- **Mathematics.** No numerical determinism follows from the trait.
- **Programming.** The compiler determines it from a type's contents and implementations.
- **Related.** [Sync](#sync).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#thread-safety).

### Serialization

- **Definition.** Encodes a value using a specified byte representation.
- **Intuition.** Save enough information to rebuild the value later.
- **Programming.** The dense model format uses a version, architecture fields and little-endian f64 parameters.
- **Related.** [Wire format](#wire-format).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#model-only).

### Shader

- **Definition.** A program for GPU execution.
- **Programming.** A compute shader exposes an entry point that processes invocation IDs and resources.
- **Related.** [WGSL](#wgsl), [kernel](#kernel).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#wgsl-primitives).

### Shape

- **Definition.** The ordered list of a tensor's axis sizes.
- **Intuition.** The outline of the box.
- **Mathematics.** $(d_0, \dots, d_{r-1})$
- **Programming.** `Tensor::shape`.
- **Related.** [Axis](#axis), [rank](#rank).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#shape).

### Sigmoid

- **Definition.** The smooth function mapping real scores between 0 and 1.
- **Intuition.** Turn one score into a bounded binary probability parameter.
- **Mathematics.** $\sigma(z)=1/(1+e^{-z})$; derivative $\sigma(z)(1-\sigma(z))$.
- **Programming.** Activation::Sigmoid uses a tanh identity; finite tails can round to endpoints.
- **Related.** [Activation function](#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/03-activation-functions#saturation).

### Significand

- **Definition.** The part of a floating-point number that holds its significant digits (also called the *mantissa*).
- **Mathematics.** In $1.b_1 b_2 \dots \times 2^e$, the significand is $1.b_1 b_2 \dots$. `f64` has 53 bits of precision for normal values, equivalent to about 16 decimal digits. Fifteen digits are guaranteed to survive decimal-to-binary-to-decimal conversion within the normal range.
- **Related.** [Floating-point number](#floating-point-number).
- **Introduced in.** [Numbers Inside a Computer §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary).

### SIMD

- **Definition.** Single instruction, multiple data: one instruction acts on several data lanes.
- **Intuition.** One instruction applies a rule to a group of values.
- **Mathematics.** A hypothetical width-four instruction handles four elements.
- **Programming.** SIMD width is independent of Rayon worker count.
- **Related.** [Lane](#lane).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#lanes).

### Simultaneous multithreading

- **Definition.** Hardware support for multiple thread contexts sharing a core's resources.
- **Intuition.** Multiple streams sharing one execution resource.
- **Mathematics.** Two contexts do not imply twice the arithmetic throughput.
- **Programming.** Reported logical parallelism does not uniquely specify core topology.
- **Related.** [Core](#core).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#cores).

### Single-consumer intermediate

- **Definition.** A result read by one later operation.
- **Intuition.** Only one operation depends on keeping the temporary available.
- **Programming.** Part VII additionally counts operand occurrences and requires one edge before removing the temporary.
- **Related.** [Use count](#use-count).
- **Introduced in.** [Part VII theory](/course/part-7/theory/04-operator-fusion#single-consumer).

### Slice

- **Definition.** A borrowed view of consecutive elements.
- **Intuition.** A window onto a list somebody else owns.
- **Programming.** `&[f64]` and `&mut [f64]`: an address and a length.
- **Related.** [Vec](#vec), [borrow](#borrow).
- **Introduced in.** [Gradients](/course/theory/05-gradients#slices).

### Slope

- **Definition.** The steepness of a straight line: rise divided by run, $\frac{y_2 - y_1}{x_2 - x_1}$.
- **Intuition.** How much the output goes up for each step to the right.
- **Related.** [Rate of change](#rate-of-change), [derivative](#derivative).
- **Introduced in.** [Understanding Derivatives §1](/course/theory/02-derivatives#_1-slope-how-steep-is-a-line).

### Smart pointer

- **Definition.** A type that points to a value and manages its memory.
- **Intuition.** A pointer with responsibilities.
- **Programming.** `Box`, `Rc`, `Weak`.
- **Related.** [Rc](#rc), [Box](#box).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#ownership).

### Softmax

- **Definition.** A function turning scores into positive numbers that add to 1.
- **Intuition.** Sharing one pie according to scores.
- **Mathematics.** $p_i = e^{z_i}/\sum_j e^{z_j}$
- **Programming.** Subtract the maximum first to avoid overflow.
- **Related.** [Reduction](#reduction).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#softmax).

### Spacing

- **Definition.** The gap between a floating-point number and the next representable one. Also called the *ulp* (unit in the last place).
- **Intuition.** The resolution of the number line near a value.
- **Mathematics.** For normal numbers, spacing scales in steps as the magnitude crosses powers of two: about $2.2 \times 10^{-16}$ near 1, and about $1.5 \times 10^{-8}$ near $10^8$. It changes at powers of two, so it can differ on the two sides of a number.
- **Programming.** If `h` is below half the spacing at `x`, then `x + h == x`.
- **Related.** [Machine epsilon](#machine-epsilon), [step size](#step-size).
- **Introduced in.** [Numbers Inside a Computer §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon).

### Sparsity

- **Definition.** The presence and pattern of entries that can be represented implicitly, often zeros.
- **Intuition.** When few slots need explicit values, an index can replace many stored zeros.
- **Programming.** Storage and execution depend on both the number of entries and where they occur.
- **Related.** [Compressed sparse row](#compressed-sparse-row).
- **Introduced in.** [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors#sparse-structure).

### Spatial locality

- **Definition.** The tendency of a program to use neighbouring memory soon after.
- **Intuition.** Shopping aisle by aisle.
- **Programming.** Why row-by-row loops suit row-major data.
- **Related.** [Cache line](#cache-line).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#cache).

### Specialization

- **Definition.** Preparing a program version under restricted execution assumptions.
- **Intuition.** A plan can use facts it knows in advance about a workload.
- **Programming.** A specialized plan needs guards for facts such as shape, data type or device.
- **Related.** [Intermediate representation](#intermediate-representation), [Lowering](#lowering).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#specialization).

### Speedup

- **Definition.** The ratio of comparable baseline time to candidate time.
- **Intuition.** How many baseline durations fit in the candidate duration.
- **Mathematics.** S=T_baseline/T_candidate; below 1 means slower.
- **Programming.** The timing boundary and workload must match.
- **Related.** [Parallel efficiency](#parallel-efficiency).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Stack overflow

- **Definition.** Exhausting the call stack, usually by deep recursion.
- **Intuition.** A tower of unfinished tasks that falls over.
- **Programming.** Very deep graphs, when sorted or dropped.
- **Related.** [Depth-first search](#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#recursion-limit).

### Staging buffer

- **Definition.** An intermediate buffer for moving bytes across an access boundary.
- **Programming.** A GPU copy into readable staging precedes a CPU readback.
- **Related.** [Buffer mapping](#buffer-mapping), [command queue](#command-queue).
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

### Standardization

- **Definition.** Centering and scaling features using statistics fitted on training data.
- **Intuition.** Put features on more comparable scales without consulting held-out answers.
- **Mathematics.** $x_j^\prime=(x_j-\mu_j)/s_j$, with a constant-feature policy.
- **Programming.** Fit Standardizer once on training data and apply it unchanged to other splits.
- **Related.** [Data leakage](#data-leakage).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#standardization).

### Static graph

- **Definition.** A graph whose operation structure is described before it executes on given data.
- **Intuition.** Keep the plan and change the supplied values.
- **Programming.** Part VII can validate a list of operations before inspecting operand contents.
- **Related.** [Ordered execution plan](#ordered-execution-plan).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan).

### Steepest ascent

- **Definition.** The direction in which a function increases fastest from a point.
- **Intuition.** Straight uphill.
- **Mathematics.** For a nonzero Euclidean gradient, its unit direction gives the maximum directional derivative $\lVert\nabla f\rVert$. At a zero gradient every directional derivative vanishes for differentiable $f$.
- **Related.** [Gradient](#gradient), [directional derivative](#directional-derivative).
- **Introduced in.** [Gradients](/course/theory/05-gradients#steepest-ascent).

### Step size

- **Definition.** The distance $h$ between the sample points used by a finite difference.
- **Intuition.** How far you move to measure a change. Too far is inaccurate; too close is noisy.
- **Programming.** The `h` argument. It must be finite, positive, and large enough to change `x` in `f64` arithmetic.
- **Related.** [Truncation error](#truncation-error), [rounding error](#rounding-error).
- **Introduced in.** [Understanding Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness).

### Stochastic gradient descent

- **Definition.** Gradient descent using sampled examples or mini-batches for each update.
- **Intuition.** Use partial data to choose the next downhill step.
- **Mathematics.** $\theta\leftarrow\theta-\eta g$ for the current batch gradient $g$.
- **Programming.** Sgd can also take full-dataset gradients; sampling happens in the training loop.
- **Related.** [Momentum](#momentum).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#sgd).

### Storage buffer

- **Definition.** A GPU buffer binding used as shader-accessible data storage.
- **Programming.** A storage binding may declare read-only data or read/write output.
- **Related.** [Address space](#address-space), [uniform buffer](#uniform-buffer).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Stride

- **Definition.** The storage distance, in elements, between neighbours along an axis.
- **Intuition.** The length of one step.
- **Mathematics.** $s_k$ in $o + \sum_k i_k s_k$.
- **Programming.** `Tensor::strides`.
- **Related.** [Offset](#offset), [memory layout](#memory-layout).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#strides).

### Strong scaling {#strong-scaling}

- **Definition.** How execution time changes as workers are added while total work stays fixed.
- **Intuition.** Give the same job to more workers and measure whether it finishes sooner.
- **Related.** [Weak scaling](#weak-scaling), [Amdahl’s law](#amdahls-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### Struct update syntax

- **Definition.** Rust syntax that takes the remaining fields of a struct from another value.
- **Intuition.** "The same as that one, except …"
- **Programming.** `DescentSettings { max_steps: 10, ..base }`.
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-2-—-the-implementation-descent-rs).

### Subgradient

- **Definition.** A slope chosen at a corner from between the one-sided slopes.
- **Intuition.** A reasonable answer where none is unique.
- **Mathematics.** Any number in $[0, 1]$ for ReLU at $0$.
- **Related.** [ReLU](#relu).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#derivations).

### Subgroup

- **Definition.** A subset of shader invocations with a hardware-dependent grouping.
- **Programming.** Subgroup operations can exchange values within this set when the feature is available.
- **Related.** [Lane](#lane), [workgroup](#workgroup).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Subnormal

- **Definition.** A nonzero floating-point value smaller in magnitude than the smallest positive normal.
- **Mathematics.** Positive binary32 subnormals are multiples of $2^{-149}$ below $2^{-126}$.
- **Programming.** Subnormals allow gradual underflow. Some shader operations can flush them to zero.
- **Related.** [Floating-point number](#floating-point-number).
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
- **Related.** [Contour line](#contour-line), [graph](#graph).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs).

### Symbolic differentiation

- **Definition.** Rewriting a formula into the formula of its derivative.
- **Intuition.** Calculus on paper.
- **Related.** [Expression swell](#expression-swell).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation).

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
- **Related.** [Join](#join).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Tangent

- **Definition.** The derivative of a value with respect to one chosen input, carried forward.
- **Intuition.** The value's speed.
- **Mathematics.** $\dot v$.
- **Related.** [Dual number](#dual-number), [Adjoint](#adjoint).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Tangent line

- **Definition.** The straight line that touches a curve at a point and has the curve's slope there.
- **Mathematics.** Through $(x, f(x))$ with slope $f'(x)$.
- **Related.** [Secant line](#secant-line), [derivative](#derivative).
- **Introduced in.** [Understanding Derivatives §3](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line).

### Tape

- **Definition.** A recorded list of operations, replayed in reverse.
- **Intuition.** A recording.
- **Programming.** A `Vec` of entries addressed by index.
- **Related.** [Arena](#arena), [Evaluation trace](#evaluation-trace).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#design-decision).

### Target

- **Definition.** The desired answer supplied with a supervised example.
- **Intuition.** The answer the model should learn to predict.
- **Mathematics.** It may be a real value or a class index, depending on the task.
- **Programming.** Targets remain constants in the model's gradient graph.
- **Related.** [Loss](#loss).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#objective).

### Task parallelism

- **Definition.** Parallel execution of different activities.
- **Intuition.** Different jobs progress together.
- **Mathematics.** Tasks can have different costs and dependencies.
- **Programming.** Loading a batch and processing another is distinct from mapping one buffer.
- **Related.** [Data parallelism](#data-parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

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
- **Related.** [Shape](#shape), [rank](#rank).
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

### Thread

- **Definition.** A schedulable sequence of execution with its own execution state.
- **Intuition.** One stream of work sharing its process memory.
- **Mathematics.** Multiple threads can divide independent work.
- **Programming.** An OS thread is not necessarily a distinct physical core.
- **Related.** [Core](#core).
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
- **Related.** [Cell](#cell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#identity).

### Throughput

- **Definition.** Completed useful work per unit time.
- **Intuition.** How much gets done per second.
- **Mathematics.** N elements in t seconds gives N/t elements per second.
- **Programming.** Declare whether work means elements, logical bytes or flops.
- **Related.** [Memory bandwidth](#memory-bandwidth).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#bandwidth).

### Tile

- **Definition.** A rectangular region of a matrix processed as a unit.
- **Mathematics.** A full $8\times8$ workgroup tile has 64 entries.
- **Programming.** A workgroup computes an output tile by sharing smaller input regions.
- **Related.** [Blocking](#blocking), [workgroup](#workgroup).
- **Introduced in.** [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#tile).

### Timestamp query

- **Definition.** A request to capture a device clock reading at a command boundary.
- **Mathematics.** With start $q_0$, end $q_1$ and period $p$ nanoseconds per tick, elapsed device time is $(q_1-q_0)p$ nanoseconds.
- **Programming.** Resolve two GPU timestamps and subtract their counts to estimate a pass interval.
- **Related.** [Profiling](#profiling), [compute pass](#compute-pass).
- **Introduced in.** [GPU Profiling](/course/part-6/theory/10-gpu-profiling#timestamps).

### Topological order

- **Definition.** An order in which every node comes after its inputs.
- **Intuition.** Socks before shoes.
- **Programming.** `graph::topological_order`.
- **Related.** [Post-order](#post-order), [Directed acyclic graph](#directed-acyclic-graph).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#definition).

### Training checkpoint

- **Definition.** Saved state intended to continue a training process from a particular point.
- **Intuition.** Resuming the same update sequence needs more than model parameters.
- **Programming.** A faithful continuation may require optimizer buffers, current step and randomness or data-order state.
- **Related.** [Model-only file](#model-only-file).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#fresh-optimizer).

### Training set

- **Definition.** Examples used to compute gradients and fit parameters.
- **Intuition.** The examples learning is allowed to study.
- **Mathematics.** The training objective aggregates their prediction errors.
- **Programming.** Fit preprocessing statistics here before transforming held-out sets.
- **Related.** [Validation set](#validation-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Trait

- **Definition.** A named set of abilities that types can implement.
- **Intuition.** An interface: "anything that can do X".
- **Programming.** `Fn(f64) -> f64`, `Debug`, `Display` and `std::error::Error` are traits.
- **Related.** [Trait bound](#trait-bound), [derive](#derive), [trait object](#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### Trait bound

- **Definition.** In Rust, a requirement that a generic type implements a trait, written `F: Fn(f64) -> f64`.
- **Intuition.** "Any type is accepted, as long as it can do this."
- **Programming.** Lets `forward_difference` accept closures, named functions and function pointers.
- **Related.** [Closure](#closure), [trait](#trait), [generic](#generic).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### Trait object

- **Definition.** A value of type `dyn Trait` behind a pointer (`&dyn Fn(f64) -> f64`, `Box<dyn Fn(f64) -> f64>`), whose methods are found at run time through a vtable.
- **Intuition.** "Some type that implements this trait, decided at run time."
- **Programming.** Allows different closures to be stored in one collection, at the cost of an indirect call. This is called dynamic dispatch.
- **Related.** [Generic](#generic), [monomorphization](#monomorphization).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#the-alternative-trait-objects-dyn-fn).

### Transpose

- **Definition.** A tensor with two axes exchanged.
- **Intuition.** Flipping a table over its diagonal.
- **Mathematics.** $(A^\top)_{ij} = A_{ji}$
- **Programming.** `Tensor::transpose`, a view.
- **Related.** [Permutation](#permutation), [view](#view).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#laws).

### Truncation error

- **Definition.** Error caused by replacing an exact mathematical process (here, a limit) with a finite approximation.
- **Intuition.** The error you would still have even with perfect arithmetic.
- **Mathematics.** For sufficiently smooth functions, the forward and central differences have truncation errors of $O(h)$ and $O(h^2)$ respectively. The leading term can vanish.
- **Related.** [Order of accuracy](#order-of-accuracy), [rounding error](#rounding-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better).

### Type alias

- **Definition.** A new name for an existing type, written `type Name = ...;`.
- **Programming.** `type Method = fn(fn(f64) -> f64, f64, f64) -> Result<f64, DerivativeError>;` in the integration tests.
- **Introduced in.** [Numerical Derivatives in Rust, step 5](/course/implementation/01-numerical-derivatives#step-5-—-integration-tests).

### Underfitting

- **Definition.** Failure to capture relevant training structure.
- **Intuition.** The model has not learned enough even about seen data.
- **Mathematics.** High training loss can arise from limited capacity, poor optimization or inadequate features.
- **Programming.** Investigate implementation and training settings before merely increasing width.
- **Related.** [Overfitting](#overfitting).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Unified memory

- **Definition.** A physical memory architecture with common memory for host and GPU.
- **Programming.** Resource use and mapping still determine when code can access a particular buffer.
- **Related.** [Device memory](#device-memory).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Uniform buffer

- **Definition.** A read-only GPU buffer binding for shader parameters.
- **Mathematics.** Four consecutive 32-bit components occupy 16 bytes.
- **Programming.** A small uniform can hold a logical count or matrix dimensions.
- **Related.** [Storage buffer](#storage-buffer), [bind group](#bind-group).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Uniform control flow

- **Definition.** Control flow in which all invocations in a required scope reach the same collective operation.
- **Programming.** All lanes reach a workgroup barrier even when only some lanes update scratch.
- **Related.** [Barrier](#barrier), [workgroup](#workgroup).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#uniformity).

### Unit roundoff

- **Definition.** An upper bound on the relative error from rounding a result to nearest under the usual model, which excludes overflow and underflow.
- **Intuition.** Half a tick of the ruler.
- **Mathematics.** $u = \varepsilon/2 \approx 1.1 \times 10^{-16}$ for `f64`.
- **Related.** [Machine epsilon](#machine-epsilon), [rounding error](#rounding-error).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#_1-every-addition-rounds).

### Unit test

- **Definition.** A test of one small piece of code, written next to it, which can access private items.
- **Programming.** In Rust, functions marked `#[test]` inside a `#[cfg(test)] mod tests` block.
- **Related.** [Integration test](#integration-test), [doc test](#doc-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Unit vector

- **Definition.** A vector of length 1.
- **Intuition.** A pure direction.
- **Mathematics.** $\mathbf{a}/\lVert\mathbf{a}\rVert$.
- **Related.** [Vector](#vector), [norm](#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Upstream gradient

- **Definition.** The derivative of the final output with respect to a node, as received from its users.
- **Intuition.** Everything above, summarised in one number.
- **Related.** [Adjoint](#adjoint).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#local-derivative).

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

### Vanishing gradient

- **Definition.** Decay of a gradient through a long product of local derivatives smaller than 1.
- **Intuition.** A whisper lost along a chain of messengers.
- **Mathematics.** $0.5^{50} \approx 8.9 \times 10^{-16}$.
- **Related.** [Exploding gradient](#exploding-gradient), [chain rule](#chain-rule).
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
- **Related.** [Scalar](#scalar), [norm](#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Vector-Jacobian product

- **Definition.** The product of an output gradient with a Jacobian, computed without building it.
- **Intuition.** The answer without the table.
- **Mathematics.** $\bar X_i = \sum_j \bar Y_j \frac{\partial Y_j}{\partial X_i}$
- **Programming.** `parent_gradients` computes one per operation.
- **Related.** [Jacobian](#jacobian).
- **Introduced in.** [Tensor Differentiation](/course/part-3/theory/10-tensor-differentiation#vjp).

### View

- **Definition.** A tensor that uses another tensor's storage with its own shape, strides and offset.
- **Intuition.** The same scene through another window.
- **Programming.** `transpose`, `select`, `narrow`, `broadcast_to`.
- **Related.** [Contiguous](#contiguous), [aliasing](#aliasing).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view).

### Virtual manifest

- **Definition.** A workspace `Cargo.toml` that has a `[workspace]` section but no `[package]`, so it builds nothing itself.
- **Programming.** The root `Cargo.toml` after step 1 of the implementation lesson.
- **Related.** [Workspace](#workspace).
- **Introduced in.** [Numerical Derivatives in Rust, step 1](/course/implementation/01-numerical-derivatives#step-1-—-turn-the-repository-into-a-workspace).

### Warm-up

- **Definition.** Preliminary execution before collecting steady-state timing samples.
- **Intuition.** Let lazy setup happen before the chosen measurement phase.
- **Mathematics.** It does not eliminate every source of variability.
- **Programming.** First-call latency needs a separately labelled experiment.
- **Related.** [Benchmark](#benchmark).
- **Introduced in.** [Part V](/workshop/benchmarking#sampling).

### Weak

- **Definition.** A handle to a counted value that does not keep it alive.
- **Intuition.** A forwarding address that may be out of date.
- **Programming.** `Rc::downgrade`, `upgrade`.
- **Related.** [Rc](#rc), [Reference cycle](#reference-cycle).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#weak).

### Weak scaling {#weak-scaling}

- **Definition.** How execution time changes as workers are added and total work grows to keep work per worker fixed.
- **Intuition.** Give each worker the same share and measure whether adding more workers keeps completion time constant.
- **Related.** [Strong scaling](#strong-scaling), [Gustafson’s law](#gustafsons-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### WebGPU

- **Definition.** An API specification for access to GPU compute and graphics resources.
- **Programming.** The native Rust wgpu crate provides an API based on WebGPU.
- **Related.** [WGSL](#wgsl), [device](#device).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#wgpu-stack).

### Weight

- **Definition.** A number multiplying a neuron's input.
- **Intuition.** How much an input matters.
- **Mathematics.** The $w$ in $xw + b$.
- **Related.** [Neuron](#neuron), [Bias](#bias).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Weight decay

- **Definition.** An update mechanism that discourages large weight values.
- **Intuition.** Pull weights toward zero while learning from data.
- **Mathematics.** Plain SGD with L2 adds $\lambda W$ to the gradient.
- **Programming.** Part IV couples this term into SGD momentum for rank-2-or-higher parameters only.
- **Related.** [L2 penalty](#l2-penalty).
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
- **Related.** [Grain size](#grain-size).
- **Introduced in.** [Part V](/course/part-5/theory/08-work-partitioning#partitions).

### Work stealing

- **Definition.** Scheduling that lets idle workers take pending work associated with other workers.
- **Intuition.** A worker helps when another has spare queued work.
- **Mathematics.** It can improve balance but does not guarantee speedup.
- **Programming.** Do not depend on a fixed chunk-to-thread mapping.
- **Related.** [Load balance](#load-balance).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#work-stealing).

### Workgroup

- **Definition.** A programmer-defined group of GPU invocations with shared scratch and collective barriers.
- **Programming.** A workgroup can compute one tile or one reduction partial.
- **Related.** [Invocation](#invocation), [barrier](#barrier).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids).

### Working set

- **Definition.** The data actively reused in a phase of computation.
- **Intuition.** What should stay nearby while a block is processed.
- **Mathematics.** An `f64` tile of r by c values has 8rc payload bytes.
- **Programming.** A payload count alone does not prove cache residency.
- **Related.** [Cache](#cache).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#working-set).

### Workspace

- **Definition.** Several packages built together, sharing one `Cargo.lock` and one `target/` folder.
- **Programming.** The root of your learner project, created outside the course clone in [Numerical Derivatives, Step 0](/course/implementation/01-numerical-derivatives#create-learner-project). New crates under `crates/` join through the `crates/*` pattern in `members`.
- **Related.** [Package](#package), [virtual manifest](#virtual-manifest).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Xavier initialization

- **Definition.** An initialization balancing approximate forward and backward signal scales.
- **Intuition.** Adjust spread for both input and output width.
- **Mathematics.** The normal variant here has variance $2/(I+O)$.
- **Programming.** Init::Xavier uses a normal sampler with this scale; the cited original uses uniform sampling.
- **Related.** [Initialization](#initialization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#xavier-he).

### XOR

- **Definition.** Exclusive OR: true when two binary inputs differ.
- **Intuition.** Opposite bits give true; matching bits give false.
- **Mathematics.** The two positive corners of a square are not separable from the other two by one affine threshold.
- **Programming.** The XOR experiment trains a nonlinear hidden layer with two output logits.
- **Related.** [Multilayer perceptron](#multilayer-perceptron).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#xor).

### Zero grad

- **Definition.** Resetting gradients before the next backward pass.
- **Intuition.** Clearing the calculator.
- **Programming.** `value.zero_grad()`.
- **Related.** [Gradient accumulation](#gradient-accumulation).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#zero-grad).

### Zero point

- **Definition.** The integer code that reconstructs zero in an affine quantization scheme.
- **Intuition.** Move the zero of the code grid to fit an asymmetric range.
- **Mathematics.** Substituting $q=z$ into $s(q-z)$ yields zero.
- **Related.** [Affine quantization](#affine-quantization), [Quantization scale](#quantization-scale).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Zero stride

- **Definition.** A stride of 0, used for repeated axes.
- **Intuition.** Walking on the spot.
- **Mathematics.** $i_k \cdot 0 = 0$
- **Programming.** `broadcast_to` produces it.
- **Related.** [Broadcasting](#broadcasting), [stride](#stride).
- **Introduced in.** [Broadcasting](/course/part-3/theory/05-broadcasting#stride-zero).
