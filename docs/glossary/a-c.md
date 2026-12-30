---
title: Glossary A–C
prev:
  text: Glossary
  link: /glossary/
next:
  text: "Glossary D–F"
  link: /glossary/d-f
---

# Glossary: A–C

[All sections](/glossary/) · **A–C** · [D–F](/glossary/d-f) · [G–M](/glossary/g-m) · [N–R](/glossary/n-r) · [S–Z](/glossary/s-z)

### Absolute tolerance

- **Definition.** A fixed allowance on the magnitude of a numerical difference.
- **Intuition.** A comparison near zero still has some room for rounding.
- **Programming.** The test $|g-r|\le a+b|r|$ uses absolute allowance $a$.
- **Related.** [Relative tolerance](/glossary/n-r#relative-tolerance).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#gpu-tolerance).

### Absorption

- **Definition.** A small addend having no effect because it is below the spacing of the large one.
- **Intuition.** A drop in the ocean that the measuring stick cannot see.
- **Mathematics.** $10^{16} + 1 \to 10^{16}$ in `f64`.
- **Programming.** Why long sums lose small terms.
- **Related.** [Naive summation](/glossary/n-r#naive-summation), [spacing](/glossary/s-z#spacing).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive).

### Accumulator

- **Definition.** A running partial result updated as inputs are processed.
- **Intuition.** A subtotal retained for more additions.
- **Mathematics.** a becomes a+x on each assigned input.
- **Programming.** Several independent accumulators change the sum grouping.
- **Related.** [Pairwise summation](/glossary/n-r#pairwise-summation).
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
- **Related.** [ReLU](/glossary/n-r#relu).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#activation).

### Adam

- **Definition.** An optimizer using moving averages of gradients and squared gradients with bias correction.
- **Intuition.** Scale each parameter update using its own recent gradient history.
- **Mathematics.** $\theta\leftarrow\theta-\eta\widehat m/(\sqrt{\widehat v}+\varepsilon)$.
- **Programming.** Adam stores two plain Tensor buffers per parameter and running beta powers.
- **Related.** [Optimizer](/glossary/n-r#optimizer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Adapter

- **Definition.** A candidate execution device with reported capabilities and limits.
- **Programming.** Use the adapter to request a logical device with selected features.
- **Related.** [Device](/glossary/d-f#device).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#device-setup).

### Address space

- **Definition.** A shader memory category determining variable visibility and access rules.
- **Programming.** Each workgroup has its own workgroup array. Storage bindings can be accessible from many workgroups.
- **Related.** [Workgroup](/glossary/s-z#workgroup), [storage buffer](/glossary/s-z#storage-buffer).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#address-spaces).

### Adjoint

- **Definition.** The derivative of the final output with respect to a node.
- **Intuition.** How strongly the output reacts to this node.
- **Mathematics.** $\bar v = \partial d / \partial v$.
- **Programming.** `value.grad()`.
- **Related.** [Tangent](/glossary/s-z#tangent), [Seed](/glossary/s-z#seed).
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
- **Related.** [Quantization scale](/glossary/n-r#quantization-scale), [Zero point](/glossary/s-z#zero-point).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Aliasing

- **Definition.** Two values that read the same memory.
- **Intuition.** Two names for one thing.
- **Programming.** Safe in Deriva because tensors are immutable.
- **Related.** [View](/glossary/s-z#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#aliasing).

### Alignment

- **Definition.** A constraint requiring an address or offset to be a multiple of a specified unit.
- **Mathematics.** An offset $o$ with alignment $a$ satisfies $o \bmod a=0$.
- **Programming.** Layout rules can require padding between fields or allocations.
- **Related.** [Padding](/glossary/n-r#padding).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#storage-layout).

### All-reduce

- **Definition.** A collective that reduces corresponding inputs across a group and returns the result to every participant.
- **Intuition.** Everyone provides a local subtotal and receives the group total.
- **Programming.** Synchronous data-parallel ranks can use a sum all-reduce on gradient sums and counts.
- **Related.** [Collective](#collective), [Data parallelism](/glossary/d-f#data-parallelism).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#distributed-step).

### Amdahl’s law {#amdahls-law}

- **Definition.** With fixed work and a serial fraction $s$, ideal speedup on $P$ workers is $1/(s+(1-s)/P)$.
- **Intuition.** Adding workers leaves the work that must run alone.
- **Related.** [Strong scaling](/glossary/s-z#strong-scaling), [Gustafson’s law](/glossary/g-m#gustafsons-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Arc

- **Definition.** A thread-safe, reference-counted pointer: "atomically reference counted".
- **Intuition.** A library book with a counter that several people can update safely at once.
- **Programming.** `Arc<[f64]>` is a tensor's storage.
- **Related.** [Reference counting](/glossary/n-r#reference-counting), [fat pointer](/glossary/d-f#fat-pointer).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc).

### Arena

- **Definition.** A region of memory whose contents are freed together, addressed by index or reference.
- **Intuition.** One big box instead of many small ones.
- **Programming.** The design Deriva compared with `Rc` nodes.
- **Related.** [Tape](/glossary/s-z#tape), [Rc](/glossary/n-r#rc).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#design-decision).

### Argmax

- **Definition.** The index of a largest value, under a declared tie policy.
- **Intuition.** Ask which entry wins, not how large it is.
- **Mathematics.** $\operatorname{argmax}_j z_j$.
- **Programming.** Prediction selects a class index; it is not the differentiable loss.
- **Related.** [Logit](/glossary/g-m#logit).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#softmax).

### Arithmetic intensity

- **Definition.** Arithmetic work divided by data movement at a specified level.
- **Intuition.** How much calculation each byte enables.
- **Mathematics.** I=F/Q in flops per byte.
- **Programming.** A logical map traffic model differs from observed memory traffic.
- **Related.** [Flop](/glossary/d-f#flop).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#intensity).

### Associated type

- **Definition.** A type that each implementation of a trait chooses.
- **Intuition.** A blank in the trait for the implementer to fill in.
- **Programming.** `Iterator::Item`, `Add::Output`.
- **Related.** [Trait](/glossary/s-z#trait), [iterator](/glossary/g-m#iterator).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#iterators).

### Associative

- **Definition.** An operation whose grouping does not affect the result.
- **Intuition.** It does not matter which pair you combine first.
- **Mathematics.** $(a + b) + c = a + (b + c)$ for real numbers, not for floating point.
- **Programming.** Why summation order changes the last digits.
- **Related.** [Reduction](/glossary/n-r#reduction).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#_5-order-and-associativity).

### Atomic operation

- **Definition.** An operation observed indivisibly with respect to relevant concurrent accesses.
- **Intuition.** One update cannot be torn into conflicting pieces.
- **Mathematics.** Integer fetch-add is not floating-point addition on its bits.
- **Programming.** Memory ordering additionally governs relationships with other accesses.
- **Related.** [Memory ordering](/glossary/g-m#memory-ordering).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#atomics).

### Attention

- **Definition.** A layer in which every position computes a weighted average of value vectors, with weights from a softmax over query-key scores.
- **Intuition.** A soft dictionary lookup: every key matches a little, the best matches count most.
- **Mathematics.** $\operatorname{softmax}(QK^{\mathsf T}/\sqrt{d_k})\,V$.
- **Programming.** `Head::forward` in `deriva-attention`, built from `matmul`, `transpose`, `mul_scalar` and `masked_softmax`.
- **Related.** [Self-attention](/glossary/s-z#self-attention), [softmax](/glossary/s-z#softmax), [attention weights](#attention-weights).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#soft-lookup).

### Attention head

- **Definition.** One set of query, key and value projections with its own attention weights.
- **Intuition.** One independent way of looking at the sequence.
- **Mathematics.** Projections of shape $[d, d/h]$ when $h$ heads share width $d$.
- **Programming.** `deriva_attention::Head`.
- **Related.** [Multi-head attention](/glossary/g-m#multi-head-attention).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#multi-head).

### Attention weights

- **Definition.** The $[T, T]$ matrix of softmax outputs; row $i$ says how much position $i$ takes from each position.
- **Intuition.** Where each position looks.
- **Mathematics.** Rows are non-negative and sum to 1.
- **Programming.** `Head::weights`, `Transformer::attention_weights`.
- **Related.** [Attention](#attention), [causal mask](#causal-mask).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#formula).

### Auto-vectorization

- **Definition.** A compiler transformation introducing vector operations from suitable scalar code.
- **Intuition.** The compiler discovers legal grouped work.
- **Mathematics.** Floating-point dependencies constrain regrouping.
- **Programming.** Source structure and release builds do not guarantee SIMD instructions.
- **Related.** [SIMD](/glossary/s-z#simd).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#auto-vectorization).

### Automatic differentiation

- **Definition.** Computing derivatives of a program by applying the chain rule to the operations it performs, using numbers.
- **Intuition.** Differentiate every small step, then combine.
- **Programming.** `value.backward()`.
- **Related.** [Forward mode](/glossary/d-f#forward-mode), [Reverse mode](/glossary/n-r#reverse-mode).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Autoregressive generation

- **Definition.** Producing a sequence one token at a time, each chosen from the model's prediction given everything generated so far.
- **Intuition.** Writing by repeatedly asking "what comes next?".
- **Programming.** `deriva_attention::generate`.
- **Related.** [Greedy decoding](/glossary/g-m#greedy-decoding), [temperature](/glossary/s-z#temperature), [context window](#context-window).
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#generation).

### Average pooling

- **Definition.** Pooling that replaces each window of each channel by the mean of its values.
- **Intuition.** A blur followed by keeping every $s$-th value.
- **Mathematics.** $Y[o_y,o_x] = \frac{1}{k^2}\sum_{d_y,d_x} X[o_y s + d_y, o_x s + d_x]$; linear, so a product with a constant matrix; each pixel receives $1/k^2$ of each covering window's gradient.
- **Programming.** `AvgPool2d`, a product with `averaging_matrix`.
- **Related.** [Pooling](/glossary/n-r#pooling), [global average pooling](/glossary/g-m#global-average-pooling).
- **Introduced in.** [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#pooling).

### Axis

- **Definition.** One direction of a tensor, numbered from 0.
- **Intuition.** Rows are one direction, columns another.
- **Mathematics.** Index position $k$ of $T_{i_0 i_1 \dots}$.
- **Programming.** `t.sum_axis(0, false)` removes axis 0.
- **Related.** [Rank](/glossary/n-r#rank), [shape](/glossary/s-z#shape).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Backend

- **Definition.** An implementation of operations for a particular execution environment.
- **Programming.** Part VI has a separate device tensor type for its GPU backend. Not to be confused with wgpu's graphics API backend (Metal, Vulkan, DX12), which Part VI selects per operating system; see [Graphics API backend](/glossary/g-m#graphics-api-backend).
- **Related.** [Tensor](/glossary/s-z#tensor), [resident tensor](/glossary/n-r#resident-tensor).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#backend-boundary).

### Backpropagation

- **Definition.** Reverse-mode differentiation applied to a loss.
- **Intuition.** Responsibility for the result flows backwards.
- **Programming.** `Value::backward`.
- **Related.** [Reverse mode](/glossary/n-r#reverse-mode), [Topological order](/glossary/s-z#topological-order).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#algorithm).

### Backward compatibility

- **Definition.** The property that a newer reader can read data written by older writers.
- **Intuition.** Upgrading the program must not make yesterday's files useless.
- **Programming.** Deriva keeps it by refusing unknown format versions and, when a version 2 exists, keeping the version 1 reader.
- **Related.** [Forward compatibility](/glossary/d-f#forward-compatibility), [Format version](/glossary/d-f#format-version).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#compatibility).

### Backward pass

- **Definition.** The sweep from output to inputs that fills in gradients.
- **Intuition.** The return journey.
- **Programming.** `run_backward`.
- **Related.** [Forward pass](/glossary/d-f#forward-pass).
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
- **Related.** [Synchronization](/glossary/s-z#synchronization).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#partials).

### Baseline

- **Definition.** The stated procedure or configuration against which a candidate is compared.
- **Intuition.** An improvement has meaning relative to a particular comparison.
- **Programming.** Keep the baseline's input, output contract and timing boundary comparable to the candidate's.
- **Related.** [Benchmark](#benchmark), [speedup](/glossary/s-z#speedup).
- **Introduced in.** [Reading Research Papers](/course/part-8/research-foundations/reading-research-papers#reading-for-a-decision).

### Batch

- **Definition.** A group of examples processed together.
- **Intuition.** Baking a tray of biscuits instead of one at a time.
- **Programming.** Usually the first axis.
- **Related.** [Axis](#axis).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Batch normalization

- **Definition.** A layer that normalizes each feature (column) of a batch to mean 0 and variance 1 over the batch's examples, then applies a learned gain and shift. In evaluation it uses running statistics instead.
- **Intuition.** Rescale each feature by how the current batch spreads it.
- **Mathematics.** $Y_{ij} = \gamma_j (X_{ij}-\mu_j)/\sqrt{\sigma_j^2+\varepsilon} + \beta_j$, with $\mu_j, \sigma_j^2$ taken over the rows in training and replaced by running statistics in evaluation.
- **Programming.** `deriva_train::BatchNorm::new(features, &mode, settings)`. For images, `BatchNorm::channels(c, positions, …)` takes one set of statistics per channel over all pixels.
- **Related.** [Layer normalization](/glossary/g-m#layer-normalization), [Running statistics](/glossary/n-r#running-statistics), [Training mode](/glossary/s-z#training-mode).
- **Introduced in.** [Part XII theory](/course/part-12/theory/05-batch-normalization#t5-formula).

### Benchmark

- **Definition.** A controlled measurement experiment with a declared workload and timing boundary.
- **Intuition.** Ask one reproducible performance question.
- **Mathematics.** Compare equivalent work and repeated estimates.
- **Programming.** Passing timings do not establish correctness.
- **Related.** [Throughput](/glossary/s-z#throughput).
- **Introduced in.** [Part V](/workshop/benchmarking#question).

### Bessel's correction

- **Definition.** Multiplying a sample variance computed with divisor $N$ by $N/(N-1)$, which makes it an unbiased estimate of the population variance.
- **Intuition.** A sample's points sit closer to their own mean than to the true mean, so their spread underestimates the truth a little.
- **Mathematics.** $\mathbb{E}\big[\tfrac1N\sum(x_i-\bar x)^2\big] = \tfrac{N-1}{N}\sigma^2$.
- **Programming.** `BatchNorm` normalizes with the batch's own variance (divisor $N$) and multiplies by `n / (n - 1)` only when it updates the running variance.
- **Related.** [Variance](/glossary/s-z#variance), [Running statistics](/glossary/n-r#running-statistics).
- **Introduced in.** [Part XII theory](/course/part-12/theory/05-batch-normalization#t5-running).

### Bfloat16

- **Definition.** A 16-bit floating-point format with 1 sign bit, 8 exponent bits and 7 stored fraction bits (8 significant bits).
- **Intuition.** Binary32's range with far fewer digits.
- **Mathematics.** Spacing near 1 is $2^{-7}$; smallest positive normal $2^{-126}$.
- **Programming.** Simulated by `BF16` and `BF16_TRUNCATED` in `examples/support/precision.rs`.
- **Related.** [Mixed precision](/glossary/g-m#mixed-precision), [Spacing](/glossary/s-z#spacing).
- **Introduced in.** [Mixed Precision](/course/part-7/theory/07-mixed-precision#precision-and-range).

### Bias

- **Definition.** The constant a neuron adds to its weighted sum.
- **Intuition.** Moves the threshold.
- **Mathematics.** The $b$ in $xw + b$.
- **Related.** [Neuron](/glossary/n-r#neuron), [Weight](/glossary/s-z#weight).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Bias correction

- **Definition.** Dividing a zero-initialized moving average by its accumulated weight.
- **Intuition.** Correct the initial pull toward the zero starting value.
- **Mathematics.** $\widehat m_t=m_t/(1-\beta^t)$.
- **Programming.** Adam tracks beta powers and corrects both gradient moments.
- **Related.** [Moving average](/glossary/g-m#moving-average).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Bigram model

- **Definition.** A predictor of the next token from the previous token only, usually from counts.
- **Intuition.** "What usually follows this character?"
- **Mathematics.** $P(x_{t+1}\mid x_t)$ estimated by (count of the pair + 1) / (count of $x_t$ + $V$) with add-one smoothing.
- **Programming.** `count_baselines` in `attn_charlm.rs`.
- **Related.** [Unigram model](/glossary/s-z#unigram-model), [perplexity](/glossary/n-r#perplexity).
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#why-not-mlp).

### Binary target

- **Definition.** A crate in a Cargo package that compiles to an executable program with a `main` function.
- **Intuition.** The part of a package you run, as opposed to the part other code uses.
- **Programming.** `deriva-cli` declares `[[bin]] name = "deriva"`, so its executable is called `deriva`; integration tests find it through `CARGO_BIN_EXE_deriva`.
- **Related.** [Library target](/glossary/g-m#library-target), [Crate](/glossary/a-c#crate), [Package](/glossary/n-r#package).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#targets).

### Binary16

- **Definition.** The IEEE 754 16-bit format: 1 sign bit, 5 exponent bits, 10 stored fraction bits (11 significant bits); also called half precision.
- **Intuition.** More digits than bfloat16, much less range.
- **Mathematics.** Largest finite 65504; smallest normal $2^{-14}$; smallest subnormal $2^{-24}$.
- **Programming.** Simulated by `F16` in `examples/support/precision.rs` (Rust's `f16` type is unstable).
- **Related.** [Subnormal](/glossary/s-z#subnormal), [IEEE 754](/glossary/g-m#ieee-754).
- **Introduced in.** [Mixed Precision](/course/part-7/theory/07-mixed-precision#precision-and-range).

### Bind group

- **Definition.** A set of numbered resources matching one group in a pipeline layout.
- **Programming.** An input buffer must be bound at the slot declared by the shader.
- **Related.** [Compute pipeline](#compute-pipeline), [storage buffer](/glossary/s-z#storage-buffer).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#bindings).

### BLAS

- **Definition.** Basic Linear Algebra Subprograms: standard vector and matrix operation interfaces.
- **Intuition.** A shared vocabulary for numerical library operations.
- **Mathematics.** Levels 1, 2 and 3 cover vector, matrix-vector and matrix-matrix families.
- **Programming.** This milestone explains BLAS without linking a native implementation.
- **Related.** [GEMM](/glossary/g-m#gemm).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Blocking

- **Definition.** Splitting a computation into tiles that fit in the cache.
- **Intuition.** Work at a desk in small piles instead of walking to the archive for each page.
- **Programming.** Implemented in [Optimized Matrix Multiplication](/course/part-5/implementation/04-optimized-matrix-multiplication).
- **Related.** [Loop order](/glossary/g-m#loop-order), [cache line](#cache-line).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#loop-orders).

### Borrow

- **Definition.** Temporary access to a value in Rust without taking ownership of it.
- **Intuition.** Lending a book: the owner keeps it.
- **Programming.** `&x` may be shared many times; `&mut x` is exclusive.
- **Related.** [Slice](/glossary/s-z#slice).
- **Introduced in.** [Gradients](/course/theory/05-gradients#borrowing).

### Box

- **Definition.** An owning pointer. `Box::new` stores a nonzero-sized value on the heap.
- **Intuition.** A value in a box, held by one person.
- **Programming.** `Box::new(value)`.
- **Related.** [Smart pointer](/glossary/s-z#smart-pointer), [Rc](/glossary/n-r#rc).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#box).

### Branch divergence

- **Definition.** A condition in which invocations executing together take different paths.
- **Programming.** Different lane masks can leave some execution lanes idle while a path runs.
- **Related.** [Subgroup](/glossary/s-z#subgroup).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Breaking change

- **Definition.** A change to a public API after which some code that compiled against the old version no longer compiles or behaves differently.
- **Intuition.** Anything that forces users to edit their code when they upgrade.
- **Programming.** Removing a public item, changing a signature, or adding a variant to a public enum that is not `#[non_exhaustive]`.
- **Related.** [Semantic versioning](/glossary/s-z#semantic-versioning), [Public API](/glossary/n-r#public-api).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#semver).

### Broadcasting

- **Definition.** Combining tensors of different shapes by repeating along axes of size 1 or missing axes.
- **Intuition.** One sender, many receivers.
- **Mathematics.** $C_{ij} = A_{i0} + B_{0j}$ for shapes $[m, 1]$ and $[1, n]$.
- **Programming.** `broadcast_shapes`, `Tensor::broadcast_to`.
- **Related.** [Zero stride](/glossary/s-z#zero-stride), [shape](/glossary/s-z#shape).
- **Introduced in.** [Broadcasting](/course/part-3/theory/05-broadcasting#rule).

### Broken pipe

- **Definition.** The error a program gets when it writes to a pipe whose reading end has been closed (EPIPE on Unix).
- **Intuition.** The next program in the pipeline stopped listening, as `head` does after its lines.
- **Programming.** Rust ignores SIGPIPE, so the write returns `ErrorKind::BrokenPipe`; `println!` would panic, so `deriva` writes with `writeln!` and treats the error as success.
- **Related.** [Standard output stream](/glossary/s-z#standard-output-stream), [Exit status](/glossary/d-f#exit-status).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#broken-pipe).

### Buffer mapping

- **Definition.** Requesting host access to a range of a GPU buffer.
- **Programming.** Read mapped bytes only after successful mapping and while the range view is valid.
- **Related.** [Staging buffer](/glossary/s-z#staging-buffer), [callback](#callback).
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
- **Related.** [False sharing](/glossary/d-f#false-sharing).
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
- **Related.** [Spatial locality](/glossary/s-z#spatial-locality).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#cache).

### Cache miss

- **Definition.** A request not being satisfied by the cache level being examined.
- **Intuition.** Ask another level for the data.
- **Mathematics.** A miss can fetch neighboring bytes as a line.
- **Programming.** A miss is a performance event, not a correctness failure.
- **Related.** [Cache hit](#cache-hit).
- **Introduced in.** [Part V](/course/part-5/theory/03-cache-hierarchy#hierarchy).

### Calibration

- **Definition.** Choosing quantization parameters, such as the range of an activation, from representative data.
- **Intuition.** Look at typical values before fixing the grid.
- **Programming.** The int8 experiment calibrates the input scale on the 120 training rows only, so the validation rows stay held out.
- **Related.** [Data leakage](/glossary/d-f#data-leakage), [Held-out data](/glossary/g-m#held-out-data).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#quantization-evidence).

### Callback

- **Definition.** A function or closure registered for invocation after an event.
- **Programming.** A map callback communicates a success or error to the host.
- **Related.** [Channel](#channel), [buffer mapping](#buffer-mapping).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency).

### Cargo

- **Definition.** Rust's build tool and package manager.
- **Intuition.** The command that compiles, tests, runs and documents Rust code, and downloads dependencies.
- **Programming.** `cargo build`, `cargo test`, `cargo run --example name`, `cargo doc --open`.
- **Related.** [Crate](#crate), [package](/glossary/n-r#package), [workspace](/glossary/s-z#workspace).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Catastrophic cancellation

- **Definition.** The loss of significant digits when two nearly equal floating-point numbers are subtracted.
- **Intuition.** If two numbers agree in their first 12 of 16 digits, their difference keeps only about 4 trustworthy digits.
- **Mathematics.** For $a \approx b$, the relative error of $a - b$ can be much larger than the relative errors of $a$ and $b$.
- **Programming.** The main cause of rounding error in `f(x + h) - f(x)` when `h` is tiny.
- **Related.** [Rounding error](/glossary/n-r#rounding-error), [floating-point number](/glossary/d-f#floating-point-number), [step size](/glossary/s-z#step-size).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-smaller-is-not-always-better).

### Causal mask

- **Definition.** The lower-triangular mask that lets each position attend only to itself and earlier positions.
- **Intuition.** No peeking at the answer.
- **Mathematics.** $M_{ij}=1$ if $j\le i$, else 0.
- **Programming.** `deriva_attention::causal_mask`.
- **Related.** [Mask](/glossary/g-m#mask), [masked softmax](/glossary/g-m#masked-softmax).
- **Introduced in.** [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking#causal-mask).

### Cell

- **Definition.** Interior mutability by copying values in and out.
- **Intuition.** A slot you can swap, but never point into.
- **Programming.** `Cell<f64>` holds data and gradient.
- **Related.** [RefCell](/glossary/n-r#refcell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#cell).

### Central difference

- **Definition.** The derivative approximation $f'(x) \approx \dfrac{f(x+h) - f(x-h)}{2h}$.
- **Intuition.** The slope between two points placed symmetrically around $x$.
- **Mathematics.** Its truncation error is $O(h^2)$ when the third derivative is bounded near the point.
- **Programming.** `deriva_core::central_difference(f, x, h)`.
- **Related.** [Forward difference](/glossary/d-f#forward-difference), [order of accuracy](/glossary/n-r#order-of-accuracy).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Chain rule

- **Definition.** The rule for differentiating a composition: the outer slope at the inner value, times the inner slope.
- **Intuition.** Rates multiply along a chain of gears.
- **Mathematics.** $\frac{d}{dx} f(g(x)) = f'(g(x))\,g'(x)$.
- **Programming.** The basis of backpropagation.
- **Related.** [Function composition](/glossary/d-f#function-composition), [local derivative](/glossary/g-m#local-derivative).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#chain-rule-statement).

### Channel

- **Definition.** A message-passing connection with sending and receiving endpoints.
- **Programming.** A staging readback uses a channel to deliver a map result from a callback.
- **Related.** [Callback](#callback), [synchronization](/glossary/s-z#synchronization).
- **Introduced in.** [GPU Synchronization](/course/part-6/theory/09-gpu-synchronization#rust-concurrency).

### Channels-first order

- **Definition.** Storing an image's numbers channel by channel, each channel row by row: axes $(C, H, W)$ in row-major order.
- **Intuition.** All of the red picture, then all of the green, then all of the blue.
- **Mathematics.** Pixel $(y, x)$ of channel $c$ is at $c\,HW + yW + x$.
- **Programming.** Deriva's image rows; a reshape to `[B·C, H·W]` puts one channel per row without copying. The alternative is channels-last, $(H, W, C)$.
- **Related.** [Row-major order](/glossary/n-r#row-major-order), [image channel](/glossary/g-m#image-channel).
- **Introduced in.** [Images as Tensors](/course/part-9/theory/01-images-as-tensors#layout).

### Checked arithmetic

- **Definition.** Arithmetic that reports overflow instead of wrapping.
- **Intuition.** A counter that says "full" instead of rolling over to 0.
- **Programming.** `a.checked_mul(b)` returns `Option`.
- **Related.** [Element count](/glossary/d-f#element-count), [overflow](/glossary/n-r#overflow).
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
- **Related.** [Regression](/glossary/n-r#regression).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#objective).

### Closure

- **Definition.** In Rust, an anonymous function that can capture variables from the scope where it is written.
- **Intuition.** A function you write inline, on the spot, which can "remember" nearby values.
- **Programming.** `let a = 4.0; let line = |x: f64| a * x;` creates a closure that captures `a`.
- **Related.** [Pure function](/glossary/n-r#pure-function), [trait bound](/glossary/s-z#trait-bound).
- **Introduced in.** [Rust Building Blocks §2](/course/theory/08-rust-building-blocks#_2-closures-functions-you-write-inline).

### Coalescing

- **Definition.** Combining nearby GPU memory accesses into fewer transactions when the hardware permits.
- **Mathematics.** In a compact binary32 array, consecutive indices start four bytes apart.
- **Programming.** Adjacent invocations reading adjacent entries can improve memory access efficiency.
- **Related.** [Lane](/glossary/g-m#lane), [spatial locality](/glossary/s-z#spatial-locality).
- **Introduced in.** [GPU Memory Hierarchy](/course/part-6/theory/04-gpu-memory-hierarchy#memory-access).

### Codomain

- **Definition.** The set that a function's outputs are declared to belong to.
- **Intuition.** The "type" of the output, which is not necessarily every value the function actually produces.
- **Mathematics.** In $f : A \to B$, the codomain is $B$.
- **Programming.** Like a declared return type.
- **Related.** [Domain](/glossary/d-f#domain), [range](/glossary/n-r#range).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### col2im

- **Definition.** The reverse of im2col: adding each value of a patch matrix back to the image position it was copied from.
- **Intuition.** Scatter with addition; pixels in several windows collect several values.
- **Mathematics.** Multiplication by the transposed selection matrix, $g S^\top$.
- **Programming.** Not a separate function in Deriva: `Var::matmul`'s backward rule computes it.
- **Related.** [im2col](/glossary/g-m#im2col), [transposed selection](/glossary/s-z#transposed-selection).
- **Introduced in.** [Backpropagation Through Convolution](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection).

### Collective

- **Definition.** A communication operation with group-wide semantics.
- **Intuition.** Each participant plays its role in a shared operation.
- **Programming.** Match call order, buffer counts and types according to the operation's contract.
- **Related.** [All-reduce](#all-reduce), [Gradient bucket](/glossary/g-m#gradient-bucket).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#distributed-step).

### Column-major order

- **Definition.** A layout in which the first index changes fastest.
- **Intuition.** Store the table column by column.
- **Mathematics.** $s_0 = 1$, $s_k = d_{k-1}s_{k-1}$.
- **Programming.** Fortran, MATLAB, Julia.
- **Related.** [Row-major order](/glossary/n-r#row-major-order).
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

### Command-line argument

- **Definition.** One of the strings a process receives when it starts, after the shell has split the command line.
- **Intuition.** The words you type after a program's name.
- **Programming.** `std::env::args_os()` returns them as `OsString`, which keeps arguments that are not valid UTF-8; `std::env::args()` panics on those.
- **Related.** [Subcommand](/glossary/s-z#subcommand), [Command-line option](/glossary/a-c#command-line-option).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#process).

### Command-line option

- **Definition.** A command-line argument identified by a name such as `--out` (not Rust's `Option` type), either followed by a value or acting as an on/off switch.
- **Intuition.** Named settings that can come in any order.
- **Programming.** `deriva`'s grammar marks each option as taking a value or not; `--` ends the options.
- **Related.** [Command-line argument](/glossary/a-c#command-line-argument), [Subcommand](/glossary/s-z#subcommand).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#vocabulary).

### Compressed sparse row

- **Definition.** A row-oriented storage format for sparse matrices, commonly abbreviated CSR.
- **Intuition.** Group stored values by row and keep a directory of row boundaries.
- **Mathematics.** With $m$ rows and $k$ stored elements, CSR uses $m+1$ row offsets and $k$ entries in each of the value and column-index arrays.
- **Programming.** An empty row has equal start and end offsets.
- **Related.** [Sparsity](/glossary/s-z#sparsity).
- **Introduced in.** [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors#sparse-structure).

### Computational graph

- **Definition.** Nodes for values and operations, joined by edges from inputs to results. Unrelated to the graph of a function.
- **Intuition.** A wiring diagram of a calculation.
- **Programming.** Linked `Value`s.
- **Related.** [Node](/glossary/n-r#node), [Edge](/glossary/d-f#edge), [Directed acyclic graph](/glossary/d-f#directed-acyclic-graph).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Compute pass

- **Definition.** An encoded command scope for compute operations.
- **Programming.** A pass sets the pipeline and resource bindings, then records one or more dispatches.
- **Related.** [Dispatch](/glossary/d-f#dispatch), [command buffer](#command-buffer).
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
- **Related.** [Parallelism](/glossary/n-r#parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

### Condition number

- **Definition.** For a quadratic bowl, the ratio of the largest to the smallest curvature.
- **Intuition.** How elongated the valley is.
- **Mathematics.** For the quadratic $x^2+10y^2$, the Hessian condition number in the Euclidean norm is $20/2=10$.
- **Programming.** Large values make plain gradient descent slow.
- **Related.** [Curvature](#curvature), [gradient descent](/glossary/g-m#gradient-descent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#two-curvatures).

### Confidence interval

- **Definition.** An interval constructed by a procedure intended to cover its target statistic at a stated long-run rate under assumptions.
- **Intuition.** Uncertainty in an estimate rather than a universal performance range.
- **Mathematics.** A 95% interval is not 95% of individual call times.
- **Programming.** Independent process repeats can expose variation missed within one run.
- **Related.** [Sample](/glossary/s-z#sample).
- **Introduced in.** [Part V](/workshop/benchmarking#sampling).

### Confounding factor

- **Definition.** A condition that varies with the comparison and supplies an alternative explanation for the observed effect.
- **Intuition.** If the schedule changes whenever the worker count changes, either can explain a timing difference.
- **Programming.** Hold worker count fixed when studying a CPU schedule at that count.
- **Related.** [Paired trial](/glossary/n-r#paired-trial), [claim boundary](#claim-boundary).
- **Introduced in.** [Designing Experiments](/course/part-8/research-foundations/designing-experiments#pair-observations).

### Context window

- **Definition.** The maximum number of tokens a model reads at once.
- **Intuition.** How far back the model can see.
- **Programming.** `CONTEXT` in `attn_charlm.rs`; the `context` argument of `generate`.
- **Related.** [Autoregressive generation](#autoregressive-generation), [quadratic cost of attention](/glossary/n-r#quadratic-cost-of-attention).
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#generation).

### Contiguous

- **Definition.** Elements in row-major order occupy consecutive memory cells.
- **Intuition.** Seats side by side with no gaps.
- **Programming.** `Tensor::is_contiguous`, `Tensor::as_slice`.
- **Related.** [Stride](/glossary/s-z#stride), [view](/glossary/s-z#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#contiguous).

### Contour line

- **Definition.** A line joining inputs at which a function has the same value.
- **Intuition.** A line of equal altitude on a hiking map.
- **Mathematics.** The set of points with $f(x, y) = c$.
- **Related.** [Surface](/glossary/s-z#surface), [gradient](/glossary/g-m#gradient).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs).

### Contracted arithmetic

- **Definition.** Arithmetic that combines multiple source operations into a single operation with a different rounding sequence where permitted.
- **Mathematics.** Multiplication followed by addition can round twice. A fused multiply-add rounds the ideal product plus addend once.
- **Programming.** A multiply-add can round once where separate multiplication and addition round twice.
- **Related.** [Rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#matmul-bounds).

### Convergence

- **Definition.** In an iterative method, meeting the stopping tolerance.
- **Intuition.** Progress has settled.
- **Mathematics.** Here: $\lVert\nabla f\rVert \le$ tolerance.
- **Programming.** `StopReason::Converged`. It does not prove that the minimum was found.
- **Related.** [Divergence](/glossary/d-f#divergence), [gradient descent](/glossary/g-m#gradient-descent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#stopping).

### Convolution

- **Definition.** In mathematics and signal processing, sliding a flipped filter over a signal and summing products; in deep learning, the name used for cross-correlation.
- **Intuition.** A weighted average that moves along the signal.
- **Mathematics.** $(X * K)[i,j] = \sum_{m,n} X[i-m, j-n]\,K[m,n]$; commutative and associative.
- **Programming.** `Conv2d` computes cross-correlation, as deep-learning libraries do.
- **Related.** [Cross-correlation](#cross-correlation), [filter](/glossary/d-f#filter).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#flip).

### Convolution stride

- **Definition.** The distance, in pixels, between neighbouring positions of a sliding window.
- **Intuition.** How far the filter jumps each time.
- **Mathematics.** $s$ in $O = \lfloor (N + 2p - k)/s \rfloor + 1$.
- **Programming.** Called `step` in Deriva's `Window`, to keep it apart from a tensor's memory [stride](/glossary/s-z#stride).
- **Related.** [Zero padding](/glossary/s-z#zero-padding), [receptive field](/glossary/n-r#receptive-field).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#conv-stride).

### Convolutional neural network

- **Definition.** A network whose early layers are convolutions, usually with pooling, followed by a classifier. Abbreviated CNN.
- **Intuition.** Local detectors shared across the image, combined into larger patterns layer by layer.
- **Programming.** The capstone's CNN: two `Conv2d` layers, `AvgPool2d`, global averaging and a `Linear` head.
- **Related.** [Parameter sharing](/glossary/n-r#parameter-sharing), [multilayer perceptron](/glossary/g-m#multilayer-perceptron).
- **Introduced in.** [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#history).

### Core

- **Definition.** A processor execution resource capable of running an instruction stream.
- **Intuition.** An execution resource, rather than a task list.
- **Mathematics.** Ideal independent work can divide across cores.
- **Programming.** A software thread is scheduled onto available resources.
- **Related.** [Thread](/glossary/s-z#thread).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#cores).

### Corner

- **Definition.** A point where a function is continuous but its one-sided slopes differ, so it has no derivative there.
- **Intuition.** A kink in the graph: no single tangent line.
- **Mathematics.** $\max(a, b)$ at $a = b$, $|x|$ and relu at 0. Every slope between the one-sided slopes is a subgradient.
- **Programming.** Each Deriva rule fixes a convention at its corner (half each for a tie in `maximum`, $g/k$ for $k$ tied maxima in `max_axis`), and tests state it.
- **Related.** [Subgradient](/glossary/s-z#subgradient), [ReLU](/glossary/n-r#relu).
- **Introduced in.** [Part XII theory](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum).

### Correctly rounded

- **Definition.** An operation whose result is the exact mathematical answer rounded to the nearest representable value.
- **Intuition.** The best answer a floating-point format can give.
- **Programming.** IEEE 754 requires correct rounding for basic arithmetic and square root. It lists correctly rounded sine and exponential among recommended operations. Rust specifies unspecified precision for `f64::sin` and `f64::exp`.
- **Related.** [IEEE 754](/glossary/g-m#ieee-754), [rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Floating-Point Precision §3](/course/theory/07-floating-point-precision#_3-why-different-machines-print-different-last-digits).

### Cosine annealing

- **Definition.** A learning-rate schedule whose multiplier falls from 1 to a floor along half a cosine wave over a fixed number of steps.
- **Intuition.** Slow down gently at first, fastest in the middle, gently again at the end.
- **Mathematics.** $f(t) = f_{\min} + \tfrac12(1-f_{\min})(1+\cos(\pi t/T))$ for $t < T$, then $f_{\min}$.
- **Programming.** `Schedule::Cosine { total, floor }` in `deriva_train::LrSchedule`.
- **Related.** [Learning-rate schedule](/glossary/g-m#learning-rate-schedule), [Step decay](/glossary/s-z#step-decay).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-formulas).

### CPU

- **Definition.** A central processing unit that executes machine instructions.
- **Intuition.** The processor running the numerical loops.
- **Mathematics.** Its running time depends on work and data supply.
- **Programming.** Rust compiles to instructions for its target ISA.
- **Related.** [Instruction](/glossary/g-m#instruction).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Crate

- **Definition.** The unit of code the Rust compiler builds at once: a library or a binary (program).
- **Intuition.** A box of code; roughly what other languages call a library.
- **Programming.** `deriva-core` is a library crate. In code, its name is written `deriva_core`.
- **Related.** [Package](/glossary/n-r#package), [crate root](#crate-root), [module](/glossary/g-m#module).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Crate root

- **Definition.** The source file the compiler starts from when building a crate: `src/lib.rs` for a library, `src/main.rs` for a binary.
- **Programming.** It declares modules (`pub mod differentiation;`) and re-exports the public API (`pub use`).
- **Related.** [Crate](#crate), [module](/glossary/g-m#module).
- **Introduced in.** [Numerical Derivatives in Rust, step 3](/course/implementation/01-numerical-derivatives#step-3-—-the-crate-root-lib-rs).

### Critical point

- **Definition.** A point where the gradient is zero.
- **Intuition.** Level ground: a valley floor, a peak or a pass.
- **Mathematics.** $\nabla f(\mathbf{x}) = \mathbf{0}$.
- **Related.** [Saddle point](/glossary/s-z#saddle-point), [gradient](/glossary/g-m#gradient).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Cross-correlation

- **Definition.** Sliding a filter over a signal without flipping it, and summing the products at each position.
- **Intuition.** "How much does this window look like the filter?"
- **Mathematics.** $Y[o_y,o_x] = b + \sum_{d_y,d_x} K[d_y,d_x]\,X[o_y s + d_y - p,\, o_x s + d_x - p]$.
- **Programming.** What `Conv2d` computes; a single bright pixel comes out as the filter rotated by 180°.
- **Related.** [Convolution](#convolution).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#formula).

### Cross-entropy

- **Definition.** For these single-class targets, the mean negative log probability assigned to the correct class.
- **Intuition.** Penalize confident incorrect predictions strongly.
- **Mathematics.** $L=-\frac1B\sum_r\ln p_{r,y_r}$.
- **Programming.** cross_entropy accepts logits, not softmax probabilities.
- **Related.** [Softmax](/glossary/s-z#softmax).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#cross-entropy).

### Cross-validation

- **Definition.** Evaluating a training recipe by dividing the rows into $k$ folds and training $k$ models, each tested on the one fold it did not train on.
- **Intuition.** Every row is held out exactly once.
- **Mathematics.** $k$ fold scores give a mean and a spread from non-overlapping test sets.
- **Programming.** Shuffle indices once with a seed, cut them into folds and build each part with `Dataset::subset`.
- **Related.** [Held-out data](/glossary/g-m#held-out-data), [Test set](/glossary/s-z#test-set).
- **Introduced in.** [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation#heldout-cross-validation).

### CSV

- **Definition.** Comma-separated values: a text format for tables with one record per line and fields separated by commas, documented in RFC 4180.
- **Intuition.** A spreadsheet saved as plain text.
- **Programming.** `deriva_io::parse_table` reads numbers followed by a label, accepts `\n` and `\r\n` and an optional header, and refuses quoted fields.
- **Related.** [Strict validation](/glossary/s-z#strict-validation), [Label mapping](/glossary/g-m#label-mapping).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#csv).

### Curvature

- **Definition.** The rate at which a slope itself changes.
- **Intuition.** How sharply the ground bends.
- **Mathematics.** For $\frac{c}{2}x^2$ the curvature is $c$.
- **Programming.** It limits the learning rate.
- **Related.** [Learning rate](/glossary/g-m#learning-rate), [condition number](#condition-number).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).
