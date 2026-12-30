---
title: Glossary G–M
prev:
  text: "Glossary D–F"
  link: /glossary/d-f
next:
  text: "Glossary N–R"
  link: /glossary/n-r
---

# Glossary: G–M

[All sections](/glossary/) · [A–C](/glossary/a-c) · [D–F](/glossary/d-f) · **G–M** · [N–R](/glossary/n-r) · [S–Z](/glossary/s-z)

### Gather

- **Definition.** An operation that copies chosen rows (or elements) of a tensor by index; its backward pass adds gradients back into those rows.
- **Intuition.** Indexing as a tensor operation.
- **Programming.** Not in Deriva's `Var`; `select_rows` computes the same result as a one-hot matrix product.
- **Related.** [Embedding table](/glossary/d-f#embedding-table).
- **Introduced in.** [Embeddings](/course/part-10/theory/02-embeddings#cost).

### GEMM

- **Definition.** General matrix-matrix multiplication with scaling and optional transposition.
- **Intuition.** A standard generalized matrix product.
- **Mathematics.** C becomes alpha op(A)op(B)+beta C.
- **Programming.** The teaching crate implements the simpler ordinary rank-two product.
- **Related.** [BLAS](/glossary/a-c#blas).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Generalization

- **Definition.** Useful prediction behavior on examples outside model fitting and selection.
- **Intuition.** Work beyond the examples used to choose the model.
- **Mathematics.** Held-out performance estimates it under a stated data-sampling protocol.
- **Programming.** Reserve test data until model choices are fixed.
- **Related.** [Overfitting](/glossary/n-r#overfitting).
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
- **Related.** [Trait bound](/glossary/s-z#trait-bound), [monomorphization](#monomorphization), [trait object](/glossary/s-z#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#_4-traits-and-generics).

### Global average pooling

- **Definition.** Average pooling with one window covering the whole feature map: one number per channel.
- **Intuition.** "How much of this feature is there, anywhere?"
- **Mathematics.** Invariant to shifts of the map's content that stay away from the border.
- **Programming.** `AvgPool2d::global`.
- **Related.** [Translation invariance](/glossary/s-z#translation-invariance), [average pooling](/glossary/a-c#average-pooling).
- **Introduced in.** [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#global-pooling).

### Global gradient norm

- **Definition.** The Euclidean norm of the gradients of all parameters taken together as one vector.
- **Intuition.** How long the whole step direction is.
- **Mathematics.** $\lVert g\rVert = \sqrt{\sum_k g_k^2}$ over every element of every parameter's gradient. It is computed as $s\sqrt{\sum (g_k/s)^2}$ with $s = \max|g_k|$ to avoid overflow.
- **Programming.** `deriva_train::gradient_norm(&parameters)`.
- **Related.** [Norm](/glossary/n-r#norm), [Gradient clipping](/glossary/g-m#gradient-clipping).
- **Introduced in.** [Part XII theory](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm).

### GPU

- **Definition.** Graphics processing unit, a processor organized to run many similar computations concurrently.
- **Programming.** One kernel can apply the same formula to many tensor entries.
- **Related.** [Lane](#lane), [throughput](/glossary/s-z#throughput).
- **Introduced in.** [CPU vs GPU Architecture](/course/part-6/theory/01-cpu-vs-gpu-architecture#execution-resources).

### Gradient

- **Definition.** The vector of all the partial derivatives of a function at a point.
- **Intuition.** An arrow pointing up the steepest slope.
- **Mathematics.** $\nabla f = (\partial f/\partial x_1, \dots, \partial f/\partial x_n)$.
- **Programming.** `central_gradient(f, &x, h)` returns a `Vec<f64>`.
- **Related.** [Partial derivative](/glossary/n-r#partial-derivative), [steepest ascent](/glossary/s-z#steepest-ascent).
- **Introduced in.** [Gradients](/course/theory/05-gradients#the-gradient).

### Gradient accumulation

- **Definition.** Adding contributions to a gradient, within one pass or across passes.
- **Intuition.** Several payments into one account.
- **Mathematics.** $\sum_i \frac{\partial d}{\partial u_i}\frac{\partial u_i}{\partial x}$.
- **Programming.** `+=`, never `=`.
- **Related.** [Zero grad](/glossary/s-z#zero-grad), [Fan-out](/glossary/d-f#fan-out).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#within).

### Gradient bucket

- **Definition.** A buffer grouping gradients for one collective operation.
- **Intuition.** Combine small transfers to share the setup cost.
- **Programming.** Bucket size affects when communication can start and how much local computation can overlap it.
- **Related.** [Collective](/glossary/a-c#collective), [All-reduce](/glossary/a-c#all-reduce).
- **Introduced in.** [Distributed Training](/course/part-8/advanced-theory/distributed-training#communication-cost).

### Gradient checking

- **Definition.** Comparing a gradient with a numerical estimate of it.
- **Intuition.** A second opinion on your algebra or your code.
- **Mathematics.** One symmetric relative error is $\lVert a-n\rVert/(\lVert a\rVert+\lVert n\rVert)$ when the denominator is positive. Use an absolute check near zero.
- **Programming.** `tests/gradient_descent.rs` checks each hand-written gradient.
- **Related.** [Numerical gradient](/glossary/n-r#numerical-gradient).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-3-—-integration-tests).

### Gradient clipping

- **Definition.** Scaling all gradients by one factor when their global norm exceeds a limit, before the optimizer uses them.
- **Intuition.** Keep the direction, cap the length.
- **Mathematics.** $g \leftarrow g\cdot\min(1, c/\lVert g\rVert)$.
- **Programming.** `deriva_train::clip_gradient_norm(&parameters, c)`, or `Scheduled::with_clipping(c)`. A non-finite gradient or norm is an error.
- **Related.** [Exploding gradient](/glossary/d-f#exploding-gradient), [Global gradient norm](/glossary/g-m#global-gradient-norm).
- **Introduced in.** [Part XII theory](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm).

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
- **Related.** [Function](/glossary/d-f#function), [slope](/glossary/s-z#slope).
- **Introduced in.** [Understanding Functions §4](/course/theory/01-functions#_4-graphs-seeing-a-function).

### Graph rewrite

- **Definition.** Substitutes a new graph or execution instruction for an existing pattern under a stated contract.
- **Intuition.** Change the implementation while preserving the promised observations.
- **Programming.** A local match and global use counts support recognition of an eligible CPU fusion.
- **Related.** [Operator fusion](/glossary/n-r#operator-fusion).
- **Introduced in.** [Part VII theory](/course/part-7/theory/03-graph-optimization#safe-rewrite).

### Graph snapshot

- **Definition.** A JSON record of a computational graph, its values and gradients, and the steps of its backward pass.
- **Intuition.** A photograph of a calculation that another program can open.
- **Programming.** Format `deriva-graph-snapshot`, version 1. Nodes are listed in topological order and steps in execution order.
- **Related.** [Graph](#graph).
- **Introduced in.** [Computational Graph Inspector](/visual-lab/computational-graph-inspector#the-snapshot-format).

### Graphics API backend

- **Definition.** The native graphics and compute interface that wgpu translates its calls into: Metal, Vulkan or Direct3D 12 (DX12) in this course.
- **Intuition.** wgpu is one front door; the graphics API backend is the corridor it uses on a given operating system.
- **Programming.** Compiled in by the wgpu Cargo features `metal`, `vulkan` and `dx12`, allowed by the instance's `wgpu::Backends` flags, and reported by `AdapterInfo::backend`. Deriva allows Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows.
- **Related.** [Backend](/glossary/a-c#backend) (Deriva's own, broader sense), [Adapter](/glossary/a-c#adapter), [Software adapter](/glossary/s-z#software-adapter).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#portability).

### Greedy decoding

- **Definition.** Choosing the highest-scoring token at every generation step.
- **Intuition.** Always take the most likely next step; often ends in a loop.
- **Programming.** `Decoding::Greedy`.
- **Related.** [Temperature](/glossary/s-z#temperature), [autoregressive generation](/glossary/a-c#autoregressive-generation).
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#generation).

### Gustafson’s law {#gustafsons-law}

- **Definition.** With a workload scaled to the worker count, ideal scaled speedup is $s_P+P(1-s_P)$, where $s_P$ is the measured serial time fraction on $P$ workers.
- **Intuition.** More workers can finish a larger problem in the same time.
- **Related.** [Weak scaling](/glossary/s-z#weak-scaling), [Amdahl’s law](/glossary/a-c#amdahls-law).
- **Introduced in.** [Parallelism vs Concurrency](/course/part-5/theory/06-parallelism-vs-concurrency#inspect).

### Hadamard product

- **Definition.** Element-by-element multiplication.
- **Intuition.** Multiply matching cells.
- **Mathematics.** $(A \odot B)_{ij} = A_{ij}B_{ij}$
- **Programming.** `&a * &b`, `try_mul`.
- **Related.** [Element-wise operation](/glossary/d-f#element-wise-operation), [matrix multiplication](#matrix-multiplication).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#hadamard).

### Hash set

- **Definition.** A collection of distinct items with fast membership tests.
- **Intuition.** A guest list you can check instantly.
- **Programming.** `HashSet<usize>` of visited ids.
- **Related.** [Depth-first search](/glossary/d-f#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#hash-set).

### He initialization

- **Definition.** A weight initialization scaled for rectifier signal propagation under approximate assumptions.
- **Intuition.** Compensate for the suppressed negative half of a symmetric signal.
- **Mathematics.** Fan-in normal variant has variance $2/I$ and standard deviation $\sqrt{2/I}$.
- **Programming.** Init::He samples zero-mean normal weights with this scale.
- **Related.** [Initialization](#initialization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#xavier-he).

### Held-out data

- **Definition.** Examples the model received no gradients from, used to estimate how it does on new data.
- **Intuition.** Questions kept back from the study material.
- **Mathematics.** Its score estimates generalization only if it comes from the same population and influenced no choice.
- **Programming.** The capstone's 30 validation rows, split off with a seed before scaling or training.
- **Related.** [Validation set](/glossary/s-z#validation-set), [Test set](/glossary/s-z#test-set), [Data leakage](/glossary/d-f#data-leakage).
- **Introduced in.** [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate).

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
- **Related.** [Device](/glossary/d-f#device).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Hyperbolic tangent

- **Definition.** A smooth function squashing any number into $(-1, 1)$.
- **Intuition.** A soft switch.
- **Mathematics.** $\frac{e^x - e^{-x}}{e^x + e^{-x}}$.
- **Programming.** `value.tanh()`.
- **Related.** [ReLU](/glossary/n-r#relu).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table).

### Hyperparameter

- **Definition.** A setting chosen by a person rather than learned in training.
- **Intuition.** A dial you set before starting.
- **Programming.** The learning rate is one.
- **Related.** [Parameter](/glossary/n-r#parameter), [learning rate](#learning-rate).
- **Introduced in.** [Gradients](/course/theory/05-gradients#gradient-descent).

### Identity element

- **Definition.** The value that leaves an operation's other operand unchanged.
- **Intuition.** Adding nothing.
- **Mathematics.** $x + 0 = x$, $x \cdot 1 = x$, $\max(x, -\infty) = x$
- **Programming.** The start of a `fold`.
- **Related.** [Reduction](/glossary/n-r#reduction).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#empty).

### IEEE 754

- **Definition.** The international standard for floating-point arithmetic used by almost all hardware and languages.
- **Intuition.** The reason Rust, JavaScript, Python and C agree on what `0.1 + 0.2` is.
- **Programming.** Rust's `f64` is IEEE 754 double precision (binary64).
- **Related.** [Floating-point number](/glossary/d-f#floating-point-number), [correctly rounded](/glossary/a-c#correctly-rounded).
- **Introduced in.** [Numbers Inside a Computer §1](/course/theory/06-numbers-inside-a-computer#_1-a-computer-cannot-store-every-number).

### im2col

- **Definition.** Laying out every window of an image as a row or column of a matrix, so that one matrix product applies the filters.
- **Intuition.** Copy the patches out, then multiply once.
- **Mathematics.** A linear map; in Deriva, the product with a constant 0/1 selection matrix.
- **Programming.** `selection_matrix` and `extract_patches`.
- **Related.** [Selection matrix](/glossary/s-z#selection-matrix), [col2im](/glossary/a-c#col2im).
- **Introduced in.** [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#linear).

### Image channel

- **Definition.** One layer of numbers of an image, one number per pixel: brightness for grayscale, or red, green or blue.
- **Intuition.** A colour picture is three grayscale pictures stacked.
- **Programming.** Convolutional layers read $C$ channels and write one per filter. Unrelated to the message-passing [channel](/glossary/a-c#channel) of Part VI.
- **Related.** [Pixel](/glossary/n-r#pixel), [channels-first order](/glossary/a-c#channels-first-order).
- **Introduced in.** [Images as Tensors](/course/part-9/theory/01-images-as-tensors#pixels).

### Indexed parallel iterator

- **Definition.** A parallel iterator with exact length and exact-position splitting.
- **Intuition.** Parallel work retains a logical sequence.
- **Mathematics.** Ordered collection preserves output positions, not completion order.
- **Programming.** Ranges and slice iterators support positional adapters.
- **Related.** [Iterator](#iterator).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#indexed-order).

### Inductive bias

- **Definition.** An assumption built into a model that makes some functions easier to learn than others before any data is seen.
- **Intuition.** What the model expects the world to be like.
- **Programming.** Convolutional layers assume locality and that position does not change meaning.
- **Related.** [Parameter sharing](/glossary/n-r#parameter-sharing), [translation equivariance](/glossary/s-z#translation-equivariance).
- **Introduced in.** [Images as Tensors](/course/part-9/theory/01-images-as-tensors#locality).

### Initialization

- **Definition.** Choosing parameter values before the first training update.
- **Intuition.** Pick the starting point of optimization.
- **Mathematics.** Its scale affects initial signals and gradients.
- **Programming.** Init supports zeros, fixed normal scale, Xavier and He variants.
- **Related.** [Parameter](/glossary/n-r#parameter).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#symmetry).

### Input

- **Definition.** The value given to a function. Also called the *argument* or the *variable*.
- **Mathematics.** The $x$ in $f(x)$.
- **Related.** [Output](/glossary/n-r#output), [domain](/glossary/d-f#domain).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Instruction

- **Definition.** An operation encoded for an instruction set architecture.
- **Intuition.** One machine-level action, rather than one Rust source line.
- **Mathematics.** A mathematical operation can require several instructions.
- **Programming.** Loads, arithmetic and stores implement kernels.
- **Related.** [CPU](/glossary/a-c#cpu).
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
- **Related.** [Unit test](/glossary/s-z#unit-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Interior mutability

- **Definition.** Modifying data through a shared (`&`) reference, using types such as `Cell` or `RefCell` that enforce safety themselves.
- **Intuition.** A controlled exception to "shared means read-only".
- **Programming.** It explains why `Fn` does not guarantee purity. The scalar and tensor autograd lessons use `RefCell` for state with runtime borrow checking.
- **Related.** [Closure](/glossary/a-c#closure), [pure function](/glossary/n-r#pure-function).
- **Introduced in.** [Rust Building Blocks §3](/course/theory/08-rust-building-blocks#_3-fn-fnmut-fnonce-what-a-closure-may-do).

### Intermediate representation

- **Definition.** A program description used between stages of translation.
- **Intuition.** Describe the operation dependencies before choosing how to run them.
- **Programming.** A graph IR can express named values, shapes and uses that guide validation or rewriting.
- **Related.** [Lowering](#lowering), [Specialization](/glossary/s-z#specialization).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#graph-ir).

### Intermediate value

- **Definition.** A value computed on the way from input to output.
- **Intuition.** What flows between two stages of a pipeline.
- **Mathematics.** $u = g(x)$ in $f(g(x))$.
- **Related.** [Function composition](/glossary/d-f#function-composition).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#_1-function-composition).

### Inverted dropout

- **Definition.** Dropout that multiplies the surviving elements by $1/(1-p)$ during training, so that evaluation is the identity.
- **Intuition.** Do the correction while training, so prediction needs to know nothing about dropout.
- **Mathematics.** $\mathbb{E}[m x/(1-p)] = x$ for $m \sim \text{Bernoulli}(1-p)$.
- **Programming.** `deriva_train::Dropout::new(p, &mode, seed)`, with its own seeded generator.
- **Related.** [Dropout](/glossary/d-f#dropout), [Training mode](/glossary/s-z#training-mode).
- **Introduced in.** [Part XII theory](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted).

### Invocation

- **Definition.** One execution of a GPU entry point.
- **Mathematics.** On one axis the global ID equals group ID times group width plus local ID.
- **Programming.** Its built-in coordinates identify the element or partial result it handles.
- **Related.** [Workgroup](/glossary/s-z#workgroup), [dispatch](/glossary/d-f#dispatch).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids).

### Iterator

- **Definition.** A Rust value that produces items one at a time when asked.
- **Intuition.** A lazy conveyor belt.
- **Programming.** `iter`, `iter_mut`, `map`, `zip` and `collect`.
- **Related.** [Slice](/glossary/s-z#slice), [closure](/glossary/a-c#closure).
- **Introduced in.** [Gradients](/course/theory/05-gradients#iterators).

### Jacobian

- **Definition.** The table of all partial derivatives of several outputs with respect to several inputs.
- **Intuition.** Every sensitivity at once.
- **Mathematics.** $m$ rows (outputs) by $n$ columns (inputs).
- **Related.** [Forward mode](/glossary/d-f#forward-mode), [Reverse mode](/glossary/n-r#reverse-mode).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Join

- **Definition.** Waiting for a worker to finish and observing its completion.
- **Intuition.** Do not consume unfinished work.
- **Mathematics.** Partial results must be ready before combination.
- **Programming.** Scoped workers join automatically; explicit join can inspect a panic.
- **Related.** [Synchronization](/glossary/s-z#synchronization).
- **Introduced in.** [Part V](/course/part-5/theory/02-cores-and-threads#scoped-threads).

### Kahan summation

- **Definition.** Summation that measures each rounding error and corrects the next addition.
- **Intuition.** Keeping the change instead of dropping it.
- **Mathematics.** Error bound about $2u\sum\lvert x_i\rvert$.
- **Programming.** `summation::kahan_sum`.
- **Related.** [Naive summation](/glossary/n-r#naive-summation), [pairwise summation](/glossary/n-r#pairwise-summation).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#kahan).

### Kernel

- **Definition.** A focused numerical routine over input and output data.
- **Intuition.** The inner computation separated from shape and allocation work.
- **Mathematics.** A map kernel computes one scalar rule per element.
- **Programming.** CPU slice kernels are distinct from the operating-system kernel.
- **Related.** [Element-wise operation](/glossary/d-f#element-wise-operation).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#rust-kernels).

### Kernel selection

- **Definition.** Chooses a concrete arithmetic routine for an operation.
- **Intuition.** One matrix product can use a reference loop, packing or row parallelism.
- **Programming.** Match a CPU choice to a function pointer and retain the selection for backward.
- **Related.** [Backend](/glossary/a-c#backend).
- **Introduced in.** [Part VII theory](/course/part-7/theory/06-kernel-selection#cpu-selection).

### Key

- **Definition.** In attention, the projected vector a position offers to be matched against queries.
- **Mathematics.** $K=XW_K$; scores are $q_i\cdot k_j$.
- **Related.** [Query](/glossary/n-r#query), [value vector](/glossary/s-z#value-vector).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#qkv).

### L2 penalty

- **Definition.** An objective term proportional to the squared Euclidean norm of chosen weights.
- **Intuition.** Discourage large weights.
- **Mathematics.** $\frac\lambda2\sum_kW_k^2$ contributes gradient $\lambda W$.
- **Programming.** Part IV SGD adds this term to matrix gradients before momentum.
- **Related.** [Weight decay](/glossary/s-z#weight-decay).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#weight-decay).

### Label mapping

- **Definition.** The rule that assigns each class name a label number, the index of the network's output for that class.
- **Intuition.** Which output means "setosa".
- **Programming.** Tables use the sorted distinct labels (`Table::classes`), image files list their classes, and prediction maps through the trained model's own list.
- **Related.** [CSV](/glossary/a-c#csv), [One-hot encoding](/glossary/n-r#one-hot-encoding).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#labels).

### Lane

- **Definition.** The elements met by moving along one axis with all other indices fixed.
- **Intuition.** One row, one column or one tube.
- **Programming.** The argument of the function in `reduce_axis`.
- **Related.** [Reduction](/glossary/n-r#reduction), [axis](/glossary/a-c#axis).
- **Introduced in.** [Reductions](/course/part-3/theory/07-reductions#axis).

### Language model

- **Definition.** A model that assigns probabilities to the next token given the previous ones.
- **Mathematics.** $P(x_{t+1}\mid x_0,\dots,x_t)$ at every position.
- **Programming.** `Transformer` trained in `attn_charlm.rs`.
- **Related.** [Next-token prediction](/glossary/n-r#next-token-prediction), [perplexity](/glossary/n-r#perplexity).
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#next-token).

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
- **Related.** [Throughput](/glossary/s-z#throughput).
- **Introduced in.** [Part V](/course/part-5/theory/04-memory-bandwidth#bandwidth).

### Layer

- **Definition.** A reusable transformation from one batch signal to another.
- **Intuition.** One stage of a network.
- **Mathematics.** Composition feeds one output into the next transformation.
- **Programming.** Layer is a trait with forward, parameters and describe methods.
- **Related.** [Dense layer](/glossary/d-f#dense-layer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Layer normalization

- **Definition.** Rescaling each row to mean 0 and variance 1, followed by a learned per-column gain and shift.
- **Intuition.** Keep every sub-layer's input at a predictable size.
- **Mathematics.** $y_c=\gamma_c(x_c-\mu)/\sqrt{\sigma^2+\varepsilon}+\beta_c$.
- **Programming.** `deriva_attention::LayerNorm`; the root as $\exp(-\tfrac12\ln(\sigma^2+\varepsilon))$.
- **Related.** [Pre-norm](/glossary/n-r#pre-norm), [standardization](/glossary/s-z#standardization).
- **Introduced in.** [The Transformer Block](/course/part-10/theory/06-the-transformer-block#layer-norm).

### Leading dimension

- **Definition.** Physical storage spacing between adjacent major matrix slices in a BLAS layout.
- **Intuition.** A storage stride, not necessarily a logical width.
- **Mathematics.** Its interpretation depends on the storage convention.
- **Programming.** GEMM arguments distinguish logical dimensions and storage spacing.
- **Related.** [Stride](/glossary/s-z#stride).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#blas-levels).

### Leaf

- **Definition.** A node with no inputs.
- **Intuition.** Where data enters.
- **Programming.** `Value::new`.
- **Related.** [Root](/glossary/n-r#root), [Node](/glossary/n-r#node).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Leaky ReLU

- **Definition.** An activation with slope 1 for positive inputs and a configured slope on the negative side.
- **Intuition.** Keep a smaller gradient path for negative signals.
- **Mathematics.** $\phi(z)=z$ for $z>0$ and $\alpha z$ for $z<0$.
- **Programming.** The composition of two ReLUs chooses backward slope 0 at zero in this engine.
- **Related.** [Activation function](/glossary/a-c#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/03-activation-functions#relu).

### Learned position embedding

- **Definition.** A trained $[T_{\max}, d]$ table with one row per position, added to the token embeddings.
- **Related.** [Positional encoding](/glossary/n-r#positional-encoding).
- **Introduced in.** [Positional Information](/course/part-10/theory/05-positional-information#learned).

### Learning rate

- **Definition.** The positive number that scales the gradient into a step.
- **Intuition.** How long your stride is.
- **Mathematics.** $\eta$; on $\frac{c}{2}x^2$ it converges for $0 < \eta < 2/c$.
- **Programming.** `DescentSettings::learning_rate`.
- **Related.** [Gradient descent](#gradient-descent), [curvature](/glossary/a-c#curvature).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).

### Learning-rate schedule

- **Definition.** A rule that sets the learning rate for each optimizer step, usually as a multiplier of a base rate.
- **Intuition.** Different stride lengths at different stages of the walk.
- **Mathematics.** $\eta_t = \eta_0 f(t)$, with $t$ counting updates from 0.
- **Programming.** `deriva_train::LrSchedule`, applied to Part IV's optimizers by `Scheduled`, which rescales each step.
- **Related.** [Learning rate](/glossary/g-m#learning-rate), [Cosine annealing](/glossary/a-c#cosine-annealing), [Step decay](/glossary/s-z#step-decay), [Learning-rate warmup](/glossary/g-m#learning-rate-warmup).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-why).

### Learning-rate warmup

- **Definition.** A first phase of training in which the learning rate rises from small to its base value. It is not the benchmarking sense of [Warm-up](/glossary/s-z#warm-up).
- **Intuition.** Take careful steps before the optimizer's estimates have settled.
- **Mathematics.** $f(t) = (t+1)/W$ for $t < W$. The main schedule then starts at its own step 0.
- **Programming.** The `warmup` argument of `LrSchedule::new`.
- **Related.** [Learning-rate schedule](/glossary/g-m#learning-rate-schedule).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-formulas).

### Leibniz notation

- **Definition.** Writing a derivative as $\frac{dy}{dx}$, naming both variables.
- **Intuition.** It says what changes with respect to what.
- **Mathematics.** $\frac{dy}{dx} = \frac{dy}{du}\frac{du}{dx}$.
- **Related.** [Derivative](/glossary/d-f#derivative), [chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#leibniz-notation).

### Length prefix

- **Definition.** A count stored before a variable-length value saying how many bytes or items follow.
- **Intuition.** Knowing how much to take before taking it.
- **Programming.** Strings in Deriva model files are a little-endian `u32` byte count followed by UTF-8 bytes; the reader caps the count and checks the bytes exist.
- **Related.** [Wire format](/glossary/s-z#wire-format), [Untrusted input](/glossary/s-z#untrusted-input).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#encoding).

### Library target

- **Definition.** The crate in a Cargo package (at most one, normally `src/lib.rs`) whose public items other crates can use.
- **Intuition.** Code for other code.
- **Programming.** `deriva-cli` keeps its logic in its library `deriva_cli` so tests can call `parse` and `run` directly.
- **Related.** [Binary target](/glossary/a-c#binary-target).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#targets).

### Limit

- **Definition.** The value a quantity approaches as its input gets arbitrarily close to some point.
- **Intuition.** Where a sequence of values is heading, even if it never gets there.
- **Mathematics.** $\lim_{h \to 0} g(h) = L$ means $g(h)$ gets as close to $L$ as we like when $h$ is close enough to $0$ (but not equal to $0$).
- **Related.** [Derivative](/glossary/d-f#derivative).
- **Introduced in.** [Understanding Derivatives §3](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line).

### Linear map

- **Definition.** A function $f$ with $f(a + b) = f(a) + f(b)$ and $f(\alpha a) = \alpha f(a)$.
- **Intuition.** Doubling the input doubles the output; adding inputs adds outputs.
- **Mathematics.** Between finite rows of numbers, every linear map is multiplication by a matrix. A nonzero bias makes a map affine, not linear.
- **Programming.** Patch extraction and average pooling are linear, so they are products with constant matrices.
- **Related.** [im2col](#im2col).
- **Introduced in.** [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#linear).

### Little-endian

- **Definition.** A byte order that stores the least significant byte of a multi-byte number first.
- **Intuition.** Writing a number's digits starting from the ones.
- **Programming.** `u32::to_le_bytes` and `f64::from_le_bytes`; every multi-byte value in Deriva's model files is little-endian.
- **Related.** [Wire format](/glossary/s-z#wire-format).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#encoding).

### Load balance

- **Definition.** How evenly useful work is distributed over execution resources.
- **Intuition.** Avoid leaving one worker with the long tail.
- **Mathematics.** Equal element counts need not mean equal execution costs.
- **Programming.** Input-dependent closures may create imbalance in equal chunks.
- **Related.** [Work stealing](/glossary/s-z#work-stealing).
- **Introduced in.** [Part V](/course/part-5/theory/08-work-partitioning#grain-size).

### Local derivative

- **Definition.** The slope of one piece of a composition, at the value flowing into it.
- **Intuition.** What one gear does, ignoring the rest of the machine.
- **Mathematics.** $\frac{dv}{du} = 2u$ for $v = u^2$.
- **Programming.** The local rule supplies a derivative in the scalar engine or a vector–Jacobian product in the tensor engine.
- **Related.** [Chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#chain-rule-statement).

### Logical race

- **Definition.** A protocol error whose outcome depends on scheduling despite race-free individual operations.
- **Intuition.** Safe accesses can still form the wrong algorithm.
- **Mathematics.** Separately locked read and write can lose an increment.
- **Programming.** Protect the whole read-modify-write protocol or redesign ownership.
- **Related.** [Data race](/glossary/d-f#data-race).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Logit

- **Definition.** An unrestricted real class score before probability normalization.
- **Intuition.** Evidence for one class relative to the other scores.
- **Mathematics.** $p_j=e^{z_j}/\sum_ke^{z_k}$.
- **Programming.** The final affine layer returns logits directly to cross_entropy.
- **Related.** [Softmax](/glossary/s-z#softmax).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#softmax).

### Loop order

- **Definition.** The nesting order of the loops of a computation.
- **Intuition.** The same walk taken in a different order.
- **Programming.** i, p, j in `Tensor::matmul`.
- **Related.** [Matrix multiplication](#matrix-multiplication), [spatial locality](/glossary/s-z#spatial-locality).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#loop-orders).

### Loss

- **Definition.** A single number measuring how wrong a model is.
- **Intuition.** A score to minimise.
- **Mathematics.** For example $L = (ax + b - t)^2$.
- **Related.** [Gradient descent](#gradient-descent), [parameter](/glossary/n-r#parameter).
- **Introduced in.** [Gradients](/course/theory/05-gradients#_5-why-training-needs-the-gradient).

### Loss scaling

- **Definition.** Multiplying the loss (and so every gradient) by a scale factor before gradients are stored in a narrow format, and dividing by it in wider arithmetic before the update.
- **Intuition.** Shift small gradients up into the range the narrow format can represent.
- **Mathematics.** Store $\operatorname{round}(S g)$, update with $\operatorname{round}(S g)/S$.
- **Programming.** `Policy::loss_scale` in the reduced-precision experiment.
- **Related.** [Mixed precision](/glossary/g-m#mixed-precision), [Subnormal](/glossary/s-z#subnormal).
- **Introduced in.** [Mixed Precision](/course/part-7/theory/07-mixed-precision#training-precision-policy).

### Lowering

- **Definition.** Translating higher-level operations into forms supported at a lower abstraction level.
- **Intuition.** Replace a product operation with target-appropriate instructions or calls.
- **Programming.** Lowering can choose a library call, a loop or a shader dispatch with explicit buffers.
- **Related.** [Intermediate representation](#intermediate-representation), [Specialization](/glossary/s-z#specialization).
- **Introduced in.** [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#lowering).

### Machine epsilon

- **Definition.** The gap between `1.0` and the next larger floating-point number. For `f64` it is $2^{-52} \approx 2.2 \times 10^{-16}$.
- **Intuition.** The finest detail an `f64` can resolve near `1.0`.
- **Programming.** `f64::EPSILON` in Rust. `1.0 + 1e-17 == 1.0` is `true`.
- **Related.** [Floating-point number](/glossary/d-f#floating-point-number), [rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Numbers Inside a Computer §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon).

### Magic number

- **Definition.** A fixed signature identifying a file or message type.
- **Intuition.** Recognize the expected format before reading its fields.
- **Programming.** Check the initial bytes before decoding a version. A matching signature does not authenticate authorship.
- **Related.** [Wire format](/glossary/s-z#wire-format).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#wire-format).

### Marker trait

- **Definition.** A trait with no methods. Implementing it states a property of the type that the compiler cannot check.
- **Intuition.** A signed promise attached to a type.
- **Programming.** `deriva_train::RescalableRate: Optimizer {}` promises that the optimizer's state never contains the learning rate. Rust's `Send` and `Copy` are marker traits too.
- **Related.** [Orphan rule](/glossary/n-r#orphan-rule).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-rust).

### Mask

- **Definition.** A 0/1 matrix saying which entries an operation may use.
- **Programming.** A `Tensor` of 0.0 and 1.0 passed to `masked_softmax`.
- **Related.** [Causal mask](/glossary/a-c#causal-mask).
- **Introduced in.** [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking#causal-mask).

### Masked softmax

- **Definition.** Softmax over the allowed entries of each row only; masked entries get weight exactly 0.
- **Programming.** `masked_softmax`: maximum over allowed entries as a constant, mask applied before and after `exp`.
- **Related.** [Softmax](/glossary/s-z#softmax), [shift invariance](/glossary/s-z#shift-invariance).
- **Introduced in.** [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods).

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
- **Related.** [Vector](/glossary/s-z#vector), [tensor](/glossary/s-z#tensor).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#matrix).

### Matrix multiplication

- **Definition.** The operation whose element $(i, j)$ is the dot product of row $i$ and column $j$.
- **Intuition.** Every row meets every column.
- **Mathematics.** $C_{ij} = \sum_p A_{ip}B_{pj}$
- **Programming.** `Tensor::matmul`.
- **Related.** [Dot product](/glossary/d-f#dot-product), [Hadamard product](#hadamard-product).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#definition).

### Max pooling

- **Definition.** Pooling that replaces each window by its largest value.
- **Intuition.** "Is the feature present anywhere in this window?"
- **Mathematics.** The gradient goes to the window's argmax; ties need a convention.
- **Programming.** No `Var` operation; buildable as $a + \operatorname{relu}(b-a)$ or with a constant argmax mask (the Part IX checkpoint).
- **Related.** [Argmax](/glossary/a-c#argmax), [average pooling](/glossary/a-c#average-pooling).
- **Introduced in.** [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#max-pooling).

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
- **Related.** [Stride](/glossary/s-z#stride), [row-major order](/glossary/n-r#row-major-order).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#row-major).

### Memory leak

- **Definition.** Memory that is never freed although nothing uses it.
- **Intuition.** A light left on in a locked room.
- **Related.** [Reference cycle](/glossary/n-r#reference-cycle).
- **Introduced in.** [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation#lifecycle).

### Memory ordering

- **Definition.** The synchronization constraints relating atomic operations and surrounding memory accesses.
- **Intuition.** Specify what publication and observation mean.
- **Mathematics.** Atomicity alone does not publish a separate buffer.
- **Programming.** Relaxed, acquire/release and sequentially consistent have different contracts.
- **Related.** [Atomic operation](/glossary/a-c#atomic-operation).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#atomics).

### Memory planning

- **Definition.** Decides which values and storage an execution keeps over its lifetime.
- **Intuition.** Keep a result through the steps that still need it.
- **Programming.** A forward plan can release owned slots after the final operand use.
- **Related.** [Value liveness](/glossary/s-z#value-liveness).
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
- **Related.** [Accumulator](/glossary/a-c#accumulator).
- **Introduced in.** [Part V](/course/part-5/theory/11-blas#packing).

### Mini-batch

- **Definition.** A subset of training examples used together for one gradient update.
- **Intuition.** Learn from a few examples at a time.
- **Mathematics.** A mean batch loss scales each example's contribution by inverse batch size.
- **Programming.** The last chunk may be shorter and must be weighted by its actual size in reports.
- **Related.** [Batch](/glossary/a-c#batch).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#training-loop).

### Minimum supported Rust version

- **Definition.** The oldest Rust compiler a crate promises to build with, declared as `rust-version` (MSRV).
- **Intuition.** A floor, not the version you build with.
- **Programming.** `deriva-io`, `deriva` and `deriva-cli` declare 1.87 because the engine and GPU crates they depend on do.
- **Related.** [Edition](/glossary/d-f#edition), [Dependency graph](/glossary/d-f#dependency-graph).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#msrv).

### Mixed precision

- **Definition.** Uses different numerical precisions in parts of one computation.
- **Intuition.** Decide which parts can work with narrower numbers and which retain more bits.
- **Programming.** Specify the stored representation, executed operations and accumulator precision separately.
- **Related.** [Rounding error](/glossary/n-r#rounding-error).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#precision-and-range).

### Model-only file

- **Definition.** Stores a model description and parameters for inference or fresh training.
- **Intuition.** The same predictions can be restored even when an optimizer starts its history again.
- **Programming.** The versioned Part VII file stores dense widths, activation and finite f64 parameters.
- **Related.** [Training checkpoint](/glossary/s-z#training-checkpoint).
- **Introduced in.** [Part VII theory](/course/part-7/theory/08-serialization#model-only).

### Module

- **Definition.** A named namespace inside a crate, usually one file.
- **Programming.** `differentiation` is a module of `deriva-core`, declared with `pub mod differentiation;`.
- **Related.** [Crate](/glossary/a-c#crate), [crate root](/glossary/a-c#crate-root).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Momentum

- **Definition.** An optimizer state that retains a weighted contribution from previous gradients.
- **Intuition.** Carry a persistent direction between batches.
- **Mathematics.** $v\leftarrow\mu v+g$, then $\theta\leftarrow\theta-\eta v$.
- **Programming.** Sgd stores one velocity Tensor per parameter.
- **Related.** [Stochastic gradient descent](/glossary/s-z#stochastic-gradient-descent).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#momentum).

### Monomorphization

- **Definition.** Compiling a separate, specialised copy of a generic function for each concrete type it is used with.
- **Intuition.** The compiler writes the type-specific versions for you.
- **Programming.** A concrete closure type can let the compiler inline calls from `forward_difference`. The compiler still decides whether to inline each call.
- **Related.** [Generic](#generic), [trait object](/glossary/s-z#trait-object).
- **Introduced in.** [Rust Building Blocks §4](/course/theory/08-rust-building-blocks#how-generics-are-compiled-monomorphization).

### Moving average

- **Definition.** A running weighted combination of earlier values and the newest value.
- **Intuition.** Remember recent history without storing every observation.
- **Mathematics.** $m_t=\beta m_{t-1}+(1-\beta)g_t$.
- **Programming.** Adam uses averages of gradients and squared gradients.
- **Related.** [Bias correction](/glossary/a-c#bias-correction).
- **Introduced in.** [Part IV theory](/course/part-4/theory/06-optimizers#adam).

### Multi-head attention

- **Definition.** Several attention heads run in parallel, their outputs combined by an output projection.
- **Mathematics.** $[H^{(1)}|\cdots|H^{(h)}]W_O=\sum_mH^{(m)}W_O^{(m)}$.
- **Programming.** `MultiHeadAttention`, which adds the projected heads.
- **Related.** [Attention head](/glossary/a-c#attention-head).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#multi-head).

### Multilayer perceptron

- **Definition.** A feedforward network of dense affine maps separated by nonlinear activations.
- **Intuition.** Compose learned features rather than only raw inputs.
- **Mathematics.** $z=\phi(xW_1+b_1)W_2+b_2$ is one hidden-layer example.
- **Programming.** Sequential::mlp inserts activations between its affine layers, not after the last.
- **Related.** [Feedforward network](/glossary/d-f#feedforward-network).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### Multivariable chain rule

- **Definition.** The chain rule with several paths: multiply along each path and add across paths.
- **Intuition.** Every route contributes.
- **Mathematics.** $\frac{df}{dx} = \frac{\partial f}{\partial u}\frac{du}{dx} + \frac{\partial f}{\partial v}\frac{dv}{dx}$.
- **Programming.** The reason autograd accumulates gradients.
- **Related.** [Chain rule](/glossary/a-c#chain-rule), [partial derivative](/glossary/n-r#partial-derivative).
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
- **Related.** [Poisoning](/glossary/n-r#poisoning).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#mutex).
