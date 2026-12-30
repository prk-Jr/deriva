---
title: Glossary N–R
prev:
  text: "Glossary G–M"
  link: /glossary/g-m
next:
  text: "Glossary S–Z"
  link: /glossary/s-z
---

# Glossary: N–R

[All sections](/glossary/) · [A–C](/glossary/a-c) · [D–F](/glossary/d-f) · [G–M](/glossary/g-m) · **N–R** · [S–Z](/glossary/s-z)

### Naive summation

- **Definition.** Adding values from first to last.
- **Intuition.** A running total.
- **Mathematics.** Error bound about $(n-1)u\sum\lvert x_i\rvert$.
- **Programming.** `summation::naive_sum`.
- **Related.** [Pairwise summation](#pairwise-summation), [Kahan summation](/glossary/g-m#kahan-summation).
- **Introduced in.** [Numerical Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive).

### NaN

- **Definition.** "Not a Number": a special floating-point value that results from undefined operations such as $\sqrt{-1}$ or $0/0$.
- **Intuition.** A silent marker for "this computation has no meaningful answer".
- **Programming.** `f64::NAN`. The standard equality and ordered comparisons with NaN return false, and `!=` returns true. Use `is_nan()` to detect NaN or `is_finite()` to reject both NaN and infinities.
- **Related.** [Domain](/glossary/d-f#domain), [floating-point number](/glossary/d-f#floating-point-number).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Neuron

- **Definition.** A weighted sum of inputs plus a bias, passed through a squashing function.
- **Intuition.** A small adjustable decision.
- **Mathematics.** $\tanh(x_1 w_1 + x_2 w_2 + b)$.
- **Related.** [Weight](/glossary/s-z#weight), [Bias](/glossary/a-c#bias).
- **Introduced in.** [Backpropagation](/course/part-2/theory/07-backpropagation#neuron).

### Next-token prediction

- **Definition.** Training a model to predict each token of a text from the ones before it.
- **Intuition.** The text is its own label.
- **Programming.** `next_token_window`.
- **Related.** [Language model](/glossary/g-m#language-model).
- **Introduced in.** [Sequences and Tokens](/course/part-10/theory/01-sequences-and-tokens#next-token).

### Node

- **Definition.** One value in a computational graph, with the operation that produced it.
- **Intuition.** A knot where lines meet.
- **Programming.** `Value`.
- **Related.** [Edge](/glossary/d-f#edge), [Leaf](/glossary/g-m#leaf).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Norm

- **Definition.** The length of a vector. Here, the Euclidean length.
- **Intuition.** Pythagoras's theorem in any number of dimensions.
- **Mathematics.** $\lVert\mathbf{a}\rVert = \sqrt{\sum_i a_i^2}$.
- **Programming.** `deriva_core::norm(&v)`.
- **Related.** [Vector](/glossary/s-z#vector), [unit vector](/glossary/s-z#unit-vector).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Normal distribution

- **Definition.** The bell-shaped family of distributions specified by a mean and variance.
- **Intuition.** Most samples lie near the center, with values on both sides.
- **Mathematics.** $U\sim\mathcal N(0,s^2)$ means mean 0 and standard deviation $s$.
- **Programming.** Random::normal uses a Box–Muller transform with finite floating-point samples.
- **Related.** [Standard deviation](/glossary/s-z#standard-deviation).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#variance).

### Numerical differentiation

- **Definition.** Estimating a derivative from function values at nearby points.
- **Intuition.** Nudge and measure.
- **Programming.** `central_difference`.
- **Related.** [Automatic differentiation](/glossary/a-c#automatic-differentiation).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#numerical).

### Numerical gradient

- **Definition.** A gradient estimated with a finite difference for each input.
- **Intuition.** Nudge each input in turn and watch the output.
- **Programming.** Costs $2n$ evaluations in `deriva-core`.
- **Related.** [Gradient](/glossary/g-m#gradient), [finite difference](/glossary/d-f#finite-difference).
- **Introduced in.** [Numerical Gradients](/course/implementation/02-numerical-gradients#design-notes).

### Offset

- **Definition.** The storage position of a tensor's element $(0, \dots, 0)$.
- **Intuition.** Where to start reading.
- **Mathematics.** $o$ in $o + \sum_k i_k s_k$.
- **Programming.** `Tensor::offset`.
- **Related.** [Stride](/glossary/s-z#stride), [view](/glossary/s-z#view).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#strides).

### One-hot encoding

- **Definition.** A class index represented as one 1 among zeros.
- **Intuition.** Select one class using a mask.
- **Mathematics.** Class 1 among three classes is $[0,1,0]$.
- **Programming.** one_hot builds a target matrix to select finite log probabilities.
- **Related.** [Classification](/glossary/a-c#classification).
- **Introduced in.** [Part IV theory](/course/part-4/theory/05-loss-functions#cross-entropy).

### Operator fusion

- **Definition.** Combines work from multiple operations into one execution step.
- **Intuition.** Compute a temporary scalar when the next operation needs it.
- **Programming.** One CPU loop can evaluate an element-wise product and following add without a product tensor.
- **Related.** [Fused multiply-add](/glossary/d-f#fused-multiply-add).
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
- **Related.** [Gradient descent](/glossary/g-m#gradient-descent).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent).

### Order of accuracy

- **Definition.** The power $p$ in an approximation's error behaviour $\text{error} \approx C h^p$.
- **Intuition.** How quickly the error falls when you shrink the step. Halving $h$ divides the error by $2^p$.
- **Mathematics.** Forward difference: $p = 1$. Central difference: $p = 2$.
- **Programming.** Checked by the `*_order_accurate` integration tests.
- **Related.** [Truncation error](/glossary/s-z#truncation-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-the-central-difference-is-usually-better).

### Ordered execution plan

- **Definition.** A list in which each operation refers only to predecessor results.
- **Intuition.** List each producer before its consumers.
- **Programming.** A vector index identifies a node. For a use by node $i$ of node $j$, require $j<i$.
- **Related.** [Directed acyclic graph](/glossary/d-f#directed-acyclic-graph).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan).

### Orphan rule

- **Definition.** Rust's rule that a crate may implement a trait for a type only if it defines the trait or the type.
- **Intuition.** No two crates can give conflicting answers to the same question.
- **Programming.** `deriva-train` may write `impl RescalableRate for deriva_nn::Sgd {}` because it owns `RescalableRate`.
- **Related.** [Marker trait](/glossary/g-m#marker-trait).
- **Introduced in.** [Part XII theory](/course/part-12/theory/02-learning-rate-schedules#t2-rust).

### Output

- **Definition.** The value a function produces for a given input.
- **Mathematics.** $f(x)$, often named $y$.
- **Related.** [Input](/glossary/g-m#input), [range](#range).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Overfitting

- **Definition.** Fitting details of a training sample that do not transfer well to unseen examples.
- **Intuition.** Memorize sample peculiarities instead of useful structure.
- **Mathematics.** Falling training loss with worsening validation loss is evidence to investigate.
- **Programming.** Compare fixed-model training and held-out metrics.
- **Related.** [Generalization](/glossary/g-m#generalization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#generalization).

### Overflow

- **Definition.** A result too large in magnitude for the number format.
- **Intuition.** Running off the end of the number line.
- **Programming.** In `f64`, overflow produces `inf` silently, for example `1e308 * 10.0`. The implementation rejects steps where `x + h` overflows (`StepTooLarge`).
- **Related.** [NaN](#nan), [floating-point number](/glossary/d-f#floating-point-number).
- **Introduced in.** [Numbers Inside a Computer §5](/course/theory/06-numbers-inside-a-computer#_5-the-special-values).

### Oversubscription

- **Definition.** More runnable workers competing for resources than the workload can effectively use.
- **Intuition.** Too many cooks contend for the same resources.
- **Mathematics.** More workers need not lower time.
- **Programming.** Nested independent pools or threaded libraries can cause it.
- **Related.** [Thread pool](/glossary/s-z#thread-pool).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#pools).

### Package

- **Definition.** A folder with a `Cargo.toml` manifest that builds one or more crates.
- **Programming.** `crates/deriva-core/` is a package containing one library crate.
- **Related.** [Crate](/glossary/a-c#crate), [workspace](/glossary/s-z#workspace).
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
- **Related.** [Confounding factor](/glossary/a-c#confounding-factor), [warm-up](/glossary/s-z#warm-up).
- **Introduced in.** [Designing Experiments](/course/part-8/research-foundations/designing-experiments#pair-observations).

### Pairwise summation

- **Definition.** Summing halves separately, then adding the results.
- **Intuition.** A knockout tournament instead of a queue.
- **Mathematics.** Error bound about $u\log_2 n\sum\lvert x_i\rvert$.
- **Programming.** `summation::pairwise_sum`, used by reductions.
- **Related.** [Naive summation](#naive-summation), [Kahan summation](/glossary/g-m#kahan-summation).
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
- **Related.** [Speedup](/glossary/s-z#speedup).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#speedup).

### Parallelism

- **Definition.** Execution of multiple pieces of work at the same time.
- **Intuition.** Several resources work simultaneously.
- **Mathematics.** Ideal independent work W on P workers takes W/P work-time units.
- **Programming.** Actual overhead and serial phases limit speedup.
- **Related.** [Concurrency](/glossary/a-c#concurrency).
- **Introduced in.** [Part V](/course/part-5/theory/06-parallelism-vs-concurrency#distinction).

### Parameter

- **Definition.** An adjustable number inside a model.
- **Intuition.** A knob that training turns.
- **Mathematics.** $a$ and $b$ in $ax + b$.
- **Related.** [Loss](/glossary/g-m#loss), [hyperparameter](/glossary/g-m#hyperparameter).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#computing).

### Parameter sharing

- **Definition.** Using one parameter in many places of the same computation.
- **Intuition.** One detector, reused at every position.
- **Mathematics.** The shared parameter's gradient is the sum of its contributions from every use.
- **Programming.** Every position of every image uses `Conv2d`'s one weight matrix.
- **Related.** [Filter](/glossary/d-f#filter), [translation equivariance](/glossary/s-z#translation-equivariance).
- **Introduced in.** [Channels, Filters and Parameter Sharing](/course/part-9/theory/03-channels-filters-and-sharing#sharing).

### Partial derivative

- **Definition.** The derivative with respect to one input, with the others held fixed.
- **Intuition.** Steepness due east, or due north.
- **Mathematics.** $\frac{\partial f}{\partial x} = \lim_{h\to 0}\frac{f(x+h, y) - f(x, y)}{h}$.
- **Programming.** A closure that captures the other inputs, passed to `central_difference`.
- **Related.** [Derivative](/glossary/d-f#derivative), [gradient](/glossary/g-m#gradient).
- **Introduced in.** [Partial Derivatives](/course/theory/04-partial-derivatives#definition).

### Partial sum

- **Definition.** A sum over some inputs in a larger reduction.
- **Mathematics.** With $n$ original values of magnitude at most $a$, an exact partial sum has magnitude at most $na$.
- **Programming.** A workgroup writes its own subtotal to a unique result slot.
- **Related.** [Reduction tree](#reduction-tree), [accumulator](/glossary/a-c#accumulator).
- **Introduced in.** [Parallel Reductions](/course/part-6/theory/07-parallel-reductions#tree).

### Patience

- **Definition.** The allowed number of consecutive non-improving validation epochs before early stopping.
- **Intuition.** Wait a configured number of epochs for a new best result.
- **Mathematics.** A tied loss is not a strict improvement here.
- **Programming.** FitSettings uses None to disable stopping or Some(n) with positive n.
- **Related.** [Early stopping](/glossary/d-f#early-stopping).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#early-stopping).

### Per-channel quantization

- **Definition.** Quantization with one scale (and zero point) per output channel of a weight tensor instead of one per tensor.
- **Intuition.** A channel of small weights gets a fine grid of its own instead of sharing the grid of the largest channel.
- **Mathematics.** For $y_j = \sum_i x_i w_{ij}$, a scale $s_j$ per output $j$ is constant along the reduction and factors out: $y_j \approx s_j \sum_i x_i q_{ij}$.
- **Programming.** `Granularity::PerColumn` (columns of Deriva's `[inputs, outputs]` weights).
- **Related.** [Quantization scale](/glossary/n-r#quantization-scale).
- **Introduced in.** [Int8 Quantization of the Iris Model](/course/part-8/implementation-experiments/iris-int8-quantization#int8-support).

### Permutation

- **Definition.** A reordering of axes.
- **Intuition.** Turning the box.
- **Mathematics.** Shape and strides are reordered the same way.
- **Programming.** `Tensor::permute`.
- **Related.** [Transpose](/glossary/s-z#transpose), [view](/glossary/s-z#view).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view).

### Permutation equivariance

- **Definition.** Permuting the inputs permutes the outputs in the same way.
- **Intuition.** Attention without positions treats its input as a set.
- **Related.** [Positional encoding](#positional-encoding).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#order-blind).

### Perplexity

- **Definition.** The exponential of the mean cross-entropy per token.
- **Intuition.** The effective number of equally likely choices; uniform over $V$ tokens gives $V$.
- **Mathematics.** $e^{L}$.
- **Related.** [Cross-entropy](/glossary/a-c#cross-entropy).
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#perplexity).

### Pixel

- **Definition.** One sample of an image at one position (picture element).
- **Intuition.** One square of the grid.
- **Programming.** In Deriva, one number per channel, at $c\,HW + yW + x$ in an image row.
- **Related.** [Image channel](/glossary/g-m#image-channel).
- **Introduced in.** [Images as Tensors](/course/part-9/theory/01-images-as-tensors#pixels).

### Poisoning

- **Definition.** An advisory indication that a panic occurred while a mutex was held.
- **Intuition.** An invariant might have been interrupted.
- **Mathematics.** It is separate from the protected value's numeric validity.
- **Programming.** `lock` returns an error; the caller chooses recovery or propagation.
- **Related.** [Mutex](/glossary/g-m#mutex).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#mutex).

### Pooling

- **Definition.** Summarising each window of each channel by one number, with no parameters.
- **Intuition.** Shrink the map and keep its gist.
- **Programming.** `AvgPool2d`; max pooling in the checkpoint.
- **Related.** [Average pooling](/glossary/a-c#average-pooling), [max pooling](/glossary/g-m#max-pooling).
- **Introduced in.** [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#pooling).

### Position-wise feedforward network

- **Definition.** The MLP inside a transformer block, applied to every position separately with the same weights.
- **Programming.** Two `deriva_nn::Linear` layers with relu in `TransformerBlock`.
- **Related.** [Feedforward network](/glossary/d-f#feedforward-network).
- **Introduced in.** [The Transformer Block](/course/part-10/theory/06-the-transformer-block#mlp).

### Positional encoding

- **Definition.** A vector per position added to the token embeddings so attention can use order.
- **Related.** [Sinusoidal positional encoding](/glossary/s-z#sinusoidal-positional-encoding), [learned position embedding](/glossary/g-m#learned-position-embedding).
- **Introduced in.** [Positional Information](/course/part-10/theory/05-positional-information#where).

### Post-order

- **Definition.** Listing a node after everything below it.
- **Intuition.** Finish the parts, then the whole.
- **Programming.** `order.push` after the loop.
- **Related.** [Depth-first search](/glossary/d-f#depth-first-search).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#dfs).

### Power preference

- **Definition.** A hint passed to `request_adapter` for choosing among several adapters: `None`, `LowPower` or `HighPerformance`.
- **Programming.** In wgpu 30.0.2, `None` keeps the drivers' enumeration order; `HighPerformance` sorts discrete, integrated, other, virtual, then CPU adapters. Deriva uses `HighPerformance` so that a CPU implementation such as lavapipe is chosen only when nothing else is available.
- **Related.** [Adapter](/glossary/a-c#adapter), [Software adapter](/glossary/s-z#software-adapter).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#portability).

### Pre-activation

- **Definition.** The weighted sum before a neuron's activation function.
- **Intuition.** The signal before its nonlinear transformation.
- **Mathematics.** $z=\sum_iw_ix_i+b$.
- **Programming.** Linear returns pre-activations; a separate Activation transforms them.
- **Related.** [Activation function](/glossary/a-c#activation-function).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#weighted-sum).

### Pre-norm

- **Definition.** Placing layer normalization at the input of each sub-layer, inside the residual branch: $x+f(\operatorname{LN}(x))$.
- **Related.** [Layer normalization](/glossary/g-m#layer-normalization), [residual connection](#residual-connection).
- **Introduced in.** [The Transformer Block](/course/part-10/theory/06-the-transformer-block#pre-norm).

### Prelude

- **Definition.** A module of commonly used names meant to be imported all at once with a glob, `use crate::prelude::*`.
- **Intuition.** The short list of things almost every program needs.
- **Programming.** `deriva::prelude` lists about 40 items one by one; ambiguous names such as Part II's `Value` stay in their modules.
- **Related.** [Re-export](/glossary/n-r#re-export), [Umbrella crate](/glossary/s-z#umbrella-crate).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#prelude).

### Primitive operation

- **Definition.** An operation simple enough that its derivative is known.
- **Intuition.** An item on the menu.
- **Programming.** A variant of `Op`.
- **Related.** [Local derivative](/glossary/g-m#local-derivative).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Product rule

- **Definition.** The rule for differentiating a product.
- **Intuition.** Each factor takes its turn to change.
- **Mathematics.** $(ab)' = a'b + ab'$.
- **Related.** [Chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#sums-and-products).

### Profiling

- **Definition.** Observing execution to attribute time or resource use to particular parts of a program.
- **Programming.** Separating resident and end-to-end timings helps identify host-boundary costs.
- **Related.** [Benchmark](/glossary/a-c#benchmark), [timestamp query](/glossary/s-z#timestamp-query).
- **Introduced in.** [GPU Profiling](/course/part-6/theory/10-gpu-profiling#measurement-boundaries).

### Prompt

- **Definition.** The tokens generation starts from.
- **Programming.** The `prompt` argument of `generate`.
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#generation).

### Pseudorandom generator

- **Definition.** A deterministic state machine producing a sequence intended to resemble random samples for a stated purpose.
- **Intuition.** A reproducible source of experimental choices.
- **Mathematics.** The seed fixes the initial state, not a probability theorem about a finite run.
- **Programming.** Random stores u64 state; the teaching generator is not cryptographic.
- **Related.** [Seed](/glossary/s-z#seed).
- **Introduced in.** [Part IV theory](/course/part-4/theory/09-weight-initialization#randomness).

### Public API

- **Definition.** Everything another crate can name and use: public items reachable through public paths, their public fields and methods, and the traits they implement.
- **Intuition.** The promises a crate makes; everything else may change freely.
- **Programming.** Part IV's `Standardizer` keeps its statistics outside its public API, which is why `deriva-io` has its own `Scaler`.
- **Related.** [Breaking change](/glossary/a-c#breaking-change), [Semantic versioning](/glossary/s-z#semantic-versioning).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#api-surface).

### Pure function

- **Definition.** A program function whose output depends only on its inputs and which has no side effects.
- **Intuition.** A program function that behaves like a mathematical function.
- **Programming.** Deriva's numerical methods assume pure functions. The `Fn` bound does not allow a closure to require mutable access to its captured environment. Side effects through shared references, such as through `Cell` or `RefCell`, and I/O are still possible. The caller must supply a pure function.
- **Related.** [Function](/glossary/d-f#function), [closure](/glossary/a-c#closure).
- **Introduced in.** [Understanding Functions §5](/course/theory/01-functions#_5-functions-in-programs-vs-functions-in-mathematics).

### Quadratic cost of attention

- **Definition.** The $T^2$ growth of attention's score computation and stored weights with sequence length $T$.
- **Mathematics.** $2T^2d$ multiply-adds and $T^2$ weights per head and layer.
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#cost).

### Quantization scale

- **Definition.** The positive spacing between adjacent values represented by an affine integer quantizer.
- **Intuition.** A larger step gives broader range with coarser resolution.
- **Mathematics.** The distance between reconstructed values for $q$ and $q+1$ is $s$.
- **Related.** [Affine quantization](/glossary/a-c#affine-quantization), [Zero point](/glossary/s-z#zero-point).
- **Introduced in.** [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding).

### Query

- **Definition.** In attention, the projected vector a position uses to score the keys.
- **Mathematics.** $Q=XW_Q$.
- **Related.** [Key](/glossary/g-m#key).
- **Introduced in.** [Attention](/course/part-10/theory/03-attention#qkv).

### Range

- **Definition.** The set of outputs a function actually produces. Also called the *image*.
- **Mathematics.** For $f(x) = x^2$ over the real numbers, the range is $[0, \infty)$.
- **Related.** [Codomain](/glossary/a-c#codomain), [domain](/glossary/d-f#domain).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Rank

- **Definition.** The number of axes of a tensor.
- **Intuition.** How many indices name one element.
- **Mathematics.** $r$ in $d_0 \times \dots \times d_{r-1}$. Not the rank of a matrix in linear algebra.
- **Programming.** `Tensor::rank`.
- **Related.** [Axis](/glossary/a-c#axis), [shape](/glossary/s-z#shape).
- **Introduced in.** [Scalars, Vectors, Matrices and Tensors](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#tensor).

### Rate of change

- **Definition.** How much a function's output changes per unit change in its input.
- **Intuition.** Speed is the rate of change of position with respect to time.
- **Mathematics.** Average: $\frac{f(x+h) - f(x)}{h}$. Instantaneous: the derivative $f'(x)$.
- **Related.** [Slope](/glossary/s-z#slope), [derivative](/glossary/d-f#derivative).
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
- **Related.** [Thread pool](/glossary/s-z#thread-pool).
- **Introduced in.** [Part V](/course/part-5/theory/10-rayon#work-stealing).

### Rc

- **Definition.** A smart pointer sharing ownership within one thread by counting handles.
- **Intuition.** The last one out turns off the light.
- **Programming.** `Rc<Node>` inside `Value`.
- **Related.** [Weak](/glossary/s-z#weak), [Smart pointer](/glossary/s-z#smart-pointer).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#rc).

### Re-export

- **Definition.** Making an item available under a second path with `pub use`, without copying it.
- **Intuition.** A second address for the same house.
- **Programming.** `pub use deriva_nn as nn;` makes `deriva::nn::Dataset` the same type as `deriva_nn::Dataset`.
- **Related.** [Umbrella crate](/glossary/s-z#umbrella-crate), [Prelude](/glossary/n-r#prelude).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#umbrella).

### Real numbers

- **Definition.** All numbers on the continuous number line, including negatives, fractions and irrational numbers such as $\pi$. Written $\mathbb{R}$.
- **Programming.** `f64` approximates real numbers but can represent only finitely many of them.
- **Related.** [Floating-point number](/glossary/d-f#floating-point-number).
- **Introduced in.** [Understanding Functions §2](/course/theory/01-functions#_2-reading-the-notation).

### Receptive field

- **Definition.** The region of the input that can influence one output.
- **Intuition.** How far one unit can see.
- **Mathematics.** $r \leftarrow r + (k-1)j$, $j \leftarrow js$ layer by layer, from $r = j = 1$.
- **Programming.** The capstone's second convolution sees $8 \times 8$.
- **Related.** [Convolution stride](/glossary/a-c#convolution-stride).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#receptive-field).

### Redirection

- **Definition.** A shell instruction that connects one of a command's standard streams to a file or to another stream.
- **Intuition.** Choosing where a program's output and messages go.
- **Programming.** `> file` redirects standard output, `2>&1` points standard error where standard output currently goes; redirections apply left to right.
- **Related.** [Standard output stream](/glossary/s-z#standard-output-stream), [Standard error stream](/glossary/s-z#standard-error-stream).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#streams).

### Reduction

- **Definition.** An operation combining many elements into fewer.
- **Intuition.** Boiling down.
- **Mathematics.** $\sum_i A_i$
- **Programming.** `Tensor::sum`, `sum_axis`, `mean`, `max`.
- **Related.** [Lane](/glossary/g-m#lane), [identity element](/glossary/g-m#identity-element).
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
- **Related.** [Cell](/glossary/a-c#cell).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#refcell).

### Reference counting

- **Definition.** Keeping a value alive by counting its owners and freeing it at zero.
- **Intuition.** The last one out turns off the light.
- **Programming.** `Rc<T>`, `Arc<T>`.
- **Related.** [Arc](/glossary/a-c#arc).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#rc).

### Reference cycle

- **Definition.** Counted pointers that form a loop and keep each other alive.
- **Intuition.** Two people each waiting for the other to leave.
- **Related.** [Weak](/glossary/s-z#weak), [Memory leak](/glossary/g-m#memory-leak).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#weak).

### Register

- **Definition.** Small processor storage used for instruction operands and results.
- **Intuition.** An immediate work area for executing arithmetic.
- **Mathematics.** A partial sum may remain in a register.
- **Programming.** Source variables are not guaranteed one dedicated register each.
- **Related.** [Accumulator](/glossary/a-c#accumulator).
- **Introduced in.** [Part V](/course/part-5/theory/01-how-a-cpu-works#instructions).

### Regression

- **Definition.** Predicting a real-valued target rather than a category index.
- **Intuition.** Estimate a measurement.
- **Mathematics.** A squared-error objective compares numerical predictions with targets.
- **Programming.** Use matching prediction and target tensor shapes for mean_squared_error.
- **Related.** [Classification](/glossary/a-c#classification).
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
- **Related.** [Absolute tolerance](/glossary/a-c#absolute-tolerance).
- **Introduced in.** [Part VII theory](/course/part-7/theory/07-mixed-precision#gpu-tolerance).

### ReLU

- **Definition.** Rectified linear unit: a number if positive, otherwise zero.
- **Intuition.** A one-way valve.
- **Mathematics.** $\max(0, x)$.
- **Programming.** `value.relu()`.
- **Related.** [Subgradient](/glossary/s-z#subgradient).
- **Introduced in.** [The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#table).

### Remainder

- **Definition.** The values left outside complete equal-sized groups.
- **Intuition.** The short final piece.
- **Mathematics.** 19 values grouped by 8 leave 3 values.
- **Programming.** `chunks_exact` excludes its remainder, which must be handled separately.
- **Related.** [Work partitioning](/glossary/s-z#work-partitioning).
- **Introduced in.** [Part V](/course/part-5/theory/05-simd#accumulators).

### Reshape

- **Definition.** Regrouping the same elements, in the same order, under another shape.
- **Intuition.** The same beads on a different frame.
- **Programming.** `Tensor::reshape`: a view if contiguous, otherwise a copy.
- **Related.** [Shape](/glossary/s-z#shape), [contiguous](/glossary/a-c#contiguous).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#reshape).

### Resident tensor

- **Definition.** A tensor whose values remain in device-accessible storage.
- **Programming.** Chaining kernels on resident tensors avoids reading every intermediate back to the host.
- **Related.** [Device memory](/glossary/d-f#device-memory).
- **Introduced in.** [Host and Device Memory](/course/part-6/theory/05-host-and-device-memory#resident-tensors).

### Residual connection

- **Definition.** Adding a sub-layer's input to its output: $y=x+f(x)$.
- **Intuition.** Learn the change, keep the rest; a direct path for gradients.
- **Programming.** The two `try_add`s in `TransformerBlock::forward`.
- **Related.** [Vanishing gradient](/glossary/s-z#vanishing-gradient).
- **Introduced in.** [The Transformer Block](/course/part-10/theory/06-the-transformer-block#residual).

### Result

- **Definition.** Rust's standard type for an operation that can fail: `Result<T, E>` is either `Ok(T)` or `Err(E)`.
- **Intuition.** A return value that forces the caller to consider failure.
- **Programming.** `forward_difference` returns `Result<f64, DerivativeError>`. The `?` operator propagates an `Err`.
- **Introduced in.** [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and).

### Reverse mode

- **Definition.** Automatic differentiation that carries derivatives from an output back to all inputs.
- **Intuition.** What would make this output move?
- **Mathematics.** One backward sweep per output coordinate to materialize the full Jacobian using coordinate seeds. A single output cotangent gives one vector–Jacobian product.
- **Related.** [Forward mode](/glossary/d-f#forward-mode), [Adjoint](/glossary/a-c#adjoint).
- **Introduced in.** [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation).

### Root

- **Definition.** The node a backward pass starts from.
- **Intuition.** The final answer, usually the loss.
- **Programming.** The value `backward` is called on.
- **Related.** [Leaf](/glossary/g-m#leaf).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Rosenbrock function

- **Definition.** A standard optimization test function with a curved, nearly flat valley.
- **Intuition.** Easy to reach the valley, slow to walk along it.
- **Mathematics.** $(1 - x)^2 + 100(y - x^2)^2$.
- **Programming.** Minimum $0$ at $(1, 1)$.
- **Related.** [Gradient descent](/glossary/g-m#gradient-descent).
- **Introduced in.** [Gradient Descent](/course/implementation/03-gradient-descent#step-3-—-integration-tests).

### Round trip

- **Definition.** Writing a value in a format and reading it back; a format round-trips if the result equals the original.
- **Intuition.** Out and back without change.
- **Programming.** Deriva tests bit-identical model outputs and byte-identical re-saved files for all three model kinds, and bit-identical pixels for image files.
- **Related.** [Serialization](/glossary/s-z#serialization).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#round-trip).

### Rounding error

- **Definition.** Error caused by representing numbers with limited precision.
- **Intuition.** Basic arithmetic can round the exact result to the nearest representable value. Subtraction of nearby rounded inputs can magnify earlier rounding errors relative to the small difference.
- **Mathematics.** With function values of order one, a common finite-difference model bounds a rounding contribution by a constant times $\varepsilon/h$. Actual errors depend on the evaluation and may fluctuate as $h$ changes.
- **Related.** [Catastrophic cancellation](/glossary/a-c#catastrophic-cancellation), [truncation error](/glossary/s-z#truncation-error).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#why-smaller-is-not-always-better).

### Row-major order

- **Definition.** A layout in which the last index changes fastest.
- **Intuition.** Reading a page, line by line.
- **Mathematics.** $s_{r-1} = 1$, $s_k = d_{k+1}s_{k+1}$
- **Programming.** Deriva's default.
- **Related.** [Column-major order](/glossary/a-c#column-major-order), [stride](/glossary/s-z#stride).
- **Introduced in.** [Memory Layout and Strides](/course/part-3/theory/03-memory-layout-and-strides#row-major).

### Running statistics

- **Definition.** Moving averages of batch means and variances, kept by batch normalization for use in evaluation.
- **Intuition.** A memory of how the training data were spread.
- **Mathematics.** $\hat\mu \leftarrow (1-m)\hat\mu + m\mu_B$, and likewise for the variance with Bessel's correction.
- **Programming.** `deriva_train::RunningStats`, a shared handle with `snapshot` and `restore`. It is not in `parameters()`.
- **Related.** [Batch normalization](/glossary/a-c#batch-normalization), [Bessel's correction](/glossary/a-c#bessel-s-correction).
- **Introduced in.** [Part XII theory](/course/part-12/theory/05-batch-normalization#t5-running).
