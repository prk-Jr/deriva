---
title: Glossary D–F
prev:
  text: "Glossary A–C"
  link: /glossary/a-c
next:
  text: "Glossary G–M"
  link: /glossary/g-m
---

# Glossary: D–F

[All sections](/glossary/) · [A–C](/glossary/a-c) · **D–F** · [G–M](/glossary/g-m) · [N–R](/glossary/n-r) · [S–Z](/glossary/s-z)

### Data augmentation

- **Definition.** Creating task-appropriate altered examples for training.
- **Intuition.** Teach an intended invariance using transformed observations.
- **Mathematics.** The transformation should preserve the task's intended target or change it consistently.
- **Programming.** Discussed as an alternative; not implemented in Part IV.
- **Related.** [Regularization](/glossary/n-r#regularization).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#alternatives).

### Data leakage

- **Definition.** Information unavailable under the intended learning protocol influencing fitting or selection.
- **Intuition.** Letting part of the answer enter through a side door.
- **Mathematics.** Statistics fitted on held-out examples can bias evaluation.
- **Programming.** Fit Standardizer on training data only; do not tune on the test set.
- **Related.** [Test set](/glossary/s-z#test-set).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#data-splits).

### Data parallelism

- **Definition.** Applying one computation to different regions of data.
- **Intuition.** Split the values while keeping the rule.
- **Mathematics.** A map computes y_i=f(x_i) independently.
- **Programming.** Disjoint outputs and immutable inputs avoid shared writes.
- **Related.** [Task parallelism](/glossary/s-z#task-parallelism).
- **Introduced in.** [Part V](/course/part-5/theory/07-data-parallelism#map-and-zip).

### Data race

- **Definition.** Unsynchronized conflicting cross-thread accesses to the same memory location, with at least one write.
- **Intuition.** Two workers conflict without a safe access protocol.
- **Mathematics.** It is a memory-safety issue, distinct from rounded arithmetic.
- **Programming.** Safe Rust's ownership and synchronization rules prevent it.
- **Related.** [Logical race](/glossary/g-m#logical-race).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#races).

### Dead-code elimination

- **Definition.** Removes work whose removal cannot change the promised observable behavior of a program.
- **Intuition.** A computed value can be unused while its error is observable.
- **Programming.** Part VII's forward runner preserves the errors of all declared nodes.
- **Related.** [Graph rewrite](/glossary/g-m#graph-rewrite).
- **Introduced in.** [Part VII theory](/course/part-7/theory/03-graph-optimization#safe-rewrite).

### Deadlock

- **Definition.** A waiting dependency cycle that prevents progress.
- **Intuition.** Each participant waits for someone who cannot advance.
- **Mathematics.** A cycle of lock dependencies can block forever.
- **Programming.** Joining while holding a lock needed by the joined worker can deadlock.
- **Related.** [Mutex](/glossary/g-m#mutex).
- **Introduced in.** [Part V](/course/part-5/theory/09-synchronization#partials).

### Decoder-only transformer

- **Definition.** A transformer of causal blocks that predicts the next token at every position; the architecture of language models.
- **Mathematics.** Embeddings plus positions, $L$ blocks, a final layer norm, a linear layer to $V$ logits.
- **Programming.** `deriva_attention::Transformer`.
- **Related.** [Transformer](/glossary/s-z#transformer), [language model](/glossary/g-m#language-model).
- **Introduced in.** [Training Language Models](/course/part-10/theory/07-training-language-models#loss).

### Dense layer

- **Definition.** An affine layer in which every input feature connects to every output unit.
- **Intuition.** Each output has its own weighted combination of all inputs.
- **Mathematics.** $Z=XW+b$.
- **Programming.** Linear stores a weight matrix and bias vector as Var leaves.
- **Related.** [Layer](/glossary/g-m#layer).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#layer-preview).

### Dependency graph

- **Definition.** The directed graph whose nodes are crates and whose edges point from each crate to the crates it depends on.
- **Intuition.** Who needs whom; Cargo builds the crates nobody else waits for last.
- **Mathematics.** Cargo requires it to be a [directed acyclic graph](/glossary/d-f#directed-acyclic-graph) and builds it in [topological order](/glossary/s-z#topological-order).
- **Programming.** `cargo tree` prints it. Part XI adds `deriva-io` → engine, vision, attention; `deriva` → every crate; `deriva-cli` → `deriva`.
- **Related.** [Crate](/glossary/a-c#crate), [Umbrella crate](/glossary/s-z#umbrella-crate).
- **Introduced in.** [Part XI theory](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#graph).

### Depth-first search

- **Definition.** A traversal that follows one route as deep as possible before another.
- **Intuition.** Explore one corridor to its end.
- **Programming.** `graph::topological_order`.
- **Related.** [Post-order](/glossary/n-r#post-order).
- **Introduced in.** [Topological Sorting](/course/part-2/theory/08-topological-sorting#dfs).

### Derivative

- **Definition.** The instantaneous rate of change of a function: $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$, when the limit exists.
- **Intuition.** How steep the graph is at exactly one point; the slope of the tangent line.
- **Mathematics.** Written $f'(x)$, $\frac{df}{dx}$ or $\frac{dy}{dx}$.
- **Programming.** Approximated in Release 0.1 by finite differences. Computed exactly (up to rounding) by automatic differentiation from Release 0.4.
- **Related.** [Limit](/glossary/g-m#limit), [tangent line](/glossary/s-z#tangent-line), [differentiable](#differentiable).
- **Introduced in.** [Understanding Derivatives §4](/course/theory/02-derivatives#_4-the-derivative).

### Derive

- **Definition.** An attribute, `#[derive(...)]`, that asks the compiler to generate standard trait implementations.
- **Intuition.** Boilerplate written for you.
- **Programming.** `#[derive(Debug, Clone, Copy, PartialEq)]` on `DerivativeError`. `Eq` cannot be derived for types containing `f64`, because `NaN != NaN`.
- **Related.** [Trait](/glossary/s-z#trait).
- **Introduced in.** [Rust Building Blocks §6](/course/theory/08-rust-building-blocks#_6-derive-and-why-f64-is-not-eq).

### Deterministic reduction

- **Definition.** A reduction with an explicitly stable arithmetic grouping within a stated environment.
- **Intuition.** Fix the tree while workers may change.
- **Mathematics.** Fixed chunk sums followed by a fixed combine define the result.
- **Programming.** This is not exact real arithmetic or a NaN-payload guarantee.
- **Related.** [Reduction](/glossary/n-r#reduction).
- **Introduced in.** [Part V](/course/part-5/theory/07-data-parallelism#reductions).

### Device

- **Definition.** The logical GPU context used to create and own resources.
- **Programming.** Buffers and pipelines are associated with the device that made them.
- **Related.** [Adapter](/glossary/a-c#adapter), [device memory](#device-memory).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#device-setup).

### Device memory

- **Definition.** Memory accessible by the device under the resource's usage and access rules.
- **Programming.** Host and device may share physical memory while retaining separate synchronization requirements.
- **Related.** [Unified memory](/glossary/s-z#unified-memory), [host](/glossary/g-m#host).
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
- **Related.** [Computational graph](/glossary/a-c#computational-graph), [Topological order](/glossary/s-z#topological-order).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Directional derivative

- **Definition.** The slope of a function in a chosen direction.
- **Intuition.** How steep the ground is if you walk that way.
- **Mathematics.** $\nabla f \cdot \mathbf{u}$ for a unit vector $\mathbf{u}$.
- **Related.** [Gradient](/glossary/g-m#gradient), [dot product](#dot-product), [unit vector](/glossary/s-z#unit-vector).
- **Introduced in.** [Gradients](/course/theory/05-gradients#directional).

### Dispatch

- **Definition.** A command that runs a compute entry point across a grid of workgroups.
- **Mathematics.** With $n$ outputs and $s$ invocations per group, use $\lceil n/s\rceil$ groups.
- **Programming.** Round the group count up and guard the excess invocation positions.
- **Related.** [Invocation](/glossary/g-m#invocation), [compute pass](/glossary/a-c#compute-pass).
- **Introduced in.** [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#dispatch-arithmetic).

### Dispatch instrumentation

- **Definition.** Observes which calls reach a particular implementation.
- **Intuition.** Measure whether the configured kernel was actually called.
- **Programming.** A test kernel records forward and both gradient products, independently of checking their values.
- **Related.** [Kernel selection](/glossary/g-m#kernel-selection).
- **Introduced in.** [Part VII theory](/course/part-7/theory/06-kernel-selection#training-kernel).

### Divergence

- **Definition.** In an iterative method, moving ever farther from a solution.
- **Intuition.** Each overshoot is bigger than the last.
- **Mathematics.** For $c>0$ and a nonzero starting point, gradient descent on $\frac{c}{2}x^2$ diverges when $\eta>2/c$. The update multiplies each point by $1-\eta c$, whose magnitude then exceeds one.
- **Programming.** `StopReason::Diverged` is reported once a number is no longer finite.
- **Related.** [Convergence](/glossary/a-c#convergence), [learning rate](/glossary/g-m#learning-rate).
- **Introduced in.** [Gradients](/course/theory/05-gradients#learning-rate).

### Doc test

- **Definition.** A code example inside Rust documentation comments that `cargo test` compiles and runs.
- **Intuition.** Documentation that fails the build if it stops being true.
- **Programming.** The examples in the `///` comments on `forward_difference` and `central_difference`.
- **Related.** [Unit test](/glossary/s-z#unit-test), [integration test](/glossary/g-m#integration-test).
- **Introduced in.** [Rust Building Blocks §8](/course/theory/08-rust-building-blocks#_8-three-kinds-of-tests).

### Domain

- **Definition.** The set of inputs a function accepts.
- **Intuition.** Which values you are allowed to put into the machine.
- **Mathematics.** In $f : A \to B$, the domain is $A$. The domain of $\sqrt{x}$ (over the real numbers) is $x \ge 0$.
- **Programming.** Evaluating `f64::sqrt` outside its domain returns `NaN` rather than an error.
- **Related.** [Codomain](/glossary/a-c#codomain), [range](/glossary/n-r#range), [NaN](/glossary/n-r#nan).
- **Introduced in.** [Understanding Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range).

### Dot product

- **Definition.** The sum of the products of matching components of two vectors.
- **Intuition.** A measure of how much two arrows agree.
- **Mathematics.** $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$.
- **Programming.** `a.iter().zip(b).map(|(x, y)| x * y).sum()`, after checking the lengths.
- **Related.** [Vector](/glossary/s-z#vector), [norm](/glossary/n-r#norm).
- **Introduced in.** [Gradients](/course/theory/05-gradients#vectors).

### Drop guard

- **Definition.** A value whose destructor (`Drop`) undoes a temporary change, so the change is undone on every way out of a scope, including early returns and panics.
- **Intuition.** A promise kept by the language rather than by remembering to call cleanup code.
- **Programming.** `Mode::training(f)` stores the previous phase in a `Restore` guard. Part VII's `RestoreKernel` does the same for the matmul kernel.
- **Related.** [Interior mutability](/glossary/g-m#interior-mutability), [Training mode](/glossary/s-z#training-mode).
- **Introduced in.** [Part XII theory](/course/part-12/theory/04-dropout-and-training-modes#t4-rust).

### Dropout

- **Definition.** A regularization technique that randomly removes activation contributions during training.
- **Intuition.** Require a model to work with changing subsets of its signals.
- **Mathematics.** Training-time sampling needs a corresponding inference convention.
- **Programming.** Part IV discusses it only. `deriva_train::Dropout` (Part XII) implements inverted dropout with an explicit [training mode](/glossary/s-z#training-mode).
- **Related.** [Regularization](/glossary/n-r#regularization), [Inverted dropout](/glossary/g-m#inverted-dropout).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#alternatives).

### Dual number

- **Definition.** A pair of value and tangent with $\epsilon^2 = 0$.
- **Intuition.** A number that carries its own slope.
- **Mathematics.** $v + \dot v\,\epsilon$.
- **Programming.** A struct with overloaded operators.
- **Related.** [Forward mode](#forward-mode), [Tangent](/glossary/s-z#tangent).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation#dual-numbers).

### Dynamic dispatch

- **Definition.** Selecting a trait-method implementation at runtime through a trait object.
- **Intuition.** Call the appropriate layer behavior through one interface.
- **Mathematics.** No new mathematical operation is implied.
- **Programming.** `Vec<Box<dyn Layer>>` stores differently typed owned layers.
- **Related.** [Trait object](/glossary/s-z#trait-object).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#rust-layers).

### Eager execution

- **Definition.** Computes the result of an operation when the operation is called.
- **Intuition.** The caller immediately gets a value for the executed operation.
- **Programming.** Part III's Var operations compute values while constructing dynamic differentiation nodes.
- **Related.** [Computational graph](/glossary/a-c#computational-graph).
- **Introduced in.** [Part VII theory](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#dynamic-recording).

### Early stopping

- **Definition.** Selecting training duration using held-out validation behavior and restoring the best observed model.
- **Intuition.** Keep the best validation epoch instead of automatically keeping the last.
- **Mathematics.** This implementation minimizes validation loss with a strict-improvement rule.
- **Programming.** fit optionally uses patience and restores parameter values, not optimizer state.
- **Related.** [Patience](/glossary/n-r#patience).
- **Introduced in.** [Part IV theory](/course/part-4/theory/08-overfitting-and-regularization#early-stopping).

### Edge

- **Definition.** A link from an input to an operation that uses it.
- **Intuition.** An arrow in the diagram.
- **Programming.** An entry of `inputs()`.
- **Related.** [Node](/glossary/n-r#node).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Edition

- **Definition.** A version of the Rust language rules (2015, 2018, 2021, 2024), chosen per crate.
- **Intuition.** Lets the language evolve without breaking old code. It is not the compiler version.
- **Programming.** `edition = "2024"` in `Cargo.toml`. It needs Rust 1.85 or newer.
- **Related.** [Cargo](/glossary/a-c#cargo).
- **Introduced in.** [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

### Element count

- **Definition.** The number of elements of a tensor.
- **Intuition.** Rows times columns, continued.
- **Mathematics.** $N = \prod_k d_k$; 1 for the empty shape.
- **Programming.** `Tensor::len`.
- **Related.** [Shape](/glossary/s-z#shape).
- **Introduced in.** [Tensor Shapes and Dimensions](/course/part-3/theory/02-tensor-shapes-and-dimensions#element-count).

### Element-wise operation

- **Definition.** An operation computing each output from the corresponding input elements. Broadcasting can map several output indices to the same input element.
- **Intuition.** Each position minds its own business.
- **Mathematics.** $C_i = f(A_i, B_i)$
- **Programming.** `Tensor::map`, `Tensor::zip_with`.
- **Related.** [Hadamard product](/glossary/g-m#hadamard-product).
- **Introduced in.** [Element-wise Operations](/course/part-3/theory/06-element-wise-operations#element-wise).

### Embedding

- **Definition.** The learned vector that represents a token: one row of the embedding table.
- **Intuition.** A token's coordinates, placed by training.
- **Mathematics.** $E_i$, row $i$ of $E\in\mathbb R^{V\times d}$; equals $e_iE$ for the one-hot row $e_i$.
- **Programming.** `Embedding::forward`.
- **Related.** [Embedding table](#embedding-table), [one-hot encoding](/glossary/n-r#one-hot-encoding).
- **Introduced in.** [Embeddings](/course/part-10/theory/02-embeddings#from-names).

### Embedding table

- **Definition.** The $[V, d]$ parameter matrix holding one embedding per token.
- **Mathematics.** Its gradient is $X^{\mathsf T}G$: each used token's row gets the sum of its positions' gradients.
- **Programming.** `Embedding::table`.
- **Related.** [Embedding](#embedding), [gather](/glossary/g-m#gather).
- **Introduced in.** [Embeddings](/course/part-10/theory/02-embeddings#gradient).

### Embedding width

- **Definition.** The number $d$ of entries in each embedding, and in each position's vector throughout the model.
- **Programming.** `TransformerConfig::dim`.
- **Related.** [Embedding](#embedding).
- **Introduced in.** [Embeddings](/course/part-10/theory/02-embeddings#width).

### Enum

- **Definition.** A type whose value is exactly one of a listed set of variants, each of which can carry data.
- **Intuition.** "One of these possibilities", with details attached.
- **Programming.** `DerivativeError` has six variants. `match` must handle every variant, so adding one makes the compiler find every place to update.
- **Related.** [Result](/glossary/n-r#result).
- **Introduced in.** [Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and).

### Epoch

- **Definition.** One pass over the training examples.
- **Intuition.** Every training row gets a turn.
- **Mathematics.** With $N$ examples and batch size $B$, there are $\lceil N/B\rceil$ updates if the final short batch is kept.
- **Programming.** train_epoch shuffles row indices and consumes all chunks.
- **Related.** [Mini-batch](/glossary/g-m#mini-batch).
- **Introduced in.** [Part IV theory](/course/part-4/theory/07-training-and-evaluation#training-loop).

### Error source

- **Definition.** The underlying error that caused another error.
- **Intuition.** "It failed, because …"
- **Programming.** `std::error::Error::source`.
- **Related.** [Result](/glossary/n-r#result).
- **Introduced in.** [Gradients](/course/theory/05-gradients#error-source).

### Evaluation mode

- **Definition.** The phase in which mode-dependent layers behave deterministically for prediction: dropout passes values through, and batch normalization uses its running statistics without changing them.
- **Intuition.** Use the model, don't train it.
- **Programming.** `Phase::Eval`. A new `deriva_train::Mode` starts in it, and `Mode::evaluating(f)` runs `f` in it.
- **Related.** [Training mode](/glossary/s-z#training-mode), [Dropout](/glossary/d-f#dropout), [Batch normalization](/glossary/a-c#batch-normalization).
- **Introduced in.** [Part XII theory](/course/part-12/theory/04-dropout-and-training-modes#t4-mode).

### Evaluation trace

- **Definition.** The list of primitive operations a program performs, with values. Also called a Wengert list.
- **Intuition.** A log of the arithmetic.
- **Related.** [Primitive operation](/glossary/n-r#primitive-operation), [Tape](/glossary/s-z#tape).
- **Introduced in.** [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).

### Execution engine

- **Definition.** Organizes operations, dependencies and values into calls that produce a result.
- **Intuition.** Choose when an operation runs and which backend receives it.
- **Programming.** An ordered runner calls a backend for each node, then returns the selected value.
- **Related.** [Backend](/glossary/a-c#backend).
- **Introduced in.** [Part VII theory](/course/part-7/theory/01-execution-engines#engine-roles).

### Exit status

- **Definition.** The small integer a process returns to whoever started it when it ends.
- **Intuition.** A one-number answer to "did it work?": 0 for yes.
- **Programming.** `fn main() -> ExitCode`; `deriva` returns 0 on success, 1 when a command fails and 2 for a usage error.
- **Related.** [Usage error](/glossary/s-z#usage-error), [Standard error stream](/glossary/s-z#standard-error-stream).
- **Introduced in.** [Part XI theory](/course/part-11/theory/02-command-line-programs#exit-status).

### Experiment artifact

- **Definition.** A retained source, binary, input, command, environment record or observation that supports rerunning or auditing an experiment.
- **Intuition.** Preserve the procedure and evidence from which others can reconstruct the result.
- **Programming.** Keep the actual source changes, dependency lockfile, launch command and trial rows, including undesirable results.
- **Related.** [Benchmark](/glossary/a-c#benchmark), [paired trial](/glossary/n-r#paired-trial).
- **Introduced in.** [Reproducible Measurements](/course/part-8/research-foundations/reproducible-measurements#record-what-ran).

### Exploding gradient

- **Definition.** Large growth in gradient magnitude, which can occur when successive local Jacobians amplify the propagated direction.
- **Intuition.** Small nudges amplified at every link.
- **Mathematics.** $1.5^{50} \approx 6.4 \times 10^8$.
- **Related.** [Vanishing gradient](/glossary/s-z#vanishing-gradient), [chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#when-chains-misbehave).

### Expression swell

- **Definition.** The growth of symbolic derivatives far beyond the original formula.
- **Intuition.** The answer is correct but enormous.
- **Mathematics.** The fully expanded product rule has $n$ terms with $n$ factors each before simplification.
- **Related.** [Symbolic differentiation](/glossary/s-z#symbolic-differentiation).
- **Introduced in.** [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#expression-swell).

### Fail fast

- **Definition.** Stopping at the first problem and reporting it, instead of continuing or collecting every problem.
- **Intuition.** Fix the first error, which often causes the rest, then run again.
- **Programming.** Deriva's readers return the first invalid line as a `DataError` with its line and field.
- **Related.** [Strict validation](/glossary/s-z#strict-validation).
- **Introduced in.** [Part XI theory](/course/part-11/theory/04-loading-and-validating-data#fail-fast).

### False sharing

- **Definition.** Contention caused by different workers accessing distinct mutable values on the same cache line.
- **Intuition.** Independent variables share a hardware transfer unit.
- **Mathematics.** Disjoint element intervals can intersect one physical line.
- **Programming.** Safe disjoint slices may still suffer this performance effect.
- **Related.** [Cache coherence](/glossary/a-c#cache-coherence).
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
- **Related.** [Gradient accumulation](/glossary/g-m#gradient-accumulation).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#graph).

### Fat pointer

- **Definition.** A pointer that also carries extra information, such as a length.
- **Intuition.** An address with a size written next to it.
- **Programming.** `&[f64]`, `Arc<[f64]>`.
- **Related.** [Slice](/glossary/s-z#slice), [Arc](/glossary/a-c#arc).
- **Introduced in.** [Contiguous vs Non-contiguous Memory](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#arc).

### Feature

- **Definition.** A numerical input supplied to a model, or a learned intermediate representation in a hidden layer.
- **Intuition.** A measurement or representation the next computation can use.
- **Mathematics.** A row $x$ has entries $x_1,\ldots,x_I$.
- **Programming.** Dataset features are rows of a Tensor; hidden activations become later-layer features.
- **Related.** [Input](/glossary/g-m#input).
- **Introduced in.** [Part IV theory](/course/part-4/theory/01-what-is-a-neuron#weighted-sum).

### Feature map

- **Definition.** The grid of one filter's responses at every position of an image.
- **Intuition.** A map of where the filter's pattern appears.
- **Programming.** One output channel of `Conv2d`.
- **Related.** [Filter](#filter), [feature](/glossary/d-f#feature).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#sliding).

### Feedforward network

- **Definition.** A network whose forward computation moves from inputs toward outputs without feedback loops in that computation.
- **Intuition.** Pass a signal through successive stages.
- **Mathematics.** $f=f_n\circ\cdots\circ f_1$.
- **Programming.** Sequential evaluates its ordered layers.
- **Related.** [Multilayer perceptron](/glossary/g-m#multilayer-perceptron).
- **Introduced in.** [Part IV theory](/course/part-4/theory/04-layers-and-networks#architecture).

### File header

- **Definition.** Fixed fields at the start of a file that identify its family, layout version and contents before any payload.
- **Intuition.** The label on the box, read before opening it.
- **Programming.** Deriva model files start with 11 bytes: the magic `DRVAIO\0\0`, a little-endian `u16` version and a kind byte.
- **Related.** [Magic number](/glossary/g-m#magic-number), [Format version](/glossary/d-f#format-version).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#self-describing).

### Filter

- **Definition.** A small grid of weights, one $k \times k$ grid per input channel, slid over an image by a convolutional layer.
- **Intuition.** A pattern detector applied everywhere.
- **Mathematics.** $C k^2$ weights and one bias; a layer of $F$ filters has $(C k^2 + 1)F$ parameters.
- **Programming.** One column of `Conv2d`'s `[C·k·k, F]` weight. Often called a kernel elsewhere; the course reserves [kernel](/glossary/g-m#kernel) for compute routines.
- **Related.** [Feature map](#feature-map), [parameter sharing](/glossary/n-r#parameter-sharing).
- **Introduced in.** [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution#sliding).

### Finite difference

- **Definition.** An approximation of a derivative that uses function values at points a finite distance $h$ apart.
- **Intuition.** Replace "the limit as $h \to 0$" with "a small, fixed $h$".
- **Related.** [Forward difference](#forward-difference), [central difference](/glossary/a-c#central-difference), [step size](/glossary/s-z#step-size).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Finite math assumption

- **Definition.** WGSL permission to assume overflow, NaN and infinity do not occur during execution.
- **Programming.** Validate inputs and use numerically bounded expressions before relying on a shader result.
- **Related.** [NaN](/glossary/n-r#nan), [overflow](/glossary/n-r#overflow).
- **Introduced in.** [GPU Kernels](/course/part-6/theory/06-gpu-kernels#float-contract).

### Floating-point number

- **Definition.** A number stored as a sign, a fixed number of significant binary digits and an exponent. Rust's `f64` follows the IEEE-754 double-precision standard.
- **Intuition.** Scientific notation in binary, with about 16 significant decimal digits.
- **Mathematics.** The finite values form a finite subset of the real numbers. For normal values, spacing increases at powers of two; subnormal values have constant spacing.
- **Programming.** `f64` in Rust; `number` in JavaScript.
- **Related.** [IEEE 754](/glossary/g-m#ieee-754), [significand](/glossary/s-z#significand), [spacing](/glossary/s-z#spacing), [machine epsilon](/glossary/g-m#machine-epsilon), [NaN](/glossary/n-r#nan).
- **Introduced in.** [Numbers Inside a Computer §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary).

### Flop

- **Definition.** One floating-point operation.
- **Intuition.** A unit of arithmetic work.
- **Mathematics.** A matrix product needs about $2mnk$.
- **Related.** [Matrix multiplication](/glossary/g-m#matrix-multiplication).
- **Introduced in.** [Matrix Multiplication](/course/part-3/theory/08-matrix-multiplication#cost).

### Format version

- **Definition.** A number stored in a file that selects how the rest of it is to be interpreted, including computation details the file does not store.
- **Intuition.** The edition of the rulebook the file was written with.
- **Programming.** Version 1 of Deriva's text-model file implies Part X's layer-norm epsilon of 1e-5; changing it requires a new version.
- **Related.** [Backward compatibility](/glossary/a-c#backward-compatibility), [Forward compatibility](/glossary/d-f#forward-compatibility).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#version-meaning).

### Forward compatibility

- **Definition.** The property that an older reader can read, or at least safely reject, data written by newer writers.
- **Intuition.** Old programs must not misread new files.
- **Programming.** Deriva gets the "safely reject" form by refusing unknown versions; PNG's skippable ancillary chunks are an example of the "read" form.
- **Related.** [Backward compatibility](/glossary/a-c#backward-compatibility).
- **Introduced in.** [Part XI theory](/course/part-11/theory/03-file-formats-and-versioning#compatibility).

### Forward difference

- **Definition.** The derivative approximation $f'(x) \approx \dfrac{f(x+h) - f(x)}{h}$.
- **Intuition.** The slope of the secant line from $x$ to a point a little to its right.
- **Mathematics.** For a smooth function its truncation error is $O(h)$. In exact arithmetic, applying the formula to $f(x)=x^2$ gives $2x+h$.
- **Programming.** `deriva_core::forward_difference(f, x, h)`.
- **Related.** [Central difference](/glossary/a-c#central-difference), [secant line](/glossary/s-z#secant-line).
- **Introduced in.** [Understanding Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).

### Forward mode

- **Definition.** Automatic differentiation that carries derivatives from inputs to outputs.
- **Intuition.** If this input moves, what moves?
- **Mathematics.** One pass per input coordinate to materialize the full Jacobian using coordinate seeds. One directional derivative needs one seed.
- **Related.** [Reverse mode](/glossary/n-r#reverse-mode), [Dual number](#dual-number).
- **Introduced in.** [Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation).

### Forward pass

- **Definition.** Computing values from leaves to root.
- **Intuition.** Running the calculation.
- **Programming.** Evaluating an expression of `Value`s.
- **Related.** [Backward pass](/glossary/a-c#backward-pass).
- **Introduced in.** [Computational Graphs](/course/part-2/theory/03-computational-graphs#forward-pass).

### Function

- **Definition.** A rule that assigns to each allowed input exactly one output.
- **Intuition.** A consistent machine: same input in, same output out.
- **Mathematics.** Written $f : A \to B$ and $y = f(x)$.
- **Programming.** A *pure* program function behaves like a mathematical function.
- **Related.** [Domain](#domain), [graph](/glossary/g-m#graph), [pure function](/glossary/n-r#pure-function).
- **Introduced in.** [Understanding Functions §1](/course/theory/01-functions#_1-the-idea-a-rule-that-turns-each-input-into-exactly-one-output).

### Function composition

- **Definition.** Feeding one function's output into another.
- **Intuition.** A pipeline.
- **Mathematics.** $(f \circ g)(x) = f(g(x))$.
- **Programming.** `f(g(x))`.
- **Related.** [Function](#function), [chain rule](/glossary/a-c#chain-rule).
- **Introduced in.** [The Chain Rule](/course/theory/03-the-chain-rule#_1-function-composition).

### Function pointer

- **Definition.** A value of type `fn(A) -> B` that refers to a function.
- **Intuition.** A function treated as data, with no captured environment.
- **Programming.** Non-capturing closures convert to function pointers automatically. The integration tests store them in a `Vec` of test cases.
- **Related.** [Closure](/glossary/a-c#closure), [trait object](/glossary/s-z#trait-object).
- **Introduced in.** [Numerical Derivatives in Rust, step 5](/course/implementation/01-numerical-derivatives#step-5-—-integration-tests).

### Fused multiply-add

- **Definition.** Computes a product plus an addend with one final rounding.
- **Intuition.** Round the whole expression once.
- **Programming.** Rust's f64::mul_add can differ from separately rounded multiplication and addition.
- **Related.** [Operator fusion](/glossary/n-r#operator-fusion).
- **Introduced in.** [Part VII theory](/course/part-7/theory/04-operator-fusion#rounding-order).

### Future

- **Definition.** A Rust value that can be polled to make progress toward an eventual result.
- **Programming.** A small synchronous app can poll an adapter request to completion using an executor.
- **Related.** [Adapter](/glossary/a-c#adapter).
- **Introduced in.** [GPU Execution Model](/course/part-6/theory/02-gpu-execution-model#rust-async).
