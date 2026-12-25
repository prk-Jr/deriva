# Algorithms & Data Structures

A guide to the course’s principal algorithms and data structures, with their costs, numerical limits and companion lessons.

## Implemented so far

| Algorithm | Formula | Function evaluations | Error order | Taught in |
| --- | --- | --- | --- | --- |
| Forward difference | $\frac{f(x+h) - f(x)}{h}$ | 2 | $O(h)$ truncation, $O(\varepsilon/h)$ rounding | [Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer), [implementation step 4](/course/implementation/01-numerical-derivatives#step-4-—-the-implementation-differentiation-rs) |
| Central difference | $\frac{f(x+h) - f(x-h)}{2h}$ | 2 | $O(h^2)$ truncation, $O(\varepsilon/h)$ rounding | Same |
| Backward difference (exercise) | $\frac{f(x) - f(x-h)}{h}$ | 2 | $O(h)$ | [Part I Checkpoint](/course/practice/part-1-checkpoint#_2-implement-independently) |
| Forward gradient | Forward difference per input | $2n$ here; $n + 1$ if $f(\mathbf{x})$ is reused | $O(h)$ truncation, $O(\varepsilon/h)$ rounding | [Numerical Gradients](/course/implementation/02-numerical-gradients) |
| Central gradient | Central difference per input | $2n$ | $O(h^2)$ truncation, $O(\varepsilon/h)$ rounding | Same |
| Gradient descent | $\mathbf{x} \leftarrow \mathbf{x} - \eta\nabla f(\mathbf{x})$ | One gradient and one objective value per visited point with finite coordinates and objective, including the terminal point on convergence or the step limit | On $\frac{c}{2}x^2$, the signed iterate is multiplied by $1 - \eta c$ and its distance from zero by $\lvert 1 - \eta c\rvert$ | [Gradient Descent](/course/implementation/03-gradient-descent) |

**Reading the error column.** $O(h)$, "big-O of h", means the error is at most a constant times $h$ when $h$ is small. When the leading truncation coefficient is nonzero and that term dominates, halving $h$ roughly halves a first-order error and quarters a second-order error. The best step balances truncation against rounding ([Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)):

| Method | Best step near $x = 1$ (order of magnitude) | Best error (`sin` at 1, measured) |
| --- | --- | --- |
| Forward | about $\sqrt{\varepsilon} \approx 10^{-8}$ | `1.41e-8` |
| Central | about $\sqrt[3]{\varepsilon} \approx 10^{-5}$ | `1.11e-11` |

**Data structures so far:** `f64` values, closures, slices `&[f64]` and `Vec<f64>` (for gradients and the descent history in `DescentReport`). The finite-difference functions are stateless.

## Part II algorithms

| Algorithm or structure | Cost | Taught in |
| --- | --- | --- |
| Computational graph (DAG) of `Rc` nodes | One `Rc` allocation per node, with separate vector storage for nonempty input lists | [Graphs](/course/part-2/theory/03-computational-graphs) |
| Reachable nodes (stack-based traversal) | $O(V+E)$ | [Graph building](/course/part-2/implementation/03-building-a-computational-graph) |
| Topological order (recursive DFS post-order) | $O(V+E)$ time; recursion depth is bounded by graph depth | [Topological sorting](/course/part-2/theory/08-topological-sorting#dfs) |
| Topological order (iterative; checkpoint) | $O(V+E)$, no recursion | [Checkpoint](/course/part-2/practice/checkpoint) |
| Reverse accumulation (backpropagation) | Visit each reachable node and accumulate contributions along its input edges for the seeded scalar output | [Backpropagation](/course/part-2/theory/07-backpropagation#algorithm) |
| Forward mode with dual numbers (theory, checkpoint) | One forward pass per input coordinate for a full gradient or Jacobian built from coordinate seeds | [Forward mode](/course/part-2/theory/04-forward-mode-differentiation) |
| Gradient checking | $2n$ evaluations for $n$ inputs | [Three methods](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation#gradient-checking) |
| 64-bit linear congruential generator | One multiply and add; not for statistics or security | [Micrograd](/course/part-2/implementation/07-micrograd-style-experiments) |

## Part III algorithms

| Algorithm | Cost | Accuracy | Taught in |
| --- | --- | --- | --- |
| Row-major strides | $O(r)$ | exact | [Strides §4](/course/part-3/theory/03-memory-layout-and-strides#deriving-strides) |
| Odometer iteration | $O(rN)$ as written | exact | [Strides §5](/course/part-3/theory/03-memory-layout-and-strides#odometer) |
| Broadcasting by stride 0 | $O(r)$ per view | exact | [Broadcasting §3](/course/part-3/theory/05-broadcasting#stride-zero) |
| Naive / pairwise / Kahan summation | $n$ / $n+b-1$ / $4n$ add or subtract operations, with $b$ sequential leaf blocks in Deriva’s pairwise sum | For nonempty finite inputs with no intermediate overflow or underflow, leading error-bound factors are $(n-1)u$, $\lceil\log_2 n\rceil u$ for a fully split tree, and $2u$ for compensated summation, each times $\sum_i\lvert x_i\rvert$. Deriva’s short sequential blocks increase the pairwise path depth. | [Precision](/course/part-3/theory/09-numerical-precision-in-tensor-computing#naive) |
| Matrix product, order i, p, j | $2mnk$ flops | naive sums | [Matrix Multiplication §6](/course/part-3/theory/08-matrix-multiplication#loop-orders) |
| Reverse-mode tensor autograd | One reverse sweep. Cost depends on the backward rule and the storage or recomputation strategy. | Rounding applies to smooth local rules. At kinks, the engine uses the lesson’s stated convention. | [Differentiation §4](/course/part-3/theory/10-tensor-differentiation#rules) |

Data structure: strided n-dimensional array (`Arc<[f64]>`, shape, strides, offset).

## Part IV algorithms

| Algorithm or structure | Rule and limits | Taught in |
| --- | --- | --- |
| Dense affine layer | $Z=XW+b$; positive input and output widths, batched row convention | [Weights](/course/part-4/theory/02-weights-and-biases#shapes), [implementation](/course/part-4/implementation/01-linear-layer) |
| Sequential MLP | Nonlinearity between affine maps; final layer returns logits | [Networks](/course/part-4/theory/04-layers-and-networks#shape-trace), [implementation](/course/part-4/implementation/03-multilayer-perceptron) |
| MSE | Mean over every tensor element; equal target shape required | [Loss](/course/part-4/theory/05-loss-functions#mean-squared-error) |
| Shifted log-softmax cross-entropy | Subtract the constant row maximum before exponentiation. Reject non-finite input logits and non-finite shifted values. | [Stability](/course/part-4/theory/05-loss-functions#stability), [implementation](/course/part-4/implementation/04-loss-functions) |
| SGD with momentum | Velocity $v\leftarrow\mu v+g+\lambda W$ for parameters of rank at least two, then update the parameter. Lower-rank parameters omit decay. | [Momentum](/course/part-4/theory/06-optimizers#momentum) |
| Adam | First and squared-gradient averages, bias correction, per-element scaling; no AdamW here | [Adam](/course/part-4/theory/06-optimizers#adam) |
| Mini-batch training | Fresh graph, clear gradients, backward, update; weight epoch trace by actual batch sizes | [Training](/course/part-4/theory/07-training-and-evaluation#training-loop) |
| Standardization | Training-only mean and population variance; validate finite derived statistics | [Preprocessing](/course/part-4/theory/07-training-and-evaluation#standardization) |
| Early stopping | Restore best validation epoch's parameters; does not restore optimizer state | [Stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) |
| Seeded SplitMix64 and normal transform | Modular integer state, 53-bit uniform grid, Box–Muller normal samples; approximate finite-bit sampling, not cryptographic | [Initialization](/course/part-4/theory/09-weight-initialization#randomness) |

## Part V algorithms

| Algorithm | Idea and contract | Cost / limitation | Lesson |
| --- | --- | --- | --- |
| Scoped output chunks | Ceiling-sized contiguous chunks own exclusive output regions | Thread start/join per call; differs from balanced visual-model partition | [Partitioning](/course/part-5/theory/08-work-partitioning#partitions) |
| Parallel map and broadcast zip | Share immutable materialized logical inputs; assign each output once | O(N) arithmetic plus allocation/materialization and scheduler overhead | [Data parallelism](/course/part-5/theory/07-data-parallelism#map-and-zip) |
| Fixed chunk/tree sum | Pairwise sum inside fixed chunks; indexed partial collection; same pairwise combine in reference and parallel paths | O(N) work and partial storage; tree fixed for build/platform, not exact real summation | [Reduction policy](/course/part-5/theory/07-data-parallelism#reductions) |
| Ordered maximum | NaN-aware chunk maximum, ordered partials and first-equal final fold | Preserve first signed-zero tie; classify NaNs, do not promise payloads | [Reduction policy](/course/part-5/theory/07-data-parallelism#reduction-policy) |
| Axis lane reduction | Independent output lanes gather values into reused job scratch before pairwise sum | Strided-lane copies and scratch storage; no shared result mutation | [Axis](/course/part-5/theory/07-data-parallelism#axis) |
| Eight independent accumulators | Separate recurrence chains and process full groups plus tail | Different arithmetic grouping; no guarantee of SIMD instructions | [SIMD](/course/part-5/theory/05-simd#accumulators) |
| Blocked and packed matmul | Reorder interleaving for locality; pack panels for a 4 by 8 output tile | Copying/padding overhead, checked extents and remainder writeback | [Packing](/course/part-5/theory/11-blas#packing) |
| Parallel output-row matmul | Assign disjoint rows/row blocks while keeping increasing depth order per output | Limited by output task count; no depth-split reduction tree | [Matmul contract](/course/part-5/theory/11-blas#numerical-contract) |

## Part VI algorithms

| Algorithm | Key choice | Lesson |
| --- | --- | --- |
| GPU element-wise map | One guarded invocation per result, with ceil-divided groups | [GPU Kernels](/course/part-6/theory/06-gpu-kernels#elementwise) |
| Stable GPU tanh | Evaluate only a nonpositive exponential and recover the original sign | [GPU Kernels](/course/part-6/theory/06-gpu-kernels#stable-tanh) |
| Multipass resident sum | Group-local 64-lane trees followed by queued dispatches until one value remains | [Parallel Reductions](/course/part-6/theory/07-parallel-reductions#algorithms) |
| Tiled GPU matrix multiplication | Share two eight-by-eight input tiles per depth strip, with barriers before use and reuse | [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#tile) |

## Part VII algorithms

| Algorithm | Key choice | Lesson |
| --- | --- | --- |
| Ordered DAG execution | Validate each dependency against the current index, then dispatch nodes in list order | [Dynamic vs Static Computational Graphs](/course/part-7/theory/02-dynamic-vs-static-computational-graphs#ordered-plan) |
| Single-consumer CPU multiply/add fusion | Keep operand order and separate rounding while avoiding the intermediate tensor | [Operator Fusion](/course/part-7/theory/04-operator-fusion#single-consumer) |
| Last-use release | Count operand edges, protect the output and release at the last read | [Memory Planning](/course/part-7/theory/05-memory-planning#last-use) |
| Model decoding | Validate version, compute checked sizes and reconstruct finite f64 parameters | [Serialization](/course/part-7/theory/08-serialization#format-validation) |

## Part VIII experiments

The [CPU selection experiment](/course/part-8/implementation-experiments/automatic-kernel-selection) observes the threshold and compares measured medians. The [custom Metal kernel](/course/part-8/implementation-experiments/custom-gpu-kernels) combines element-wise addition and ReLU within the existing checked forward boundary.
