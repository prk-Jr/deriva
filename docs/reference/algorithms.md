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

## Part IX algorithms

| Algorithm | Key choice | Lesson |
| --- | --- | --- |
| Window geometry | $\lfloor (N + 2p - k)/s \rfloor + 1$ positions per axis; `Window::new` rejects zero sizes, a zero step and a window larger than the padded image | [Convolution §4](/course/part-9/theory/02-convolution#output-size), [Patches as a Matrix](/course/part-9/implementation/01-patches-as-a-matrix#patches-step-window) |
| Patch extraction (im2col) by a constant selection matrix | A `[HW, P k²]` 0/1 matrix with one 1 per column and a zero column for padding; reshaping the batch to `[B·C, HW]` lets one $S$ serve every channel | [Convolution as Matrix Multiplication §2](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection), [Patches as a Matrix](/course/part-9/implementation/01-patches-as-a-matrix#patches-step-patches) |
| Convolution as matrix multiplication | `reshape`, product with $S$, `reshape`, `transpose(1, 2)`, `reshape`, product with the `[C k², F]` filters, add the bias, then the same moves in reverse to channels-first rows | [Convolution as Matrix Multiplication §4](/course/part-9/theory/04-convolution-as-matrix-multiplication#regroup), [Convolution Layer](/course/part-9/implementation/02-convolution-layer#conv-step-layer) |
| Backpropagation through convolution | Part III's existing rules: the filter gradient $R^\top G$ sums patches over positions and images; the image gradient is the product with $S^\top$, a scatter with addition | [Backpropagation Through Convolution §2–3](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection) |
| Average pooling as a matrix | A constant `[HW, P]` matrix with entries $1/k^2$; no transpose, since pooling never mixes channels. Global average pooling is one window the size of the map | [Convolution as Matrix Multiplication §5](/course/part-9/theory/04-convolution-as-matrix-multiplication#pool-matrix), [Pooling](/course/part-9/implementation/03-pooling#pool-step-layer) |
| Max pooling from existing operations (checkpoint) | A constant mask with a 1 at each window's argmax, computed from the forward values, multiplied by the patches and summed with `sum_axis` | [Pooling and CNN Architecture §2](/course/part-9/theory/06-pooling-and-cnn-architecture#max-pooling), [Checkpoint](/course/part-9/practice/checkpoint#implement) |
| Seeded synthetic shape images | $8 \times 8$ images of four shapes at chosen left columns, with normal noise, generated in code | [Synthetic Shape Images](/course/part-9/implementation/04-synthetic-shape-images#shapes-step-module) |

The selection matrix grows with the square of the pixel count; it is a teaching device for small images. Libraries use im2col by copying, direct loops, FFTs or Winograd's algorithms instead, none of which the course implements ([How libraries avoid it](/course/part-9/theory/04-convolution-as-matrix-multiplication#real-kernels)).

## Part X algorithms

| Algorithm | Key choice | Lesson |
| --- | --- | --- |
| Embedding lookup as a one-hot product (`select_rows`) | $XE$ with a constant one-hot chooser; the gradient $X^{\mathsf T}G$ sums rows per token. Costs $TVd$ multiply-adds against $Td$ copies for a gather | [Embeddings §2–4](/course/part-10/theory/02-embeddings#one-hot-product), [Tokens, Embeddings and Positions](/course/part-10/implementation/01-tokens-and-embeddings#step-embedding) |
| Sinusoidal position codes | $\sin(\omega_i p)$ and $\cos(\omega_i p)$ with $\omega_i = 10000^{-2i/d}$, added to the embeddings as a constant | [Positional Information §3](/course/part-10/theory/05-positional-information#sinusoidal), [Tokens, Embeddings and Positions](/course/part-10/implementation/01-tokens-and-embeddings#step-embedding) |
| Stable masked softmax | Row maximum over allowed entries taken from the values as a constant; the mask multiplies the shifted scores before `exp` and the exponentials after it. No infinities; a row with no allowed entry is an error; NaN keeps its row NaN | [Softmax Stability and Masking §2](/course/part-10/theory/04-softmax-stability-and-masking#constant-shift), [§5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods), [Scaled Dot-Product Attention](/course/part-10/implementation/02-scaled-dot-product-attention#step-softmax) |
| Scaled dot-product attention | $\operatorname{softmax}(QK^{\mathsf T}/\sqrt{d_k})V$ with the causal mask, so output row $i$ depends only on input rows $0, \dots, i$ | [Attention §4](/course/part-10/theory/03-attention#formula), [Scaled Dot-Product Attention](/course/part-10/implementation/02-scaled-dot-product-attention#step-attention) |
| Multi-head attention by summing projected heads | One $[d/h, d]$ output matrix per head; adding the projected heads equals concatenation followed by one projection | [Attention §5](/course/part-10/theory/03-attention#multi-head) |
| Layer normalization | Per-row mean and variance; $1/\sqrt{v + \varepsilon}$ computed as $\exp(-\tfrac12\ln(v + \varepsilon))$, then gain and shift | [The Transformer Block §3–4](/course/part-10/theory/06-the-transformer-block#sqrt), [The Transformer Block](/course/part-10/implementation/03-transformer-block#step-norm) |
| Pre-norm transformer block | $H = X + \operatorname{MultiHead}(\operatorname{LN}_1(X))$, $Y = H + \operatorname{MLP}(\operatorname{LN}_2(H))$; only attention mixes rows | [The Transformer Block §1](/course/part-10/theory/06-the-transformer-block#block), [The Transformer Block](/course/part-10/implementation/03-transformer-block#step-block) |
| Batches by gradient accumulation | Run one sequence at a time, scale each loss by $1/B$ and call `backward`, then take one optimizer step: the gradient of the batch mean | [Training Language Models §2](/course/part-10/theory/07-training-language-models#batches), [The Transformer and the k-back Task](/course/part-10/implementation/04-transformer-and-k-back-task#step-model) |
| Next-token windows and a contiguous validation tail | Targets are the input window shifted by one; the last 10% of the text is held out so no training window overlaps it | [Training Language Models §4](/course/part-10/theory/07-training-language-models#split), [A Character Language Model](/course/part-10/implementation/05-character-language-model#lm-language), [run](/course/part-10/implementation/05-character-language-model#lm-run) |
| Unigram and bigram baselines | Add-one smoothed character counts, scored on the same validation targets as the model | [Training Language Models §3](/course/part-10/theory/07-training-language-models#perplexity), [A Character Language Model](/course/part-10/implementation/05-character-language-model#lm-run) |
| Greedy decoding | Take the highest score, ties to the first; deterministic and prone to loops | [Training Language Models §5](/course/part-10/theory/07-training-language-models#generation), [A Character Language Model](/course/part-10/implementation/05-character-language-model#lm-language) |
| Temperature sampling | Weights $\exp((s - \max)/\tau)$, largest exactly 1; inverse-CDF draw with the seeded `Random` | [Training Language Models §5](/course/part-10/theory/07-training-language-models#generation), [A Character Language Model](/course/part-10/implementation/05-character-language-model#lm-language) |

Attention's score and weighting steps cost $T^2 d$ multiply-adds each per block, against terms linear in $T$ for the projections and MLP ([The cost of attention](/course/part-10/theory/07-training-language-models#cost)).

## Part XI algorithms

| Algorithm | Key choice | Lesson |
| --- | --- | --- |
| Strict CSV row reading | First row decides the shape; every row checked for field count, quotes, finite numbers, non-empty label; first error reported with line and field | [Loading and Validating Data §2](/course/part-11/theory/04-loading-and-validating-data#strict), [Loading Data, step 3](/course/part-11/implementation/01-loading-data#l1-csv) |
| Sorted label mapping | Distinct labels sorted, so numbering is independent of row order; prediction maps through the model's list | [Loading and Validating Data §3](/course/part-11/theory/04-loading-and-validating-data#labels), [Loading Data, step 3](/course/part-11/implementation/01-loading-data#l1-csv) |
| Ordered validation of untrusted model files | Header, bounded reads, capped and checked sizes, claimed size against remaining bytes, finite numbers, fitting pieces, no trailing bytes, then build | [File Formats and Versioning §5](/course/part-11/theory/03-file-formats-and-versioning#untrusted), [Saving and Loading Models](/course/part-11/implementation/02-saving-and-loading-models#l2-image) |
| CNN architecture planning | Walk the layer list tracking image or flat shape; check each layer, count parameters and window-matrix entries with checked arithmetic | [Saving and Loading Models, step 7](/course/part-11/implementation/02-saving-and-loading-models#l2-image) |
| Build-then-overwrite loading | Build the architecture with throwaway weights, then `set_value` every parameter after a shape check | [Saving and Loading Models](/course/part-11/implementation/02-saving-and-loading-models#l2-rebuild) |
| Two-stage argument parsing | Sort words into positionals and options against a grammar table, then convert values; all before any file is read | [Command-Line Programs §2](/course/part-11/theory/02-command-line-programs#usage-errors), [The Command-Line Program, step 3](/course/part-11/implementation/04-the-command-line-program#l4-args) |

## Part XII algorithms

| Algorithm | In one line | Where |
| --- | --- | --- |
| Gather and scatter-add along an axis | Move the axis to the front, copy (or add) whole slices by index, move it back; repeated indices accumulate | [Theory 1 §5](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-gather), [New Autograd Operations, step 1](/course/part-12/implementation/01-new-autograd-operations#l1-ops) |
| Tie-sharing max gradients | Element-wise: half to each side at a tie. Along an axis: $g/k$ to each of $k$ tied maxima. NaN poisons both operands or the whole lane | [Theory 1 §3–4](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-maximum) |
| Cross-entropy pick by gather | Flatten $[B, C]$ log-probabilities and gather positions $iC + y_i$ | [Theory 1 §5](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-pick), [Losses from the New Operations](/course/part-12/implementation/02-losses-from-the-new-operations#l2-loss) |
| Warmup followed by step or cosine decay | $f(t) = (t+1)/W$, then the main schedule from its own step 0 | [Theory 2 §2](/course/part-12/theory/02-learning-rate-schedules#t2-formulas) |
| Step rescaling for a scheduled rate | Step at the base rate, then $p \leftarrow p + f(p' - p)$. Exact when state never holds the rate, and skipped when $f = 1$ | [Theory 2 §4](/course/part-12/theory/02-learning-rate-schedules#t2-rescale), [Schedules and Clipping, step 4](/course/part-12/implementation/03-schedules-and-clipping#l3-scheduled) |
| Overflow-safe global norm and clipping | Scale by the largest magnitude, take the norm, refuse non-finite values, and above the limit compute x / norm × limit (nothing overflows) | [Theory 3 §2, §5](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-overflow) |
| Inverted dropout | Keep each element with probability $1-p$ and scale by $1/(1-p)$; identity in evaluation | [Theory 4 §2](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted) |
| Batch normalization with running statistics | Column statistics in training (gradients through them), exponential moving averages with Bessel's correction, running statistics in evaluation | [Theory 5 §2–5](/course/part-12/theory/05-batch-normalization#t5-formula) |
| Per-channel statistics on channels-first rows | Reshape `[B, C·P]` to `[B·P, C]` by reshape, swap of the last two axes and reshape; normalize columns; undo | [Theory 5 §6](/course/part-12/theory/05-batch-normalization#t5-channels) |
