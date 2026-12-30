# Mathematical Notation

Every symbol used in the available lessons, how to read it aloud, what it means, and where it is introduced. Symbols are added here as new lessons are written.

## Functions

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $f(x)$ | "f of x" | The output of function $f$ for input $x$. The parentheses mean *apply*, not multiply. | [Functions §2](/course/theory/01-functions#_2-reading-the-notation) |
| $y = f(x)$ | "y equals f of x" | Gives the output the name $y$ | [Functions §2](/course/theory/01-functions#_2-reading-the-notation) |
| $f : A \to B$ | "f maps A to B" | $f$ takes inputs from set $A$ and returns outputs in set $B$, like a type signature | [Functions §2](/course/theory/01-functions#_2-reading-the-notation) |
| $\mathbb{R}$ | "the reals" | The real numbers: every point on the number line | [Functions §2](/course/theory/01-functions#_2-reading-the-notation) |
| $(x, f(x))$ | "the point x, f of x" | A point on the graph: horizontal position $x$, height $f(x)$ | [Functions §4](/course/theory/01-functions#_4-graphs-seeing-a-function) |
| $\lvert x \rvert$ | "absolute value of x" | $x$ without its sign: $\lvert -3 \rvert = 3$ | [Functions §7](/course/theory/01-functions#_7-common-misconceptions) |
| $\sqrt{x}$ | "square root of x" | The non-negative number whose square is $x$; defined for $x \ge 0$ | [Functions §3](/course/theory/01-functions#_3-domain-codomain-and-range) |
| $e^x$ | "e to the x" | The exponential function; $e \approx 2.718$ | [Derivatives §4](/course/theory/02-derivatives#_4-the-derivative) |
| $[0, \infty)$ | "from zero to infinity" | All numbers $\ge 0$. A square bracket includes the end; a round one excludes it. | [Glossary: range](/glossary/n-r#range) |

## Derivatives

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $h$ | "h" | A small step in the input | [Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness) |
| $\frac{f(x+h) - f(x)}{h}$ | "f of x plus h minus f of x, over h" | Average rate of change; slope of a secant line | [Derivatives §2](/course/theory/02-derivatives#_2-curves-change-steepness) |
| $\lim_{h \to 0}$ | "the limit as h goes to zero" | The value approached by the expression as $h$ tends to $0$, if the limit exists | [Derivatives §3](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line) |
| $f'(x)$ | "f prime of x" | The derivative of $f$ at $x$ | [Derivatives §4](/course/theory/02-derivatives#_4-the-derivative) |
| $\frac{df}{dx}$, $\frac{dy}{dx}$ | "d f d x", "d y d x" | The derivative, emphasising the input being changed. One symbol, not a fraction. | [Derivatives §4](/course/theory/02-derivatives#other-notations) |
| $\frac{d}{dx}\,x^2$ | "d by d x of x squared" | Apply differentiation to an expression | [Derivatives §4](/course/theory/02-derivatives#other-notations) |
| $\approx$ | "approximately equals" | Close to, but not exactly equal | [Derivatives §6](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer) |

## Compositions, partial derivatives and gradients

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $f(g(x))$, $(f \circ g)(x)$ | "f of g of x" | Composition: $g$ runs first | [Chain Rule §1](/course/theory/03-the-chain-rule#_1-function-composition) |
| $\Delta x$ | "delta x" | A small change in $x$ | [Chain Rule §2](/course/theory/03-the-chain-rule#why-rates-multiply) |
| $\frac{dy}{du}\cdot\frac{du}{dx}$ | "d y d u times d u d x" | The chain rule in Leibniz notation | [Chain Rule §3](/course/theory/03-the-chain-rule#leibniz-notation) |
| $\frac{\partial f}{\partial x}$ | "partial f, partial x" | Derivative with the other inputs held fixed | [Partial Derivatives §3](/course/theory/04-partial-derivatives#definition) |
| $\mathbb{R}^n$ | "R n" | All lists of $n$ real numbers | [Partial Derivatives §1](/course/theory/04-partial-derivatives#_1-functions-of-several-inputs) |
| $\mathbf{v}$, $v_i$ | "v", "v i" | A vector and its component $i$ | [Gradients §1](/course/theory/05-gradients#vectors) |
| $\lVert\mathbf{v}\rVert$ | "norm of v" | Euclidean length in this lesson | [Gradients §1](/course/theory/05-gradients#vectors) |
| $\mathbf{a}\cdot\mathbf{b}$ | "a dot b" | Dot product | [Gradients §1](/course/theory/05-gradients#vectors) |
| $\nabla f$ | "grad f" | The gradient | [Gradients §2](/course/theory/05-gradients#the-gradient) |
| $\theta$ | "theta" | An angle | [Gradients §1](/course/theory/05-gradients#vectors) |
| $\eta$ | "eta" | The learning rate | [Gradients §6](/course/theory/05-gradients#gradient-descent) |
| $\mathbf{x}_k$ | "x k" | The point after $k$ steps | [Gradients §6](/course/theory/05-gradients#gradient-descent) |

## Numbers inside a computer

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $6.02 \times 10^{23}$, `6.02e23` | "six point oh two times ten to the twenty-three" | Scientific notation; `e` is the programming form | [Numbers §2](/course/theory/06-numbers-inside-a-computer#_2-scientific-notation-in-binary) |
| $2^{-52}$ | "two to the minus fifty-two" | $1 / 2^{52} \approx 2.2 \times 10^{-16}$ | [Numbers §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon) |
| $\varepsilon$ | "epsilon" | Machine epsilon: the spacing of `f64` just above 1 | [Numbers §4](/course/theory/06-numbers-inside-a-computer#_4-spacing-and-machine-epsilon) |
| $\sqrt[3]{\varepsilon}$ | "cube root of epsilon" | The number whose cube is $\varepsilon$; about $6 \times 10^{-6}$ | [Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is) |

## Part II notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $v_1, v_2, \dots$ | "v one, v two" | Steps of an evaluation trace | [AD §2](/course/part-2/theory/01-what-is-automatic-differentiation) |
| $\dot v$ | "v dot" | Tangent: derivative of $v$ with respect to the seeded input | [Forward mode](/course/part-2/theory/04-forward-mode-differentiation) |
| $\epsilon$, $\epsilon^2 = 0$ | "epsilon" | Dual unit; not machine epsilon $\varepsilon$ | [Dual numbers](/course/part-2/theory/04-forward-mode-differentiation#dual-numbers) |
| $\bar v$ | "v bar" | Adjoint: derivative of the output with respect to $v$ | [Reverse mode](/course/part-2/theory/05-reverse-mode-differentiation#adjoint) |
| $\eta$ | "eta" | Learning rate | [Backpropagation](/course/part-2/theory/07-backpropagation) |
| $p \leftarrow \dots$ | "p becomes" | Assignment | [Backpropagation](/course/part-2/theory/07-backpropagation) |
| $O(V + E)$ | "order V plus E" | An asymptotic upper bound proportional to the number of vertices plus edges | [Topological sorting](/course/part-2/theory/08-topological-sorting#dfs) |

## Part III notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $x \in \mathbb{R}$ | "x is in the reals" | $x$ is one real number | [Tensors §2](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#scalar) |
| $\mathbf{v} \in \mathbb{R}^n$ | "v in R n" | A vector of $n$ numbers | [Tensors §3](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#vector) |
| $A \in \mathbb{R}^{m \times n}$, $A_{ij}$ | "A in R m by n", "A i j" | A matrix; its element in row $i$, column $j$ | [Tensors §4](/course/part-3/theory/01-scalars-vectors-matrices-and-tensors#matrix) |
| $\prod_k d_k$ | "product over k of d k" | Multiply all $d_k$; 1 if there are none | [Shapes §2](/course/part-3/theory/02-tensor-shapes-and-dimensions#element-count) |
| $o + \sum_k i_k s_k$ | "o plus the sum of i k s k" | Storage position of an element | [Strides §3](/course/part-3/theory/03-memory-layout-and-strides#strides) |
| $A \odot B$ | "A Hadamard B" | Element-by-element product | [Element-wise §2](/course/part-3/theory/06-element-wise-operations#hadamard) |
| $\sum_i$ | "sum over i" | Add for every value of $i$ | [Reductions §1](/course/part-3/theory/07-reductions#reduction) |
| $AB$, $A^\top$ | "A B", "A transpose" | Matrix product; rows and columns exchanged | [Matrix Multiplication §3](/course/part-3/theory/08-matrix-multiplication#laws) |
| $O(n^3)$ | "order n cubed" | Work is bounded above by a constant times $n^3$ for sufficiently large $n$ | [Matrix Multiplication §5](/course/part-3/theory/08-matrix-multiplication#cost) |
| $\operatorname{fl}(\cdot)$, $u$ | "float of", "unit roundoff" | Computed in floating point; $u = \varepsilon/2$ | [Precision §1](/course/part-3/theory/09-numerical-precision-in-tensor-computing#_1-every-addition-rounds) |
| $\bar X$ | "X bar" | The gradient of the loss with respect to $X$ | [Tensor Differentiation §1](/course/part-3/theory/10-tensor-differentiation#gradient-shape) |

## Part IV notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $z$, $a=\phi(z)$ | "z", "a equals phi of z" | Pre-activation and activated output; $\phi$ is an activation function | [Neuron](/course/part-4/theory/01-what-is-a-neuron#activation) |
| $\theta$ | "theta" | All model parameters collectively; not the angle denoted by the same letter in Part I | [Parameters](/course/part-4/theory/02-weights-and-biases#parameters) |
| $B$, $I$, $O$ | "B", "I", "O" | Batch size, input width and output width | [Layer shapes](/course/part-4/theory/02-weights-and-biases#shapes) |
| $\sigma(z)$ | "sigma of z" | Sigmoid function, $1/(1+e^{-z})$ | [Activations](/course/part-4/theory/03-activation-functions#saturation) |
| $p_{rj}$, $y_r$, $q_{rj}$ | "p r j", "y r", "q r j" | Class probability, target class index and one-hot target entry | [Cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) |
| $\operatorname{argmax}_j z_j$ | "arg max over j of z j" | Index of a largest class score, with a declared tie policy | [Scores](/course/part-4/theory/05-loss-functions#softmax) |
| $v$, $\mu$ | "v", "mu" | SGD velocity and momentum coefficient; Adam uses $v$ for squared-gradient state instead | [Momentum](/course/part-4/theory/06-optimizers#momentum) |
| $\beta_1$, $\beta_2$, $\widehat m_t$, $\widehat v_t$ | "beta one", "beta two", "m hat t", "v hat t" | Adam forgetting factors and bias-corrected moments | [Adam](/course/part-4/theory/06-optimizers#adam) |
| $\lambda$ | "lambda" | Non-negative squared-weight penalty strength | [Weight decay](/course/part-4/theory/08-overfitting-and-regularization#weight-decay) |
| $\mathbb E[U]$, $\operatorname{Var}(U)$ | "expectation of U", "variance of U" | Probability-weighted mean and mean squared deviation | [Initialization](/course/part-4/theory/09-weight-initialization#variance) |
| $U\sim\mathcal N(0,s^2)$ | "U distributed as normal zero, s squared" | Normal samples with mean zero, variance $s^2$ and standard deviation $s$ | [Initialization](/course/part-4/theory/09-weight-initialization#variance) |

## Part V notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $Q/t$, $N/t$ | "Q over t", "N over t" | Bytes per second or elements per second, with the traffic boundary declared | [Bandwidth](/course/part-5/theory/04-memory-bandwidth#bandwidth) |
| $I=F/Q$ | "I equals F over Q" | Arithmetic intensity: flops divided by transferred bytes | [Intensity](/course/part-5/theory/04-memory-bandwidth#intensity) |
| $R\le\min(P,BI)$ | "R is at most the minimum of P and B I" | Conditional arithmetic-rate ceiling from compute rate P, bandwidth B and intensity I | [Ceilings](/course/part-5/theory/04-memory-bandwidth#model) |
| $S_P=T_1/T_P$, $E_P=S_P/P$ | "S P", "E P" | Fixed-workload speedup and speedup per worker | [Speedup](/course/part-5/theory/06-parallelism-vs-concurrency#speedup) |
| $s+(1-s)/P$ | "s plus one minus s over P" | Ideal normalized time with serial fraction s and P workers; ignores overhead | [Serial fraction](/course/part-5/theory/06-parallelism-vs-concurrency#speedup) |
| $\lfloor N/P\rfloor$, $\lceil N/P\rceil$ | "floor N over P", "ceiling N over P" | Integer quotient rounded down or up | [Partitions](/course/part-5/theory/08-work-partitioning#partitions) |
| $N\bmod P$ | "N modulo P" | Remainder after division by P | [Partitions](/course/part-5/theory/08-work-partitioning#partitions) |
| $[a,b)$ | "a inclusive to b exclusive" | Half-open interval; positions a through b−1 | [Partition inspection](/course/part-5/theory/08-work-partitioning#inspect) |
| $C\leftarrow\alpha\operatorname{op}(A)\operatorname{op}(B)+\beta C$ | "C becomes alpha op A op B plus beta C" | GEMM operation; op selects original or transposed matrix | [BLAS](/course/part-5/theory/11-blas#blas-levels) |

## Part VI notation

| Symbol or expression | Meaning in Part VI | Lesson |
| --- | --- | --- |
| $s$, $g$, $i$ | Invocations per workgroup, workgroup index, invocation index in the grid | [Threads and Thread Blocks](/course/part-6/theory/03-threads-and-thread-blocks#invocation-ids) |
| $m$, $k$, $n$ | Rows of the left matrix, common dimension, columns of the right matrix | [GPU Matrix Multiplication](/course/part-6/theory/08-gpu-matrix-multiplication#matrix-indices) |
| $a$, $b$ as bounds | Conservative bounds on absolute input magnitudes (carried estimates, not necessarily the actual maxima), used to bound intermediate shader arithmetic | [GPU Kernels](/course/part-6/theory/06-gpu-kernels#range-validation) |
| $q_0$, $q_1$, $p$ | Two device timestamp readings and the nanoseconds represented by one tick | [GPU Profiling](/course/part-6/theory/10-gpu-profiling#timestamps) |

## Part VII notation

| Symbol or expression | Meaning in Part VII | Lesson |
| --- | --- | --- |
| $A$, $B$, $G$ | Matmul's left and right inputs and the gradient arriving at its output | [Execution Engines](/course/part-7/theory/01-execution-engines#cpu-training-dispatch) |
| $u_i$ | Number of operand references to the value at node $i$ | [Graph Optimization](/course/part-7/theory/03-graph-optimization#use-counts) |
| $T_\mathrm{seq}/T_\mathrm{par}$ | Sequential training time divided by parallel training time for the same workload | [Kernel Selection](/course/part-7/theory/06-kernel-selection#training-performance) |
| $\lvert g-r\rvert\le a+b\lvert r\rvert$ | Comparison of a finite GPU value with the CPU reference using absolute and relative allowances | [Mixed Precision](/course/part-7/theory/07-mixed-precision#gpu-tolerance) |

## Part VIII notation

| Symbol or expression | Meaning in Part VIII | Lesson |
| --- | --- | --- |
| $H_{ij}$, $H(x)v$ | Derivative of gradient component $i$ with respect to coordinate $j$, and the directional derivative of the gradient along $v$ | [Higher-Order Differentiation](/course/part-8/advanced-theory/higher-order-differentiation#hessian-vector-product) |
| $q$, $s$, $z$, $\hat x$ | Integer code, positive quantization scale, zero point and reconstructed value | [Quantization](/course/part-8/advanced-theory/quantization#affine-encoding) |
| $8mn$, $12k+4(m+1)$ | Dense and CSR array bytes for $m$ rows, $n$ columns and $k$ stored entries under the stated widths | [Sparse Tensors](/course/part-8/advanced-theory/sparse-tensors#csr-example) |
| $NT_d$, $C+NT_c$ | Totals after $N$ direct and prepared calls, including one-time preparation $C$ only on the second path | [Graph Compilation](/course/part-8/advanced-theory/graph-compilation#specialization) |
| $n_r$, $g_r$, $\sum_r n_r g_r/\sum_r n_r$ | Rank $r$'s example count and mean gradient, and their sample-weighted global mean | [Distributed Training](/course/part-8/advanced-theory/distributed-training#weighted-gradients) |

## Part IX notation

Part X reuses several of these letters with other meanings. Each row says which meaning applies. Part IX writes "filter" rather than "kernel", because the course already uses kernel for a compute routine.

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $H$, $W$, $C$ | "H, W, C" | Image height (rows), width (columns) and number of channels; an image holds $C \cdot H \cdot W$ numbers | [Images as Tensors §1](/course/part-9/theory/01-images-as-tensors#pixels) |
| $(y, x)$ | "y, x" | The pixel in row $y$ and column $x$, both counted from 0 at the top left | [Images as Tensors §1](/course/part-9/theory/01-images-as-tensors#pixels) |
| $B$ | "B" | Number of images in a batch, stored as a `[B, C·H·W]` matrix, one image per row | [Images as Tensors §2](/course/part-9/theory/01-images-as-tensors#layout) |
| $c \cdot HW + y \cdot W + x$ | "c times H W plus y times W plus x" | Position of pixel $(y, x)$ of channel $c$ within a row, in channels-first order | [Images as Tensors §2](/course/part-9/theory/01-images-as-tensors#layout) |
| $X[y, x]$, $K[d_y, d_x]$, $b$ | "X at y, x", "K at d-y, d-x", "b" | A pixel; the weight in row $d_y$ and column $d_x$ of a $k \times k$ filter; the bias | [Convolution §2](/course/part-9/theory/02-convolution#formula) |
| $k$ | "k" | Side of the square filter (window) | [Convolution §2](/course/part-9/theory/02-convolution#formula) |
| $(o_y, o_x)$, $Y[o_y, o_x]$ | "o-y, o-x", "Y at o-y, o-x" | An output position and the feature-map value computed there | [Convolution §2](/course/part-9/theory/02-convolution#formula) |
| $s$ | "s" | Convolution stride: the step between neighbouring window positions. Deriva's code calls it `step`; it is not Part III's tensor stride | [Convolution §6](/course/part-9/theory/02-convolution#conv-stride) |
| $p$ | "p" | Zero padding: rows and columns of zeros added on each side before sliding | [Convolution §5](/course/part-9/theory/02-convolution#padding) |
| $X * K$ | "X convolved with K" | Convolution of signal processing, which flips the filter; deep-learning libraries compute cross-correlation instead | [Convolution §3](/course/part-9/theory/02-convolution#flip) |
| $O = \left\lfloor \frac{N + 2p - k}{s} \right\rfloor + 1$ | "O equals the floor of N plus 2p minus k, over s, plus one" | Number of window positions along an axis of $N$ pixels, provided $k \le N + 2p$ | [Convolution §4](/course/part-9/theory/02-convolution#output-size) |
| $r$, $j$ | "r", "j" | Receptive-field side and the input distance between neighbouring outputs; a layer updates them by $r \leftarrow r + (k - 1)j$, $j \leftarrow js$ | [Convolution §7](/course/part-9/theory/02-convolution#receptive-field) |
| $K[c, d_y, d_x]$ | "K at c, d-y, d-x" | Filter weight for input channel $c$ at window entry $(d_y, d_x)$ | [Channels §1](/course/part-9/theory/03-channels-filters-and-sharing#channels-in) |
| $F$ | "F" | Number of filters, and so of output channels; the weights form a $[C k^2, F]$ matrix | [Channels §2](/course/part-9/theory/03-channels-filters-and-sharing#filters-out) |
| $(C k^2 + 1) F$ | "C k squared plus one, times F" | Parameters of a convolution layer, independent of the image size | [Channels §3](/course/part-9/theory/03-channels-filters-and-sharing#parameter-count) |
| $T$ (Part IX), $f(TX) = T'f(X)$ | "T", "f of T X equals T prime f of X" | $T$ shifts an image by $(a, b)$; the equation is translation equivariance | [Channels §5](/course/part-9/theory/03-channels-filters-and-sharing#equivariance) |
| $f(TX) = f(X)$ | "f of T X equals f of X" | Translation invariance: shifting the input leaves the output unchanged | [Channels §6](/course/part-9/theory/03-channels-filters-and-sharing#invariance) |
| $S$ (Part IX) | "S" | Selection matrix, `[HW, P k²]`: one row per pixel, one column per window entry per position, a single 1 in each column, or none for padding | [Convolution as Matrix Multiplication §2](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection) |
| $P$ (Part IX), $O_W$, $q$ | "P", "O W", "q" | Number of window positions (the output size), output width, and position index $q = o_y O_W + o_x$ | [Convolution as Matrix Multiplication §2](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection) |
| $A$ (Part IX) | "A" | Average-pooling matrix, `[HW, P]`, with $A_{iq} = 1/k^2$ when pixel $i$ lies in window $q$ | [Convolution as Matrix Multiplication §5](/course/part-9/theory/04-convolution-as-matrix-multiplication#pool-matrix) |
| $P = XS$, $R$, $G$ | "P equals X S", "R", "G" | The patches, the regrouped patches (one patch across all channels per row), and $\partial L / \partial Y$, the gradient arriving at the output | [Backpropagation Through Convolution §1](/course/part-9/theory/05-backpropagation-through-convolution#three-rules) |
| $\operatorname{regroup}$, $\operatorname{regroup}^{-1}$ | "regroup", "regroup inverse" | The reshape–transpose–reshape that turns patches into rows, and its reverse in the backward pass | [Backpropagation Through Convolution §1](/course/part-9/theory/05-backpropagation-through-convolution#three-rules) |
| $\mathbf{1} b$ | "one b" | The bias added to every row | [Backpropagation Through Convolution §1](/course/part-9/theory/05-backpropagation-through-convolution#three-rules) |
| $S^\top$ | "S transpose" | Sends each patch-entry gradient back to its pixel and adds them: a scatter with addition | [Backpropagation Through Convolution §3](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection) |

## Part X notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $x_0, \dots, x_{T-1}$, $T$, $t$ | "x zero to x T minus one", "T", "t" | A sequence, its length, and a position in it (counted from 0) | [Sequences and Tokens §1](/course/part-10/theory/01-sequences-and-tokens#sequence) |
| $V$ (vocabulary) | "V" | Vocabulary size; token ids run from $0$ to $V - 1$ | [Sequences and Tokens §2](/course/part-10/theory/01-sequences-and-tokens#tokens) |
| $P(x_{t+1} \mid x_0, \dots, x_t)$ | "the probability of x t plus one given x zero to x t" | What a language model computes at position $t$; the bar means "given" | [Sequences and Tokens §4](/course/part-10/theory/01-sequences-and-tokens#next-token) |
| $E$, $E_i$, $d$ | "E", "E i", "d" | Embedding table of shape $[V, d]$, its row for token $i$, and the embedding (model) width | [Embeddings §1](/course/part-10/theory/02-embeddings#from-names) |
| $e_i$, $X$ (chooser) | "e i", "X" | One-hot row for token $i$; the $[T, V]$ matrix of one-hot rows, so that $XE$ is the $[T, d]$ matrix of embeddings | [Embeddings §2](/course/part-10/theory/02-embeddings#one-hot-product) |
| $X^{\mathsf T} G$ | "X transpose G" | Gradient of the embedding table: row $i$ sums the incoming gradient rows at the positions holding token $i$ | [Embeddings §3](/course/part-10/theory/02-embeddings#gradient) |
| $Q$, $K$, $V$ (Part X) | "Q, K, V" | Queries, keys and values, each $[T, d_k]$ | [Attention §2](/course/part-10/theory/03-attention#qkv) |
| $W_Q$, $W_K$, $W_V$, $d_k$ | "W Q, W K, W V", "d k" | The three learned $[d, d_k]$ projections, and the head width | [Attention §2](/course/part-10/theory/03-attention#qkv) |
| $S = QK^{\mathsf T} / \sqrt{d_k}$ (Part X) | "S equals Q K transpose over root d k" | The $[T, T]$ score matrix; row $i$ holds query $i$'s scores against every key | [Attention §2](/course/part-10/theory/03-attention#qkv) |
| $\sqrt{d_k}$ | "root d k" | Standard deviation of a dot product of $d_k$ independent unit-variance terms; dividing by it brings the variance of the scores back to 1 | [Attention §3](/course/part-10/theory/03-attention#scaling) |
| $A$ (Part X), $\operatorname{softmax}$ | "A", "soft-max" | Attention weights $A_{ij} = e^{S_{ij}} / \sum_m e^{S_{im}}$: rows positive and summing to 1 | [Attention §4](/course/part-10/theory/03-attention#formula) |
| $\operatorname{Attention}(Q, K, V)$ | "attention of Q, K, V" | $\operatorname{softmax}(QK^{\mathsf T} / \sqrt{d_k})\,V$, scaled dot-product attention | [Attention §4](/course/part-10/theory/03-attention#formula) |
| $h$, $H^{(m)}$, $W_O$, $W_O^{(m)}$ | "h", "H m", "W O", "W O m" | Number of heads, the output of head $m$, the output projection, and its block of $d/h$ rows for head $m$ | [Attention §5](/course/part-10/theory/03-attention#multi-head) |
| $c$, $m_i$ | "c", "m i" | A shift added to every score of a row; the maximum of row $i$ over allowed entries, used as a constant shift | [Softmax Stability and Masking §1](/course/part-10/theory/04-softmax-stability-and-masking#shift), [§5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods) |
| $\delta_{ij}$ | "delta i j" | 1 if $i = j$, 0 otherwise | [Softmax Stability and Masking §3](/course/part-10/theory/04-softmax-stability-and-masking#softmax-gradient) |
| $M$, $M_{ij}$ | "M", "M i j" | A $[T, T]$ mask of zeros and ones; $M_{ij} = 1$ means position $i$ may look at position $j$. The causal mask allows $j \le i$ | [Softmax Stability and Masking §4](/course/part-10/theory/04-softmax-stability-and-masking#causal-mask) |
| $P$ (Part X) | "P" | The $[T, d]$ position code (positional encoding) added to the embeddings | [Positional Information §1](/course/part-10/theory/05-positional-information#where) |
| $T_{\max}$ | "T max" | The longest position a learned position table has a row for | [Positional Information §2](/course/part-10/theory/05-positional-information#learned) |
| $\mathrm{PE}(p)_{2i}$, $\mathrm{PE}(p)_{2i+1}$, $\omega_i$ | "P E of p, entry 2i", "omega i" | Sinusoidal code of position $p$: $\sin(\omega_i p)$ and $\cos(\omega_i p)$, with frequency $\omega_i = 10000^{-2i/d}$ | [Positional Information §3](/course/part-10/theory/05-positional-information#sinusoidal) |
| $\mathrm{PE}(p) \cdot \mathrm{PE}(p + k) = \sum_i \cos(\omega_i k)$ | "P E of p dot P E of p plus k" | The similarity of two codes depends only on the offset $k$ | [Positional Information §4](/course/part-10/theory/05-positional-information#offsets) |
| $\operatorname{LN}$, $\operatorname{MultiHead}$ | "L N", "multi-head" | Layer normalization and multi-head attention, the parts of the block $H = X + \operatorname{MultiHead}(\operatorname{LN}_1(X))$, $Y = H + \operatorname{MLP}(\operatorname{LN}_2(H))$ | [The Transformer Block §1](/course/part-10/theory/06-the-transformer-block#block) |
| $y = x + f(x)$ | "y equals x plus f of x" | A residual connection around a sub-layer $f$ | [The Transformer Block §2](/course/part-10/theory/06-the-transformer-block#residual) |
| $\mu$, $\sigma^2$, $\varepsilon$ | "mu", "sigma squared", "epsilon" | A row's mean, its variance (dividing by $d$), and a small positive constant ($10^{-5}$ here) | [The Transformer Block §3](/course/part-10/theory/06-the-transformer-block#layer-norm) |
| $\gamma$, $\beta$ | "gamma", "beta" | Layer normalization's learned per-column gain and shift, both $[d]$ | [The Transformer Block §3](/course/part-10/theory/06-the-transformer-block#layer-norm) |
| $\exp(-\tfrac12 \ln(v + \varepsilon))$ | "exp of minus a half log of v plus epsilon" | $1 / \sqrt{v + \varepsilon}$, built from operations `Var` already has | [The Transformer Block §4](/course/part-10/theory/06-the-transformer-block#sqrt) |
| $\text{hidden}$, $n$ | "hidden", "n" | Width of the position-wise MLP, $\operatorname{relu}(ZW_1 + b_1)W_2 + b_2$; the cost table writes it $n$ | [The Transformer Block §5](/course/part-10/theory/06-the-transformer-block#mlp) |
| $Z$, $y_t$, $p_t$ | "Z", "y t", "p t" | The $[T, V]$ logits, the target at position $t$, and $\operatorname{softmax}(Z_t)$ | [Training Language Models §1](/course/part-10/theory/07-training-language-models#loss) |
| $L = -\frac1T \sum_t \ln p_t(y_t)$ | "L equals minus one over T times the sum of log p t of y t" | Cross-entropy of one window, averaged over positions | [Training Language Models §1](/course/part-10/theory/07-training-language-models#loss) |
| $k$ (k-back) | "k" | In the k-back task, the target at position $t$ is the token $k$ places back | [Training Language Models §1](/course/part-10/theory/07-training-language-models#loss) |
| $\operatorname{PPL} = e^{L}$ | "perplexity equals e to the L" | Perplexity: an effective number of equally likely choices; uniform guessing over $V$ tokens gives exactly $V$ | [Training Language Models §3](/course/part-10/theory/07-training-language-models#perplexity) |
| $\alpha$ | "alpha" | Number added to every count of a smoothed counting baseline (add-one uses 1) | [Training Language Models §3](/course/part-10/theory/07-training-language-models#perplexity) |
| $C$ (Part X) | "C" | Context window: the number of last tokens fed to the model during generation (32 here) | [Training Language Models §5](/course/part-10/theory/07-training-language-models#generation) |
| $\tau$, $\operatorname{softmax}(z / \tau)$ | "tau", "soft-max of z over tau" | Sampling temperature: below 1 sharpens the distribution towards greedy, above 1 flattens it towards uniform | [Training Language Models §5](/course/part-10/theory/07-training-language-models#generation) |

## Part XI notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| MAJOR.MINOR.PATCH | "major, minor, patch" | A semantic version; Cargo treats the left-most non-zero part as major | [Crates, Workspaces and API Surfaces §6](/course/part-11/theory/01-crates-workspaces-and-api-surfaces#semver) |
| `2>&1`, `> file` | "two to one", "to file" | Shell redirections of standard error and standard output, applied left to right | [Command-Line Programs §4](/course/part-11/theory/02-command-line-programs#streams) |
| `$?` | "dollar question mark" | The exit status of the last command in a POSIX shell | [Command-Line Programs §3](/course/part-11/theory/02-command-line-programs#exit-status) |
| `DRVAIO\0\0` | "D R V A I O, two zero bytes" | The magic number of Deriva model files | [File Formats and Versioning §1](/course/part-11/theory/03-file-formats-and-versioning#self-describing) |
| $4d^2 + 4d + 2dh + h + d$ | | Parameter numbers in one transformer block of width $d$ and MLP size $h$ | [Saving and Loading Models, step 8](/course/part-11/implementation/02-saving-and-loading-models#l2-text) |
| $(x - \mu)/\sigma$ | "x minus mu over sigma" | Standardization with the *training* mean and deviation, stored in a tabular model file | [Loading and Validating Data §6](/course/part-11/theory/04-loading-and-validating-data#statistics-travel) |

## Part XII notation

| Symbol | Read as | Meaning | Introduced in |
| --- | --- | --- | --- |
| $\eta_t = \eta_0 f(t)$ | "eta t equals eta zero times f of t" | The learning rate at update $t$ (counted from 0), as a multiplier of the base rate | [Learning-Rate Schedules §1](/course/part-12/theory/02-learning-rate-schedules#t2-why) |
| $\lfloor t/s\rfloor$ | "floor of t over s" | The whole number of completed blocks of $s$ steps | [Learning-Rate Schedules §2](/course/part-12/theory/02-learning-rate-schedules#t2-formulas) |
| $\lVert g\rVert$ | "norm of g" | The global gradient norm, over every element of every parameter's gradient | [Exploding Gradients and Clipping §2](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm) |
| $g\cdot\min(1, c/\lVert g\rVert)$ | "g times the smaller of 1 and c over the norm" | Clipping by norm with limit $c$ | [Exploding Gradients and Clipping §2](/course/part-12/theory/03-exploding-gradients-and-clipping#t3-global-norm) |
| $\mathbb{E}[\cdot]$ | "expected value of" | The average over the randomness, here over dropout masks | [Dropout and Training Modes §2](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted) |
| $m_i \in \{0, 1\}$, $1/(1-p)$ | "mask i", "one over one minus p" | A dropout mask element and the inverted-dropout scale | [Dropout and Training Modes §2](/course/part-12/theory/04-dropout-and-training-modes#t4-inverted) |
| $\mu_j, \sigma_j^2$ | "mu j, sigma j squared" | A column's mean and variance over the batch, in batch normalization | [Batch Normalization §2](/course/part-12/theory/05-batch-normalization#t5-formula) |
| $\hat\mu_j, \hat\sigma^2_j$ | "mu hat, sigma hat squared" | Running statistics, used in evaluation | [Batch Normalization §4](/course/part-12/theory/05-batch-normalization#t5-running) |
| $B/(B-1)$ | "B over B minus one" | Bessel's correction | [Batch Normalization §4](/course/part-12/theory/05-batch-normalization#t5-running) |
| $i\cdot C + y_i$ | "i times C plus y i" | The flat position of row $i$'s label entry in a $[B, C]$ matrix | [Square Roots, Maxima and Gathers §5](/course/part-12/theory/01-square-roots-maxima-and-gathers#t1-pick) |

## Reading tips

- Mathematicians use single letters for brevity. Programmers would write `step` where maths writes $h$. Translating each symbol into words is the fastest way to read a formula.
- When a formula looks dense, evaluate it with small numbers by hand, as the lessons' worked examples do.
