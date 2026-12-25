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

## Reading tips

- Mathematicians use single letters for brevity. Programmers would write `step` where maths writes $h$. Translating each symbol into words is the fastest way to read a formula.
- When a formula looks dense, evaluate it with small numbers by hand, as the lessons' worked examples do.
