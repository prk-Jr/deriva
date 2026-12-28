---
track: theory
lesson: Part X · Theory lesson 2
status: available
prerequisites:
  - text: Sequences and Tokens
    link: /course/part-10/theory/01-sequences-and-tokens
  - text: Matrix Multiplication
    link: /course/part-3/theory/08-matrix-multiplication
  - text: Weights and Biases
    link: /course/part-4/theory/02-weights-and-biases
companions:
  - text: Tokens, Embeddings and Positions
    link: /course/part-10/implementation/01-tokens-and-embeddings
---

# Embeddings

<LessonMeta />

A token id is a name. A network needs a vector of real numbers it can multiply, add and differentiate. An **embedding** is the bridge: a learned table with one row of $d$ numbers per token. This lesson shows that looking up a row is a matrix product with a one-hot matrix, which is why Deriva can build embeddings from the tensor operations of Part III without a new differentiable operation, and what the gradient of a lookup looks like.

## Learning objectives

- Define embedding, embedding table and embedding width, with shapes.
- Show that a one-hot row times a matrix selects one row, and that a one-hot matrix selects several.
- Derive the gradient of the table: rows of used tokens receive the sum of their positions' gradients, other rows receive zero.
- Compare the one-hot product with a direct row lookup (a "gather") and explain why the course uses the product.
- Explain what an embedding is *not*: a fixed code, or a meaning assigned by hand.

## 1. From names to vectors {#from-names}

An **embedding table** $E$ is a matrix of shape $[V, d]$: one row per token of the vocabulary, $d$ numbers per row. $d$ is the **embedding width** (or model width). The **embedding** of token $i$ is row $i$, written $E_i$. For a sequence of token ids $x_0,\dots,x_{T-1}$ the embedding layer returns the $[T, d]$ matrix whose row $t$ is $E_{x_t}$.

The numbers in $E$ are **parameters**, exactly like the weights of a linear layer ([Weights and Biases](/course/part-4/theory/02-weights-and-biases#parameters)). They start random and training adjusts them. Nothing tells the network in advance that `a` and `e` are both vowels; if treating them alike lowers the loss, gradient descent moves their rows closer together.

Why not use the one-hot vector itself as the input? It *is* a valid input: a $[T, V]$ matrix with a single 1 per row. But its width is $V$, every pair of tokens is equally far apart, and the next layer's first matrix multiplication would do the same thing as an embedding anyway. That is the next section.

## 2. A lookup is a product with a one-hot matrix {#one-hot-product}

Recall [one-hot encoding](/course/part-4/theory/05-loss-functions#cross-entropy): class $i$ among $V$ becomes the row vector $e_i$ with a 1 in column $i$ and zeros elsewhere. Multiply it by $E$:

$$(e_i E)_j=\sum_{k=0}^{V-1}(e_i)_k\,E_{kj}=E_{ij}.$$

Every term of the sum is zero except $k=i$, so the product is exactly row $i$ of $E$. Stack one one-hot row per position into a $[T, V]$ matrix $X$ (the **chooser**); then $XE$ is the $[T,d]$ matrix of embeddings. A worked case with $V=3$, $d=2$:

$$\underbrace{\begin{bmatrix}0&0&1\\1&0&0\\0&0&1\end{bmatrix}}_{X:\ \text{tokens }2,0,2}
\underbrace{\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}}_{E}
=\begin{bmatrix}5&6\\1&2\\5&6\end{bmatrix}.$$

So an embedding layer is a [linear layer](/course/part-3/theory/08-matrix-multiplication#linear-layer) with no bias whose input is one-hot. The same trick selects *any* rows of *any* matrix, which the implementation uses three times: for token embeddings, for scoring only some positions of the logits ([Implementation lesson 4](../implementation/04-transformer-and-k-back-task)), and for the scored logits of the [learned-positions experiment](../practice/experiments#learned-positions). The function is called `select_rows`.

## 3. The gradient of a lookup {#gradient}

Let $G=\partial L/\partial(XE)$, the $[T,d]$ gradient arriving at the embeddings. The [gradient of a matrix product](/course/part-3/theory/08-matrix-multiplication#gradients) with respect to its right factor is

$$\frac{\partial L}{\partial E}=X^{\mathsf T}G.$$

$X^{\mathsf T}$ has shape $[V,T]$; its row $i$ has a 1 at every position where token $i$ occurs. So row $i$ of the table's gradient is the **sum of the rows of $G$ at the positions holding token $i$**, and the rows of tokens that do not occur are exactly zero.

This is [shared use means summed gradients](/course/part-4/theory/02-weights-and-biases#batch-gradients) again, now at the level of rows: a token used three times collects three contributions. For `to be or not to be` with $L=\sum$ of all embedding entries, $G$ is all ones and the first column of the table's gradient counts how often each token occurs: `[5, 2, 2, 1, 4, 1, 3]` for space, `b`, `e`, `n`, `o`, `r`, `t`. [Implementation lesson 1](../implementation/01-tokens-and-embeddings#step-run) prints exactly this.

Because unused rows get zero gradient, a token that never appears in the training text keeps its random initial row forever. With Adam, a zero gradient also leaves the moment estimates decaying towards zero, so the row does not move. A language model trained on one text knows nothing useful about characters it never saw.

## 4. The cost, and why the course accepts it {#cost}

The product $XE$ costs $T\cdot V\cdot d$ multiply-adds, almost all of them multiplications by zero. A direct **gather**, copying row $x_t$ of $E$ for each $t$, costs $T\cdot d$ copies, and its backward pass adds each row of $G$ into row $x_t$ of the gradient (a "scatter-add").

Real frameworks implement embeddings as gather and scatter-add. Deriva's `Var` does not have them: Part III's autograd records element-wise operations, reductions, reshapes, transposes and the matrix product, and this part is written under the decision to add **no new differentiable operation** ([decision record](#decision)). With $V=60$, $d=32$ and $T=32$, the product is $61{,}440$ multiply-adds per sequence, against $327{,}680$ for the one transformer block of that model ([counted in Theory lesson 7](./07-training-language-models#cost)): noticeable, not dominant. Correctness comes free: the gradient above is just the existing matmul rule, already gradient-checked in Part III.

If you later want speed, a gather `Op` with a scatter-add backward is a self-contained addition to `backward.rs`, and the one-hot version remains the reference to test it against.

## 5. What the width means {#width}

$d$ is a choice, a **hyperparameter**. Wider rows can separate more tokens in more ways, but cost more in every layer that follows (most layers scale with $d^2$). With 60 characters, $d=32$ is enough to give every character its own direction with room to spare; real language models use widths in the hundreds or thousands for vocabularies of tens of thousands.

Do not read individual columns as named features ("column 3 means vowel"). Training only constrains what the rows do *after* the following layers multiply them; rotating all rows by the same orthogonal matrix and undoing the rotation in the next layer gives the same outputs. Only relations between rows (their dot products, their distances) can carry meaning, and only what the training text made useful.

Initialization matters in the usual way ([Weight Initialization](/course/part-4/theory/09-weight-initialization#variance)). The implementation draws rows from a normal distribution with standard deviation 1, because the next operation is a [layer normalization](./06-the-transformer-block#layer-norm) that rescales each row anyway, and because the fixed position codes of [Theory lesson 5](./05-positional-information) have entries of size about 1: neither should drown the other at the start.

## Decision: no new differentiable operations {#decision}

Every Part X computation is composed from operations `Var` already has. Embeddings use a one-hot product instead of a gather, the softmax shift is a constant computed from the values, the square root of layer normalization is $\exp(\tfrac12\ln v)$, and multi-head attention adds projected heads instead of concatenating them. This keeps Part III's tested backward rules as the only differentiation code, makes every new layer gradient-checkable against finite differences with nothing new to trust, and keeps `deriva-tensor` and `deriva-nn` unchanged. The costs, each measured or bounded in its lesson, are extra multiplications by zero and a few extra graph nodes.

## Key ideas {#key-ideas}

- An embedding table $E$ of shape $[V,d]$ holds one learned row per token; the embedding layer turns $T$ ids into a $[T,d]$ matrix.
- A one-hot row times $E$ selects one row; a $[T,V]$ one-hot chooser selects $T$ rows. An embedding is a bias-free linear layer on one-hot input.
- The table's gradient is $X^{\mathsf T}G$: each used token's row receives the sum of its positions' gradients, and unused rows receive zero.
- The one-hot product costs $TVd$ multiply-adds instead of $Td$ copies; the course accepts this to avoid a new differentiable operation, and every Part X layer is built from existing `Var` operations.
- Individual embedding columns have no fixed meaning; only the relations between rows that training made useful do.

## Common misconceptions

- **"Embeddings are a fixed code, like ASCII."** They are parameters, learned from the loss like any weight.
- **"Similar characters start with similar rows."** They start random. Any similarity is produced by training, and only if it helped.
- **"An unused token's row is reset or zeroed."** Its gradient is zero, so it simply never changes from its random start.
- **"The one-hot product is wrong because it is slow."** It computes exactly the lookup and exactly its gradient; it is slower, by a measurable and here small amount.

## Knowledge check

**Conceptual.** Why is an embedding layer the same as a linear layer without bias applied to one-hot rows?

**Mathematical.** $E=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}$, tokens $[1,1,0]$, and the gradient arriving at the embeddings is $G=\begin{bmatrix}1&0\\0&1\\2&2\end{bmatrix}$. Give the embedding output and $\partial L/\partial E$.

**Programming.** `select_rows` builds its chooser with `one_hot(rows, count)`. Which error does it return for a row id equal to `count`, and where does that check live?

**Investigation.** In the [example](../implementation/01-tokens-and-embeddings#step-run), change the loss from the sum to the sum of squares. Predict the new table gradient for the space character before running.

::: details Answers

Each one-hot row has a single 1, so the product picks one row of the weight matrix, which is what a lookup does. Output: rows 1, 1, 0 of $E$, that is $\begin{bmatrix}3&4\\3&4\\1&2\end{bmatrix}$. Gradient: row 0 gets row 2 of $G$, $[2,2]$; row 1 gets rows 0 and 1 summed, $[1,1]$; row 2 gets $[0,0]$. A row id of `count` gives `NnError::LabelOutOfRange`, raised by `deriva_nn::loss::one_hot` from Part IV. With the sum of squares the gradient is $2\times$ the embedding values summed over uses: the space (row 0, values $[0,0]$) still gets $[0,0]$.
:::

## Completion criteria

- [ ] I can write the shapes of $E$, the chooser and the output.
- [ ] I can show by the sum formula that a one-hot product selects a row.
- [ ] I can compute the table gradient for repeated tokens by hand.
- [ ] I can state what the one-hot approach costs and why the course accepts it.

## Next

[Attention](./03-attention) lets each position look at the others. [Tokens, Embeddings and Positions](../implementation/01-tokens-and-embeddings) implements `select_rows` and the embedding layer.

New terms from this lesson: [embedding](/glossary/d-f#embedding), [embedding table](/glossary/d-f#embedding-table), [embedding width](/glossary/d-f#embedding-width), [gather](/glossary/g-m#gather).
