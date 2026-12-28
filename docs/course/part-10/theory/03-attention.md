---
track: theory
lesson: Part X · Theory lesson 3
status: available
prerequisites:
  - text: Embeddings
    link: /course/part-10/theory/02-embeddings
  - text: Matrix Multiplication
    link: /course/part-3/theory/08-matrix-multiplication
  - text: Loss Functions
    link: /course/part-4/theory/05-loss-functions
companions:
  - text: Scaled Dot-Product Attention
    link: /course/part-10/implementation/02-scaled-dot-product-attention
---

# Attention

<LessonMeta />

After embedding, a sequence is a $[T,d]$ matrix: one row per position, and so far each row knows only its own token. **Attention** is the layer that lets every position gather information from the others. It works like a lookup in a dictionary, except that instead of finding one exact key it takes a weighted average over all entries, with weights computed from how well each entry matches. Everything in it is a matrix product, a scaling or a softmax, so it is differentiable with the operations you already have.

## Learning objectives

- Explain attention as a soft lookup: queries, keys, values and attention weights.
- Write scaled dot-product attention in matrix form and give every shape.
- Derive why scores are divided by $\sqrt{d_k}$.
- Compute a small attention output by hand.
- Explain multi-head attention and why adding projected heads equals concatenating them.
- State what attention cannot see on its own: the order of positions.

## 1. A soft lookup {#soft-lookup}

A dictionary lookup takes a **query**, compares it with every stored **key**, and returns the **value** stored under the key that matches. In Rust, `HashMap::get(&query)` returns one value or none.

Make that soft. Let every key match a little: give key $j$ a **score** saying how well it matches the query, turn the scores into positive **weights** that sum to 1, and return the weighted average of all values. If one score is much larger than the rest, its weight is close to 1 and the answer is close to that one value, as in a hard lookup. If scores are equal, the answer is the plain average. Because the weights are a smooth function of the scores, the whole lookup can be differentiated, and gradient descent can learn *what* to look for.

In **self-attention** every position of the sequence is at the same time a query ("what am I looking for?"), a key ("what do I contain, for others to match?") and a value ("what do I hand over if chosen?"). Row $t$ of the output is position $t$'s answer: a mixture of the values of the positions it attended to.

## 2. Queries, keys and values from the input {#qkv}

A position's embedding is one vector, but it must play three roles. Attention therefore projects the input $X$ ($[T,d]$) three times, with three learned matrices of shape $[d,d_k]$:

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.$$

$Q$, $K$ and $V$ are all $[T,d_k]$. Row $t$ of $Q$ is the query of position $t$, and so on. $d_k$ is the **head width**; with one head it is usually $d$. The projections are what training adjusts: they decide which features a position searches for and which it offers.

The score of query $i$ against key $j$ is their [dot product](/course/part-3/theory/08-matrix-multiplication#dot-product), $q_i\cdot k_j=\sum_{c}Q_{ic}K_{jc}$. All $T^2$ scores at once are one matrix product,

$$S=\frac{QK^{\mathsf T}}{\sqrt{d_k}}\quad([T,T]),$$

where $K^{\mathsf T}$ is the [transpose](/glossary/s-z#transpose) of $K$. Row $i$ of $S$ holds the scores of query $i$ against every key.

## 3. Why divide by $\sqrt{d_k}$ {#scaling}

Suppose, as at initialization, that the entries of a query $q$ and a key $k$ are independent, with mean 0 and variance 1. Their dot product is a sum of $d_k$ products $q_ck_c$, each with mean 0 and variance $E[q_c^2]E[k_c^2]=1$. Variances of independent terms add, so

$$\operatorname{Var}(q\cdot k)=d_k,\qquad\text{standard deviation }\sqrt{d_k}.$$

With $d_k=64$, scores typically differ by about 8, and softmax of numbers that far apart puts nearly all weight on one position. Then every other weight is close to 0, and so is its [gradient](./04-softmax-stability-and-masking#softmax-gradient): the layer [saturates](/glossary/s-z#saturation) before it has learned anything. Dividing by $\sqrt{d_k}$ brings the variance back to 1 whatever the width. This is the "scaled" in **scaled dot-product attention**, the form introduced by Vaswani et al. (2017). It is a statement about typical sizes at the start, not a guarantee during training; the projections can and do grow scores later, as the trained attention patterns of [Implementation lesson 4](../implementation/04-transformer-and-k-back-task#kback-read) show.

## 4. Weights and the output {#formula}

Softmax along each row turns scores into **attention weights** $A$, a $[T,T]$ matrix whose rows are positive and sum to 1:

$$A_{ij}=\frac{e^{S_{ij}}}{\sum_{m}e^{S_{im}}},\qquad
\operatorname{Attention}(X)=AV\quad([T,T]\times[T,d_k]=[T,d_k]).$$

Row $i$ of $AV$ is $\sum_j A_{ij}v_j$: the weighted average of the value rows. The whole layer, in one line, is

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}\right)V.$$

Computing softmax without overflow, and stopping a position from looking at later ones, are [Theory lesson 4](./04-softmax-stability-and-masking).

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="attention-head" viewBox="0 0 340 414" role="img" aria-labelledby="attention-head-title attention-head-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="attention-head-title">One attention head: queries, keys and values to the weighted sum</title>
    <desc id="attention-head-desc">One attention head. The input X has shape T by d. Three learned matrices W_Q, W_K and W_V, each d by d_k, give Q = X W_Q, K = X W_K and V = X W_V, each T by d_k. Q and K give the scores S = Q K transposed divided by the square root of d_k, T by T: row i holds query i against every key j. An optional mask, the causal mask of lesson 4, comes next. Softmax along each row gives the attention weights A, T by T, each row summing to 1. The output is A times V: T by T times T by d_k gives T by d_k. V goes straight to that last product.</desc>
    <rect x="100" y="4" width="140" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="23" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">X</text>
    <text x="170" y="41" text-anchor="middle" font-size="12" fill="currentColor">[T, d]</text>
    <rect x="8" y="80" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="58" y="99" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">Q = X·W<tspan dy="3" font-size="0.75em">Q</tspan><tspan dy="-3"></tspan></text>
    <text x="58" y="117" text-anchor="middle" font-size="12" fill="currentColor">[T, dₖ]</text>
    <path d="M170 48L58 79" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M61.1 74.5L58 79L63 81.3" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="120" y="80" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="99" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">K = X·W<tspan dy="3" font-size="0.75em">K</tspan><tspan dy="-3"></tspan></text>
    <text x="170" y="117" text-anchor="middle" font-size="12" fill="currentColor">[T, dₖ]</text>
    <path d="M170 48L170 79" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M166.5 74.8L170 79L173.5 74.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="232" y="80" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="282" y="99" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">V = X·W<tspan dy="3" font-size="0.75em">V</tspan><tspan dy="-3"></tspan></text>
    <text x="282" y="117" text-anchor="middle" font-size="12" fill="currentColor">[T, dₖ]</text>
    <path d="M170 48L282 79" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M277 81.3L282 79L278.9 74.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="20" y="156" width="200" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="120" y="175" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">S = QKᵀ / √dₖ</text>
    <text x="120" y="193" text-anchor="middle" font-size="12" fill="currentColor">[T, T]: query i against key j</text>
    <path d="M58 124L80 155" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M74.7 153.6L80 155L80.4 149.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M170 124L160 155" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M157.9 149.9L160 155L164.7 152.1" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="20" y="226" width="200" height="44" rx="8" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="5 3" />
    <text x="120" y="245" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">mask (optional)</text>
    <text x="120" y="263" text-anchor="middle" font-size="12" fill="currentColor">causal: lesson 4</text>
    <path d="M120 200L120 225" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M116.5 220.8L120 225L123.5 220.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="20" y="296" width="200" height="44" rx="8" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="120" y="315" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">A = softmax of each row</text>
    <text x="120" y="333" text-anchor="middle" font-size="12" fill="currentColor">[T, T]; each row sums to 1</text>
    <path d="M120 270L120 295" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M116.5 290.8L120 295L123.5 290.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="20" y="366" width="300" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="385" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">output = A V</text>
    <text x="170" y="403" text-anchor="middle" font-size="12" fill="currentColor">[T, T] × [T, dₖ] = [T, dₖ]</text>
    <path d="M120 340L120 365" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M116.5 360.8L120 365L123.5 360.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M282 124L282 365" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M278.5 360.8L282 365L285.5 360.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="290" y="250" font-size="13" font-weight="600" fill="currentColor">V</text>
  </svg>
  <figcaption>Shapes through one head; each projection W is [d, dₖ]. Only the score matrix S and the weights A are T × T; every row of the output is a weighted average of the rows of V.</figcaption>
</figure>

**A case by hand.** Three positions, $d=d_k=2$, and identity projections, so $Q=K=V=X$:

$$X=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad
S=\frac{XX^{\mathsf T}}{\sqrt2}=\begin{bmatrix}0.7071&0&0.7071\\0&0.7071&0.7071\\0.7071&0.7071&1.4142\end{bmatrix}.$$

Row 0: $e^{0.7071}\approx2.0281$, so the weights are $2.0281/5.0562\approx0.4011$, $1/5.0562\approx0.1978$, and $0.4011$ again. Position 0's output is $0.4011\,[1,0]+0.1978\,[0,1]+0.4011\,[1,1]=[0.8022, 0.5989]$. Position 0 matched itself and position 2 (both have a 1 in column 0) equally, and position 1 less. [Implementation lesson 2](../implementation/02-scaled-dot-product-attention#step-run) prints this matrix.

## 5. Several heads {#multi-head}

One softmax row is one weighting: a position can only take one blend. Often a position needs two different things, for example "the previous character" and "the start of the current word". **Multi-head attention** runs $h$ independent heads, each with its own $W_Q^{(m)}, W_K^{(m)}, W_V^{(m)}$ of shape $[d,d/h]$, so the total cost is about that of one head of width $d$. The usual definition concatenates the head outputs side by side into a $[T,d]$ matrix and multiplies by one output projection $W_O$ ($[d,d]$):

$$\operatorname{MultiHead}(X)=\big[H^{(1)}\,\big|\,\cdots\,\big|\,H^{(h)}\big]\,W_O.$$

Split $W_O$ into $h$ horizontal blocks $W_O^{(m)}$ of $d/h$ rows each. Block matrix multiplication gives

$$\big[H^{(1)}\,\big|\,\cdots\,\big|\,H^{(h)}\big]\,W_O=\sum_{m=1}^{h}H^{(m)}W_O^{(m)},$$

because each output entry is a sum over the concatenated columns, and those columns split into the heads' groups. `Var` has no concatenation, so the implementation stores one $[d/h,d]$ output matrix per head and **adds** the projected heads. It is the same function with the same parameters, and the test `adding_projected_heads_equals_one_projection_of_their_concatenation` checks the identity numerically.

The language model of [Implementation lesson 5](../implementation/05-character-language-model) uses two heads; the k-back task uses one, so its single attention pattern can be printed and read.

## 6. What attention cannot see {#order-blind}

Shuffle the rows of $X$ by a permutation. $Q$, $K$ and $V$ shuffle the same way, the score matrix's rows and columns shuffle together, and the output rows come out shuffled in exactly the same way. Attention is **permutation-equivariant**: it treats the input as a set. Position 7 attending to position 3 looks the same as position 3 attending to position 7 if their contents are swapped; nothing in the formula knows which came first.

That is why `dog bites man` needs more than attention. Two things break the symmetry: the causal mask of [Theory lesson 4](./04-softmax-stability-and-masking#causal-mask), which gives each position a different set of visible keys, and position information added to the input, the subject of [Theory lesson 5](./05-positional-information).

## 7. Where attention comes from and where it is used {#history}

Bahdanau, Cho and Bengio (2014) introduced learned attention for machine translation, scoring with a small network instead of a dot product. Vaswani et al. (2017), "Attention Is All You Need", introduced the scaled dot-product form, multi-head attention, and the **transformer**, a network built from attention and per-position MLPs without recurrence. Transformers are now the standard architecture for language models and are widely used for images, audio and protein structure. Full references are in the [hand-off bibliography](#references).

## 8. Rust used here {#rust-attention}

- **`Var::transpose(0, 1)`** returns a [view](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) with swapped strides, no copy; its backward rule transposes the gradient back. `Tensor::matmul` copies non-contiguous inputs into rows itself.
- **`Option<Var>` as an accumulator.** Summing the heads starts with `None` and replaces it with the first head's output, so no zero matrix of the right shape has to be built first. `ok_or` turns a still-`None` total (no heads) into an error.
- **`impl Layer for MultiHeadAttention`.** The block stores attention beside `Linear` layers and calls the same `forward`/`parameters` methods ([one interface, different layer types](/course/part-4/theory/04-layers-and-networks#rust-layers)). The model itself does not implement `Layer`, because its input is a list of token ids, not a `Var`.

## References {#references}

- D. Bahdanau, K. Cho, Y. Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* [arXiv:1409.0473](https://arxiv.org/abs/1409.0473).
- A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

## Key ideas {#key-ideas}

- Attention is a soft lookup: each query scores every key, softmax turns the scores into weights, and the output is the weighted average of the values.
- $Q=XW_Q$, $K=XW_K$, $V=XW_V$ are $[T,d_k]$; scores $QK^{\mathsf T}/\sqrt{d_k}$ and weights are $[T,T]$; the output $AV$ is $[T,d_k]$.
- The dot product of two independent unit-variance $d_k$-vectors has variance $d_k$; dividing by $\sqrt{d_k}$ keeps initial scores near unit size so softmax does not saturate.
- Multi-head attention runs $h$ heads of width $d/h$; concatenating them and projecting by $W_O$ equals adding each head's output times its block of $W_O$, which is how Deriva computes it.
- Attention alone is permutation-equivariant: it does not know the order of positions.

## Common misconceptions

- **"Attention weights explain the model's decision."** They show where one layer took information from, at one point in the computation; later layers and the MLP transform it further. They are a useful view, not a proof.
- **"Queries, keys and values are different inputs."** In self-attention all three are projections of the same $X$.
- **"More heads cost more."** With head width $d/h$, the projection cost stays that of one head of width $d$; only the $[T,T]$ score matrices multiply by $h$.
- **"Scaling by $\sqrt{d_k}$ is for numerical overflow."** It controls the spread of the scores so softmax keeps useful gradients. Overflow is handled by the shift of Theory lesson 4.

## Knowledge check

**Conceptual.** What does a row of the attention weight matrix tell you, and what does a column tell you?

**Mathematical.** Finish the hand example: compute row 2 of the weights and of the output.

**Programming.** In `Head::weights`, which operation produces $K^{\mathsf T}$, and does it copy the data?

**Investigation.** Change the hand example's projections to $W_Q=2I$ (keys and values unchanged). Predict whether row 0's weights become more or less even, then run `attn_weights` with that change.

::: details Answers

Row $i$: how position $i$ splits its attention over all positions (sums to 1). Column $j$: how much each position takes from position $j$ (no constraint on its sum). Row 2: scores $[0.7071, 0.7071, 1.4142]$, exponentials $[2.0281, 2.0281, 4.1133]$, total $8.1695$, weights $[0.2483, 0.2483, 0.5035]$; output $0.2483[1,0]+0.2483[0,1]+0.5035[1,1]=[0.7517,0.7517]$, as printed by the example. `keys.transpose(0, 1)` produces a strided view, no copy; the matmul copies it into contiguous rows. Doubling $W_Q$ doubles every score, which makes the weights *less* even: row 0 becomes softmax of $[1.4142, 0, 1.4142]$, so about $[0.4458, 0.1084, 0.4458]$.
:::

## Completion criteria

- [ ] I can explain queries, keys and values with the dictionary analogy.
- [ ] I can write scaled dot-product attention with every shape.
- [ ] I can derive the variance argument for $\sqrt{d_k}$.
- [ ] I can compute a three-position attention output by hand.
- [ ] I can show why adding projected heads equals concatenation followed by one projection.

## Next

[Softmax Stability and Masking](./04-softmax-stability-and-masking) computes the weights safely and hides the future. [Scaled Dot-Product Attention](../implementation/02-scaled-dot-product-attention) implements heads and multi-head attention.

New terms from this lesson: [attention](/glossary/a-c#attention), [self-attention](/glossary/s-z#self-attention), [query](/glossary/n-r#query), [key](/glossary/g-m#key), [value vector](/glossary/s-z#value-vector), [attention weights](/glossary/a-c#attention-weights), [scaled dot-product attention](/glossary/s-z#scaled-dot-product-attention), [attention head](/glossary/a-c#attention-head), [multi-head attention](/glossary/g-m#multi-head-attention), [permutation equivariance](/glossary/n-r#permutation-equivariance), [transformer](/glossary/s-z#transformer).
