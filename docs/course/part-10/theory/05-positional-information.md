---
track: theory
lesson: Part X · Theory lesson 5
status: available
prerequisites:
  - text: Attention
    link: /course/part-10/theory/03-attention
  - text: Softmax Stability and Masking
    link: /course/part-10/theory/04-softmax-stability-and-masking
companions:
  - text: Tokens, Embeddings and Positions
    link: /course/part-10/implementation/01-tokens-and-embeddings
  - text: The Transformer and the k-back Task
    link: /course/part-10/implementation/04-transformer-and-k-back-task
---

# Positional Information

<LessonMeta />

[Attention treats its input as a set](./03-attention#order-blind): shuffle the rows and the outputs shuffle with them. Yet "the token three places back" is a statement about order. This lesson shows how a transformer learns where each token is: by adding a position code to every embedding. It compares learned and fixed codes, derives why the sinusoidal codes make "$k$ places apart" easy to express, and tests whether the causal mask alone gives our model usable order information.

## Learning objectives

- Explain why attention needs position information and where it is added.
- Compare learned absolute position embeddings with fixed sinusoidal codes.
- Compute sinusoidal codes by hand and derive that $\mathrm{PE}(p)\cdot\mathrm{PE}(p+k)$ depends only on $k$.
- Explain how a causal model can infer some order without codes, and quote the measured effect.
- Justify the course's choice and name its costs.

## 1. Where the order goes {#where}

Let $P$ be a $[T,d]$ matrix with one row per position, the **position code** or **positional encoding**. The input of the first block becomes

$$X=\underbrace{\text{embeddings}}_{[T,d]}+\underbrace{P}_{[T,d]}.$$

Now row $t$ carries both "which token" and "where". A query built from row $t$ can ask for "a key whose position part says $t-3$", and the projections can learn to read either part.

Why add instead of concatenating? Concatenation (token vector beside position vector) would double the width and every cost after it. In a width-$d$ space the network can learn projections that mostly read the token part from some directions and the position part from others. Adding is what Vaswani et al. (2017) did, and it costs nothing extra.

## 2. Learned position embeddings {#learned}

The simplest code is another embedding table: a $[T_{\max}, d]$ matrix of parameters, with row $t$ used for position $t$. It is selected exactly like token embeddings ([one-hot product](./02-embeddings#one-hot-product)) and trained by the same gradients.

It is flexible, since the network finds whatever code helps, but it has costs: $T_{\max}\cdot d$ extra parameters, no code at all for positions beyond $T_{\max}$, and rows for late positions are trained only as often as long windows occur. Each position's row is learned separately, so "three apart" must be learned separately at every place.

## 3. Sinusoidal codes {#sinusoidal}

Vaswani et al. (2017) proposed fixed codes. For position $p$ and column pair $i=0,1,\dots$:

$$\mathrm{PE}(p)_{2i}=\sin(\omega_i p),\qquad \mathrm{PE}(p)_{2i+1}=\cos(\omega_i p),\qquad \omega_i=10000^{-2i/d}.$$

Each column pair is a point going round a circle at its own speed. Pair 0 turns by 1 radian per position (period $2\pi\approx6.3$ positions); the last pair turns very slowly. Like the hands of a clock, the fast pairs tell nearby positions apart and the slow ones distinguish distant ones. For $d=4$ the frequencies are $\omega_0=1$ and $\omega_1=10000^{-1/2}=0.01$:

| $p$ | $\sin p$ | $\cos p$ | $\sin 0.01p$ | $\cos 0.01p$ |
| --- | --- | --- | --- | --- |
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |
| 3 | 0.1411 | −0.9900 | 0.0300 | 0.9996 |

[Implementation lesson 1](../implementation/01-tokens-and-embeddings#step-run) prints this table from Rust.

## 4. Offsets are linear, distances are dot products {#offsets}

Take one pair with frequency $\omega$. The angle-addition formulas give

$$\begin{bmatrix}\sin\omega(p+k)\\\cos\omega(p+k)\end{bmatrix}=
\begin{bmatrix}\cos\omega k&\sin\omega k\\-\sin\omega k&\cos\omega k\end{bmatrix}
\begin{bmatrix}\sin\omega p\\\cos\omega p\end{bmatrix}.$$

The matrix depends on the offset $k$ but **not** on $p$. So "the code of the position $k$ later" is the same linear map, a rotation, applied at every position. A linear projection such as $W_Q$ can learn that map once and use it everywhere.

Dot products are even simpler. For one pair, $\sin\omega p\,\sin\omega(p+k)+\cos\omega p\,\cos\omega(p+k)=\cos(\omega k)$, so

$$\mathrm{PE}(p)\cdot\mathrm{PE}(p+k)=\sum_{i}\cos(\omega_i k),\qquad \mathrm{PE}(p)\cdot\mathrm{PE}(p)=\frac d2 .$$

The similarity of two codes depends only on how far apart they are. The test `position_codes_have_constant_length_and_offset_dot_products` checks both facts to $10^{-12}$ for every position up to 20.

Attention compares $q_i=x_iW_Q$ with $k_j=x_jW_K$, not the raw codes, and layer normalization sits in between, so these identities are not used directly. They show that the information "how far back" is present in a form linear maps can extract.

## 5. What the causal mask leaks {#causal-leak}

Without any codes, is a causal transformer completely order-blind? No. Position $t$ attends over $t+1$ keys, so, for example, a head whose scores are all equal returns the *average* of the first $t+1$ values, a quantity that changes with $t$. After one block, rows already differ by position, and a second block can exploit that. Haviv et al. (2022) report that causal transformer language models trained without positional encodings still learn positional information.

The k-back task of [Implementation lesson 4](../implementation/04-transformer-and-k-back-task) tests this on our model: predict the token 3 places back among 8 equally likely tokens, so guessing gives loss $\ln 8\approx2.0794$ and accuracy $1/8$. With sinusoidal codes the one-block model reaches test loss 0.0012 and 1400/1400 correct; the same model without codes stops at test loss 1.4810 and 523/1400 correct (measured on macOS; see the lesson).

The 523 is **not** evidence that the model used order. The mask separates the past from the future, so at position $t$ the answer is one of the visible tokens $0,\dots,t-1$; a rule that ignores order entirely, "guess the most frequent token among positions $0,\dots,t-1$" (ties to the smallest token), scores 519/1400 on the same test set, and its expected accuracy over all sequences is 37.05%. The best loss any order-blind predictor can reach, by giving each visible token a probability proportional to its count, is 1.3450 on average (1.3392 on this test set). The no-code model, at 1.4810 and 523/1400, is at that order-blind level, not beyond it. So the run shows that the mask lets the model narrow the answer to the visible tokens; it does not show that the model learned which of them came three places back. The no-code attention pattern in that lesson is a spread-out average rather than a sharp diagonal, which is what an order-blind count needs.

There is also an exact statement at the scale of one block: without codes, swapping two earlier tokens leaves the *last* position's output unchanged up to rounding, since the last position sees the same set of rows. With codes it changes. The test `without_position_codes_one_block_cannot_tell_the_order_apart` checks both.

## 6. Other schemes {#other-schemes}

Many models now inject relative position inside the attention scores instead of adding a code to the input, for example by rotating queries and keys by position-dependent angles, or by adding a penalty that grows with distance. Their motivation is the same as section 4: make "how far apart" directly available to the score. They change `Head::weights`, not the embeddings; this course does not implement them.

## 7. The course's choice {#decision}

Deriva uses **sinusoidal codes**, added to the embeddings when `TransformerConfig::positions` is true. The reasons:

- **No parameters and no length limit.** `sinusoidal_positions(len, dim)` works for any length; nothing must be trained or sized in advance.
- **A testable property.** Section 4's identities are exact facts the tests can check, which a learned table does not have.
- **Nothing new in the graph.** The codes are a `Var::constant` added with broadcasting-free addition; no one-hot product, no gradient.
- **An on/off switch for experiments.** Setting `positions: false` removes them, which section 5 uses.

The costs: the model must learn to use a fixed code instead of shaping its own, and the codes are computed with `powf`, `sin` and `cos`, whose last bits come from the platform's maths library. Learned position embeddings are the first [experiment](../practice/experiments#learned-positions) in this part.

## 8. Rust used here {#rust-positions}

- **`f64::powf`, `sin`, `cos`** call the platform's maths library. Results agree to the last bit or two across platforms, not exactly, which is one reason trained outputs in this part are recorded per platform ([Floating-Point Precision](/course/theory/07-floating-point-precision)).
- **Integer division for the pair index.** `column / 2` maps columns 0, 1, 2, 3 to pairs 0, 0, 1, 1, and `column % 2` picks sine or cosine.
- **`Vec::with_capacity(len * dim)`** allocates once; the code pushes exactly that many values, so the vector never reallocates.

## References {#references}

- A. Vaswani et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).
- A. Haviv, O. Ram, O. Press, P. Izsak, O. Levy (2022). *Transformer Language Models without Positional Encodings Still Learn Positional Information.* [arXiv:2203.16634](https://arxiv.org/abs/2203.16634).

## Key ideas {#key-ideas}

- Attention is order-blind, so each embedding gets a position code added: $X=\text{embeddings}+P$.
- Learned position embeddings are a $[T_{\max},d]$ table: flexible, but limited to $T_{\max}$ and learned separately per position.
- Sinusoidal codes put column pair $i$ on a circle turning at $\omega_i=10000^{-2i/d}$ radians per position.
- Moving $k$ positions is the same rotation at every position, and $\mathrm{PE}(p)\cdot\mathrm{PE}(p+k)=\sum_i\cos(\omega_ik)$ depends only on $k$.
- A causal mask makes positions distinguishable in principle, but on the k-back task the model without codes (523/1400) only matched an order-blind "most frequent visible token" rule (519/1400); with codes it reached 1400/1400.

## Common misconceptions

- **"Position codes are learned."** Sinusoidal codes are fixed; only learned position embeddings are trained.
- **"Adding positions corrupts the token information."** In $d$ dimensions the projections can separate the two; the k-back model learns both.
- **"Without codes a causal model knows nothing about order."** The mask can leak some, and Haviv et al. (2022) observed it in language models. Our k-back run did not show it: the no-code model scored no better than a rule that ignores order.
- **"Better than guessing means the model used order."** The mask already restricts the answer to the visible tokens; an order-blind count of them gets 37% on k-back. Compare with that baseline, not with $1/8$.
- **"The model reads the code tables directly."** It reads them after layer normalization and learned projections; the exact identities show the information is there, not how it is used.

## Knowledge check

**Conceptual.** Why can a learned position table not handle a sequence longer than $T_{\max}$, while sinusoidal codes can?

**Mathematical.** For $d=4$, compute $\mathrm{PE}(0)\cdot\mathrm{PE}(1)$ and $\mathrm{PE}(5)\cdot\mathrm{PE}(6)$ from the formula, without the table.

**Programming.** `sinusoidal_positions(0, 4)` returns an error. Which variant, and why is that better than returning an empty tensor?

**Investigation.** Run `cargo run --quiet --example attn_kback -- no-positions` and read its attention pattern. Which positions of row 9 receive the most weight, and does that match "three back"?

::: details Answers

A learned table has rows only for positions $0,\dots,T_{\max}-1$; sinusoidal codes are a formula defined for every $p$. Both dot products equal $\cos(1)+\cos(0.01)\approx0.5403+1.0000=1.5403$. `NnError::Zero { what: "positions" }`: a zero-length request is almost always a bug upstream, and an empty `[0, 4]` tensor would fail later, further from the cause. In the recorded run, row 9 spreads its weight between about 0.08 and 0.11 over all ten positions, with no clear peak at position 6: without codes the head has not found "three back".
:::

## Completion criteria

- [ ] I can explain why position must be added and why it is added rather than concatenated.
- [ ] I can compute sinusoidal codes for small $p$ and $d$.
- [ ] I can derive the offset rotation and the dot-product identity.
- [ ] I can explain how the causal mask can leak order, and why the no-code k-back result (523/1400 against an order-blind 519/1400) is not evidence of it.

## Next

[The Transformer Block](./06-the-transformer-block) combines attention with residual connections, layer normalization and an MLP. [Tokens, Embeddings and Positions](../implementation/01-tokens-and-embeddings) implements `sinusoidal_positions`.

New terms from this lesson: [positional encoding](/glossary/n-r#positional-encoding), [sinusoidal positional encoding](/glossary/s-z#sinusoidal-positional-encoding), [learned position embedding](/glossary/g-m#learned-position-embedding).
