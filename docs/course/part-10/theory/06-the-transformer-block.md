---
track: theory
lesson: Part X · Theory lesson 6
status: available
prerequisites:
  - text: Attention
    link: /course/part-10/theory/03-attention
  - text: Activation Functions
    link: /course/part-4/theory/03-activation-functions
  - text: Reductions
    link: /course/part-3/theory/07-reductions
companions:
  - text: The Transformer Block
    link: /course/part-10/implementation/03-transformer-block
---

# The Transformer Block

<LessonMeta />

Attention mixes information *between* positions. A transformer stacks blocks that also transform each position *on its own* with an MLP, and wraps both parts in two devices that keep deep stacks trainable: **residual connections** and **layer normalization**. This lesson explains each part, shows how Deriva computes the square root of layer normalization from `exp` and `ln`, and counts the parameters of a block.

## Learning objectives

- Draw a pre-norm transformer block and give the shape at every arrow.
- Explain what a residual connection does to the forward values and to the gradient.
- Write layer normalization, explain epsilon, gain and shift, and compute it by hand.
- Show that $\exp(-\tfrac12\ln(v+\varepsilon))=1/\sqrt{v+\varepsilon}$ and that its derivative is the same.
- Explain the position-wise MLP and count a block's parameters.
- Contrast pre-norm and post-norm placement.

## 1. The whole block {#block}

For an input $X$ of shape $[T,d]$, Deriva's block computes

$$H=X+\operatorname{MultiHead}\big(\operatorname{LN}_1(X)\big),\qquad
Y=H+\operatorname{MLP}\big(\operatorname{LN}_2(H)\big).$$

```text
X [T,d] ──┬──────────────────────────────┐
          └─ LN1 ─ multi-head attention ─(+)─ H [T,d] ──┬──────────────────────────────┐
                                                        └─ LN2 ─ Linear ─ relu ─ Linear ─(+)─ Y [T,d]
```

Every arrow carries a $[T,d]$ matrix except inside the MLP, where it widens to $[T,\text{hidden}]$. Input and output have the same shape, so blocks stack: the output of one is the input of the next. Attention is the only step that mixes rows. Layer normalization, the MLP and the additions all work on each row separately, which is why the causal guarantee of [Theory lesson 4](./04-softmax-stability-and-masking#causal-mask) survives the whole block.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="transformer-block" viewBox="0 0 340 582" role="img" aria-labelledby="transformer-block-title transformer-block-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="transformer-block-title">The pre-norm transformer block with its two residual paths</title>
    <desc id="transformer-block-desc">Deriva's pre-norm transformer block, top to bottom. The input X, T by d, goes two ways: straight down a residual path, and through layer norm LN1 and multi-head attention; the two are added to give H, T by d. H again goes two ways: straight down a second residual path, and through LN2, a linear layer from d to hidden width (T by hidden), relu, and a linear layer back to d; the two are added to give Y, T by d. Neither residual path passes through a layer norm.</desc>
    <rect x="10" y="4" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="60" y="23" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">X</text>
    <text x="60" y="41" text-anchor="middle" font-size="12" fill="currentColor">[T, d]</text>
    <path d="M60 48L60 176" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M60 60L235 60L235 75" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 70.8L235 75L238.5 70.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="76" width="190" height="34" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="98" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">LN₁</text>
    <path d="M235 110L235 123" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 118.8L235 123L238.5 118.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="124" width="190" height="34" rx="8" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="146" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">multi-head attention</text>
    <path d="M235 158L235 188L72 188" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M76.2 184.5L72 188L76.2 191.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <circle cx="60" cy="188" r="12" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <text x="60" y="193" text-anchor="middle" font-size="16" font-weight="600" fill="currentColor">+</text>
    <path d="M60 200L60 215" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M56.5 210.8L60 215L63.5 210.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="10" y="216" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="60" y="235" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">H</text>
    <text x="60" y="253" text-anchor="middle" font-size="12" fill="currentColor">[T, d]</text>
    <path d="M60 260L60 494" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M60 272L235 272L235 287" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 282.8L235 287L238.5 282.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="288" width="190" height="34" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="310" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">LN₂</text>
    <path d="M235 322L235 335" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 330.8L235 335L238.5 330.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="336" width="190" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="355" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">Linear d → hidden</text>
    <text x="235" y="373" text-anchor="middle" font-size="12" fill="currentColor">[T, hidden]</text>
    <path d="M235 380L235 393" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 388.8L235 393L238.5 388.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="394" width="190" height="34" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="416" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">relu</text>
    <path d="M235 428L235 441" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M231.5 436.8L235 441L238.5 436.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="140" y="442" width="190" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="235" y="461" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">Linear hidden → d</text>
    <text x="235" y="479" text-anchor="middle" font-size="12" fill="currentColor">[T, d]</text>
    <path d="M235 486L235 506L72 506" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M76.2 502.5L72 506L76.2 509.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <circle cx="60" cy="506" r="12" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
    <text x="60" y="511" text-anchor="middle" font-size="16" font-weight="600" fill="currentColor">+</text>
    <path d="M60 518L60 533" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M56.5 528.8L60 533L63.5 528.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="10" y="534" width="100" height="44" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="60" y="553" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">Y</text>
    <text x="60" y="571" text-anchor="middle" font-size="12" fill="currentColor">[T, d]</text>
    <text x="52" y="120" text-anchor="middle" font-size="12" fill="currentColor" transform="rotate(-90 52 120)">residual</text>
    <text x="52" y="390" text-anchor="middle" font-size="12" fill="currentColor" transform="rotate(-90 52 390)">residual</text>
  </svg>
  <figcaption>The same block as the text diagram, drawn top to bottom. Each residual path carries X or H to its addition unchanged; the layer norms sit only on the branches, which is what pre-norm means (§7).</figcaption>
</figure>

## 2. Residual connections {#residual}

A **residual connection** adds a sub-layer's input to its output: $y=x+f(x)$. The sub-layer only has to learn the *change* $f(x)$ to make, the residual, rather than rebuild everything it passes on.

Two consequences:

- **Forward.** If $f$ outputs zero, the block is exactly the identity. A freshly initialized deep stack therefore starts close to "do little", not "scramble everything". The test `with_both_branches_silenced_a_block_is_the_identity` zeroes the attention output projections and the MLP's last layer and checks that $Y=X$ exactly.
- **Backward.** The derivative of $x+f(x)$ is the identity plus $f$'s Jacobian. In reverse mode the gradient reaching $x$ is the incoming gradient *plus* what flows back through $f$: the [addition rule](/course/part-3/theory/10-tensor-differentiation#rules) copies the gradient to both branches. However many blocks are stacked, there is a path along which the gradient is passed unchanged, so it does not have to survive a long product of small factors ([vanishing gradient](/glossary/s-z#vanishing-gradient)).

He et al. (2015) introduced residual connections for very deep image networks; transformers use one around every sub-layer.

## 3. Layer normalization {#layer-norm}

**Layer normalization** rescales each row to mean 0 and variance 1, then applies a learned per-column **gain** $\gamma$ and **shift** $\beta$ (both $[d]$). For one row $x$ of $d$ numbers:

$$\mu=\frac1d\sum_{c}x_c,\qquad \sigma^2=\frac1d\sum_c(x_c-\mu)^2,\qquad
y_c=\gamma_c\,\frac{x_c-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_c .$$

$\mu$ is the row's mean and $\sigma^2$ its variance (dividing by $d$, not $d-1$: this is a property of the row, not an estimate of a population). $\varepsilon$ is a small positive constant, $10^{-5}$ here.

Why normalize? Residual connections keep adding to the same rows, so their size can drift from block to block, and the scale of the scores entering softmax would drift with it. Normalizing each sub-layer's *input* gives attention and the MLP rows of a predictable size whatever happened before. $\gamma$ and $\beta$ let training choose a different scale and offset for each column where that helps. They cannot undo the normalization in general: $\mu$ and $\sigma$ change from row to row, while $\gamma$ and $\beta$ are fixed per column, so every row is still centred and rescaled by its own statistics before the gain and shift are applied.

**By hand.** Row $[1,2,3,4]$: $\mu=2.5$, centred $[-1.5,-0.5,0.5,1.5]$, $\sigma^2=1.25$, divided by $\sqrt{1.25+10^{-5}}\approx1.11804$: $[-1.3416,-0.4472,0.4472,1.3416]$. Its variance is $1.25/(1.25+10^{-5})\approx0.999992$, slightly below 1 because of $\varepsilon$. The row $[-10,0,10,20]$ is the first row times 10 minus 20, so it normalizes to the same four numbers, with variance $125/(125+10^{-5})\approx1.000000$ to six decimals. [Implementation lesson 3](../implementation/03-transformer-block#block-run) prints both.

**Why $\varepsilon$.** A constant row has $\sigma^2=0$. Without $\varepsilon$ the division would be $0/0$. With it, the centred row is 0, so the output is exactly 0 times a large finite number: $\beta$. The test `a_constant_row_becomes_zeros_thanks_to_epsilon` checks this.

**Layer versus batch normalization.** Batch normalization, common in image networks, normalizes each *column* over the examples of a batch, so a prediction depends on the other examples in the batch and training differs from evaluation. Layer normalization normalizes each *row* by itself: an example is processed the same way alone or in a batch, which suits sequences of varying length. Ba, Kiros and Hinton (2016) introduced it.

## 4. A square root from `exp` and `ln` {#sqrt}

`Var` has no square root. Instead of adding one, the implementation uses

$$\frac1{\sqrt{v+\varepsilon}}=(v+\varepsilon)^{-1/2}=\exp\!\Big(-\tfrac12\ln(v+\varepsilon)\Big),$$

because $\exp$ and $\ln$ are inverse functions and $\ln(a^r)=r\ln a$ for $a>0$. The argument is always positive here, since $v\ge0$ and $\varepsilon>0$, so the logarithm is defined.

Is the gradient right? Let $u=v+\varepsilon$ and $r=\exp(-\tfrac12\ln u)$. The chain rule through the three operations gives

$$\frac{dr}{du}=\exp\!\Big(-\tfrac12\ln u\Big)\cdot\Big(-\frac12\Big)\cdot\frac1u=-\frac12\,u^{-1/2}\,u^{-1}=-\frac12u^{-3/2},$$

which is the derivative of $u^{-1/2}$. Autograd composes the existing rules for `add_scalar`, `ln`, `mul_scalar` and `exp`, so nothing new has to be trusted. The test `layer_norm_gradients_match_finite_differences` checks every input, gain and shift.

The cost is precision and time. `f64::sqrt` is correctly rounded, while `exp` and `ln` from the maths library each add a rounding error of up to about one unit in the last place, so the composed value can differ from $1/\sqrt{u}$ in its last bits. The test compares with the direct formula to $10^{-14}$, and a difference that small does not matter for training. It is also two transcendental functions instead of one square root, applied to one number per row, $T$ per call. Like the one-hot embedding, it follows the [no-new-operations decision](./02-embeddings#decision).

**NaN.** A NaN entry makes its row's mean NaN, so the whole row is NaN, and the gain and shift gradients become NaN. The test `nan_stays_visible_in_layer_norm` checks this.

## 5. The position-wise MLP {#mlp}

The MLP is Part IV's two-layer network, $\operatorname{relu}(ZW_1+b_1)W_2+b_2$ with $W_1:[d,\text{hidden}]$ and $W_2:[\text{hidden},d]$, applied to the $[T,d]$ matrix $Z$. Because a matrix product treats each row independently, this is the same MLP applied to every position separately: **position-wise**. It is a plain `deriva_nn::Linear`, unchanged, used exactly as in Part IV.

Its job is complementary to attention. Attention moves information between positions but is, apart from softmax, a weighted average: linear in the values. The MLP adds per-position nonlinear processing of what attention gathered. Vaswani et al. used $\text{hidden}=4d$; this course uses $2d$ to $4d$ for its small models.

## 6. Counting parameters {#parameters}

For width $d$, $h$ heads of width $d/h$ and MLP width $\text{hidden}$:

| Part | Parameters |
| --- | --- |
| two layer norms | $2\times(d+d)=4d$ |
| per head: $W_Q,W_K,W_V$ ($[d,d/h]$) and $W_O^{(m)}$ ($[d/h,d]$) | $4d^2/h$, so $4d^2$ for all heads |
| MLP | $d\cdot\text{hidden}+\text{hidden}+\text{hidden}\cdot d+d$ |

For $d=4$, $h=2$, hidden 8: $16+64+76=156$, which the test `a_block_lists_its_parameters_and_describes_itself` checks. For the example's $d=8$, hidden 32: $32+256+552=840$. The attention parameters do not depend on $T$; the block works for any sequence length.

## 7. Pre-norm and post-norm {#pre-norm}

The original transformer placed layer normalization *after* each residual addition: $\operatorname{LN}(x+f(x))$, called **post-norm**. Deriva uses **pre-norm**, $x+f(\operatorname{LN}(x))$, where the residual path itself is never normalized. Xiong et al. (2020) analyse the two placements and report that pre-norm keeps gradients better behaved at initialization, so that it trains without the learning-rate warm-up post-norm needs. A practical consequence for us: with pre-norm, the residual path from the embeddings to the last block is a plain sum, and the model applies one final layer norm before the output layer.

## References {#references}

- K. He, X. Zhang, S. Ren, J. Sun (2015). *Deep Residual Learning for Image Recognition.* [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).
- J. L. Ba, J. R. Kiros, G. E. Hinton (2016). *Layer Normalization.* [arXiv:1607.06450](https://arxiv.org/abs/1607.06450).
- R. Xiong et al. (2020). *On Layer Normalization in the Transformer Architecture.* ICML 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745).
- A. Vaswani et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

## Key ideas {#key-ideas}

- A pre-norm block computes $H=X+\operatorname{MultiHead}(\operatorname{LN}_1(X))$ and $Y=H+\operatorname{MLP}(\operatorname{LN}_2(H))$; input and output are $[T,d]$, and only attention mixes rows.
- A residual connection $x+f(x)$ is the identity when $f$ is zero and passes the gradient unchanged along its skip path.
- Layer normalization gives each row mean 0 and variance $\sigma^2/(\sigma^2+\varepsilon)$, then applies a learned gain and shift; $\varepsilon$ makes a constant row map to the shift instead of $0/0$.
- $1/\sqrt{v+\varepsilon}=\exp(-\tfrac12\ln(v+\varepsilon))$ has the same derivative, so existing operations suffice, at the cost of a few last-bit rounding differences.
- The position-wise MLP is a Part IV `Linear`–relu–`Linear` applied to each row. A block has $4d+4d^2+2d\cdot\text{hidden}+\text{hidden}+d$ parameters, independent of $T$.

## Common misconceptions

- **"Layer normalization normalizes over the batch."** It normalizes each row (each position) by itself.
- **"Residual connections are an optimization trick only for very deep networks."** They also define the starting behaviour of every block: near the identity.
- **"The MLP looks at the whole sequence."** It sees one position at a time; only attention mixes positions.
- **"$\exp(-\tfrac12\ln u)$ is an approximation of $1/\sqrt u$."** It is an exact identity; only rounding differs.

## Knowledge check

**Conceptual.** Why does layer normalization not break the causal guarantee, while a batch-style normalization over positions would?

**Mathematical.** Normalize the row $[2, 4]$ with $\varepsilon=0$, then with gain $[2,3]$ and shift $[10,20]$.

**Programming.** In the block, which `Var` operation implements each residual connection, and what would `forward` return if you removed the first one?

**Investigation.** Set $\varepsilon=1$ in `LayerNorm::new` for the example's first row. Predict its normalized values and variance before running.

::: details Answers

Layer normalization uses only the numbers in one row, which all belong to one position. Normalizing a column over positions would mix later positions into earlier rows. $[2,4]$: $\mu=3$, $\sigma^2=1$, normalized $[-1,1]$; with gain and shift $[8,23]$. Each residual is a `try_add` of the block input (or `h`) to the sub-layer output. Without the first, `h` would be the attention output alone, and the block would no longer be the identity when its branches are zero (the identity test fails, and so does `the_mlp_is_not_a_linear_map`). With $\varepsilon=1$: divide $[-1.5,-0.5,0.5,1.5]$ by $\sqrt{2.25}=1.5$, giving $[-1,-\tfrac13,\tfrac13,1]$, variance $1.25/2.25\approx0.5556$.
:::

## Completion criteria

- [ ] I can draw the block with shapes and say which step mixes positions.
- [ ] I can explain residual connections forward and backward.
- [ ] I can compute layer normalization by hand, including the effect of $\varepsilon$.
- [ ] I can derive that the `exp`/`ln` composition has the right derivative.
- [ ] I can count a block's parameters.

## Next

[Training Language Models](./07-training-language-models) puts blocks into a model and trains it on next-token prediction. [The Transformer Block](../implementation/03-transformer-block) implements layer normalization and the block.

New terms from this lesson: [transformer block](/glossary/s-z#transformer-block), [residual connection](/glossary/n-r#residual-connection), [layer normalization](/glossary/g-m#layer-normalization), [pre-norm](/glossary/n-r#pre-norm), [position-wise feedforward network](/glossary/n-r#position-wise-feedforward-network).
