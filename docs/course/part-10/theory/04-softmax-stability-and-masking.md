---
track: theory
lesson: Part X · Theory lesson 4
status: available
prerequisites:
  - text: Attention
    link: /course/part-10/theory/03-attention
  - text: Numerical Precision in Tensor Computing
    link: /course/part-3/theory/09-numerical-precision-in-tensor-computing
  - text: Loss Functions
    link: /course/part-4/theory/05-loss-functions
companions:
  - text: Scaled Dot-Product Attention
    link: /course/part-10/implementation/02-scaled-dot-product-attention
---

# Softmax Stability and Masking

<LessonMeta />

Attention needs a softmax over every row of a $[T,T]$ score matrix, and a language model needs some of those entries to count for nothing: position $t$ must not see the tokens after it. Both look easy and both hide traps in floating-point arithmetic. This lesson shows why subtracting the row maximum changes neither the weights nor their gradient, compares four ways to mask, and explains the one Deriva uses, which never creates an infinity and never hides a NaN.

## Learning objectives

- Prove that softmax is unchanged by adding a constant to a row, and explain why the shift can be held constant without changing the gradient.
- Derive the softmax gradient and show that masked entries receive zero.
- Build the causal mask and state exactly what it guarantees.
- Compare additive $-\infty$, a large negative constant, masking after the exponential, and Deriva's method, with a failing input for each rejected method.
- State what happens to NaN and infinite scores, and why.

## 1. Softmax ignores a shared shift {#shift}

For a row of scores $s_0,\dots,s_{n-1}$, softmax is $a_j=e^{s_j}/\sum_m e^{s_m}$. Add the same number $c$ to every score:

$$\frac{e^{s_j+c}}{\sum_m e^{s_m+c}}=\frac{e^{c}e^{s_j}}{e^{c}\sum_m e^{s_m}}=a_j.$$

The factor $e^c$ cancels. This is **shift invariance**. [Part III](/course/part-3/theory/09-numerical-precision-in-tensor-computing#softmax) used it to avoid overflow: with $c=-\max_m s_m$, every shifted score is at most 0, so every exponential is at most 1 and at least one equals 1. The denominator is then between 1 and $n$, so it neither overflows nor becomes 0. Scores of 1000 and 1002 give the same weights as 0 and 2: $[0.2689, 0.7311]$, which [Implementation lesson 2](../implementation/02-scaled-dot-product-attention#step-run) prints.

## 2. Why the shift can be a constant {#constant-shift}

The implementation computes the row maximum from the *values*, wraps it in `Var::constant`, and subtracts it. The graph then does not know that the shift depends on the scores. Is the gradient still right?

Write the shifted softmax as $a(s, c)$ with the shift $c$ as a separate input. The true function is $a(s, c(s))$ with $c(s)=\max_m s_m$. By the [multivariable chain rule](/glossary/g-m#multivariable-chain-rule),

$$\frac{d a_j}{d s_i}=\frac{\partial a_j}{\partial s_i}+\frac{\partial a_j}{\partial c}\,\frac{\partial c}{\partial s_i}.$$

Shift invariance says $a$ does not change when $c$ changes, so $\partial a_j/\partial c=0$ and the second term vanishes, *whatever* $\partial c/\partial s_i$ is. Holding $c$ constant computes exactly the first term, which is the whole derivative. This also sidesteps the fact that the maximum has no derivative where two scores tie: that derivative is multiplied by zero, so it is never needed. Part IV's `log_softmax` uses the same argument ([Loss Functions](/course/part-4/theory/05-loss-functions#stability)).

## 3. The softmax gradient {#softmax-gradient}

Let $g_j=\partial L/\partial a_j$ be the gradient arriving at the weights. Differentiating $a_j=e^{s_j}/Z$ with $Z=\sum_m e^{s_m}$ gives $\partial a_j/\partial s_i=a_j(\delta_{ij}-a_i)$, where $\delta_{ij}$ is 1 if $i=j$ and 0 otherwise. Summing over $j$:

$$\frac{\partial L}{\partial s_i}=a_i\Big(g_i-\sum_j a_jg_j\Big).$$

Two consequences matter here. A weight $a_i$ near 0 gives its score a gradient near 0: saturated softmax learns slowly, which is why attention scales its scores ([Theory lesson 3](./03-attention#scaling)). And a weight that is *exactly* 0 gives its score a gradient of exactly 0. Autograd does not use this formula; it composes the rules of exp, sum, divide and multiply from [Part III](/course/part-3/theory/10-tensor-differentiation#rules), which give the same numbers. The test `softmax_gradients_match_finite_differences_and_skip_masked_scores` checks both claims.

## 4. The causal mask {#causal-mask}

A **mask** is a $[T,T]$ matrix $M$ of zeros and ones: $M_{ij}=1$ means position $i$ may look at position $j$. **Masked softmax** is softmax over the allowed entries only; masked entries get weight 0. The **causal mask** allows $j\le i$, itself and earlier positions:

$$M=\begin{bmatrix}1&0&0\\1&1&0\\1&1&1\end{bmatrix}.$$

It is lower triangular. With it, row $i$ of $AV$ is a weighted average of $v_0,\dots,v_i$ only, and each $v_j$ depends only on input row $j$. So output row $i$ depends on input rows $0,\dots,i$ and on nothing later. Every later layer works row by row (layer norm, MLP) or with the same mask, so the model's prediction at position $t$ is a function of $x_0,\dots,x_t$, as next-token prediction requires ([Theory lesson 1](./01-sequences-and-tokens#next-token)). Without the mask, position 2 could read the token at position 3, which is its answer, and training loss would collapse while the model learned nothing usable for generation.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="causal-mask" viewBox="0 0 340 330" role="img" aria-labelledby="causal-mask-title causal-mask-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="causal-mask-title">The causal mask applied to the hand example's scores</title>
    <desc id="causal-mask-desc">The causal mask for three positions is lower triangular: row 0 is 1, 0, 0; row 1 is 1, 1, 0; row 2 is 1, 1, 1. Masked entries are crossed out. The scores of the hand example are 0.7071, 0, 0.7071; 0, 0.7071, 0.7071; 0.7071, 0.7071, 1.4142. Without a mask the weights are 0.4011, 0.1978, 0.4011; 0.1978, 0.4011, 0.4011; 0.2483, 0.2483, 0.5035. With the causal mask they are 1, 0, 0; 0.3302, 0.6698, 0; 0.2483, 0.2483, 0.5035. Row 0 sees only itself, row 1 is the softmax of 0 and 0.7071, and row 2 sees every key, so it is unchanged.</desc>
    <text x="10" y="20" font-size="13" font-weight="600" fill="currentColor">mask M</text>
    <rect x="10" y="28" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="25" y="48" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <rect x="40" y="28" width="30" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M44 54L66 32" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="55" y="48" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <rect x="70" y="28" width="30" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M74 54L96 32" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="85" y="48" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <rect x="10" y="58" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="25" y="78" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <rect x="40" y="58" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="55" y="78" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <rect x="70" y="58" width="30" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M74 84L96 62" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="85" y="78" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <rect x="10" y="88" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="25" y="108" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <rect x="40" y="88" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="55" y="108" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <rect x="70" y="88" width="30" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="85" y="108" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <text x="140" y="20" font-size="13" font-weight="600" fill="currentColor">scores S</text>
    <rect x="140" y="28" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="171" y="48" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="202" y="28" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="233" y="48" text-anchor="middle" font-size="12" fill="currentColor">0.0000</text>
    <rect x="264" y="28" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="295" y="48" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="140" y="58" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="171" y="78" text-anchor="middle" font-size="12" fill="currentColor">0.0000</text>
    <rect x="202" y="58" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="233" y="78" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="264" y="58" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="295" y="78" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="140" y="88" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="171" y="108" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="202" y="88" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="233" y="108" text-anchor="middle" font-size="12" fill="currentColor">0.7071</text>
    <rect x="264" y="88" width="62" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="295" y="108" text-anchor="middle" font-size="12" fill="currentColor">1.4142</text>
    <text x="8" y="158" font-size="13" font-weight="600" fill="currentColor">weights, no mask</text>
    <rect x="8" y="166" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="34" y="186" text-anchor="middle" font-size="12" fill="currentColor">0.4011</text>
    <rect x="60" y="166" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="86" y="186" text-anchor="middle" font-size="12" fill="currentColor">0.1978</text>
    <rect x="112" y="166" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="138" y="186" text-anchor="middle" font-size="12" fill="currentColor">0.4011</text>
    <rect x="8" y="196" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="34" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.1978</text>
    <rect x="60" y="196" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="86" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.4011</text>
    <rect x="112" y="196" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="138" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.4011</text>
    <rect x="8" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="34" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.2483</text>
    <rect x="60" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="86" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.2483</text>
    <rect x="112" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="138" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.5035</text>
    <text x="176" y="158" font-size="13" font-weight="600" fill="currentColor">weights, causal</text>
    <rect x="176" y="166" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="202" y="186" text-anchor="middle" font-size="12" fill="currentColor">1.0000</text>
    <rect x="228" y="166" width="52" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M232 192L276 170" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="254" y="186" text-anchor="middle" font-size="12" fill="currentColor">0.0000</text>
    <rect x="280" y="166" width="52" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M284 192L328 170" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="306" y="186" text-anchor="middle" font-size="12" fill="currentColor">0.0000</text>
    <rect x="176" y="196" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="202" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.3302</text>
    <rect x="228" y="196" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="254" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.6698</text>
    <rect x="280" y="196" width="52" height="30" fill="none" stroke="var(--vp-c-divider)" stroke-width="1.5" stroke-dasharray="4 3" />
    <path d="M284 222L328 200" fill="none" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.5" />
    <text x="306" y="216" text-anchor="middle" font-size="12" fill="currentColor">0.0000</text>
    <rect x="176" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="202" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.2483</text>
    <rect x="228" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="254" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.2483</text>
    <rect x="280" y="226" width="52" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="306" y="246" text-anchor="middle" font-size="12" fill="currentColor">0.5035</text>
    <text x="10" y="284" font-size="13" fill="currentColor">row 0 sees only itself: weight 1</text>
    <text x="10" y="302" font-size="13" fill="currentColor">row 1: softmax of [0, 0.7071] = [0.3302, 0.6698]</text>
    <text x="10" y="320" font-size="13" fill="currentColor">row 2 sees every key: the same in both</text>
  </svg>
  <figcaption>The numbers printed by <code>attn_weights</code> in <a href="../implementation/02-scaled-dot-product-attention#step-run">Implementation lesson 2</a>. Crossed-out, dashed cells are masked: they get weight 0, and each row's remaining weights still sum to 1.</figcaption>
</figure>

The guarantee is exact, not approximate: changing a later token must leave every earlier output **bit-identical**. The tests check precisely that, with `assert_eq!` on the raw numbers.

The mask also breaks [attention's blindness to order](./03-attention#order-blind): position $i$ sees $i+1$ keys, so positions are no longer interchangeable. [Theory lesson 5](./05-positional-information#causal-leak) tests whether our model uses that order information without codes.

## 5. Four ways to mask {#masking-methods}

Here are four ways to compute masked softmax, each tried on a row where the trap is visible.

**Additive $-\infty$.** Add $-\infty$ to masked scores, then the usual shifted softmax: $e^{-\infty}=0$. It works for most rows, but a row with *no* allowed entry has maximum $-\infty$, and $-\infty-(-\infty)$ is NaN. That NaN comes from the masking method, not from the data. An infinity stored in the graph can also meet a zero later: if any later operation multiplies the masked scores (a multiplication's backward rule uses its operands), $0\cdot\infty$ is NaN.

**A large negative constant.** Add $-10^9$ instead. No infinity, but now correctness depends on the scores being much smaller than $10^9$. Masked weights are exactly 0 only while $e^{s-10^9-\max}$ underflows, so only while the gap stays beyond about 745. It is a magic number with a silent failure if scores ever reach that size.

**Mask after the exponential.** Compute $e^{s-\max}$ over the whole row, multiply by $M$, and divide by the masked sum. If the maximum is taken over all entries, a masked score of 1000 makes every allowed exponential underflow to 0, and the row is $0/0=$ NaN. If the maximum is taken over allowed entries only, a masked score 710 above it overflows to $+\infty$, and $\infty\cdot0$ is NaN.

**Deriva's method.** For each row, take the maximum $m_i$ over **allowed** entries only, as a constant. Then

$$a_{ij}=\frac{e^{\,M_{ij}(s_{ij}-m_i)}\,M_{ij}}{\sum_k e^{\,M_{ik}(s_{ik}-m_i)}\,M_{ik}}.$$

Multiplying the shifted score by $M_{ij}$ *before* the exponential turns every masked entry into $e^0=1$, which cannot overflow whatever the score was; multiplying by $M_{ij}$ *after* turns it into exactly 0. Allowed entries are the ordinary shifted softmax: they never exceed 1 and the largest is exactly 1, so the denominator is at least 1. There is no infinity and no magic constant, and the weights of masked entries are exactly 0.0. Their gradient is exactly 0 too: the score enters only through a multiplication by 0. A row with no allowed entry is rejected with an error before any arithmetic, because "softmax over nothing" has no answer.

| Row (one allowed entry, then masked) | Additive $-\infty$ | $-10^9$ | After exp, max over all | Deriva |
| --- | --- | --- | --- | --- |
| $[0, 1000]$ | $[1, 0]$ | $[1, 0]$ | NaN | $[1, 0]$ |
| $[0, 10^{12}]$ | $[1, 0]$ | wrong: masked entry dominates | NaN | $[1, 0]$ |
| no allowed entry | NaN | the same constant added to every entry, so the mask is ignored: plain softmax of the scores | NaN | error |

Watch it happen in the Attention Explorer below. Step through scores, scaled scores, the row-maximum shift and the weights: the shift leaves the weights as they were, every allowed exponential stays at most 1, and with the causal mask on each masked entry becomes $e^0\cdot 0 = 0$. The *Large scores* example shows what the shift saves you from, and typing `NaN` into $Q$ shows a whole row turn NaN, as the next section explains. The instrument has its [own page](/visual-lab/attention-explorer).

<AttentionExplorer :temperature="false" />

## 6. NaN and infinity stay visible {#nan}

The course rule is that a NaN in the input must give NaN in the values and the gradients, never a plausible number ([Activation Functions](/course/part-4/theory/03-activation-functions#non-finite)). The maximum over allowed entries propagates NaN, so an allowed NaN makes $s-m$ NaN for the whole row. A *masked* NaN is multiplied by 0 before the exponential, and $\text{NaN}\cdot0$ is NaN, so it reaches the row sum and the whole row becomes NaN too. That is deliberate. A NaN score means something upstream is broken, and hiding it behind a mask would let the model train on garbage elsewhere.

Infinite scores mostly behave the same way: an allowed $+\infty$ becomes the maximum and gives $\infty-\infty$; a masked $\pm\infty$ gives $\pm\infty\cdot0$. Both are NaN, so the row is visibly broken. An allowed $-\infty$ is different: if another allowed score is finite, the maximum is finite, $-\infty-m=-\infty$ and $e^{-\infty}=0$, so it simply gets weight exactly 0 and gradient 0. With scores $[[0.5, 0.25], [-\infty, 2.0]]$ and the causal mask, row 1 is $[0, 1]$ and every gradient is 0. Only if *every* allowed score of a row is $-\infty$ does the maximum become $-\infty$ and the row NaN. Other rows are unaffected, because each row has its own maximum and its own sum. The test `nan_anywhere_in_a_row_makes_that_row_nan` checks values and gradients for an allowed and a masked NaN.

## 7. Rust used here {#rust-softmax}

- **`chunks_exact(columns)`** splits the row-major values into rows without index arithmetic ([loops without indices](/course/part-3/theory/08-matrix-multiplication#chunks)). Zipping two `chunks_exact` iterators walks a score row and its mask row together.
- **A NaN-propagating maximum.** `f64::max` returns the other operand when one is NaN, which would hide it. The loop instead keeps `score` whenever `score.is_nan() || score > best`, the same rule as `Tensor::max_axis` in Part III.
- **Comparing floats with `==`.** `k == 1.0` and `k != 0.0` are exact here because mask entries are produced as exactly 0.0 or 1.0, and anything else is rejected as invalid input.

## Key ideas {#key-ideas}

- Softmax is unchanged by adding the same number to a row; shifting by the row maximum keeps every exponential at most 1.
- The shift can be a constant: its derivative is multiplied by $\partial a/\partial c=0$, so the gradient is unchanged and ties never matter.
- The softmax gradient is $a_i(g_i-\sum_j a_jg_j)$; exactly-zero weights give exactly-zero gradients.
- The causal mask is lower triangular; it makes output row $t$ depend only on inputs $0,\dots,t$, exactly, so later changes leave earlier outputs bit-identical.
- Deriva masks by taking the maximum over allowed entries and multiplying by the mask before and after the exponential: no infinities, no magic constant, exact zeros, an error for an empty row, and NaN, $+\infty$ or a masked infinity in a row makes that row NaN (an allowed $-\infty$ just gets weight 0).

## Common misconceptions

- **"Subtracting the maximum is an approximation."** In exact arithmetic it changes nothing; in floating point it is what makes the result representable.
- **"The maximum must be differentiated."** Its contribution is multiplied by zero.
- **"Masking with $-\infty$ is always safe because $e^{-\infty}=0$."** A fully masked row gives $-\infty-(-\infty)=$ NaN.
- **"A masked NaN should be ignored, since it is masked."** It means upstream values are broken; the course makes it visible.

## Knowledge check

**Conceptual.** Why does the maximum have to be taken over the allowed entries only?

**Mathematical.** Weights $a=[0.25,0.75]$ and incoming gradient $g=[1,0]$. Compute $\partial L/\partial s$. Check that the two entries sum to zero and explain why they must.

**Programming.** Which line of `masked_softmax` would you remove to reproduce the "mask after exponential" overflow, and what input would show it?

**Investigation.** In `attn_weights`, add the row `[0.0, 1e12, 1.0, 2.0]` to the stability loop. Predict the printed weights before running.

::: details Answers

A masked score larger than every allowed one would otherwise become the shift, and every allowed exponential could underflow to 0, giving $0/0$. $\partial L/\partial s_i=a_i(g_i-\sum_ja_jg_j)$ with $\sum_ja_jg_j=0.25$: $[0.25\cdot0.75,\ 0.75\cdot(-0.25)]=[0.1875,-0.1875]$. They sum to zero because adding the same amount to both scores changes nothing (shift invariance), so the gradient has no component along $[1,1]$. Remove `.try_mul(&keep)` from the `shifted` line (keeping the allowed-only maximum): a masked score more than about 709 above the allowed maximum, such as `[0.0, 1000.0]` in row 0, then gives `exp(1000) = inf`, times 0, NaN. The `1e12` row prints `[1.0000, 0.0000, 0.2689, 0.7311]`, like the `1000` row: the masked score is multiplied by zero before the exponential.
:::

## Completion criteria

- [ ] I can prove shift invariance and explain why the shift is a constant in the graph.
- [ ] I can derive the softmax gradient and say what a zero weight implies.
- [ ] I can write the causal mask and state its exact guarantee.
- [ ] I can give a failing input for each rejected masking method.
- [ ] I can explain why a masked NaN still makes its row NaN.

## Next

[Positional Information](./05-positional-information) tells attention where each token is. [Scaled Dot-Product Attention](../implementation/02-scaled-dot-product-attention) implements `masked_softmax` and its tests.

New terms from this lesson: [shift invariance](/glossary/s-z#shift-invariance), [mask](/glossary/g-m#mask), [masked softmax](/glossary/g-m#masked-softmax), [causal mask](/glossary/a-c#causal-mask).
