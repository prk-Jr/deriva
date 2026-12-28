# Attention Explorer

**Attention** lets every position of a sequence gather information from the others. Each position has a **query** (what it looks for), a **key** (what it offers to be matched) and a **value** (what it hands over). The scores of all queries against all keys, scaled by $\sqrt{d_k}$, go through a softmax along each row, and the weights mix the value rows:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}\right)V.
$$

Here $Q$, $K$ and $V$ have one row per token, and $d_k$ is the width of a query and a key. [Attention](/course/part-10/theory/03-attention) explains each part, and [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking) explains the row-maximum shift and the causal mask.

<AttentionExplorer />

## How to use it

- Choose an **example**, or type your own entries into $Q$, $K$ and $V$ (press Enter or leave the box to apply; Escape restores the last value).
- Press **Next step** to reveal one stage at a time: raw scores $QK^{\mathsf T}$, scaled scores, the row-maximum shift and exponentials, the softmax weights, and the outputs $AV$.
- Pick a **query row** to follow one token through every stage. Its row is marked with ▸ in each table, and the panels spell out its scores, which keys it attends to, and the weighted sum that gives its output.
- **Causal mask** stops each query from looking at later keys. Masked entries have a dashed border and the screen-reader text "masked".
- The live summary under the instrument describes the current step and the selected query in words.

The arithmetic follows the Part X code operation for operation: the scores are multiplied by $1/\sqrt{d_k}$, each row is shifted by its largest *allowed* score, and the mask multiplies the shifted score before the exponential and the exponential after it. So the numbers agree with what [Scaled Dot-Product Attention](/course/part-10/implementation/02-scaled-dot-product-attention#step-run) prints, to the four decimals shown.

## Guided experiments

1. **Check the hand calculation.** With the *Theory lesson 3* example, select query 0 and show all steps. Its weights are $0.4011, 0.1978, 0.4011$ and its output is $[0.8022, 0.5989]$, as computed by hand in [Weights and the output](/course/part-10/theory/03-attention#formula).
2. **The shift changes nothing.** At the row-maximum step, compare the weights with and without the shift: the largest difference is at the level of rounding. Now choose *Large scores*. Without the shift, row 2 would be NaN, because $e^{1272.8}$ overflows. [Why](/course/part-10/theory/04-softmax-stability-and-masking#shift).
3. **Masking.** Turn on the causal mask in the first example. Query 0 can see only itself, so its weight is exactly $1$; query 1's weights become $0.3302, 0.6698, 0$. Query 2 sees everything and does not change. [The causal mask](/course/part-10/theory/04-softmax-stability-and-masking#causal-mask).
4. **A lookup by position.** Choose *Look one back*. Each output is close to the token one position earlier, the lookup the [k-back task](/course/part-10/implementation/04-transformer-and-k-back-task#kback-task) must learn. Change the 4s in $Q$ and $K$ to 1s: the weights spread out and the copy becomes a blur.
5. **Equal scores.** With *Equal keys*, every weight is $1/3$ and every output is the average of the value rows. One score much larger than the rest gives a hard lookup; equal scores give a plain average.
6. **Temperature.** Lower $\tau$ towards $0.1$ and the weights approach a hard lookup on the largest score, shared between tied keys (query 0 of the first example gets $0.4998, 0.0004, 0.4998$); raise it and they flatten towards uniform. The Part X attention has no $\tau$: it is the sampling temperature of [Training Language Models](/course/part-10/theory/07-training-language-models), applied here to attention scores.
7. **NaN stays visible.** Type `NaN` into one entry of $K$. Every row becomes NaN, because every query scores that key, and a masked NaN still counts: $\text{NaN}\cdot 0$ is NaN. A NaN in $Q$ breaks only that query's row, and a NaN in $V$ only the output column it sits in. [NaN and infinity stay visible](/course/part-10/theory/04-softmax-stability-and-masking#nan).

## Limits

The examples have three or four tokens and widths up to four, small enough to read every number. The matrices are typed directly: the projections $XW_Q$, $XW_K$, $XW_V$ and several heads are left out (see [Several heads](/course/part-10/theory/03-attention#multi-head)). The browser computes in TypeScript with IEEE 754 binary64, the same format as Rust's `f64`; `Math.exp` and Rust's `f64::exp` can differ in the last digits, which four decimals hide.
