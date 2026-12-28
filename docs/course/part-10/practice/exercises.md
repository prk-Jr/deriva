---
title: Attention and Transformer Exercises
---

# Attention and Transformer Exercises

Attempt each exercise before opening its answer. They cover the seven Part X theory lessons and the five implementation lessons. Exercises marked *run* expect the learner workspace after [A Character Language Model](/course/part-10/implementation/05-character-language-model).

## A. Tokens and embeddings

1. Build the character vocabulary of `abracadabra` and encode the word.
2. An embedding table is $E=\begin{bmatrix}1&0\\0&1\\2&2\end{bmatrix}$. Write the one-hot chooser for tokens $[2,2,1]$ and the embedded matrix.
3. For the same tokens, the gradient arriving at the embeddings is all ones. Give $\partial L/\partial E$. Which row stays at zero, and what does that mean for training?
4. Count the multiply-adds of the one-hot product for $T=32$, $V=60$, $d=32$, and the number of values a gather would copy.

::: details Answers
1. Sorted distinct characters `a`, `b`, `c`, `d`, `r` (ids 0 to 4); `abracadabra` becomes `[0, 1, 4, 0, 2, 0, 3, 0, 1, 4, 0]`.
2. Chooser $\begin{bmatrix}0&0&1\\0&0&1\\0&1&0\end{bmatrix}$; output $\begin{bmatrix}2&2\\2&2\\0&1\end{bmatrix}$.
3. $X^{\mathsf T}G$: row 0 $[0,0]$, row 1 $[1,1]$, row 2 $[2,2]$. Token 0 does not occur, so its row gets no gradient and, with Adam starting from zero moments, never moves ([Theory 2 §3](/course/part-10/theory/02-embeddings#gradient)).
4. $32\times60\times32=61{,}440$ multiply-adds; a gather copies $32\times32=1{,}024$ values.
:::

## B. Attention by hand

5. Two positions, $d_k=1$, identity projections, inputs $x_0=1$, $x_1=3$. Compute the unmasked weights and outputs.
6. Same inputs with the causal mask. Compute the weights and outputs.
7. Query and key entries are independent with mean 0 and variance 1. What is the standard deviation of their dot product for $d_k=16$, before and after scaling?
8. A model has width 8 and 2 heads. Give the shapes of $W_Q^{(1)}$, the head output, $W_O^{(1)}$, and the attention output.

::: details Answers
5. Scores $x_ix_j$: $\begin{bmatrix}1&3\\3&9\end{bmatrix}$. Row 0: softmax$(1,3)=[0.1192,0.8808]$, output $0.1192+3\times0.8808=2.7616$. Row 1: softmax$(3,9)=[0.0025,0.9975]$, output $\approx2.9951$.
6. Row 0 sees only itself: weight 1, output 1. Row 1 is unchanged: $\approx2.9951$.
7. Variance $d_k=16$, standard deviation 4; after dividing by $\sqrt{16}=4$, standard deviation 1 ([Theory 3 §3](/course/part-10/theory/03-attention#scaling)).
8. $W_Q^{(1)}$: $[8,4]$; head output $[T,4]$; $W_O^{(1)}$: $[4,8]$; attention output $[T,8]$, the sum of the two projected heads.
:::

## C. Softmax and masking

9. Weights are $[0.5,0.5,0]$ (the last entry masked) and the incoming gradient is $g=[2,0,7]$. Compute $\partial L/\partial s$.
10. Explain, with the formula, why a masked score of $10^{300}$ cannot overflow in `masked_softmax`.
11. A row's allowed scores are $[2, \text{NaN}]$. What are the row's weights, and what do the other rows get?
12. Why does `masked_softmax` return an error for a mask row of zeros instead of uniform weights?

::: details Answers
9. $\sum_ja_jg_j=1$; $\partial L/\partial s=[0.5(2-1),\,0.5(0-1),\,0]=[0.5,-0.5,0]$. The masked entry's gradient is exactly 0.
10. The shifted score is multiplied by the mask before the exponential: $e^{0\cdot(10^{300}-m)}=e^0=1$, then multiplied by 0 again. Nothing large ever reaches `exp` ([Theory 4 §5](/course/part-10/theory/04-softmax-stability-and-masking#masking-methods)).
11. Every weight of that row is NaN; other rows have their own maxima and sums and stay finite. The test `nan_anywhere_in_a_row_makes_that_row_nan` checks it.
12. Softmax over no positions is undefined; any number returned would be invented. Uniform weights over masked positions would also leak exactly what the mask hides.
:::

## D. Positions and the block

13. Compute $\mathrm{PE}(2)$ for $d=2$, and $\mathrm{PE}(1)\cdot\mathrm{PE}(4)$ for $d=2$ without computing the codes.
14. Layer-normalize the row $[0, 0, 3, 3]$ with $\varepsilon=0$, then with gain $[1,1,2,2]$ and shift $[0,0,0,1]$.
15. Count the parameters of a block with $d=32$, 2 heads, hidden 64, and of the whole language model of Implementation lesson 5 ($V=60$).
16. Explain why removing the first residual connection breaks the identity test but not the causality test.

::: details Answers
13. $[\sin 2,\cos 2]\approx[0.9093,-0.4161]$. $\mathrm{PE}(1)\cdot\mathrm{PE}(4)=\cos(3)\approx-0.9900$, depending only on the offset 3.
14. $\mu=1.5$, $\sigma^2=2.25$, normalized $[-1,-1,1,1]$; with gain and shift $[-1,-1,2,3]$.
15. Block: $4\cdot32+4\cdot32^2+2\cdot32\cdot64+64+32=128+4096+4096+96=8{,}416$. Model: embeddings $60\cdot32=1{,}920$, block $8{,}416$, final norm 64, output $32\cdot60+60=1{,}980$, total $12{,}380$, as the example prints.
16. Without it, `h` is the attention output alone, which is not $X$ when the branches are zero (`the_mlp_is_not_a_linear_map` fails too). Causality still holds: every remaining operation is row-wise or masked.
:::

## E. Training and generation

17. A validation loss is 2.30 nats per character. What is the perplexity? How does it compare with a uniform model over 60 characters?
18. Why does `train_step` give the same gradient as one backward pass through the mean of the batch's losses?
19. Scores $[0, \ln 3]$, temperature 2. Give the sampling probabilities.
20. At $T=256$, $d=32$, $n=64$, which part of a block dominates: the $T^2$ terms or the rest?

::: details Answers
17. $e^{2.30}\approx9.97$, against 60 for uniform guessing.
18. Each `backward` adds the gradient of $L_b/B$; differentiation is linear, so the sum is the gradient of $\frac1B\sum_bL_b$ ([Theory 7 §2](/course/part-10/theory/07-training-language-models#batches)).
19. Divide by 2: $[0, \tfrac12\ln3]$, so odds $1:\sqrt3$, probabilities $\approx[0.366, 0.634]$.
20. $T^2$ terms: $2\times256^2\times32\approx4.19$ million. Rest: $4\times256\times32^2+2\times256\times32\times64\approx2.10$ million. The $T^2$ terms already dominate.
:::

## F. Predict, run, explain

21. *Run.* Predict what `cargo run --quiet --example attn_weights` prints for the stability row `[0.0, 1e300, 1.0, 2.0]` if you add it to the loop. Then run it.
22. *Run.* Predict the number of tests that fail in `tests/attention.rs` if `causal_mask` returns all ones. Run it, then restore.
23. *Explain.* The no-positions k-back model reached 523 of 1,400, far above the 175 that guessing gives. Does that show it used the order of the tokens? Compare it with the rule "guess the most frequent token among positions $0,\dots,t-1$".
24. *Explain.* Why does the language model example hold out the *last* tenth of the text instead of random windows?

::: details Answers
21. `[1.0000, 0.0000, 0.2689, 0.7311]`: the masked score is multiplied by zero before `exp`.
22. In the reference run four of the ten tests failed: `rows_sum_to_one_and_masked_weights_are_exactly_zero`, `huge_scores_do_not_overflow_and_shifts_change_nothing` (the score of 1000 "in the future" is now allowed and takes all the weight), `softmax_gradients_match_finite_differences_and_skip_masked_scores` (the "masked" gradients are no longer zero) and `a_causal_head_never_looks_ahead`. The NaN test still passes: with no mask, a NaN still makes its row NaN.
23. No. That order-blind rule scores 519 of 1,400 on the same test set (37.05% expected over all sequences), and the best order-blind loss is about 1.345, below the model's 1.4810. The mask separates past from future, so the answer is among the visible tokens; counting them needs no order. A causal model *can* learn something about position without codes (position $t$ sees $t+1$ keys, so averages change with $t$), but this run does not show it ([Theory 5 §5](/course/part-10/theory/05-positional-information#causal-leak)).
24. Random validation windows overlap training windows, so the model would be scored on characters it trained on. A contiguous tail cannot overlap.
:::
