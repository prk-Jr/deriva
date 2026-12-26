---
title: Convolution Exercises
---

# Convolution Exercises

Attempt each exercise before opening its answer. They connect the six Part IX theory lessons with the five implementation lessons. Work by hand first; where an exercise says "run", use your learner workspace after [Capstone: MLP versus CNN](/course/part-9/implementation/05-mlp-versus-cnn).

## A. Sliding a filter by hand

1. Cross-correlate the image $\begin{bmatrix}1&2&0\\0&1&3\\2&0&1\end{bmatrix}$ with the filter $\begin{bmatrix}1&0\\0&-1\end{bmatrix}$, step 1, no padding, bias 0.
2. Repeat exercise 1 with true convolution (flip the filter first). Which entries change?
3. A $3 \times 3$ filter with step 1 and padding 1 is applied to an image that is 0 except for one pixel of value 2 at $(1, 1)$. Describe the output in terms of the filter.

::: details Answers
1. Positions $(0,0)$: $1 - 1 = 0$; $(0,1)$: $2 - 3 = -1$; $(1,0)$: $0 - 0 = 0$; $(1,1)$: $1 - 1 = 0$. Output $\begin{bmatrix}0&-1\\0&0\end{bmatrix}$.
2. The flipped filter is $\begin{bmatrix}-1&0\\0&1\end{bmatrix}$, so every output changes sign: $\begin{bmatrix}0&1\\0&0\end{bmatrix}$. For this filter, flipping equals negating; in general the outputs are not simply negated.
3. The output is twice the filter rotated by 180 degrees, centred on $(1, 1)$, with entries cut off where they would leave the image. This is the [single-bright-pixel test](/course/part-9/theory/02-convolution#flip) scaled by 2.
:::

## B. Sizes and counts

4. Give the output size for: (a) $28 \times 28$, $k = 5$, $s = 1$, $p = 0$; (b) $32 \times 32$, $k = 3$, $s = 2$, $p = 1$; (c) $7 \times 10$, $k = 4$, $s = 3$, $p = 0$.
5. Count the parameters of a convolution from 16 to 32 channels with $3 \times 3$ filters. How many would a dense layer between the same two maps need if both are $16 \times 16$?
6. How many entries does the selection matrix of a $10 \times 10$ image have, with a $3 \times 3$ window, step 1 and padding 1? How many are 1?
7. Compute the receptive field of: conv $3 \times 3$ step 1, conv $3 \times 3$ step 2, conv $3 \times 3$ step 1.

::: details Answers
4. (a) $\lfloor 23/1 \rfloor + 1 = 24$: $24 \times 24$. (b) $\lfloor 31/2 \rfloor + 1 = 16$: $16 \times 16$. (c) rows $\lfloor 3/3 \rfloor + 1 = 2$, columns $\lfloor 6/3 \rfloor + 1 = 3$: $2 \times 3$.
5. $(16 \cdot 9 + 1) \cdot 32 = 4640$. Dense: $(16 \cdot 256) \cdot (32 \cdot 256) + 32 \cdot 256 = 33{,}554{,}432 + 8192 = 33{,}562{,}624$.
6. $P = 100$, so $100 \times 900 = 90{,}000$ entries. Per axis, the 10 window positions cover $2 + 3 \cdot 8 + 2 = 28$ real pixels (the two border windows overlap the padding by one), so there are $28 \times 28 = 784$ ones.
7. $r$: $1 \to 3$ (j = 1) $\to 5$ (then $j = 2$) $\to 5 + 2 \cdot 2 = 9$. A $9 \times 9$ receptive field.
:::

## C. Gradients

8. A one-dimensional signal $[1, 2, 3, 4]$ is cross-correlated with the filter $[w_0, w_1] = [1, -1]$, step 1, no padding. The loss is the sum of the outputs. Give the filter gradient and the signal gradient.
9. Using the [count of covering windows](/course/part-9/theory/05-backpropagation-through-convolution#transposed-selection) for a $4 \times 4$ image and a $3 \times 3$ window, what is the gradient of each pixel when the filter is all ones and every output gradient is 1?
10. Average pooling $2 \times 2$, step 1, no padding, on a $3 \times 3$ image; the loss is the sum of the four outputs. Give the gradient of each pixel.
11. Why does the gradient-check test of `Conv2d` pass even when the first transpose is removed from `forward`?

::: details Answers
8. Three outputs, each with gradient 1. Filter: $\partial L/\partial w_0 = 1 + 2 + 3 = 6$, $\partial L/\partial w_1 = 2 + 3 + 4 = 9$. Signal: $x_0$ gets $w_0 = 1$; $x_1$ gets $w_1 + w_0 = 0$; $x_2$ gets 0; $x_3$ gets $w_1 = -1$: $[1, 0, 0, -1]$.
9. Each window entry sends back weight 1, so each pixel receives its window count: $\begin{bmatrix}1&2&2&1\\2&4&4&2\\2&4&4&2\\1&2&2&1\end{bmatrix}$.
10. Each window sends $1/4$ to each of its pixels: corners are in 1 window ($0.25$), edge centres in 2 ($0.5$), the centre in 4 ($1$).
11. Autograd differentiates the function that was written, and finite differences measure the same function, so they agree even though the function is wrong. Only a comparison of values with an independent implementation catches it ([Convolution Layer, common mistakes](/course/part-9/implementation/02-convolution-layer#conv-mistakes)).
:::

## D. Design and layout

12. Why does `Conv2d::forward` check the input width before any reshape, when `reshape` already checks the element count?
13. Why is one selection matrix enough for every channel, and what would a matrix over all channels cost for the capstone's second convolution?
14. Why does the capstone not use Part IV's `Standardizer`?
15. Which of these are translation equivariant (away from borders): a $3 \times 3$ convolution with step 1; a $2 \times 2$ average with step 2; relu; a dense layer on the flattened map; global average pooling? Which are invariant?

::: details Answers
12. The reshape would also fail, because the batch size is read from the first axis, but with a `ReshapeMismatch` between shapes the caller never wrote. The check names the layer and the width it expects. It also keeps the code safe from computing the batch size from the total element count, which would let two one-channel images pass as one two-channel image ([Convolution Layer, Step 1](/course/part-9/implementation/02-convolution-layer#conv-step-layer)).
13. The windows are the same in every channel, and channels-first rows let a reshape put each channel in its own row. A matrix over all 8 input channels would have $8 \times 16 = 128$ rows and $8 \times 144 = 1152$ columns, 147,456 entries instead of 2,304: 64 times as many.
14. It scales each pixel position by its own spread, so the same ink gets different values at different positions, and it would multiply ink in columns that held only noise in training by about four.
15. Equivariant: the step-1 convolution and relu (relu acts on each element, so it commutes with any shift). The step-2 average is equivariant only for shifts by multiples of 2. Invariant: global average pooling. The dense layer is neither.
:::

## E. Predict, run, explain

16. Predict the output of `vision_conv` if the image is the transpose of the current one (bright bottom rows instead of bright right columns). Then edit the example and run it.
17. In `tests/translation.rs`, predict whether `global_averaging_forgets_the_position` still passes if the blob is placed at $(0, 0)$ instead of $(1, 1)$. Run it.
18. Predict the capstone's MLP accuracy on the training images themselves. Add an `evaluate(&model, train)` line to `run` and check.

::: details Answers
16. The filter detects left-to-right increases; a horizontal edge has none, so every output is 0. The weight gradient becomes the sum of the transposed patches, $\begin{bmatrix}3&3&3\\6&6&6\\9&9&9\end{bmatrix}$, and the image gradient keeps the $[-1, 0, 1]$ column pattern of the filter, because it depends on the filter and the output gradients, not on the image. Running confirms all three.
17. It fails (measured: the first differing pair of averages was 0.0357 against 0.0490): at $(0, 0)$ the blob touches the top and left borders, so some windows that contained it at $(1, 1)$ are now cut short by the padding, and the averages change. The test's third assertion relies on exactly this effect at another border position.
18. Its last-epoch training loss is 0.0170, so expect nearly every training image to be right. Measured with seed 7: 1.000 for the MLP (all 600), against 0.580 on fresh images at the same positions; the CNN scored 0.983 and the flattened-head CNN 0.953 on their training images. The MLP's gap between training and fresh images is the overfitting the capstone describes.
:::
