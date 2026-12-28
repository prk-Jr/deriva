---
track: theory
lesson: Part IX · Theory lesson 5
status: available
prerequisites:
  - text: Convolution as Matrix Multiplication
    link: /course/part-9/theory/04-convolution-as-matrix-multiplication
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
companions:
  - text: Convolution Layer
    link: /course/part-9/implementation/02-convolution-layer
---

# Backpropagation Through Convolution

<LessonMeta />

Because the convolution is built from matrix products, reshapes and transposes, its backward pass is already written: Part III's rules for those operations, applied in reverse order. This lesson follows the gradient through each step, shows that the gradient with respect to the image is a multiplication by the transposed selection matrix, which adds each patch value back to the pixel it came from, and lists what this approach costs.

## Learning objectives

- Derive the gradients of the filter, the bias and the image from the matrix-product rule.
- Explain the filter gradient as a sum over positions and compute it for a small example.
- Explain the image gradient as the transposed selection: a scatter that adds values back.
- Relate the image gradient to a convolution with the rotated filter.
- Explain why no new autograd operation is needed, what it costs, and how NaN spreads.

## 1. Three products, three rules {#three-rules}

Drop the batch and channel bookkeeping for a moment and write the forward pass as three steps:

$$
P = X S, \qquad R = \operatorname{regroup}(P), \qquad Y = R W + \mathbf{1} b .
$$

$X$ holds one channel per row, $S$ is the selection matrix, $\operatorname{regroup}$ is the reshape–transpose–reshape that makes each row one patch across all channels, $W$ is the $[C k^2, F]$ filter matrix, and $\mathbf{1} b$ adds the bias to every row. Let $G = \partial L / \partial Y$ be the gradient arriving from later layers, one number per output.

Part III derived the rule for a product $C = AB$: $\partial L/\partial A = G B^\top$ and $\partial L/\partial B = A^\top G$ ([the gradients of a product](/course/part-3/theory/08-matrix-multiplication#gradients)). Applied backwards through the three steps:

$$
\frac{\partial L}{\partial W} = R^\top G, \qquad
\frac{\partial L}{\partial b} = \mathbf{1}^\top G, \qquad
\frac{\partial L}{\partial R} = G W^\top,
$$

$$
\frac{\partial L}{\partial P} = \operatorname{regroup}^{-1}\!\left(\frac{\partial L}{\partial R}\right), \qquad
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial P}\, S^\top .
$$

$\operatorname{regroup}^{-1}$ needs no derivation: the backward rule of a reshape reshapes the gradient back, and the backward rule of a transpose transposes it back ([the backward rules](/course/part-3/theory/10-tensor-differentiation#rules)). The bias gradient is the column sum of $G$, which is what broadcasting's backward rule computes.

## 2. The filter gradient sums over positions {#filter-gradient}

Row $(n, q)$ of $R$ is the patch of image $n$ at position $q$, so

$$
\frac{\partial L}{\partial W_{jf}} = \sum_{n, q} R_{(n,q),\,j}\; G_{(n,q),\,f} :
$$

each patch, weighted by how much the loss cares about that filter's output there, summed over every position of every image. This is parameter sharing's summed gradient ([parameter sharing](./03-channels-filters-and-sharing#sharing)) written as one product.

For the edge example of [Convolution and Cross-Correlation](./02-convolution#sliding), with the loss equal to the sum of the nine outputs, $G$ is all ones and the filter gradient is the sum of the nine patches. The image rows are $[0, 0, 1, 1, 1]$. The windows starting at columns 0, 1 and 2 hold $[0, 0, 1]$, $[0, 1, 1]$ and $[1, 1, 1]$ in every row, so the window's left column sums to $1$ over the three horizontal positions, its middle column to $2$, its right column to $3$; three vertical positions triple each. The [convolution example](../implementation/02-convolution-layer) prints

```text
weight gradient (sum of the 9 patches):
[[3, 6, 9],
 [3, 6, 9],
 [3, 6, 9]]
bias gradient: [9.0]
```

## 3. The image gradient is the transposed selection {#transposed-selection}

$S$ copies pixel $i$ into every column that selects it. Its transpose $S^\top$ has one row per patch entry and one column per pixel. Multiplying a row of patch gradients by $S^\top$ gives, for pixel $i$,

$$
\left(g S^\top\right)_i = \sum_j g_j S_{ij} = \sum_{\text{entries } j \text{ that selected pixel } i} g_j .
$$

Every patch entry sends its gradient back to the pixel it was copied from, and a pixel that was copied into several windows **adds** the gradients from all of them. This is a scatter with addition (col2im is the usual name for it in im2col code). You never write $S^\top$ yourself: `Var::matmul`'s backward rule computes $G B^\top$ by taking a transposed view of $B$, which `Tensor::matmul` copies into contiguous order for the duration of that product.

Sending a gradient of 1 from every patch entry back counts how many windows cover each pixel. For a $4 \times 4$ image and a $3 \times 3$ window without padding:

$$
\begin{bmatrix} 1&2&2&1\\ 2&4&4&2\\ 2&4&4&2\\ 1&2&2&1 \end{bmatrix}
$$

(the test `ones_sent_back_count_the_windows_covering_each_pixel`). Corners are seen once, central pixels four times, as [the lesson on padding](./02-convolution#padding) said.

In the edge example, $\partial L/\partial R = G W^\top$ gives every patch entry the filter weight at that entry: $-1$ for the left column, 0 for the middle, $1$ for the right. Pixel $(2, 0)$ lies in the left column of the three windows that start in column 0 and cover row 2, so it receives $-3$; pixel $(0, 0)$ is in only one window and receives $-1$. The example prints the whole map:

```text
image gradient:
[[-1, -1, 0, 1, 1],
 [-2, -2, 0, 2, 2],
 [-3, -3, 0, 3, 3],
 [-2, -2, 0, 2, 2],
 [-1, -1, 0, 1, 1]]
```

## 4. It is a convolution too {#full-convolution}

Write the scatter pixel by pixel for one channel, step 1 and no padding. Pixel $(y, x)$ was under filter entry $(d_y, d_x)$ at position $(y - d_y, x - d_x)$, whenever that position exists. So

$$
\frac{\partial L}{\partial X[y, x]} = \sum_{d_y, d_x} K[d_y, d_x]\; G[y - d_y,\; x - d_x],
$$

with $G$ taken as 0 outside the output. The index of $G$ decreases as $d_y$ grows: this is a true convolution ([§3 of the convolution lesson](./02-convolution#flip)) of the output gradient with the filter, over the output padded by $k - 1$ zeros on every side, sometimes called a "full" convolution. Equivalently, it is a cross-correlation with the filter rotated by 180 degrees. With a step greater than 1, zeros appear between the entries of $G$ before this convolution, which is why the operation is often called a **transposed convolution**. You do not need to implement any of these forms: multiplying by $S^\top$ is all of them at once.

## 5. Why no new operation is needed, and what it costs {#no-new-op}

Every step of the forward pass is `matmul`, `reshape`, `transpose` or `try_add`, and Part III already verified each of their backward rules against finite differences. The tests of `Conv2d` check the composition the same way (`gradients_match_finite_differences`, for the image, the filters and the bias). A dedicated convolution operation would be faster but would need its own backward rule, its own tests and changes to the engine's `Op` enum.

The price is extra work:

- **The selection product itself.** As measured in [the cost section](./04-convolution-as-matrix-multiplication#cost), multiplying by a dense $S$ does far more arithmetic than copying patches, in the forward pass and again in the backward pass ($\partial L/\partial P \cdot S^\top$).
- **A gradient nobody wants.** `Var::matmul`'s backward rule computes the gradients of both operands, then `backward` keeps only those of operands that require one. The selection matrix is a constant, so $X^\top \cdot \partial L/\partial P$, an $S$-shaped product, is computed and thrown away in every convolution whose input requires a gradient. In the capstone's second convolution, with batches of 20, that is $16 \times 160 \times 144 = 368{,}640$ multiply-adds per batch.
- **No cost for the first layer's patches.** When the input is data (`Var::constant`), $X S$ has no operand that requires a gradient, so `Var::computed` records no history for it and the backward pass never visits it. To see the image gradient in the example, the image is created with `Var::new` instead.

## 6. NaN spreads through the zeros {#nan}

$0 \times \text{NaN}$ is NaN. Each column of $S$ multiplies **every** pixel of the channel, mostly by 0, so a single NaN pixel makes every patch entry of its channel NaN, not only the entries of windows that contain it. After regrouping, every output of that image is NaN, and so is the filter gradient, which sums over all patches. Other images in the batch are separate rows and their outputs stay finite. The test `a_nan_pixel_spoils_its_own_image_but_not_the_others` checks these statements on a one-channel input, with the loss `y.sum()`; there the bias gradient also stays finite, because a sum sends the gradient $G = 1$ to every output whatever the outputs are, and the bias gradient is a sum of $G$. That last point does not hold for a real loss. With mean squared error the NaN outputs make the loss NaN and make $G$ NaN in the bad image's rows, so the filter and bias gradients are both NaN (the input gradient of the other image stays finite); `cross_entropy` refuses NaN logits with a `NotFinite` error instead.

This differs from a convolution computed with loops, where a NaN would spread only to the outputs whose windows contain it. Neither hides the NaN, which is what the course requires ([non-finite numbers must remain visible](/course/part-4/theory/03-activation-functions#non-finite)), but you should not expect the location of NaN outputs to tell you where the bad pixel is.

## Key ideas {#key-ideas}

- The convolution's backward pass is Part III's rules for `matmul`, `reshape`, `transpose` and broadcasting `try_add`, applied in reverse; no new rule is needed.
- The filter gradient $R^\top G$ sums each patch weighted by its output gradient over every position and image; with unit gradients it is the sum of the patches.
- The image gradient multiplies by $S^\top$: each patch entry's gradient is added back to the pixel it was copied from, so pixels covered by several windows accumulate several contributions.
- Pixel by pixel, that scatter is a full convolution of the output gradient with the filter (a cross-correlation with the rotated filter); with a step it becomes a transposed convolution.
- The approach computes a wasted $S$-shaped gradient in later layers and spreads one NaN pixel to its whole image through $0 \times \text{NaN}$, while other images stay finite.

## Common misconceptions

- **Backpropagating through convolution needs a special algorithm.** For this construction it needs only the rules for the operations used.
- **A constant operand costs nothing in the backward pass.** Its gradient is computed and discarded by the current `matmul` rule.
- **The image gradient is the filter gradient transposed.** They are different sums: one over positions per filter entry, one over windows per pixel.
- **A NaN output marks the window that contains the NaN pixel.** With the dense selection matrix, the whole image becomes NaN.

## Knowledge check

**Conceptual.** Why is a pixel covered by four windows likely to receive a larger gradient than a corner pixel, for the same output gradients?

**Mathematical.** For a one-dimensional signal $[x_0, x_1, x_2, x_3]$, a filter $[w_0, w_1]$ with step 1 and no padding, and output gradients $[g_0, g_1, g_2]$, write $\partial L / \partial x_i$ for every $i$.

**Programming.** In the edge example, what would `image.grad()` return if the image were created with `Var::constant`? Why?

**Investigation.** Change one pixel of the edge example's image to `f64::NAN` and predict which of the outputs, the weight gradient and the bias gradient become NaN before running it.

::: details Answers

Its gradient is a sum of four contributions instead of one; unless they cancel, it is larger. $\partial L/\partial x_0 = w_0 g_0$, $\partial L/\partial x_1 = w_1 g_0 + w_0 g_1$, $\partial L/\partial x_2 = w_1 g_1 + w_0 g_2$, $\partial L/\partial x_3 = w_1 g_2$: the output gradients convolved with the filter. `None`: a constant does not require a gradient, so the backward pass gives it none and `grad()` returns `None` (the example's `unwrap` would then panic). All nine outputs and every weight gradient become NaN; the bias gradient stays $[9]$, because it is the sum of the output gradients, and the example's loss is the sum of the outputs, so every output gradient is 1 even when the output is NaN. With a loss that depends on the outputs it would be NaN too ([§6](#nan)).
:::

## Completion criteria

- [ ] I can derive the three gradients from the matrix-product rule.
- [ ] I can compute the filter and image gradients of the edge example by hand.
- [ ] I can explain the transposed selection as a scatter with addition, and relate it to convolution with the rotated filter.
- [ ] I can state what this construction costs and how it treats NaN.

## Next

[Pooling and CNN Architecture](./06-pooling-and-cnn-architecture) adds pooling and assembles the network. [Convolution Layer](../implementation/02-convolution-layer) checks these gradients against finite differences.

New terms from this lesson: [transposed selection](/glossary/s-z#transposed-selection), [transposed convolution](/glossary/s-z#transposed-convolution), [col2im](/glossary/a-c#col2im).
