---
track: theory
lesson: Part IX · Theory lesson 3
status: available
prerequisites:
  - text: Convolution and Cross-Correlation
    link: /course/part-9/theory/02-convolution
  - text: Weights and Biases
    link: /course/part-4/theory/02-weights-and-biases
companions:
  - text: Convolution Layer
    link: /course/part-9/implementation/02-convolution-layer
---

# Channels, Filters and Parameter Sharing

<LessonMeta />

A real convolutional layer reads several channels and writes several. Its weights are few because every position reuses them. This lesson counts those weights, shows that a shared weight's gradient is a sum over positions, and states precisely in what sense a convolution "moves with" its input.

## Learning objectives

- Describe a filter over $C$ input channels and a layer of $F$ filters, with its weight and bias shapes.
- Count a convolutional layer's parameters and compare them with a dense layer.
- Explain parameter sharing and why a shared weight's gradient sums contributions.
- Define translation equivariance and invariance, prove equivariance for step 1, and name what breaks it.

## 1. Many channels in {#channels-in}

When the input has $C$ channels, each filter has one $k \times k$ grid of weights **per channel**, $C \cdot k^2$ weights in all. At each position it multiplies every channel's window by that channel's grid and adds everything, plus one bias:

$$
Y[o_y, o_x] = b + \sum_{c=0}^{C-1} \sum_{d_y=0}^{k-1} \sum_{d_x=0}^{k-1} K[c, d_y, d_x]\; X[c,\; o_y s + d_y - p,\; o_x s + d_x - p].
$$

One filter therefore produces one feature map, whatever $C$ is. A filter can combine evidence across channels: in the capstone's second layer, it can respond where the first layer's "horizontal bar" map and "vertical bar" map are both active, which is a plus sign (`+`, the course's `Plus` shape).

## 2. Many filters out {#filters-out}

A layer usually has $F$ filters, each with its own weights and bias, and produces $F$ feature maps: an output with $F$ channels. Deriva stores the weights as one matrix of shape $[C k^2, F]$:

- column $f$ holds filter $f$;
- row $c k^2 + d_y k + d_x$ holds the weight for channel $c$ at window entry $(d_y, d_x)$.

This is the orientation of Part IV's `Linear` weight, `[inputs, outputs]` (see [the shape convention](/course/part-4/theory/02-weights-and-biases#shapes)): a patch, listed in the same order, is a row of $C k^2$ inputs, and multiplying it by the weight matrix applies all $F$ filters at once. The bias has shape $[F]$.

## 3. Counting parameters {#parameter-count}

A layer with $C$ input channels, $F$ filters and $k \times k$ windows has

$$
(C k^2 + 1)\, F
$$

parameters, independent of the image size. The capstone's networks:

| Layer | Input | Output | Parameters |
| --- | --- | --- | --- |
| Conv $3 \times 3$, 1 → 8 channels | $1 \times 8 \times 8$ | $8 \times 8 \times 8$ | $(9 + 1) \cdot 8 = 80$ |
| Average $2 \times 2$, step 2 | $8 \times 8 \times 8$ | $8 \times 4 \times 4$ | 0 |
| Conv $3 \times 3$, 8 → 16 channels | $8 \times 4 \times 4$ | $16 \times 4 \times 4$ | $(72 + 1) \cdot 16 = 1168$ |
| Global average | $16 \times 4 \times 4$ | 16 | 0 |
| Linear 16 → 4 | 16 | 4 | 68 |

The total is 1316. The MLP with widths $[64, 19, 4]$ has $(64 \cdot 19 + 19) + (19 \cdot 4 + 4) = 1315$, which is why the capstone uses 19 hidden units. For comparison, a dense layer mapping the $8 \times 8$ image to an output of the same size as the first convolution's ($8 \times 8 \times 8 = 512$ numbers) would need $64 \cdot 512 + 512 = 33{,}280$ parameters.

## 4. Parameter sharing {#sharing}

**Parameter sharing** means one parameter is used in many places in the same computation. A filter weight is used at every position of every image in the batch. The bias of a dense layer was already shared across the rows of a batch, and Part IV showed that its gradient is then the sum of one contribution per row ([shared use means summed gradients](/course/part-4/theory/02-weights-and-biases#batch-gradients)). The same rule applies here, with positions as well as images:

$$
\frac{\partial L}{\partial K[c, d_y, d_x]} = \sum_{\text{images}} \sum_{o_y, o_x} \frac{\partial L}{\partial Y[o_y, o_x]}\; X[c,\; o_y s + d_y - p,\; o_x s + d_x - p].
$$

When every output's gradient is 1 (the loss is the sum of the outputs), the gradient of the filter is the **sum of all patches**. For the edge example of the previous lesson, each window column's pixels add up to 3, 6 and 9 over the nine windows, so the filter gradient is $\begin{bmatrix}3&6&9\end{bmatrix}$ in every row. The [convolution example](../implementation/02-convolution-layer) prints this. The bias gradient is the number of positions, 9.

## 5. Translation equivariance {#equivariance}

Let $T$ shift an image by $(a, b)$: $(TX)[y, x] = X[y - a, x - b]$, with zeros shifted in. A function $f$ is **translation equivariant** if shifting the input shifts the output by the corresponding amount: $f(TX) = T'f(X)$.

For step 1 and positions away from the border, a convolutional layer is equivariant with the same shift. Substitute the shifted image into the formula of §1 with $s = 1$:

$$
\begin{aligned}
f(TX)[o_y, o_x] &= b + \sum_{c, d_y, d_x} K[c, d_y, d_x]\; X[c,\; o_y + d_y - p - a,\; o_x + d_x - p - b] \\
&= f(X)[o_y - a,\; o_x - b].
\end{aligned}
$$

The same weights meet the same pixels, one shift later. That is parameter sharing seen from the outside: the detector is the same everywhere, so a pattern that moves produces the same response, moved.

The equation holds exactly only where nothing involved crosses the border:

- **Borders.** Near the edge, a window of the shifted image may see padding where the original saw pixels, or the reverse. The test `shifting_the_image_shifts_every_feature_map` checks equality only for positions whose windows stay away from the image content's edge effects.
- **Step greater than 1.** With step $s$, the output only exists at every $s$-th position, so a shift by a multiple of $s$ moves the output by a whole number of positions, and other shifts do not move it at all in this sense. The test `a_one_pixel_shift_is_not_seen_through_a_step_of_two` shows the output changes in another way.
- **Pooling with a step.** A $2 \times 2$ average with step 2 is a step-2 operation, with the same limitation.

## 6. Translation invariance {#invariance}

A function is **translation invariant** if shifting the input leaves the output unchanged: $f(TX) = f(X)$. A feature map is not invariant, since its pattern moves. Averaging a feature map over **all** positions is: when the input moves, the same values appear at other positions and their mean does not change (up to rounding, and away from borders). The test `global_averaging_forgets_the_position` checks this for an object placed at two interior positions, and that the result differs when the object reaches the border.

Equivariance is therefore not enough for a classifier to transfer. A network that ends with "flatten the feature maps and apply a dense layer" gives each position its own head weights: its features move with the shape, but the head has never learned what those features mean at the new positions. The capstone measures this with a third model of exactly that form.

## 7. Rust: one interface, one more layer {#rust-conv-layer}

`Conv2d` implements Part IV's [`Layer` trait](/course/part-4/theory/04-layers-and-networks#rust-layers): `forward`, `parameters` and `describe`. Because `Sequential` holds `Vec<Box<dyn Layer>>`, a convolutional layer, an activation, a pooling layer and a `Linear` can sit in one list, and `fit`, `evaluate` and the optimizers work unchanged. `parameters` returns handles to the filter and bias leaves; the constant selection matrix stored in the layer is not a parameter and is never updated. `Init::sample(C·k², F)` gives a `[C·k², F]` matrix whose fan-in, the number of inputs to each filter, is exactly what He initialisation needs ([Xavier and He choices](/course/part-4/theory/09-weight-initialization#xavier-he)).

## Key ideas {#key-ideas}

- A filter has one $k \times k$ grid per input channel and gives one feature map; $F$ filters give $F$ output channels. Deriva stores them as a $[C k^2, F]$ matrix, one filter per column, plus a bias of shape $[F]$.
- A layer has $(C k^2 + 1) F$ parameters, independent of the image size. The capstone CNN has 1316, the comparison MLP 1315.
- Parameter sharing reuses each weight at every position and in every image, so its gradient is a sum over all of them; with unit output gradients, the filter gradient is the sum of the patches.
- Convolution with step 1 is translation equivariant away from the border: shifting the input shifts the output. Borders, steps above 1 and pooling with a step break it.
- Averaging a feature map over all positions is translation invariant. A flattened map with a dense head is not, because its head weights are tied to positions.

## Common misconceptions

- **A convolutional layer is translation invariant.** It is equivariant (its output moves). Invariance needs something like global averaging.
- **Parameter count grows with the image.** It depends only on $C$, $F$ and $k$; the work and the activations grow with the image.
- **Each output channel looks at one input channel.** Every filter spans all input channels.
- **Sharing makes gradients smaller.** It makes them sums over many positions, often larger than any single contribution.

## Knowledge check

**Conceptual.** Why does a flattened-head CNN trained on shapes at the left have no reason to classify shapes on the right correctly, even though its convolution is equivariant?

**Mathematical.** Count the parameters of a $5 \times 5$ convolution from 3 channels to 10, and of a dense layer from a $3 \times 32 \times 32$ image to $10 \times 28 \times 28$ outputs.

**Programming.** `Conv2d::parameters` returns two handles. What would go wrong if it also returned the selection matrix's handle?

**Investigation.** Before running the translation tests in [Pooling](../implementation/03-pooling), predict for which output positions `shifting_the_image_shifts_every_feature_map` can require exact equality. Then read the loop bounds in the test.

::: details Answers

The dense head has separate weights for every position of the feature maps; positions on the right never had large activations in training, so their weights were never shaped by the classes. Convolution: $(3 \cdot 25 + 1) \cdot 10 = 760$. Dense: $3072 \cdot 7840 + 7840 = 24{,}092{,}320$. The selection matrix is a constant leaf with no gradient, so an optimizer's step would fail with a missing gradient (and if it had one, updating it would stop the layer from taking the right patches). Positions whose windows see the same pixels before and after the shift: the test shifts by one row and two columns and compares rows 1 to 7 and columns 2 to 7, where the shifted map has a matching original position; the positions it skips are those whose original position would lie outside the map.
:::

## Completion criteria

- [ ] I can give weight and bias shapes for any convolutional layer and count its parameters.
- [ ] I can explain why a shared weight's gradient is a sum, with the edge example's numbers.
- [ ] I can prove equivariance for step 1 and name three things that break it.
- [ ] I can explain the difference between equivariance and invariance with the capstone's three models.

## Next

[Convolution as Matrix Multiplication](./04-convolution-as-matrix-multiplication) shows how the layer is computed with the existing tensor operations. [Convolution Layer](../implementation/02-convolution-layer) builds it.

New terms from this lesson: [parameter sharing](/glossary/n-r#parameter-sharing), [translation equivariance](/glossary/s-z#translation-equivariance), [translation invariance](/glossary/s-z#translation-invariance).
