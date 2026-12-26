---
track: theory
lesson: Part IX · Theory lesson 4
status: available
prerequisites:
  - text: Channels, Filters and Parameter Sharing
    link: /course/part-9/theory/03-channels-filters-and-sharing
  - text: Matrix Multiplication
    link: /course/part-3/theory/08-matrix-multiplication
companions:
  - text: Patches as a Matrix
    link: /course/part-9/implementation/01-patches-as-a-matrix
  - text: Convolution Layer
    link: /course/part-9/implementation/02-convolution-layer
---

# Convolution as Matrix Multiplication

<LessonMeta />

The engine you built has no convolution operation, and this part does not add one. Taking the patches of an image is a linear map, so it can be written as a product with a constant matrix of zeros and ones. A convolution is then two matrix products with some reshaping in between, and the existing `Var` operations already know how to differentiate all of it. This lesson builds that construction, traces its shapes, and measures what it costs.

## Learning objectives

- Explain why patch extraction is linear and describe its 0/1 selection matrix.
- Trace the shapes of a batch through the convolution as products, reshapes and transposes.
- Explain why one selection matrix serves every channel, and why channels-first order makes that cheap.
- Express average pooling as a product with a constant matrix.
- Estimate and read measurements of the selection matrix's memory and time, and name the methods real libraries use instead.

## 1. Taking patches is linear {#linear}

Write all the patches of one channel side by side in one long row: for each position in turn, the $k^2$ pixels of its window, row by row. Every number in that row is either one pixel of the image or a padding zero. Two consequences follow. Taking the patches of $X_1 + X_2$ gives the sum of the patches of $X_1$ and of $X_2$; taking the patches of $\alpha X$ gives $\alpha$ times the patches. A map with both properties is **linear**, and every linear map from one row of numbers to another is multiplication by a matrix.

The technique of laying patches out as rows or columns and then using one matrix product for the filters is known as **im2col** ("image to columns"). Chellapilla, Puri and Simard described it in 2006 for document-recognition networks, as a way to use fast matrix-multiplication routines ([bibliography](/reference/bibliography#part-ix-sources)). They copy the patches with loops; here the copy itself is a matrix product.

## 2. The selection matrix {#selection}

For an $H \times W$ channel and a window with $P$ positions (the output size), the **selection matrix** $S$ has

- one row per input pixel, row $yW + x$ for pixel $(y, x)$;
- one column per window entry per position, column $q k^2 + d_y k + d_x$ for entry $(d_y, d_x)$ at position $q = o_y O_W + o_x$, where $O_W$ is the output width.

Column $q k^2 + d_y k + d_x$ holds a single 1, in the row of the pixel under that window entry, or no 1 at all if the entry lies on the padding. Then for a row vector $x$ of pixels,

$$
(x S)_j = \sum_{i} x_i S_{ij} = \text{the pixel selected by column } j \text{, or } 0.
$$

For a $4 \times 4$ image, a $3 \times 3$ window and no padding, $S$ is $16 \times 36$: four positions of nine entries. It has 36 ones among 576 entries. Multiplying the image $1, 2, \dots, 16$ by it and arranging the result in rows of nine gives

```text
[[1, 2, 3, 5, 6, 7, 9, 10, 11],
 [2, 3, 4, 6, 7, 8, 10, 11, 12],
 [5, 6, 7, 9, 10, 11, 13, 14, 15],
 [6, 7, 8, 10, 11, 12, 14, 15, 16]]
```

one row per position, as printed by [Patches as a Matrix](../implementation/01-patches-as-a-matrix). Padding needs no special case: a window entry on the padding is a column of zeros, and selects 0.

## 3. One selection matrix for every channel {#shared-selection}

Every channel of every image uses the same windows, so the same $S$ applies to each channel separately. With channels-first rows (see [Images as Tensors](./01-images-as-tensors#layout)), reshaping the batch from $[B, C \cdot HW]$ to $[B \cdot C, HW]$ puts each channel of each image in its own row, without copying. One product then takes the patches of all of them:

$$
\underbrace{[B C, HW]}_{\text{channels}} \cdot \underbrace{[HW, P k^2]}_{S} = \underbrace{[B C, P k^2]}_{\text{patches}}.
$$

A single selection matrix over whole multi-channel images would also work, but it would have $C \cdot HW$ rows and $C \cdot P k^2$ columns, $C^2$ times as many entries, almost all zero (it is $S$ repeated along the diagonal of a block matrix). Sharing $S$ across channels avoids that.

## 4. Regroup, then apply the filters {#regroup}

The filters need each patch as one row of $C k^2$ numbers, all channels side by side, in the order of the weight matrix's rows (channel, then window row, then window column). The patches are currently grouped by channel. Two reshapes and a transpose regroup them, and the same moves in reverse restore the output order:

| Step | Operation | Shape |
| --- | --- | --- |
| Input batch | | $[B, C \cdot HW]$ |
| One channel per row | `reshape` | $[B C, HW]$ |
| Patches | `matmul` with $S$ | $[B C, P k^2]$ |
| Split the axes | `reshape` | $[B, C, P, k^2]$ |
| Positions before channels | `transpose(1, 2)` | $[B, P, C, k^2]$ |
| One patch per row | `reshape` (copies) | $[B P, C k^2]$ |
| All filters | `matmul` with $W$, `try_add` $b$ | $[B P, F]$ |
| Split the axes | `reshape` | $[B, P, F]$ |
| Filters before positions | `transpose(1, 2)` | $[B, F, P]$ |
| One image per row | `reshape` (copies) | $[B, F P]$ |

The last row is channels-first again, so a second convolution or a pooling layer can take it directly. The two reshapes after a transpose copy the numbers, because a transposed tensor is not contiguous ([why reshape sometimes copies](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#reshape-copy)). Without the transposes the reshapes would still succeed, but they would group numbers from different channels or positions into the wrong rows. The mutation test of the course's `Conv2d` removes each transpose in turn, and the comparison with a direct loop fails both times.

## 5. Average pooling is a matrix too {#pool-matrix}

Averaging each window of a channel is also linear. Its matrix $A$ has shape $[HW, P]$, with $A_{iq} = 1/k^2$ when pixel $i$ lies in window $q$ and 0 otherwise. After the same reshape to $[B C, HW]$, one product with $A$ gives $[B C, P]$, and a reshape gives $[B, C P]$. No transpose is needed, because pooling never mixes channels. Padding pixels count as zeros in the mean.

## 6. What the dense matrix costs {#cost}

The selection matrix is mostly zeros. For step 1 and "same" padding, $P = HW$, so $S$ has $HW \cdot HW k^2$ entries: it grows with the **square** of the number of pixels. Multiplying one channel by it costs $HW \cdot P k^2$ multiply-adds to produce $P k^2$ numbers that a loop would simply copy: about $HW$ times the necessary work.

`vision_cost` in [Pooling](../implementation/03-pooling#step-cost) measures both ways of taking the patches of 64 channels at once, with a $3 \times 3$ window, step 1 and padding 1, in a release build. Three runs, each the median of five timings, measured on Apple Silicon (M-series), Rust 1.99.1; your numbers will differ:

| Side | Entries of $S$ | MiB | Product (µs) | Loop (µs) | Ratio |
| --- | --- | --- | --- | --- | --- |
| 8 | 36,864 | 0.3 | 354 to 480 | 80 to 103 | 4 to 5 |
| 16 | 589,824 | 4.5 | 5,548 to 6,040 | 311 to 314 | 18 to 19 |
| 24 | 2,985,984 | 22.8 | 26,671 to 28,564 | 657 to 665 | 40 to 43 |
| 32 | 9,437,184 | 72.0 | 106,437 to 122,283 | 1,156 to 1,267 | 92 to 97 |

An earlier exploratory run, not included above, measured the side-8 loop at 408 µs; short timings like these are sensitive to what else the machine is doing.

The ratio grows with the image, as the operation count predicts, but stays well below $HW$ (64, 256, 576 and 1024). The matrix product's inner loop is short and regular, while the loop version does index arithmetic for every copied number; the measurement shows the size of that difference on this machine, not a general rule. Memory is the harder limit. For a $224 \times 224$ image with a $3 \times 3$ window and padding 1, $S$ would have $50{,}176 \times 451{,}584$ entries: about 181 GB in `f64`. The example computes this number; it does not try to build the matrix.

In the capstone the images are $8 \times 8$ and, after pooling, $4 \times 4$, so the two selection matrices have 36,864 and 2,304 entries and the whole comparison trains in a few seconds in a release build. The dense matrix is a teaching device that keeps the autograd engine unchanged, not a method for large images.

## 7. How libraries avoid it {#real-kernels}

Libraries never store $S$. Four families of methods are common; the course does not implement or measure any of them.

- **im2col by copying.** A loop (or a gather operation) writes the patch matrix directly, then one matrix product applies the filters, as in Chellapilla, Puri and Simard (2006). The gradient needs the reverse operation, a scatter that adds values back, sometimes called col2im.
- **Direct convolution.** Nested loops over images, positions, filters and window entries, with careful ordering for the cache and vector instructions. No patch matrix is built.
- **FFT convolution.** The convolution theorem turns convolution into element-wise multiplication of Fourier transforms. Mathieu, Henaff and LeCun (2013) applied it to training convolutional networks. It suits large filters better than $3 \times 3$ ones.
- **Winograd's minimal filtering.** Lavin and Gray (2016) applied Winograd's algorithms to compute small convolutions, such as $3 \times 3$, with fewer multiplications than the direct method.

Each needs a new autograd operation with its own backward rule (a gather and a scatter, or a whole convolution). Part IX's choice, recorded in its decision record, keeps the Part III engine unchanged so that every gradient comes from rules you have already verified.

## 8. Rust used for measuring {#rust-measure}

`vision_cost` times work with `std::time::Instant`: `Instant::now()` reads a monotonic clock, one that never goes backwards, and `elapsed()` returns the time since as a `Duration`. Each measurement is repeated five times and the median reported, so one slow run (another program, a cache miss) does not decide the number. `std::hint::black_box(value)` tells the compiler to assume the value is used, so an optimising build cannot delete a computation whose result is otherwise thrown away. [Benchmarking CPU Execution](/course/part-5/implementation/05-benchmarking-cpu-execution) uses the same primitives with a full benchmarking harness; one table of medians is enough here because the claim is only about the order of magnitude.

## Key ideas {#key-ideas}

- Taking patches is linear, so it is a product with a constant 0/1 selection matrix: one row per pixel, one column per window entry per position, a single 1 per column or none for padding.
- One selection matrix serves every channel: reshape the channels-first batch to one channel per row, multiply, then regroup with reshape and transpose so that each row is one patch across all channels.
- The filters are then one product with the $[C k^2, F]$ weight matrix; reshape and transpose restore one image per row. Average pooling is a product with a constant $[HW, P]$ matrix.
- The dense matrix grows with the square of the pixel count. Measured here, the product was 4 to 97 times slower than copying the patches with a loop for sides 8 to 32, and a $224 \times 224$ image would need about 181 GB.
- Libraries use im2col by copying, direct loops, FFTs or Winograd's method, each with its own backward rule. The course trades speed for an unchanged, verified autograd engine.

## Common misconceptions

- **im2col means multiplying by a selection matrix.** im2col copies; the selection matrix is this course's way to make the copy differentiable with existing operations.
- **Reshape alone can regroup the patches.** Reshape keeps the element order; changing which axis varies fastest needs a transpose.
- **The ratio of the measured times equals the ratio of operations.** Operation counts predict the trend, not the measured factor.
- **A dense selection matrix is acceptable for real images.** Its memory alone rules it out beyond small images.

## Knowledge check

**Conceptual.** Why is a column of zeros in $S$ the right way to represent a window entry on the padding?

**Mathematical.** How many entries does $S$ have for a $6 \times 6$ image, a $3 \times 3$ window, step 2 and padding 1? How many ones?

**Programming.** In the shape trace, what would `reshape([B P, C k^2])` produce without the transpose before it, for $B = 1$, $C = 2$, $P = 2$, $k^2 = 1$? Write the four numbers' channel and position labels in order.

**Investigation.** Run `vision_cost` three times in a release build and once without `--release`. Record the medians. Which column changes most between the two builds, and why might that be?

::: details Answers

A padding entry must contribute 0 for any image; a zero column multiplies every pixel by 0. Positions: $\lfloor (6 + 2 - 3)/2 \rfloor + 1 = 3$ per side, so $P = 9$; $S$ is $36 \times 81 = 2916$ entries. The ones are the window entries that land on pixels: per axis, the windows start at padded indices 0, 2 and 4 and cover $2 + 3 + 3 = 8$ real pixels, so $8 \times 8 = 64$ ones. The patches are ordered (c0 p0), (c0 p1), (c1 p0), (c1 p1); reshaping to rows of two gives rows [(c0 p0), (c0 p1)] and [(c1 p0), (c1 p1)], each mixing two positions of one channel instead of two channels of one position. The investigation's answer depends on your machine. In one debug run on the machine used for the table, every timing was 18 to 48 times slower than in release, the product slowed somewhat more than the loop, and the ratios became 10 to 153; record what you measure rather than this.
:::

## Completion criteria

- [ ] I can explain why patch extraction is a matrix product and build $S$ for a small case by hand.
- [ ] I can trace every shape of the convolution, including why the transposes are needed.
- [ ] I can explain why one $S$ serves every channel.
- [ ] I can read the cost measurements and state what they do and do not show.

## Next

[Backpropagation Through Convolution](./05-backpropagation-through-convolution) follows the gradient back through these products. [Patches as a Matrix](../implementation/01-patches-as-a-matrix) builds $S$.

New terms from this lesson: [im2col](/glossary/g-m#im2col), [selection matrix](/glossary/s-z#selection-matrix), [linear map](/glossary/g-m#linear-map).
