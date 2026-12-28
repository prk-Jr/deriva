---
track: theory
lesson: Part IX · Theory lesson 2
status: available
prerequisites:
  - text: Images as Tensors
    link: /course/part-9/theory/01-images-as-tensors
companions:
  - text: Patches as a Matrix
    link: /course/part-9/implementation/01-patches-as-a-matrix
---

# Convolution and Cross-Correlation

<LessonMeta />

A convolutional layer slides a small grid of weights over an image and, at every position, computes one weighted sum. This lesson defines that operation, explains why deep-learning libraries call it convolution although mathematicians would call it cross-correlation, and derives how many positions the window can take.

## Learning objectives

- Compute one output of a filter on an image by hand.
- Write the cross-correlation formula and explain each symbol.
- Explain how mathematical convolution differs, and why the difference does not matter for learned filters.
- Derive the output-size formula, including padding and convolution stride.
- Compute the receptive field of a small stack of layers.

## 1. Slide a small filter {#sliding}

A **filter** is a small grid of weights, typically $3 \times 3$. Place it on the top-left corner of the image, multiply each weight by the pixel under it, and add the nine products and a bias. Move the filter one pixel to the right and repeat. Every position gives one number, and the numbers form a new grid called a **feature map**: it records how strongly the pattern the filter encodes is present at each position. Many sources call the filter a "kernel"; this course already uses kernel for a compute routine (Part V), so it says filter.

Take this $5 \times 5$ image with a dark left part and a bright right part, and a filter that subtracts each window's left column from its right column:

$$
X = \begin{bmatrix}
0&0&1&1&1\\ 0&0&1&1&1\\ 0&0&1&1&1\\ 0&0&1&1&1\\ 0&0&1&1&1
\end{bmatrix},
\qquad
K = \begin{bmatrix} -1&0&1\\ -1&0&1\\ -1&0&1 \end{bmatrix}.
$$

At the top-left position the window holds columns 0 to 2, so each row contributes $-1 \cdot 0 + 0 \cdot 0 + 1 \cdot 1 = 1$ and the sum is 3. One step right, columns 1 to 3: $-0 + 0 + 1 = 1$ per row, sum 3. One more step, columns 2 to 4: $-1 + 0 + 1 = 0$. The window fits in 3 positions across and 3 down, so the feature map is

$$
\begin{bmatrix} 3&3&0\\ 3&3&0\\ 3&3&0 \end{bmatrix}.
$$

The filter responds where brightness increases from left to right, and gives 0 in the uniform region. [Convolution Layer](../implementation/02-convolution-layer) prints exactly this map.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="sliding-filter" viewBox="0 0 340 230" role="img" aria-labelledby="sliding-filter-title sliding-filter-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="sliding-filter-title">Sliding a 3 by 3 filter over a 5 by 5 image</title>
    <desc id="sliding-filter-desc">The 5 by 5 image X has columns 0 and 1 equal to 0 and columns 2 to 4 equal to 1 in every row. The 3 by 3 filter K has rows −1, 0, 1. The dashed window covers rows 0 to 2 and columns 0 to 2 of X; multiplying it entry by entry with K and adding gives 3, the top-left entry of the feature map. Sliding the window gives the 3 by 3 feature map with every row 3, 3, 0.</desc>
    <text x="68" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">image X, 5 × 5</text>
    <text x="194" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">filter K</text>
    <text x="298" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">feature map</text>
    <rect x="8" y="34" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="20" y="51" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="32" y="34" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="44" y="51" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="56" y="34" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="68" y="51" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="80" y="34" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92" y="51" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="104" y="34" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116" y="51" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="8" y="58" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="20" y="75" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="32" y="58" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="44" y="75" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="56" y="58" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="68" y="75" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="80" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92" y="75" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="104" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116" y="75" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="8" y="82" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="20" y="99" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="32" y="82" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="44" y="99" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="56" y="82" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="68" y="99" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="80" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92" y="99" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="104" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116" y="99" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="8" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="20" y="123" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="32" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="44" y="123" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="56" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="68" y="123" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="80" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92" y="123" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="104" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116" y="123" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="8" y="130" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="20" y="147" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="32" y="130" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="44" y="147" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="56" y="130" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="68" y="147" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="80" y="130" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92" y="147" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="104" y="130" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="116" y="147" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="10" y="36" width="68" height="68" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" stroke-dasharray="5 3" />
    <rect x="158" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="75" text-anchor="middle" font-size="13" fill="currentColor">−1</text>
    <rect x="262" y="58" width="24" height="24" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="274" y="75" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">3</text>
    <rect x="182" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="194" y="75" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="286" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="298" y="75" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="206" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="218" y="75" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="310" y="58" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="322" y="75" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="158" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="99" text-anchor="middle" font-size="13" fill="currentColor">−1</text>
    <rect x="262" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="274" y="99" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="182" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="194" y="99" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="286" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="298" y="99" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="206" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="218" y="99" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="310" y="82" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="322" y="99" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="158" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="123" text-anchor="middle" font-size="13" fill="currentColor">−1</text>
    <rect x="262" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="274" y="123" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="182" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="194" y="123" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="286" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="298" y="123" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="206" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="218" y="123" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="310" y="106" width="24" height="24" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="322" y="123" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="264" y="60" width="20" height="20" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" stroke-dasharray="5 3" />
    <text x="143" y="101" text-anchor="middle" font-size="24" font-weight="600" fill="currentColor">⋆</text>
    <text x="246" y="99" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">=</text>
    <text x="10" y="180" font-size="13" fill="currentColor">dashed window × K, summed: each row gives</text>
    <text x="10" y="198" font-size="13" fill="currentColor">−1·0 + 0·0 + 1·1 = 1, so 3 rows give 3</text>
    <text x="10" y="220" font-size="13" fill="currentColor">slide right one pixel per output column</text>
  </svg>
  <figcaption>The highlighted window produces the highlighted output. Each step right moves the window one column; the uniform bright region gives 0.</figcaption>
</figure>

## 2. The formula {#formula}

Write $X[y, x]$ for the pixel in row $y$ and column $x$, $K[d_y, d_x]$ for the filter weight in row $d_y$ and column $d_x$ of a $k \times k$ filter, and $b$ for the bias. The output at position $(o_y, o_x)$ is

$$
Y[o_y, o_x] = b + \sum_{d_y=0}^{k-1} \sum_{d_x=0}^{k-1} K[d_y, d_x]\; X[o_y s + d_y - p,\; o_x s + d_x - p],
$$

where $s$ is the step between positions and $p$ the padding, both explained below. With $s = 1$ and $p = 0$ the pixel under filter entry $(d_y, d_x)$ is simply $X[o_y + d_y, o_x + d_x]$. A pixel index outside the image refers to padding and contributes 0.

This operation is **cross-correlation**: the filter is laid over the image as it is, entry $(0, 0)$ over the window's top-left pixel.

## 3. Cross-correlation versus convolution {#flip}

The **convolution** of signal processing and mathematics flips the filter first. In two dimensions, with no padding and step 1,

$$
(X * K)[i, j] = \sum_{m} \sum_{n} X[i - m, j - n]\, K[m, n].
$$

As $m$ grows the image index decreases, so the filter is effectively rotated by 180 degrees before sliding. The flip gives convolution useful algebra: it is commutative ($X * K = K * X$) and associative, and the convolution theorem (convolution becomes multiplication after a Fourier transform) is stated for it.

Deep-learning libraries compute cross-correlation and call it convolution. For a learned filter the difference is irrelevant: if the best filter for a task is some $K$ under convolution, training under cross-correlation finds its rotated copy instead, and the outputs are identical. The difference matters when a filter is written by hand, or when results are compared with signal-processing code.

A single bright pixel shows which one you have. Cross-correlating an image that is 0 except for a 1 in the centre with the filter $\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix}$ (with padding 1) gives the filter rotated: $\begin{bmatrix}9&8&7\\6&5&4\\3&2&1\end{bmatrix}$. Convolution would give the filter unchanged. The test `a_single_bright_pixel_shows_the_filter_flipped` checks this for the layer you build.

## 4. How many positions fit {#output-size}

Along one axis of $N$ pixels, with $p$ zeros added on each side, the padded axis has $N + 2p$ pixels. The window of $k$ pixels starts at padded index 0, then $s$, $2s$, and so on; a start $t$ is allowed while $t + k \le N + 2p$. The allowed starts are $0, s, \dots, js$ for the largest $j$ with $js \le N + 2p - k$, so there are

$$
O = \left\lfloor \frac{N + 2p - k}{s} \right\rfloor + 1
$$

positions, provided $k \le N + 2p$ (otherwise none fit). $\lfloor \cdot \rfloor$ rounds down. The same formula applies to rows and to columns. Measured by the [patches example](../implementation/01-patches-as-a-matrix):

| Height | Width | Size $k$ | Step $s$ | Padding $p$ | Output |
| --- | --- | --- | --- | --- | --- |
| 4 | 4 | 3 | 1 | 0 | $2 \times 2$ |
| 4 | 4 | 3 | 1 | 1 | $4 \times 4$ |
| 7 | 6 | 3 | 2 | 1 | $4 \times 3$ |
| 8 | 8 | 2 | 2 | 0 | $4 \times 4$ |

For the third row: rows give $\lfloor (7 + 2 - 3)/2 \rfloor + 1 = 4$, columns $\lfloor (6 + 2 - 3)/2 \rfloor + 1 = 3$. The column division leaves a remainder of 1: the last padded column is never used.

## 5. Zero padding {#padding}

**Zero padding** surrounds the image with $p$ rows and columns of zeros before sliding. Without it, a $3 \times 3$ filter on an $8 \times 8$ image gives a $6 \times 6$ map, and each further layer shrinks the map again. Border pixels are also used by fewer windows than central ones: in a $4 \times 4$ image with a $3 \times 3$ filter and no padding, a corner pixel lies in 1 window and a central pixel in 4. With step 1 and an odd $k$, padding $p = (k - 1)/2$ keeps the output the same size as the input (often called "same" padding); $p = 0$ is often called "valid".

The zeros are not data. A window that overlaps the padding sees an artificial dark border, so a filter that detects "dark to bright" edges responds along a bright image's edges. This is one reason, met again in [Channels, Filters and Parameter Sharing](./03-channels-filters-and-sharing#equivariance), that convolutional networks treat positions near the border differently from central ones.

## 6. Convolution stride {#conv-stride}

The step $s$ between neighbouring window positions is called the **convolution stride**. It is not the tensor stride of Part III, which is a distance in memory between neighbouring elements. To keep the two apart, Deriva's code calls the convolution stride `step`.

A step of 2 roughly halves each side of the output and so quarters the work of later layers. It also means some shifts of the input do not shift the output by a whole position, which matters for [equivariance](./03-channels-filters-and-sharing#equivariance). When $N + 2p - k$ is not a multiple of $s$, the remainder pixels at the end are never covered: with $N = 6$, $k = 3$, $s = 2$, $p = 0$ the windows cover columns 0 to 4, and column 5 never influences the output.

## 7. Receptive field {#receptive-field}

The **receptive field** of an output is the region of the input that can influence it. One $3 \times 3$ layer with step 1 gives a receptive field of $3 \times 3$. Stacking layers widens it. Let $r$ be the receptive field side and $j$ the distance in input pixels between neighbouring outputs of the current layer, starting from $r = 1$, $j = 1$ for the input. A layer with window $k$ and step $s$ gives

$$
r \leftarrow r + (k - 1)\, j, \qquad j \leftarrow j \cdot s .
$$

For the capstone network, a $3 \times 3$ convolution ($r = 3$, $j = 1$), then a $2 \times 2$ average with step 2 ($r = 4$, $j = 2$), then another $3 \times 3$ convolution ($r = 4 + 2 \cdot 2 = 8$, $j = 2$). Each output of the second convolution has a nominal $8 \times 8$ field, but on an $8 \times 8$ image no single output covers the whole image: along each axis, output $o$ reaches input pixels $2o-3$ to $2o+4$, so the four outputs see pixels 0–4, 0–6, 1–7 and 3–7, and the rest of each field is padding. No output sees more than $7 \times 7$ real pixels. The global average that follows combines all of them. Two small layers see as far as one large one would, with fewer weights.

Try sections 1 to 7 on an $8 \times 8$ image below. Select an output to see its window, its nine products and the input region it can see. With the vertical-edge image and filter, the map responds only where the window crosses the edge; with step 2 and no padding, check the output-size formula and find the row and column that no window covers. The [Convolution Explorer](/visual-lab/convolution-explorer) page adds the selection matrix and average pooling once later lessons have introduced them.

<ConvolutionExplorer :matrix="false" :pooling="false" />

## 8. Rust used for windows {#rust-window}

[Patches as a Matrix](../implementation/01-patches-as-a-matrix) writes a `Window` type that answers one question: which input pixel lies under filter entry $(d_y, d_x)$ at position $(o_y, o_x)$, if any?

- **`checked_sub` returns an `Option`.** `(o_y·s + d_y).checked_sub(p)` is `None` when the result would be negative, which is exactly when the pixel is in the top or left padding. `usize` cannot hold a negative number, and plain subtraction would panic in a debug build or wrap around in a release build.
- **`?` on an `Option`.** Inside a function that returns `Option`, `value?` returns `None` early if `value` is `None`. The method stays three lines long.
- **`bool::then_some`.** `(y < height && x < width).then_some((y, x))` gives `Some((y, x))` when the condition holds and `None` otherwise: the bottom and right padding.
- **Private fields with getters.** `Window::new` checks every size once and computes the output size. Fields are private, so no code can later build a `Window` whose output size disagrees with its other sizes. The type is `Copy` because it is a few integers; copying it is as cheap as passing a reference.

## Key ideas {#key-ideas}

- A filter is a small grid of weights slid over the image; each position gives a weighted sum plus a bias, and the results form a feature map.
- Deep-learning "convolution" is cross-correlation: the filter is not flipped. Mathematical convolution flips it. For learned filters the two are equivalent, since training finds the rotated filter.
- Along an axis of $N$ pixels, a window of $k$ with step $s$ and padding $p$ fits $\lfloor (N + 2p - k)/s \rfloor + 1$ times, if $k \le N + 2p$.
- Zero padding keeps the map's size and lets border pixels take part, but its zeros are artificial. The convolution stride (`step` in the code) is unrelated to tensor strides; a remainder leaves pixels unused.
- Stacking layers widens the receptive field: $r \leftarrow r + (k-1)j$, $j \leftarrow js$. The capstone's second convolution sees an $8 \times 8$ region.

## Common misconceptions

- **A convolutional layer flips its filter.** Deep-learning layers do not; only mathematical convolution does.
- **Padding adds information.** It adds zeros so the window fits; the network must learn not to over-interpret them.
- **Step and stride are the same as in Part III.** A tensor stride is a memory distance; a convolution stride is a distance between window positions in the image.
- **The output size formula always divides evenly.** It rounds down; the remainder pixels are ignored.

## Knowledge check

**Conceptual.** Why can a network trained with cross-correlation match a network trained with true convolution?

**Mathematical.** Give the output size of a $5 \times 5$ filter with step 2 and padding 2 on a $9 \times 12$ image. Which pixels, if any, are never covered?

**Programming.** Why does `Window::source` use `checked_sub` instead of converting to `isize` and checking for negative numbers? Name one advantage of each approach.

**Investigation.** Change the filter in the edge example to `[1, 0, -1]` in every row and predict the feature map before running the [convolution example](../implementation/02-convolution-layer).

::: details Answers

Each convolution filter has a rotated cross-correlation twin with identical outputs, and training can reach either. Rows: $\lfloor (9 + 4 - 5)/2 \rfloor + 1 = 5$; columns: $\lfloor (12 + 4 - 5)/2 \rfloor + 1 = 6$. The rows divide evenly. In columns $12 + 4 - 5 = 11$ leaves remainder 1, so the last padded column, which is padding, is unused: every image pixel is covered. `checked_sub` keeps everything in `usize`, so indexing needs no conversion and a negative value cannot reach an index; the `isize` version reads like the formula and handles both ends with one comparison style but needs casts back to `usize`. The map becomes $\begin{bmatrix}-3&-3&0\end{bmatrix}$ in every row: the same edge with the opposite sign.
:::

## Completion criteria

- [ ] I can compute a feature map by hand for a small image and filter.
- [ ] I can explain cross-correlation, convolution and the single-bright-pixel test.
- [ ] I can derive and apply the output-size formula, including a remainder.
- [ ] I can compute the receptive field of the capstone network.

## Next

[Channels, Filters and Parameter Sharing](./03-channels-filters-and-sharing) extends the filter to many channels. [Patches as a Matrix](../implementation/01-patches-as-a-matrix) implements `Window` and the output size.

New terms from this lesson: [filter](/glossary/d-f#filter), [feature map](/glossary/d-f#feature-map), [cross-correlation](/glossary/a-c#cross-correlation), [convolution](/glossary/a-c#convolution), [zero padding](/glossary/s-z#zero-padding), [convolution stride](/glossary/a-c#convolution-stride), [receptive field](/glossary/n-r#receptive-field).
