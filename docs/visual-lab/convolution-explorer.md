# Convolution Explorer

A **filter** is a small grid of weights, here $3 \times 3$. A convolution layer lays it over each window of the image, multiplies each weight by the pixel under it and adds the nine products (and a bias, 0 here). Each position gives one number of the output, the **feature map**:

$$
Y[o_y, o_x] = b + \sum_{d_y=0}^{2} \sum_{d_x=0}^{2} K[d_y, d_x]\; X[o_y s + d_y - p,\; o_x s + d_x - p]
$$

$s$ is the step between window positions (the convolution stride) and $p$ the number of zero rows and columns added around the image (the padding). Along each side there are $O = \lfloor (N + 2p - k)/s \rfloor + 1$ positions. [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution) explains each symbol; [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication) the selection matrix; [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture) average pooling.

<ConvolutionExplorer />

## How to use it

- **Image.** Choose a preset (the four shapes of the Part IX dataset, drawn at row 2, column 2, as the [synthetic shapes lesson](/course/part-9/implementation/04-synthetic-shape-images) prints them), or press pixels to switch them between 0 and 1.
- **Filter.** Choose a preset or type any weight between $-10^6$ and $10^6$ into the nine boxes. Press Enter or leave a box to apply it.
- **Feature map.** Select an output cell, or use Previous, Next and Play to slide the window one position at a time. The window is outlined in the input, the panel lists the nine products and their sum, and the receptive field names the input pixels the output can see.
- **Keyboard.** Each grid is one tab stop; arrow keys, Home and End move inside it. In the input, Enter or Space switches the focused pixel. In the feature map, moving selects.

## Guided experiments

1. **The lesson's edge.** With the vertical-edge image and filter, step 1 and padding 0, the map is $6 \times 6$ and every row reads `0 0 3 3 0 0`. Select output (0, 2): its window covers columns 2 to 4, whose pixels are 0, 0 and 1, so each window row gives $-1 \cdot 0 + 0 \cdot 0 + 1 \cdot 1 = 1$ and the sum is 3. *(Theory: [slide a small filter](/course/part-9/theory/02-convolution#sliding).)*
2. **Wrong direction.** Switch to the horizontal-edge filter. The map is all zeros. Why does a filter that compares the bottom row with the top row see nothing in this image?
3. **Padding invents an edge.** Back to the vertical-edge filter, set padding 1. The map grows to $8 \times 8$, and its last column reads $-2$ or $-3$: the window there covers bright pixels on its left and padding zeros on its right. *(Theory: [zero padding](/course/part-9/theory/02-convolution#padding).)*
4. **Uncovered pixels.** Set step 2 and padding 0. The formula gives $\lfloor (8 - 3)/2 \rfloor + 1 = 3$, and the instrument reports that row 7 and column 7 are never covered. Try step 3: rows and columns 6 and 7 are left out. *(Theory: [convolution stride](/course/part-9/theory/02-convolution#conv-stride).)*
5. **Cross-correlation, not convolution.** Choose the single bright pixel, padding 0, and type the weights 1 to 9 row by row. Around the pixel the map shows the filter rotated: `9 8 7`, `6 5 4`, `3 2 1`. *(Theory: [cross-correlation versus convolution](/course/part-9/theory/02-convolution#flip).)*
6. **Blur.** Choose the plus shape and the blur filter. The centre output is $5/9 \approx 0.56$: the window holds all five ink pixels. The weights are exactly $1/9$; the boxes show them rounded.
7. **One window, nine columns.** With padding 1, select output (0, 0). In the selection-matrix table, columns 0 to 3 and 6 lie on the padding and hold no 1; columns 4, 5, 7 and 8 select pixels 0, 1, 8 and 9. *(Theory: [the selection matrix](/course/part-9/theory/04-convolution-as-matrix-multiplication#selection).)*
8. **Pooling widens the view.** Padding 0, step 1, pooling on. The pooled map is $3 \times 3$ with rows `0 3 0`. Select pooled (0, 1): it averages map cells (0, 2) to (1, 3), and its receptive field is input rows 0–3 and columns 2–5, a $4 \times 4$ region. *(Theory: [receptive field](/course/part-9/theory/02-convolution#receptive-field) and [pooling](/course/part-9/theory/06-pooling-and-cnn-architecture#pooling).)*

## How it relates to the Rust engine

The instrument computes in your browser, in TypeScript. Its formulas follow `Window`, `selection_matrix` and `AvgPool2d` from [Patches as a Matrix](/course/part-9/implementation/01-patches-as-a-matrix), [Convolution Layer](/course/part-9/implementation/02-convolution-layer) and [Pooling](/course/part-9/implementation/03-pooling), and its tests compare it with numbers those lessons' examples print.

## Limits

One input channel, one filter of side 3, bias 0, step 1 to 3 and padding 0 to 2. Weights are limited to $\pm 10^6$, so with pixels of 0 and 1 no sum can overflow; the engine has no such limit, and a sum beyond the largest `f64` (about $1.8 \times 10^{308}$) becomes infinite. The engine's layers handle many channels and filters at once; see [Channels, Filters and Parameter Sharing](/course/part-9/theory/03-channels-filters-and-sharing). Pooling here is $2 \times 2$ with step 2 and no padding; when the feature map has an odd side its last row and column are not pooled.
