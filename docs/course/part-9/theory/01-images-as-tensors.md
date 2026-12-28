---
track: theory
lesson: Part IX · Theory lesson 1
status: available
prerequisites:
  - text: Layers and Networks
    link: /course/part-4/theory/04-layers-and-networks
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
companions:
  - text: Synthetic Shape Images
    link: /course/part-9/implementation/04-synthetic-shape-images
---

# Images as Tensors

<LessonMeta />

An image is a grid of numbers. A multilayer perceptron can classify an image once the grid is flattened into a row, but it then treats every pixel as an unrelated input. This lesson describes how images are stored in Deriva, what an MLP ignores about them, and the question the rest of Part IX answers: can a network that knows about neighbourhoods recognise a shape at a place where it never saw one?

## Learning objectives

- Describe an image as height × width × channels and give the shape of a batch.
- Locate a pixel in the channels-first rows Deriva uses, and explain why that order was chosen.
- Explain why an MLP's first layer ignores which pixels are neighbours.
- Define inductive bias and state the two assumptions a convolutional network makes.
- State the capstone question and why it needs two test sets.

## 1. Pixels and channels {#pixels}

A **pixel** (picture element) is one sample of an image at one position. A grayscale image stores one number per pixel, its brightness. A colour image usually stores three numbers per pixel, for red, green and blue. Each of these layers of numbers is an **image channel**: a grayscale image has one channel, an RGB image three. (Part VI used "channel" for a message-passing connection between threads; the two meanings are unrelated.)

An image with $H$ rows, $W$ columns and $C$ channels holds $C \cdot H \cdot W$ numbers. Rows are counted from the top and columns from the left, both from 0, so pixel $(y, x)$ is in row $y$ and column $x$.

The images in this part are $8 \times 8$ with one channel. Background pixels are about 0, ink is about 1, and every pixel has normal noise added:

```text
..+..###
+..+.+#.
...+..#.
..+....+
........
...#....
.+......
....+...
```

This is a `T` drawn at row 0, column 5, with noise of standard deviation 0.25, printed by [Synthetic Shape Images](../implementation/04-synthetic-shape-images): `#` marks values above 0.5 and `+` values above 0.25. The `#` in row 5 is noise, not ink: a background pixel can exceed 0.5 by chance.

## 2. Storing a batch of images in rows {#layout}

Part IV's layers, losses and `Dataset` all take a matrix with **one example per row**. Part IX keeps that contract: a batch of $B$ images is a `[B, C·H·W]` tensor, and each layer stores the image geometry it needs. A tensor of rank 4, `[B, C, H, W]`, would describe the same numbers, but `Linear`, `cross_entropy` and `Dataset` would all reject it.

Within a row, the numbers must come in some order. Deriva uses **channels-first** order: all of channel 0 row by row, then all of channel 1, and so on. Pixel $(y, x)$ of channel $c$ is at position

$$
c \cdot H W + y \cdot W + x .
$$

This is row-major order over the axes $(C, H, W)$, the same rule as [row-major strides](/course/part-3/theory/03-memory-layout-and-strides#row-major) with strides $(HW, W, 1)$.

The alternative, **channels-last** order $(H, W, C)$, keeps the $C$ numbers of one pixel together. Both are used by real libraries. Deriva chooses channels-first for one reason you will meet in [Convolution as Matrix Multiplication](./04-convolution-as-matrix-multiplication#shared-selection): one channel of one image is then a contiguous run of $HW$ numbers, so `reshape([B·C, H·W])` puts each channel of each image in its own row without copying. A layer can then apply the same per-channel operation to every row with a single matrix product.

## 3. What an MLP sees {#mlp-view}

A dense layer computes $z = xW + b$, where $x$ is the flattened image. Every input has its own row of $W$; nothing in the formula says that inputs 0 and 1 are horizontal neighbours, or that inputs 0 and 8 are vertical neighbours.

A thought experiment makes this precise. Choose any fixed reordering of the 64 pixel positions and apply it to every image, in training and in testing. Reorder the rows of $W$ the same way. Every product $xW$ is unchanged, because each pixel still meets the same weight. Training from the correspondingly reordered start therefore follows exactly the same path. An MLP is equally able (or unable) to learn from scrambled images as from real ones. It cannot use the fact that strokes are made of neighbouring pixels, except by learning it separately for every place.

The cost also grows quickly. A dense layer from an $8 \times 8$ image to 19 units has $64 \cdot 19 + 19 = 1235$ parameters. From a $224 \times 224$ RGB image (150,528 inputs) to 1000 units it would have over 150 million.

## 4. Locality and position {#locality}

Two facts about natural images are not visible to an MLP:

- **Locality.** Useful patterns, such as an edge or the corner of a stroke, involve a few neighbouring pixels. Distant pixels matter mostly through combinations of local patterns.
- **Position does not change meaning.** A `T` near the left edge and a `T` near the right edge are both `T`s. A detector that works in one place should work everywhere.

An **inductive bias** is an assumption built into a model that makes some functions easier to learn than others, before any data is seen. A convolutional network builds in both facts: each unit looks at a small window (locality), and the same weights are used at every window position (the same detector everywhere). When the assumptions match the task, the model needs fewer parameters and less data. When they do not, the bias hurts: a convolutional network that averages over all positions cannot easily answer "is the shape on the left?", a question for which position is the whole point.

## 5. The question Part IX answers {#question}

The capstone trains on images whose shape lies in the left part of the image (its left column is 0, 1 or 2, so the ink stays in columns 0 to 4) and then tests on two new sets of images:

| Test set | Shapes appear at | What it measures |
| --- | --- | --- |
| Seen positions | left columns 0 to 2, as in training | Has the model learned the classes at all? |
| Unseen positions | left columns 3 to 5 (ink in columns 3 to 7) | Does what it learned move to new places? |

Without the first set you could not tell "did not learn the shapes" from "did not transfer them". The models are an MLP and two small convolutional networks with similar or fewer parameters, all trained with settings fixed before the first run. The results are in [Pooling and CNN Architecture](./06-pooling-and-cnn-architecture#results).

## 6. Rust used to draw images {#rust-images}

The [shapes module](../implementation/04-synthetic-shape-images) uses a few primitives that have not appeared yet.

- **`[&'static str; 3]`.** A fixed-length array of three string slices. `'static` means the text lives for the whole program, because it is written into the executable; `Shape::pattern` can return it without allocating.
- **`str::bytes` and byte literals.** `row.bytes()` iterates over a string's bytes as `u8` values. `b'#'` is the byte value of `#`. Comparing bytes is enough because the patterns contain only ASCII characters; `chars()` would be needed for arbitrary Unicode.
- **`RangeInclusive<usize>`.** `0..=2` is a range that includes its end, of type `std::ops::RangeInclusive<usize>`. `start()` and `end()` return references to its bounds. Passing a range says "a left column from this set" more directly than two separate numbers.
- **`match` with guards.** `render` chooses a character with arms such as `v if v > 0.5 => '#'`. A guard is a condition checked after the pattern matches. NaN fails every comparison, so a NaN pixel falls through to the last arm and prints as `.`; the dataset constructor, not the renderer, is what rejects non-finite values.

## Key ideas {#key-ideas}

- An image is a grid of pixels with one or more channels: $C \cdot H \cdot W$ numbers. Deriva stores a batch as `[B, C·H·W]`, one image per row, so Part IV's layers, losses and datasets still apply.
- Within a row Deriva uses channels-first order, pixel $(y, x)$ of channel $c$ at $c \cdot HW + yW + x$, so one channel of one image is a contiguous run that a reshape can make into its own row.
- An MLP gives every pixel its own weights and learns the same thing just as well from consistently scrambled pixels: it cannot use neighbourhoods or reuse a detector at a new place.
- An inductive bias is an assumption built into a model. Convolutional networks assume locality and that position does not change meaning; the assumption helps when it is true and hurts when position matters.
- The capstone measures both learning (fresh images at seen positions) and transfer (images at unseen positions). Each needs its own test set.

## Common misconceptions

- **An MLP cannot classify images.** It can, at seen positions, given enough data. What it lacks is any reason to transfer what it learned at one position to another.
- **Channels-first and channels-last are different images.** They are two orders for the same numbers; a layer must know which one it receives.
- **Parameters are what matter.** Two models with a similar parameter budget can behave very differently: one with the wrong assumptions can fit the training images and still fail on the test sets. The capstone's MLP, with almost exactly the CNN's parameter count, does exactly that.
- **A rank-4 tensor is required for images.** It is convenient in other libraries, but the course keeps the one-row-per-example contract so that existing layers compose with the new ones.

## Knowledge check

**Conceptual.** Why does the capstone need a seen-position test set as well as an unseen-position one?

**Mathematical.** In a channels-first row of a 3-channel $5 \times 4$ image, where is pixel $(y, x) = (2, 1)$ of channel 2? How long is the row?

**Programming.** Why can `Shape::pattern` return `[&'static str; 3]` without allocating, while a function that builds a pattern at run time could not?

**Investigation.** Pick a fixed random reordering of the 64 pixel positions. Predict how the MLP's accuracy on scrambled images would compare with its accuracy on the originals, then predict what would happen to a convolutional network.

::: details Answers

A failure on unseen positions alone could mean the model never learned the shapes; the seen-position set separates learning from transfer. The position is $2 \cdot 20 + 2 \cdot 4 + 1 = 49$, and the row has $3 \cdot 5 \cdot 4 = 60$ numbers. String literals are stored in the executable and live for the whole program, so references to them are `'static`; text built at run time lives in a `String` that someone must own. The MLP's accuracy would be the same, because reordering the inputs and the rows of $W$ together leaves every product unchanged. A convolutional network would lose its advantage: its windows would contain unrelated pixels, so locality and sharing would no longer match the data.
:::

## Completion criteria

- [ ] I can give the shape of a batch of images in Deriva and locate any pixel in a row.
- [ ] I can explain why the course uses channels-first order.
- [ ] I can explain, with the reordering argument, what an MLP ignores.
- [ ] I can define inductive bias and name a task where a convolutional network's bias is wrong.

## Next

[Convolution and Cross-Correlation](./02-convolution) defines the sliding filter. [Synthetic Shape Images](../implementation/04-synthetic-shape-images) builds the images used here.

New terms from this lesson: [pixel](/glossary/n-r#pixel), [image channel](/glossary/g-m#image-channel), [channels-first order](/glossary/a-c#channels-first-order), [inductive bias](/glossary/g-m#inductive-bias).
