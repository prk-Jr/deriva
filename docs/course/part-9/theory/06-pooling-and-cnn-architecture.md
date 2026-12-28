---
track: theory
lesson: Part IX · Theory lesson 6
status: available
prerequisites:
  - text: Backpropagation Through Convolution
    link: /course/part-9/theory/05-backpropagation-through-convolution
  - text: Evaluating on Held-Out Data
    link: /course/part-8/research-foundations/held-out-evaluation
companions:
  - text: Pooling
    link: /course/part-9/implementation/03-pooling
  - text: "Capstone: MLP versus CNN"
    link: /course/part-9/implementation/05-mlp-versus-cnn
---

# Pooling and CNN Architecture

<LessonMeta />

Pooling summarises each window of a feature map with one number. This lesson compares average and max pooling, explains why the course uses average pooling and how max pooling could be built, assembles the capstone's small convolutional network, and reports what the comparison with an MLP measured, with its limits.

## Learning objectives

- Define average and max pooling, with their gradients.
- Explain how max pooling can be expressed with existing `Var` operations, and what a dedicated operation would store.
- Explain how global average pooling gives translation invariance and a fixed-size input to the classifier.
- Read the capstone architecture as shapes, parameters and receptive fields.
- Describe the capstone's experimental design and interpret its results, including their spread and limits.

## 1. Pooling {#pooling}

A **pooling** layer slides a window over each channel separately and replaces each window by one summary number. It has no parameters. Its purposes are to shrink the feature maps, so later layers cost less and see further (the [receptive field](./02-convolution#receptive-field) grows by the step), and to make the result less sensitive to exactly where in the window a feature was.

**Average pooling** takes the mean:

$$
Y[o_y, o_x] = \frac{1}{k^2} \sum_{d_y, d_x} X[o_y s + d_y,\; o_x s + d_x].
$$

It is linear, so it is a product with the constant matrix of [§5 of the matrix lesson](./04-convolution-as-matrix-multiplication#pool-matrix), and its gradient sends $1/k^2$ of each output's gradient to every pixel of the window. With $2 \times 2$ windows and step 2 every pixel is in exactly one window and receives $1/4$, as the [pooling example](../implementation/03-pooling) prints. With overlapping windows a pixel receives one share per window.

## 2. Max pooling {#max-pooling}

**Max pooling** takes the largest value in each window. Its gradient goes entirely to the position of that maximum (the **argmax**) and the other pixels of the window receive 0. When two values tie, the maximum has no derivative there; a library picks one convention, such as the first.

Deriva's `Var` has no max operation, so max pooling cannot be one line. It can still be built from existing operations, in two ways:

- **The identity $\max(a, b) = a + \operatorname{relu}(b - a)$.** Pick the window's entries as separate columns (a product with a constant one-hot matrix picks one column) and fold them pairwise. Each `relu` routes the gradient to the larger of its two operands; at a tie its slope at 0 is 0, so the gradient goes to the first. It needs $k^2 - 1$ subtractions, `relu`s and additions per window.
- **A constant mask.** Compute, from the forward values, a tensor with a 1 at each window's argmax and 0 elsewhere, wrap it in `Var::constant`, multiply the patches by it and sum along the window axis with `sum_axis`. The mask is a constant, so the product's backward rule sends each output's gradient only to the selected entry: exactly the max-pooling gradient. The [Part IX checkpoint](../practice/checkpoint#implement) asks you to build this.

A dedicated operation would store the argmax index of each window during the forward pass and, in its backward rule, add each output gradient to the stored position. That is what the mask does, with a dense tensor in place of a list of indices.

The capstone uses average pooling because it is a single constant matrix, like the convolution's patch extraction, so the whole network stays a composition of verified linear operations and element-wise `relu`. This is a simplicity choice. The course has not compared average and max pooling on this task and makes no claim about which is better; you can measure it after the checkpoint.

## 3. Global average pooling {#global-pooling}

**Global average pooling** uses one window covering the whole feature map: each channel becomes one number, its mean over all positions. Lin, Chen and Yan proposed it in 2013 as the final stage of a convolutional classifier, in place of dense layers over flattened maps ([bibliography](/reference/bibliography#part-ix-sources)).

Two properties matter here. The output size depends only on the number of channels, not on the image size. And, as shown in [Translation invariance](./03-channels-filters-and-sharing#invariance), the mean over all positions does not change when the feature pattern moves, as long as it stays away from the border. A classifier on top of global averages therefore sees the same input for a shape at any interior position. A dense layer on the flattened maps sees different inputs for each position and must learn each one.

## 4. The capstone network {#architecture}

| Layer | Output (channels × rows × columns) | Parameters | Receptive field |
| --- | --- | --- | --- |
| Input | $1 \times 8 \times 8$ | 0 | $1 \times 1$ |
| Conv $3 \times 3$, step 1, padding 1, 8 filters, then relu | $8 \times 8 \times 8$ | 80 | $3 \times 3$ |
| Average $2 \times 2$, step 2 | $8 \times 4 \times 4$ | 0 | $4 \times 4$ |
| Conv $3 \times 3$, step 1, padding 1, 16 filters, then relu | $16 \times 4 \times 4$ | 1168 | $8 \times 8$ |
| Global average | 16 | 0 | whole image |
| Linear 16 → 4 | 4 logits | 68 | |

The first layer can learn strokes and corners, the second combinations of them over the whole shape, and global averaging removes position before the classifier. Two other models are trained with the same settings:

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="cnn-pipeline" viewBox="0 0 340 382" role="img" aria-labelledby="cnn-pipeline-title cnn-pipeline-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="cnn-pipeline-title">The capstone CNN: shapes and parameters from input to logits</title>
    <desc id="cnn-pipeline-desc">The capstone CNN from input to logits, with channels by rows by columns. Input 1 by 8 by 8, no parameters. Convolution 3 by 3 with 8 filters, padding 1, then relu: 8 by 8 by 8, 80 parameters. Average pooling 2 by 2 with step 2: 8 by 4 by 4, no parameters. Convolution 3 by 3 with 16 filters, padding 1, then relu: 16 by 4 by 4, 1168 parameters. Global average: 16 numbers, no parameters. Linear 16 to 4: 4 logits, 68 parameters. Total 1316. The squares at the left shrink with the spatial size: 8, 4, then 1.</desc>
    <rect x="70" y="4" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="23" font-size="13" font-weight="600" fill="currentColor">Input</text>
    <text x="80" y="41" font-size="13" fill="currentColor">1 × 8 × 8 · no parameters</text>
    <rect x="14" y="9" width="36" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <path d="M203 50L203 63" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M199.5 58.8L203 63L206.5 58.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="70" y="64" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="83" font-size="13" font-weight="600" fill="currentColor">Conv 3×3, 8 filters, padding 1, relu</text>
    <text x="80" y="101" font-size="13" fill="currentColor">8 × 8 × 8 · 80 parameters</text>
    <rect x="22" y="61" width="36" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="18" y="65" width="36" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="14" y="69" width="36" height="36" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <path d="M203 110L203 123" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M199.5 118.8L203 123L206.5 118.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="70" y="124" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="143" font-size="13" font-weight="600" fill="currentColor">Average 2×2, step 2</text>
    <text x="80" y="161" font-size="13" fill="currentColor">8 × 4 × 4 · no parameters</text>
    <rect x="31" y="130" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="27" y="134" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="23" y="138" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <path d="M203 170L203 183" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M199.5 178.8L203 183L206.5 178.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="70" y="184" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="203" font-size="13" font-weight="600" fill="currentColor">Conv 3×3, 16 filters, padding 1, relu</text>
    <text x="80" y="221" font-size="13" fill="currentColor">16 × 4 × 4 · 1168 parameters</text>
    <rect x="31" y="190" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="27" y="194" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="23" y="198" width="18" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <path d="M203 230L203 243" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M199.5 238.8L203 243L206.5 238.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="70" y="244" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="263" font-size="13" font-weight="600" fill="currentColor">Global average</text>
    <text x="80" y="281" font-size="13" fill="currentColor">16 · no parameters</text>
    <rect x="37.8" y="256.8" width="4.5" height="4.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="33.8" y="260.8" width="4.5" height="4.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <rect x="29.8" y="264.8" width="4.5" height="4.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <path d="M203 290L203 303" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M199.5 298.8L203 303L206.5 298.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="70" y="304" width="266" height="46" rx="8" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="323" font-size="13" font-weight="600" fill="currentColor">Linear 16 → 4</text>
    <text x="80" y="341" font-size="13" fill="currentColor">4 logits · 68 parameters</text>
    <circle cx="18" cy="327" r="3.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <circle cx="28" cy="327" r="3.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <circle cx="38" cy="327" r="3.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <circle cx="48" cy="327" r="3.5" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1" />
    <text x="203" y="372" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">80 + 1168 + 68 = 1316 parameters</text>
  </svg>
  <figcaption>The squares at the left are drawn to scale for the spatial size, 8, 4 and then 1; three stacked sheets stand for 8 or 16 channels. Global averaging leaves 16 numbers whatever the image size or the shape's position.</figcaption>
</figure>

- **MLP** $[64, 19, 4]$ with relu: 1315 parameters, a similar budget.
- **Flattened-head CNN**: the first convolution and pooling as above, then `Linear` from the $8 \times 4 \times 4 = 128$ flattened numbers to 4 logits: 596 parameters. It has equivariant features but a position-specific head, and isolates the effect of global averaging.

## 5. Designing a fair comparison {#fair-comparison}

The settings were written down before the first training run and not changed afterwards (see [What a held-out score estimates](/course/part-8/research-foundations/held-out-evaluation#heldout-estimate)):

- **Data.** 600 training images, 150 per class, with left columns 0 to 2; a seen-position test set of 200 new images, same columns; an unseen-position test set of 200 images with left columns 3 to 5. Data seeds 1, 2 and 3; noise 0.25. The position split is mirror-symmetric: the shape's left edge can touch the image's left border in training, its right edge the right border in the unseen set.
- **Training.** Adam with learning rate 0.01, batches of 20, 30 epochs, He initialisation, no early stopping, model seed 7 for the reported run.
- **No standardization.** Raw pixels go in. Part IV's `Standardizer` scales each pixel separately; that would give the same ink different values at different positions, breaking the point of sharing filters, and would divide the unseen columns by the small spread they had in training, where they held only noise.
- **Every seed reported.** The spread comes from rerunning with model seeds 1 to 10, the data fixed.

## 6. What the comparison measured {#results}

The reported run (model seed 7), from [the capstone](../implementation/05-mlp-versus-cnn):

| Model | Parameters | Final training loss | Seen accuracy | Unseen accuracy |
| --- | --- | --- | --- | --- |
| MLP | 1315 | 0.0170 | 0.580 | 0.225 |
| CNN, global average | 1316 | 0.1208 | 0.900 | 0.835 |
| CNN, flattened head | 596 | 0.2268 | 0.825 | 0.270 |

Accuracy over model seeds 1 to 10 (data fixed), measured on Apple Silicon (M-series), Rust 1.99.1:

| Model | Seen: min, mean, max | Unseen: min, mean, max |
| --- | --- | --- |
| MLP | 0.515, 0.590, 0.700 | 0.200, 0.231, 0.265 |
| CNN, global average | 0.900, 0.922, 0.950 | 0.820, 0.886, 0.935 |
| CNN, flattened head | 0.780, 0.799, 0.825 | 0.215, 0.281, 0.365 |

With four balanced classes, guessing gives 0.25. What the numbers show:

- **The MLP memorises.** Its training loss is the lowest of the three, yet it classifies only 51.5 to 70 % of fresh images at the positions it trained on. With 600 noisy images, 1315 parameters, and every position learned separately, it fits the training images rather than the shapes. On unseen positions it is at chance.
- **The CNN learns and transfers.** It is right on 90 to 95 % of fresh seen-position images and 82 to 93.5 % of unseen-position ones. In 8 of the 10 seeds the unseen accuracy is below the seen accuracy; in seeds 3 and 10 it is higher (0.935 against 0.900, and 0.930 against 0.925). The sets are different images, so a few points either way is within what a different sample would give: one image is half a point.
- **Equivariance alone does not transfer.** The flattened-head CNN learns the seen positions (78 to 82.5 %) but is near chance on unseen ones (21.5 to 36.5 %): its features move with the shape, and its head was never trained on them at the new positions.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="cnn-accuracy" viewBox="0 0 340 304" role="img" aria-labelledby="cnn-accuracy-title cnn-accuracy-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="cnn-accuracy-title">Seen and unseen accuracy of the MLP and the two CNNs</title>
    <desc id="cnn-accuracy-desc">Test accuracy of three models, each on 200 seen-position and 200 unseen-position images. Bars show the reported run with model seed 7; a line marks the lowest and highest accuracy over model seeds 1 to 10. MLP, 1315 parameters: seen 0.580 (range 0.515 to 0.700), unseen 0.225 (0.200 to 0.265). CNN with global average, 1316 parameters: seen 0.900 (0.900 to 0.950), unseen 0.835 (0.820 to 0.935). CNN with flattened head, 596 parameters: seen 0.825 (0.780 to 0.825), unseen 0.270 (0.215 to 0.365). A dashed vertical line marks guessing at 0.25.</desc>
    <text x="121" y="14" text-anchor="middle" font-size="12" fill="currentColor">guessing 0.25</text>
    <text x="8" y="38" font-size="13" font-weight="600" fill="currentColor">MLP · 1315 parameters</text>
    <path d="M121 44L121 96" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3" />
    <text x="60" y="61" text-anchor="end" font-size="12" fill="currentColor">seen</text>
    <rect x="66" y="48" width="127.6" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <path d="M179.3 57L220 57" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M179.3 51L179.3 63" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M220 51L220 63" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="61" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.580</text>
    <text x="60" y="87" text-anchor="end" font-size="12" fill="currentColor">unseen</text>
    <rect x="66" y="74" width="49.5" height="18" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 2" />
    <path d="M110 83L124.3 83" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M110 77L110 89" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M124.3 77L124.3 89" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="87" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.225</text>
    <text x="8" y="114" font-size="13" font-weight="600" fill="currentColor">CNN, global average · 1316 parameters</text>
    <path d="M121 120L121 172" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3" />
    <text x="60" y="137" text-anchor="end" font-size="12" fill="currentColor">seen</text>
    <rect x="66" y="124" width="198" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <path d="M264 133L275 133" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M264 127L264 139" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M275 127L275 139" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="137" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.900</text>
    <text x="60" y="163" text-anchor="end" font-size="12" fill="currentColor">unseen</text>
    <rect x="66" y="150" width="183.7" height="18" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 2" />
    <path d="M246.4 159L271.7 159" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M246.4 153L246.4 165" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M271.7 153L271.7 165" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="163" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.835</text>
    <text x="8" y="190" font-size="13" font-weight="600" fill="currentColor">CNN, flattened head · 596 parameters</text>
    <path d="M121 196L121 248" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3" />
    <text x="60" y="213" text-anchor="end" font-size="12" fill="currentColor">seen</text>
    <rect x="66" y="200" width="181.5" height="18" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <path d="M237.6 209L247.5 209" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M237.6 203L237.6 215" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M247.5 203L247.5 215" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="213" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.825</text>
    <text x="60" y="239" text-anchor="end" font-size="12" fill="currentColor">unseen</text>
    <rect x="66" y="226" width="59.4" height="18" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 2" />
    <path d="M113.3 235L146.3 235" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M113.3 229L113.3 241" fill="none" stroke="currentColor" stroke-width="2" />
    <path d="M146.3 229L146.3 241" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="334" y="239" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">0.270</text>
    <path d="M66 254L286 254" fill="none" stroke="currentColor" stroke-width="1.2" />
    <path d="M66 254L66 259" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="66" y="273" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <path d="M176 254L176 259" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="176" y="273" text-anchor="middle" font-size="12" fill="currentColor">0.5</text>
    <path d="M286 254L286 259" fill="none" stroke="currentColor" stroke-width="1.2" />
    <text x="286" y="273" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <text x="170" y="294" text-anchor="middle" font-size="12" fill="currentColor">bar: model seed 7 · line: lowest to highest, seeds 1 to 10</text>
  </svg>
  <figcaption>From the two tables above, measured on Apple Silicon (M-series). Only the CNN with global averaging stays well above guessing at unseen positions; one image is half a point.</figcaption>
</figure>

The limits matter as much as the numbers. This is one synthetic task with four $3 \times 3$ shapes, one noise level and one training-set size; the 10 runs vary only the model seed, not the data; the test sets have 200 images each. The results support "global averaging after shared filters transferred these shapes to unseen columns, and these MLPs did not", not a general ranking of architectures. [Experiments](../practice/experiments) varies the noise, the data and the positions.

## 7. Where convolutional networks came from {#history}

A **convolutional neural network** (CNN) is a network whose early layers are convolutions, usually with pooling, followed by a classifier. LeCun, Bottou, Bengio and Haffner (1998) trained such networks with gradient descent to read handwritten digits and documents, using the same ingredients as this part: local windows, shared weights and subsampling ([bibliography](/reference/bibliography#part-ix-sources)). Modern image models add many more layers, normalisation and other operations, but the principles of locality, sharing and gradually widening receptive fields are the ones this part builds.

## 8. Rust used in the capstone {#rust-capstone}

The capstone builds three models from one loop. `type Build = fn(&mut Random) -> Result<Sequential, Box<dyn Error>>;` names a **function pointer** type: `mlp`, `cnn` and `flat` are ordinary functions with that signature, so an array `[(&str, Build); 3]` can hold them and `run` can call each in turn ([function pointers and type aliases](/course/theory/08-rust-building-blocks#rust-function-pointers)). A closure that captured nothing would also coerce to this type. `Box<dyn Error>` lets `main` return the different error types of parsing arguments and of the network with one `?`.

## Key ideas {#key-ideas}

- Pooling summarises each window of each channel with one number and has no parameters. Average pooling is linear: a constant matrix whose gradient sends $1/k^2$ to every pixel of the window.
- Max pooling sends its gradient to the argmax. `Var` has no max operation, but $a + \operatorname{relu}(b - a)$ or a constant argmax mask with `sum_axis` builds it from existing operations; a dedicated operation would store argmax indices.
- Global average pooling turns each channel into its mean over all positions: a fixed-size, translation-invariant input for the classifier.
- The capstone compares an MLP (1315 parameters), a CNN with global averaging (1316) and a CNN with a flattened head (596), with settings fixed in advance, two test sets and raw pixels.
- Over 10 model seeds, the CNN with global averaging scored 0.820 to 0.935 on unseen positions, the MLP and the flattened-head CNN 0.200 to 0.365 (chance is 0.25). This is one synthetic task, not a general ranking.

## Common misconceptions

- **Pooling is what makes a CNN translation invariant.** Small pooling windows with a step are only approximately so, and not for every shift; global averaging is what removed position here.
- **Max pooling cannot be built without a new operation.** It can, from existing ones; a dedicated operation is faster and stores less.
- **A lower training loss means a better model.** The MLP had the lowest training loss and the worst test accuracy.
- **The CNN's unseen accuracy must be below its seen accuracy.** Different test images give different scores; in two of the ten seeds (3 and 10) it was higher.

## Knowledge check

**Conceptual.** The flattened-head CNN has fewer parameters than the MLP. Why does that not help it on unseen positions?

**Mathematical.** A window holds $[0.2, 0.9, 0.9, -0.5]$ and the output gradient is 2. Give the input gradients for average pooling, for max pooling with the first-maximum rule, and for $\max$ folded as $a + \operatorname{relu}(b - a)$ from left to right.

**Programming.** Why must the argmax mask be wrapped in `Var::constant` rather than computed from `Var` operations?

**Investigation.** Predict how the MLP's seen-position accuracy would change with 4 times as many training images, then run the experiment in [Experiments](../practice/experiments).

::: details Answers

Its head still has separate weights for every position of the flattened maps, and the positions on the right were never trained with shapes there. Average: $[0.5, 0.5, 0.5, 0.5]$. Max, first maximum: $[0, 2, 0, 0]$. Folded: $m_1 = 0.2 + \operatorname{relu}(0.7) = 0.9$ routes to the second entry; $m_2 = 0.9 + \operatorname{relu}(0) = 0.9$ has slope 0 at the tie, so it stays with the second; $m_3 = 0.9 + \operatorname{relu}(-1.4)$ stays too: $[0, 2, 0, 0]$. The mask is a decision (which entry is largest), not a differentiable function of the values; as a constant it routes the gradient without the engine trying to differentiate the choice, which has no useful derivative. The investigation's answer is in the experiments page; record your prediction first.
:::

## Completion criteria

- [ ] I can compute average- and max-pooling outputs and gradients by hand.
- [ ] I can describe two ways to build max pooling from existing operations.
- [ ] I can explain why global averaging gives invariance and the flattened head does not.
- [ ] I can describe the capstone's design and state what its results do and do not show.

## Next

[Pooling](../implementation/03-pooling) implements average pooling and the translation tests. [Capstone: MLP versus CNN](../implementation/05-mlp-versus-cnn) runs the comparison.

New terms from this lesson: [pooling](/glossary/n-r#pooling), [average pooling](/glossary/a-c#average-pooling), [max pooling](/glossary/g-m#max-pooling), [argmax](/glossary/a-c#argmax), [global average pooling](/glossary/g-m#global-average-pooling), [convolutional neural network](/glossary/a-c#convolutional-neural-network).
