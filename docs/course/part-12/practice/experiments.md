---
title: Part XII Experiments
---

# Part XII Experiments

Each experiment extends one of the measurements in [Measuring the Techniques](../implementation/06-measuring-the-techniques). Write your prediction down before you run anything. The reference results were measured on an Apple M3 with Rust 1.99.1, in release mode. Trained numbers can differ in the last digits on other platforms.

## E1-seeds. Is E1's dropout result typical? {#e1-seeds}

**Question.** E1 used one model seed. Over seeds 1 to 10, does dropout still lower the validation loss without raising the accuracy?

**Prediction.** Write down, for rate 0.5 against rate 0, whether the mean validation loss and the mean validation accuracy go up or down.

**Run.** `train_dropout_shapes` takes the model seed as its first argument:

```bash
for seed in 1 2 3 4 5 6 7 8 9 10; do
  cargo run --release --quiet --example train_dropout_shapes -- $seed | sed -n '3,6p'
done
```

**Reference results.** Mean over the ten seeds, with the range in brackets:

```text
rate  train loss            validation loss       validation acc        seen acc              unseen acc
0.0   0.019 [0.015, 0.024]  1.490 [1.206, 1.774]  0.609 [0.545, 0.655]  0.590 [0.515, 0.700]  0.231 [0.200, 0.265]
0.1   0.191 [0.161, 0.232]  1.371 [1.252, 1.581]  0.593 [0.530, 0.640]  0.587 [0.510, 0.665]  0.228 [0.205, 0.260]
0.3   0.423 [0.394, 0.465]  1.237 [1.100, 1.448]  0.559 [0.490, 0.625]  0.583 [0.540, 0.620]  0.226 [0.175, 0.255]
0.5   0.663 [0.603, 0.712]  1.106 [1.028, 1.213]  0.547 [0.500, 0.570]  0.559 [0.460, 0.625]  0.232 [0.190, 0.280]
```

Over these ten seeds, mean validation loss falls steadily with the rate, and mean validation accuracy falls too. Unseen accuracy stays near the 25% of guessing for every rate. The ranges overlap a lot: ten seeds of one small network are a narrow sample.

## E2-batch. Batch statistics and batch size {#e2-batch}

**Question.** E2 showed a batch-normalized network's training-mode accuracy rising with the batch size: 0.503, 0.627, 0.680 and 0.723 at batch sizes 2, 8, 32 and 300, against 0.720 in evaluation mode at every size. Between 32 and 300, does training mode reach the evaluation-mode accuracy smoothly, and where?

**Prediction.** The training-mode accuracy at batch sizes 50, 64, 75, 100, 150 and 200. Is it monotone in the batch size?

**What to change.** In `train_normalization`, replace the list `[2, 8, 32, 300]` with `[32, 50, 64, 75, 100, 150, 200, 300]`. Keep the snapshot and restore of the running statistics around each training-mode batch. The 300 validation examples are cut into chunks of the batch size, so a size that does not divide 300 leaves a smaller last batch (12 rows at 32, 44 at 64, 100 at 200).

**Reference results:**

```text
batch norm, rate 0.1: validation accuracy by batch size
  batch  32: evaluation mode 0.720, training mode 0.680
  batch  50: evaluation mode 0.720, training mode 0.720
  batch  64: evaluation mode 0.720, training mode 0.713
  batch  75: evaluation mode 0.720, training mode 0.717
  batch 100: evaluation mode 0.720, training mode 0.710
  batch 150: evaluation mode 0.720, training mode 0.723
  batch 200: evaluation mode 0.720, training mode 0.690
  batch 300: evaluation mode 0.720, training mode 0.723
```

From batch size 50 on, training mode stays within 0.01 of the evaluation-mode 0.720, except at 200 (0.690). It is not monotone. The last 100 rows form the same batch at sizes 100 and 200, so the drop from 0.710 to 0.690 (6 examples) comes entirely from normalizing the first 200 rows as one batch instead of two. Why that does worse was not measured. This is one model seed and one shuffle of the validation set. Batch size 1 is an error in training mode, because a column of one value has no variance.

## E5. Batch normalization in Part IX's CNN {#e5-cnn}

**Question.** Part IX's CNN reached 0.900 at seen positions and 0.835 at unseen ones. Does batch normalization after each convolution change that?

**Prediction.** Seen and unseen accuracy, with and without batch normalization.

**What to change.** Build Part IX's CNN with a `BatchNorm::channels` layer after each convolution and before its relu:

- `BatchNorm::channels(8, 64, &mode, settings)` after the first convolution, which has 8 maps of 8×8;
- `BatchNorm::channels(16, 16, &mode, settings)` after the second, which has 16 maps of 4×4.

Train exactly as Part IX lesson 5 does (Adam 0.01, batch 20, 30 epochs, model seed 7). Wrap each `train_epoch` in `mode.training` and leave evaluation in the default phase.

**Reference results:**

```text
seed 7 none: train loss 0.1208; seen 0.2672 0.900; unseen 0.4349 0.835
seed 7 bn  : train loss 0.0350; seen 0.1262 0.960; unseen 0.1044 0.965
seed 1 none: train loss 0.1444; seen 0.2321 0.925; unseen 0.4507 0.845
seed 1 bn  : train loss 0.0288; seen 0.0967 0.955; unseen 0.1173 0.955
seed 2 none: train loss 0.0806; seen 0.1893 0.925; unseen 0.3768 0.890
seed 2 bn  : train loss 0.0381; seen 0.0895 0.955; unseen 0.1223 0.955
seed 3 none: train loss 0.0726; seen 0.2610 0.900; unseen 0.2149 0.935
seed 3 bn  : train loss 0.0223; seen 0.1169 0.970; unseen 0.0748 0.970
seed 4 none: train loss 0.1184; seen 0.2594 0.910; unseen 0.5117 0.820
seed 4 bn  : train loss 0.0313; seen 0.1356 0.940; unseen 0.1105 0.960
```

The seed-7 "none" line reproduces Part IX's CNN exactly. In all five seeds batch normalization improved both seen and unseen accuracy, by between 3 and 14 points. Five seeds of one task, with one setting each, are evidence for this network, not a general law.

## E6. The cost of `gather` {#e6-gather}

**Question.** How much faster is a `gather` embedding lookup than the one-hot product, forward and backward, as the vocabulary grows?

**Prediction.** The ratio at $V = 16$ and at $V = 1024$, with $T = 32$ tokens of width $d = 32$.

**What to change.** Time 200 repetitions of building a `Var` table, looking up the tokens (`gather(0, &tokens)` or `one_hot.matmul(&table)`), summing and calling `backward`. Repeat each measurement five times and report the median and the range.

**Reference results**, microseconds per lookup with backward pass, median of five (min, max), in two runs on an otherwise idle machine:

```text
run 1
V    16: gather median 12.9 us (min 10.6, max 19.2); one-hot median 32.3 us (min 27.0, max 44.5)
V    64: gather median 9.7 us (min 9.6, max 11.7); one-hot median 54.1 us (min 52.0, max 56.0)
V   256: gather median 13.0 us (min 12.7, max 13.0); one-hot median 178.3 us (min 176.5, max 181.0)
V  1024: gather median 19.1 us (min 18.9, max 20.8); one-hot median 714.7 us (min 688.5, max 766.5)
run 2
V    16: gather median 9.4 us (min 9.1, max 10.2); one-hot median 25.8 us (min 25.5, max 26.0)
V    64: gather median 9.6 us (min 9.5, max 9.7); one-hot median 53.1 us (min 52.0, max 54.6)
V   256: gather median 13.0 us (min 12.7, max 13.3); one-hot median 178.7 us (min 177.9, max 182.7)
V  1024: gather median 18.8 us (min 17.8, max 19.0); one-hot median 697.5 us (min 691.7, max 702.6)
```

At the larger vocabularies the one-hot product grows roughly in proportion to $V$, as its $TVd$ cost predicts (about 4 times per 4 times $V$ from 256 to 1024). At small $V$ other costs weigh more: from 16 to 64 it grows only 1.7 to 2.1 times. Gather grows much more slowly. Its backward pass still allocates a zero table of $Vd$ numbers, which is why it is not constant. Timings depend on the machine and its load. Repeat them on yours.

## E7. Dropout without the scale {#e7-unscaled}

**Question.** What happens if dropout drops elements but does not scale the survivors, and evaluation does not compensate?

**Prediction.** Compared with inverted dropout at rate 0.5, will the evaluation-mode loss be higher or lower, and why?

**What to change.** Copy `Dropout` into an example as `PlainDropout`, with the mask holding 1 instead of `1 / keep`. Put it in E1's MLP at rate 0.5, model seed 7.

**Reference results:**

```text
inverted: last training loss (with dropout) 0.6451; evaluation mode: train loss 0.3132, seen loss 0.9544, accuracy 0.610
unscaled: last training loss (with dropout) 0.6682; evaluation mode: train loss 0.2196, seen loss 1.1935, accuracy 0.555
```

In evaluation mode the unscaled network's hidden activations are on average twice what it saw in training, so its outputs are larger and more confident. Its training-set loss drops (0.2196 against 0.3132), while its loss on the seen-position test rises (1.1935 against 0.9544) and its accuracy falls. This is the mismatch inverted dropout removes.

## E8. Warmup length {#e8-warmup}

**Question.** E3 found that warmup alone did as well as warmup plus cosine. How does the warmup length matter, with cosine decay afterwards?

**Prediction.** The best of 0, 40, 80 and 160 warmup steps.

**What to change.** In `train_schedule_lm`, replace the arms with `LrSchedule::new(w, Schedule::Cosine { total: STEPS - w, floor: 0.0 })` for `w` in 0, 40, 80 and 160.

**Reference results:**

```text
validation loss at steps 200, 400, 600, 800 (Part X: 2.4545 at step 800)
warmup 0 + cosine      2.4886 2.4099 2.3858 2.3753  (gradient norm, first 100 steps: median 0.378, max 1.507)
warmup 40 + cosine     2.5181 2.4269 2.3886 2.3797  (gradient norm, first 100 steps: median 0.412, max 1.530)
warmup 80 + cosine     2.5363 2.4209 2.3755 2.3628  (gradient norm, first 100 steps: median 0.453, max 1.533)
warmup 160 + cosine    2.5780 2.4355 2.3854 2.3774  (gradient norm, first 100 steps: median 0.665, max 1.536)
```

All four end between 2.3628 and 2.3797. Cosine without warmup (2.3753) is already well below the constant rate's 2.4545, and lesson 6 found warmup without decay (2.3612) as good. So on this model and seed, warmup, decay or both each improve on the constant rate by a similar amount. The four warmup lengths differ by at most 0.017. How large the seed-to-seed variation is was not measured, so one run per arm cannot rank them.

## Your own investigations {#exp-open}

- E2 with Part X's layer norm *before* each linear layer (pre-norm), as in the transformer block.
- Clipping thresholds between 0.1 and 10 in E4's SGD setting.
- Dropout in the character model's MLP.

## Record in your journal {#exp-journal}

For each experiment, write down your prediction, the result, and whether the result changed your understanding.
