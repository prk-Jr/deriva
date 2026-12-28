---
title: Attention and Transformer Experiments
---

# Attention and Transformer Experiments

Finish [A Character Language Model](/course/part-10/implementation/05-character-language-model) first. Every reference result below was measured with Rust 1.99.1 on an Apple M3 running macOS, by making exactly the change described to the lesson code and running the stated command. Training results depend on the platform's maths library in their last digits and on every seed; treat them as one measured run, not as properties of the method.

For each experiment, record in your journal: the question, your prediction, the single change, the command, the seeds, what you observed, and your explanation. Restore the original file before the next experiment. The examples print fixed labels such as `width 32` or `temperature 0.8`; when you change a value, the label does not change with it.

## 1. Learned position embeddings {#learned-positions}

**Question.** Does the k-back model learn faster with a learned `[10, 16]` position table than with sinusoidal codes? **Prediction.** Before running, decide which you expect and why ([Theory 5 §2](/course/part-10/theory/05-positional-information#learned)).

`Transformer` adds sinusoidal codes internally, so this experiment builds its own small model from the crate's public pieces: two `Embedding`s (tokens and positions), one `TransformerBlock`, a `LayerNorm` and a `Linear`, with the same sizes, seeds and optimizer as `attn_kback`. The position table is looked up for positions $0,\dots,T-1$ exactly like token embeddings. Save the file and run it:

::: code-group

```rust [crates/deriva-attention/examples/attn_kback_learned.rs]
//! The k-back task with learned position embeddings instead of sinusoidal
//! codes, built from the crate's public pieces.
use deriva_attention::{Embedding, LayerNorm, TransformerBlock, k_back, select_rows};
use deriva_nn::metrics::predictions;
use deriva_nn::{
    Adam, AdamSettings, Init, Layer, Linear, NnError, Optimizer, Random, cross_entropy,
};
use deriva_tensor::Var;

const LEN: usize = 10;
const VOCAB: usize = 8;
const K: usize = 3;
const DIM: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// Token embeddings plus a learned `[LEN, DIM]` position table, one block,
/// a final norm and an output layer.
struct LearnedModel {
    tokens: Embedding,
    positions: Embedding,
    block: TransformerBlock,
    norm: LayerNorm,
    output: Linear,
}

impl LearnedModel {
    fn new(random: &mut Random) -> Result<Self, NnError> {
        Ok(Self {
            tokens: Embedding::new(VOCAB, DIM, 1.0, random)?,
            positions: Embedding::new(LEN, DIM, 1.0, random)?,
            block: TransformerBlock::new(DIM, 1, 32, random)?,
            norm: LayerNorm::new(DIM, 1e-5)?,
            output: Linear::new(DIM, VOCAB, Init::Xavier, random)?,
        })
    }

    fn parameters(&self) -> Vec<Var> {
        let mut all = vec![self.tokens.table().clone(), self.positions.table().clone()];
        all.extend(self.block.parameters());
        all.extend(self.norm.parameters());
        all.extend(self.output.parameters());
        all
    }

    /// Logits for the scored positions `K..LEN`.
    fn scored_logits(&self, tokens: &[usize]) -> Result<Var, NnError> {
        let places: Vec<usize> = (0..tokens.len()).collect();
        let x = self.tokens.forward(tokens)?;
        let x = x.try_add(&self.positions.forward(&places)?)?;
        let logits = self
            .output
            .forward(&self.norm.forward(&self.block.forward(&x)?)?)?;
        let scored: Vec<usize> = (K..tokens.len()).collect();
        select_rows(&logits, &scored)
    }

    fn mean_loss(&self, data: &Batch) -> Result<f64, NnError> {
        let mut total = 0.0;
        for (tokens, targets) in data {
            let loss = cross_entropy(&self.scored_logits(tokens)?, &targets[K..])?;
            total += loss.value().item().unwrap_or(f64::NAN);
        }
        Ok(total / data.len() as f64)
    }
}

fn sequences(random: &mut Random, count: usize) -> Result<Batch, NnError> {
    (0..count).map(|_| k_back(random, LEN, VOCAB, K)).collect()
}

fn main() -> Result<(), NnError> {
    let model = LearnedModel::new(&mut Random::new(1))?;
    let settings = AdamSettings {
        learning_rate: 0.01,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(model.parameters(), settings)?;
    let test = sequences(&mut Random::new(3), 200)?;
    println!(
        "learned positions; step   0: test loss {:.4}",
        model.mean_loss(&test)?
    );
    let mut data = Random::new(2);
    for step in 1..=300 {
        let batch = sequences(&mut data, 16)?;
        adam.zero_grad();
        for (tokens, targets) in &batch {
            let loss = cross_entropy(&model.scored_logits(tokens)?, &targets[K..])?;
            loss.mul_scalar(1.0 / batch.len() as f64).backward()?;
        }
        adam.step()?;
        if step % 50 == 0 {
            println!("step {step:3}: test loss {:.4}", model.mean_loss(&test)?);
        }
    }
    let mut correct = 0;
    for (tokens, targets) in &test {
        let predicted = predictions(&model.scored_logits(tokens)?.value())?;
        correct += predicted
            .iter()
            .zip(&targets[K..])
            .filter(|(p, t)| p == t)
            .count();
    }
    println!("test accuracy: {correct}/{}", test.len() * (LEN - K));
    Ok(())
}
```

:::

```bash
cargo run --quiet --example attn_kback_learned
```

::: code-group

```text [Output of (macOS): cargo run --quiet --example attn_kback_learned]
learned positions; step   0: test loss 2.4634
step  50: test loss 0.5626
step 100: test loss 0.0066
step 150: test loss 0.0026
step 200: test loss 0.0016
step 250: test loss 0.0011
step 300: test loss 0.0008
test accuracy: 1400/1400
```

:::

**Reference result.** The learned table reached test loss 0.0066 by step 100, where the sinusoidal model of [Implementation lesson 4](/course/part-10/implementation/04-transformer-and-k-back-task#kback-read) was still at 0.7602; both ended with 1400/1400. The random weights differ between the two models (the learned version draws an extra table from the same stream), so this is one comparison, not a ranking. A plausible reading: a free table can place position $t-3$'s code wherever the query of position $t$ points, while fixed codes must be rotated into place by the projections. The learned table exists only for positions 0 to 9; a sequence of 11 tokens would fail with a `LabelOutOfRange` error.

## 2. Other weight seeds {#seeds}

**Question.** How much does the k-back run depend on the initial weights? **Change.** In `attn_kback.rs`, replace `Random::new(1)` in `Transformer::new` by `Random::new(2)`, then 3, then 4. Data and test seeds stay 2 and 3.

```text
weight seed | test loss at step 100 | first printed step below 0.1 | final accuracy
1           | 0.7602                | 150                          | 1400/1400
2           | 0.0747                | 100                          | 1400/1400
3           | 0.4962                | 150                          | 1400/1400
4           | 0.0312                | 100                          | 1400/1400
```

**Interpretation.** Every seed solves the task within 300 steps, but the step at which the loss drops differs by at least 50 steps, the resolution of the log. A single run's learning curve is not "the" speed of the model.

## 3. A larger offset {#offset}

**Question.** Can the same model look six places back? **Change.** `const K: usize = 6;`. Only positions 6 to 9 are scored, so there are 800 test predictions.

```text
step 100: batch loss 1.1542, test loss 1.0423
step 150: batch loss 0.5142, test loss 0.4267
step 200: batch loss 0.0145, test loss 0.0170
step 300: batch loss 0.0020, test loss 0.0023
test accuracy: 800/800
rows 6-9 of the attention weights put 0.74, 0.83, 0.76 and 0.76 on positions 0, 1, 2 and 3
```

**Interpretation.** The diagonal moves to offset 6. Learning took longer than for $k=3$ in this run (test loss 0.0170 at step 200 against 0.0025), with fewer scored positions per sequence to learn from.

## 4. No $1/\sqrt{d_k}$ scaling {#no-scaling}

**Question.** What does the scaling do in a model this small? **Change.** In `Head::weights`, replace `.mul_scalar(1.0 / head_dim.sqrt())` by `.mul_scalar(1.0)` (here $d_k=16$, so scores become four times larger). Run `attn_kback`.

```text
step  50: batch loss 2.0804, test loss 1.9932
step 100: batch loss 1.7512, test loss 1.6691
step 150: batch loss 0.0842, test loss 0.0700
step 300: batch loss 0.0014, test loss 0.0014
test accuracy: 1400/1400
row 4 of the attention weights: 0.01 0.98 0.01 0.00 ...   (scaled run: 0.05 0.89 0.06 ...)
```

**Interpretation.** Without the scaling the test loss stayed near guessing longer (1.9932 at step 50 against 1.7194 with scaling); then the model still solved the task, with sharper final attention. With $d_k=16$ the unscaled scores are only four times larger; [Theory 3 §3](/course/part-10/theory/03-attention#scaling) predicts the effect grows with $d_k$. Repeat with `dim: 64` to see whether it does. The unit test `a_head_computes_softmax_of_scaled_dot_products` fails with this change, because it checks the formula, not the training.

## 5. Two heads {#two-heads}

**Question.** With two heads of width 8, does one head do all the work? **Change.** `heads: 2`, and print `attention_weights(tokens)?[0][0]` and `[0][1]`.

```text
final: test loss 0.0014, accuracy 1400/1400
head 0, rows 4-9, largest weight: 0.84 0.90 0.76 0.73 0.80 0.80, on positions 1 2 3 4 5 6
head 1, rows 4-9, largest weight: 0.83 0.87 0.77 0.76 0.68 0.70, on positions 1 2 3 4 5 6
```

**Interpretation.** In this run both heads learned the same three-back diagonal. Nothing forces heads to specialize; on a task with one thing to look up, two copies of the same lookup is a valid solution.

## 6. Context length of the language model {#context}

**Question.** Does a longer context lower the validation loss on a 6 KB text? **Change.** In `attn_charlm.rs`, `const CONTEXT: usize = 8;`, then `64`. Run with `--release`.

```text
context | best printed validation loss | at step | validation loss at step 800
8       | 2.3281                       | 700     | 2.3482
32      | 2.3927                       | 400     | 2.4545   (the lesson's run)
64      | 2.3960                       | 400     | 2.4731
```

**Interpretation.** In this run the *shortest* context did best. Two cautions before concluding anything. First, the validation windows differ: with context 8 the tail is cut into 74 windows of 8, and even the bigram baseline on those targets differs slightly (2.6295 instead of 2.6357). Second, a short context gives a different training signal: fewer positions per window and shorter dependencies. What the run does show is that this text is too small for longer contexts to pay off. Time each run yourself; [Theory 7 §6](/course/part-10/theory/07-training-language-models#cost) predicts which steps grow fastest with the context. Our timings were taken while other programs loaded the machine, so they are not reported.

## 7. Temperature {#temperature}

**Question.** How does temperature change the sampled text? **Change.** `temperature: 0.5`, `1.0`, `1.5` (seed 4 each time). Training is unchanged, so the losses and the greedy text are identical to the lesson's.

```text
0.5: "He has peresent of them are and to of Trow the sthe powers of the Systand of the Basusuring destro ationd as our thes for the s"
1.0: "He has lour owerls.\nHe has lare the preiftiny.\nHe dasuringas ousther, Judamont o Aber ther s of ore thecor thes Govesed gepot t"
1.5: "He has hithens:\nFor owrl; Sg of thimes bittlyimmu begtho rlhisssifSeliame.\nHe, Se Aotivelons or ijuby:ment wems Forsucion pes s"
```

**Interpretation.** At 0.5 the text sticks to frequent words ("of the", "powers"), close to greedy but without its loop. At 1.5 rare characters and implausible combinations appear ("Sg", "rlhisssifSeliame"). Temperature reshapes the same distribution ([Theory 7 §5](/course/part-10/theory/07-training-language-models#generation)); it does not make the model know more.

## 8. Width of the language model {#width}

**Question.** Does a wider model generalize better on this text? **Change.** `dim: 16, hidden: 32`, then `dim: 64, hidden: 128` (two heads each).

```text
width | parameters | best printed validation loss | at step | at step 800 | batch loss at step 800
16    | 4,172      | 2.4142                       | 800     | 2.4142      | 2.0590
32    | 12,380     | 2.3927                       | 400     | 2.4545      | 1.6379
64    | 41,084     | 2.4064                       | 400     | 2.7263      | 1.1952
```

**Interpretation.** The wider model fits the training text much better (batch loss 1.1952) and overfits much more (validation 2.7263 at step 800). The narrow model is still improving at step 800. With 5,338 training characters, more parameters buy memorization, not better predictions. [Early stopping](/course/part-4/theory/08-overfitting-and-regularization#early-stopping) would change the comparison, at the price of choosing the step on validation data.

## 9. No position codes in the language model {#lm-no-positions}

**Question.** How much do position codes matter for next-character prediction? **Change.** `positions: false`.

```text
best printed validation loss 2.4868 at step 300; 2.5282 at step 800
greedy: "He has thase thase thase thase the ore the the the the pe pe perererere operiserintind of of the the the the the ser tof pe pe "
```

**Interpretation.** Without codes the best validation loss (2.4868) is worse than with them (2.3927) but still better than the add-one bigram (2.6357) and a bigram with tuned smoothing (2.5212, [Theory 7 §3](/course/part-10/theory/07-training-language-models#perplexity)). That does not show the model used order. The residual connection carries the current character, and attention without codes can add an unordered summary of the visible characters (which ones occurred, and how often); together they can beat a predictor that sees only the current character. As on the k-back task ([Theory 5 §5](/course/part-10/theory/05-positional-information#causal-leak)), this run gives no evidence about how much order the causal mask leaks.
