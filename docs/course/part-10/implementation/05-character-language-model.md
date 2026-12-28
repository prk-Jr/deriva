---
track: implementation
lesson: Part X · Implementation lesson 5
status: available
prerequisites:
  - text: Training Language Models
    link: /course/part-10/theory/07-training-language-models
  - text: Sequences and Tokens
    link: /course/part-10/theory/01-sequences-and-tokens
companions:
  - text: Training Language Models
    link: /course/part-10/theory/07-training-language-models
---

# A Character Language Model

<LessonMeta />

Train the transformer as a language model on a short public-domain text, the opening of the United States Declaration of Independence, compare it with counting baselines on held-out text, watch it overfit, and let it write with greedy decoding and seeded sampling. Continue in the workspace of [The Transformer and the k-back Task](/course/part-10/implementation/04-transformer-and-k-back-task).

## Learning objective

Train a character-level transformer whose held-out loss beats a bigram model, report the run honestly (including where it overfits), and generate reproducible text from it.

## Before you start

| Theory | Used for |
| --- | --- |
| [The task: predict the next token](/course/part-10/theory/01-sequences-and-tokens#next-token) | `next_token_window`. |
| [Perplexity and baselines](/course/part-10/theory/07-training-language-models#perplexity) | The counting baselines and the printed perplexity. |
| [Splitting a text honestly](/course/part-10/theory/07-training-language-models#split) | The contiguous validation tail. |
| [Generating text](/course/part-10/theory/07-training-language-models#generation) | `generate`, `Decoding::Greedy` and `Decoding::Sample`. |
| [The cost of attention](/course/part-10/theory/07-training-language-models#cost) | Why the example runs in release mode. |

Tools: as before, no new crate. The outputs were recorded with Rust 1.99.1 on an Apple M3 running macOS. The training output depends on the last bits of the platform's maths library, so it is compared exactly only on macOS.

## The text and its status {#lm-text}

The text is the beginning of the Declaration of Independence adopted by the Continental Congress on 4 July 1776, from the National Archives' transcription, [*Declaration of Independence: A Transcription*](https://www.archives.gov/founding-docs/declaration-transcript). The National Archives notes that this is a transcription of the Stone Engraving of the parchment Declaration and that "the spelling and punctuation reflect the original", so you will see "hath shewn" and "compleat".

**Public-domain status.** The document was published in 1776. The Cornell University Library chart [*Copyright Term and the Public Domain in the United States*](https://guides.library.cornell.edu/copyright/publicdomain) (Peter B. Hirtle, updated 1 January 2026) lists works published in the United States "Before 1931" as "None. In the public domain due to copyright expiration". (The National Archives' own public-domain notice on its download page concerns its *images* of the documents, so this lesson does not rely on it for the text.)

**What the file contains.** The text of the transcription page from "In Congress, July 4, 1776" to the end of the grievance that ends "or to fall themselves by their Hands.", one paragraph per line, with the HTML markup removed, `&amp;` written as `&` and non-breaking spaces as ordinary spaces. Nothing else was changed. The excerpt stops before the final grievance, which describes Native Americans with a slur, and before the closing paragraphs and signatures. A character model reproduces the words it is trained on, and a shorter file also trains faster.

The file is 5,933 bytes: 29 lines, each ending with a newline, plain ASCII with 60 distinct characters. Its SHA-256 is `c0918962330a92b50fee0df5037706c6359f5b2fb26a0a7e126fd2f57329116c`.

## What you will build

```text
crates/deriva-attention/
  data/declaration.txt    the text
  src/language.rs         next_token_window, Decoding, generate
  src/lib.rs              (final version)
  tests/language.rs
  examples/attn_charlm.rs
```

**Overview only:**

```rust
pub fn next_token_window(ids: &[usize], start: usize, len: usize) -> Result<(Vec<usize>, Vec<usize>), NnError>;
pub enum Decoding { Greedy, Sample { temperature: f64, random: Random } }
impl Decoding { pub fn choose(&mut self, scores: &[f64]) -> Result<usize, NnError>; }
pub fn generate(model: &Transformer, prompt: &[usize], count: usize, context: usize, decoding: &mut Decoding) -> Result<Vec<usize>, NnError>;
```

## Step 1 — Add the data file {#lm-data}

Copy the block exactly into `crates/deriva-attention/data/declaration.txt`. The page cannot show whether the last line ends with a newline, and editors differ; the code trims trailing whitespace after reading, so either works. To make your copy byte-identical to the published file, end it with exactly one newline, then check the hash:

```sh
printf '%s\n' "$(cat crates/deriva-attention/data/declaration.txt)" > decl.tmp && mv decl.tmp crates/deriva-attention/data/declaration.txt
shasum -a 256 crates/deriva-attention/data/declaration.txt   # sha256sum on Linux
```

`$(cat …)` drops all trailing newlines and `printf '%s\n'` adds exactly one. On Windows, save the file with LF line endings, or the hash differs. The lines are long; let your editor wrap them visually, but do not insert line breaks.

::: code-group

```text [crates/deriva-attention/data/declaration.txt]
In Congress, July 4, 1776
The unanimous Declaration of the thirteen united States of America, When in the Course of human events, it becomes necessary for one people to dissolve the political bands which have connected them with another, and to assume among the powers of the earth, the separate and equal station to which the Laws of Nature and of Nature's God entitle them, a decent respect to the opinions of mankind requires that they should declare the causes which impel them to the separation.
We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights, that among these are Life, Liberty and the pursuit of Happiness.--That to secure these rights, Governments are instituted among Men, deriving their just powers from the consent of the governed, --That whenever any Form of Government becomes destructive of these ends, it is the Right of the People to alter or to abolish it, and to institute new Government, laying its foundation on such principles and organizing its powers in such form, as to them shall seem most likely to effect their Safety and Happiness. Prudence, indeed, will dictate that Governments long established should not be changed for light and transient causes; and accordingly all experience hath shewn, that mankind are more disposed to suffer, while evils are sufferable, than to right themselves by abolishing the forms to which they are accustomed. But when a long train of abuses and usurpations, pursuing invariably the same Object evinces a design to reduce them under absolute Despotism, it is their right, it is their duty, to throw off such Government, and to provide new Guards for their future security.--Such has been the patient sufferance of these Colonies; and such is now the necessity which constrains them to alter their former Systems of Government. The history of the present King of Great Britain is a history of repeated injuries and usurpations, all having in direct object the establishment of an absolute Tyranny over these States. To prove this, let Facts be submitted to a candid world.
He has refused his Assent to Laws, the most wholesome and necessary for the public good.
He has forbidden his Governors to pass Laws of immediate and pressing importance, unless suspended in their operation till his Assent should be obtained; and when so suspended, he has utterly neglected to attend to them.
He has refused to pass other Laws for the accommodation of large districts of people, unless those people would relinquish the right of Representation in the Legislature, a right inestimable to them and formidable to tyrants only.
He has called together legislative bodies at places unusual, uncomfortable, and distant from the depository of their public Records, for the sole purpose of fatiguing them into compliance with his measures.
He has dissolved Representative Houses repeatedly, for opposing with manly firmness his invasions on the rights of the people.
He has refused for a long time, after such dissolutions, to cause others to be elected; whereby the Legislative powers, incapable of Annihilation, have returned to the People at large for their exercise; the State remaining in the mean time exposed to all the dangers of invasion from without, and convulsions within.
He has endeavoured to prevent the population of these States; for that purpose obstructing the Laws for Naturalization of Foreigners; refusing to pass others to encourage their migrations hither, and raising the conditions of new Appropriations of Lands.
He has obstructed the Administration of Justice, by refusing his Assent to Laws for establishing Judiciary powers.
He has made Judges dependent on his Will alone, for the tenure of their offices, and the amount and payment of their salaries.
He has erected a multitude of New Offices, and sent hither swarms of Officers to harrass our people, and eat out their substance.
He has kept among us, in times of peace, Standing Armies without the Consent of our legislatures.
He has affected to render the Military independent of and superior to the Civil power.
He has combined with others to subject us to a jurisdiction foreign to our constitution, and unacknowledged by our laws; giving his Assent to their Acts of pretended Legislation:
For Quartering large bodies of armed troops among us:
For protecting them, by a mock Trial, from punishment for any Murders which they should commit on the Inhabitants of these States:
For cutting off our Trade with all parts of the world:
For imposing Taxes on us without our Consent:
For depriving us in many cases, of the benefits of Trial by Jury:
For transporting us beyond Seas to be tried for pretended offences:
For abolishing the free System of English Laws in a neighbouring Province, establishing therein an Arbitrary government, and enlarging its Boundaries so as to render it at once an example and fit instrument for introducing the same absolute rule into these Colonies:
For taking away our Charters, abolishing our most valuable Laws, and altering fundamentally the Forms of our Governments:
For suspending our own Legislatures, and declaring themselves invested with power to legislate for us in all cases whatsoever.
He has abdicated Government here, by declaring us out of his Protection and waging War against us.
He has plundered our seas, ravaged our Coasts, burnt our towns, and destroyed the lives of our people.
He is at this time transporting large Armies of foreign Mercenaries to compleat the works of death, desolation and tyranny, already begun with circumstances of Cruelty & perfidy scarcely paralleled in the most barbarous ages, and totally unworthy the Head of a civilized nation.
He has constrained our fellow Citizens taken Captive on the high Seas to bear Arms against their Country, to become the executioners of their friends and Brethren, or to fall themselves by their Hands.
```

:::

Text: *Declaration of Independence* (1776), transcription by the U.S. National Archives, [archives.gov/founding-docs/declaration-transcript](https://www.archives.gov/founding-docs/declaration-transcript). Public domain. Excerpt, markup removed as described above.

## Step 2 — src/language.rs {#lm-language}

Three pieces. `next_token_window` cuts a window and its targets shifted by one ([Theory 1 §4](/course/part-10/theory/01-sequences-and-tokens#next-token)). `Decoding::choose` picks the next token, greedily or by seeded sampling with a temperature. `generate` repeats: run the model on the last `context` tokens, read the last row of logits, choose, append ([Theory 7 §5](/course/part-10/theory/07-training-language-models#generation)).

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| Slices `ids[start..end - 1]` and `ids[start + 1..end]` | Input and targets share all but one token; `to_vec` copies them into an owned example. | [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) |
| `saturating_add` and `saturating_sub` | `start + len + 1` cannot wrap around for huge arguments; the window start never goes below 0. | [Checked arithmetic](/glossary/a-c#checked-arithmetic) |
| `enum Decoding` with a data-carrying variant | The sampler owns its `Random`, so each call advances the same seeded stream. | [Handling failure: `Result`, `enum` and `?`](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and) |
| `let Self::Sample { … } = self else { return Ok(best) }` | Greedy returns early; the rest of the function handles sampling without nesting. | [Control flow and patterns](/course/theory/08-rust-building-blocks#rust-control-and-patterns) |
| `exp((s - max) / t)` | Unnormalized softmax weights; the largest is exactly 1, so nothing overflows. | [Softmax ignores a shared shift](/course/part-10/theory/04-softmax-stability-and-masking#shift) |
| `random.uniform() * total` and a running subtraction | Inverse-CDF sampling: walk the weights until the drawn point falls inside one. | [Generating text](/course/part-10/theory/07-training-language-models#generation) |
| `Tensor::select(0, last)` | The last row of logits; only it is needed for the next token. | [Views](/course/part-3/theory/04-contiguous-vs-non-contiguous-memory#view) |

**Alternatives not chosen.**

- *Sampling by sorting probabilities first.* Sorting is needed for top-$k$ or nucleus sampling, which keep only the most probable tokens; plain temperature sampling does not need it.
- *Caching keys and values between steps.* Real generators keep each layer's $K$ and $V$ so each new token costs one row instead of a whole forward pass. Here the full recomputation is cheap next to training: 240 forward passes of at most 32 tokens, against 800 steps of 16 forward and backward passes each.
- *Rejecting temperature 0 as "greedy".* Division by zero would be needed; `Decoding::Greedy` is the explicit way to say it.
- *Putting generation in `model.rs`.* It needs only `forward`; a separate module keeps `model.rs` from Lesson 4 unchanged.

::: code-group

```rust [crates/deriva-attention/src/language.rs]
//! Language modelling: next-token windows of a text, and generation.

use deriva_nn::{NnError, Random};

use crate::Transformer;

/// The window of `len` tokens starting at `start`, and as targets the same
/// window shifted one token later: each position predicts the next token.
///
/// # Errors
///
/// [`NnError::NotEnoughExamples`] if the text ends before `start + len + 1`,
/// [`NnError::Zero`] if `len` is 0.
pub fn next_token_window(
    ids: &[usize],
    start: usize,
    len: usize,
) -> Result<(Vec<usize>, Vec<usize>), NnError> {
    if len == 0 {
        return Err(NnError::Zero { what: "positions" });
    }
    let end = start.saturating_add(len).saturating_add(1);
    if end > ids.len() {
        return Err(NnError::NotEnoughExamples {
            requested: end,
            available: ids.len(),
        });
    }
    Ok((ids[start..end - 1].to_vec(), ids[start + 1..end].to_vec()))
}

/// How [`generate`] turns a row of scores into the next token.
#[derive(Debug, Clone)]
pub enum Decoding {
    /// Always the highest score; ties go to the first.
    Greedy,
    /// A random token, drawn with probability softmax(scores / temperature).
    Sample {
        /// Above 1 flattens the distribution, below 1 sharpens it.
        temperature: f64,
        /// The seeded generator to draw from.
        random: Random,
    },
}

impl Decoding {
    /// Picks one token id from a row of scores.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for no scores, [`NnError::NotFinite`] if a score is
    /// not finite, [`NnError::InvalidSetting`] unless the temperature is
    /// positive and finite.
    pub fn choose(&mut self, scores: &[f64]) -> Result<usize, NnError> {
        if scores.is_empty() {
            return Err(NnError::Zero { what: "scores" });
        }
        if !scores.iter().all(|s| s.is_finite()) {
            return Err(NnError::NotFinite { what: "a score" });
        }
        let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        let Self::Sample {
            temperature,
            random,
        } = self
        else {
            return Ok(best);
        };
        let t = *temperature;
        if !(t.is_finite() && t > 0.0) {
            return Err(NnError::InvalidSetting {
                name: "the temperature",
                value: t,
            });
        }
        // Shifted by the largest score, so the largest weight is exactly 1.
        let weights: Vec<f64> = scores
            .iter()
            .map(|s| ((s - scores[best]) / t).exp())
            .collect();
        let mut remaining = random.uniform() * weights.iter().sum::<f64>();
        for (id, &w) in weights.iter().enumerate() {
            if remaining < w {
                return Ok(id);
            }
            remaining -= w;
        }
        Ok(best) // reached only if rounding leaves a sliver at the end
    }
}

/// Extends `prompt` by `count` tokens, one at a time. Each is chosen from the
/// scores of the last position, computed from at most the last `context`
/// tokens.
///
/// # Errors
///
/// [`NnError::Zero`] for an empty prompt or a context of 0, or as
/// [`Transformer::forward`] and [`Decoding::choose`].
pub fn generate(
    model: &Transformer,
    prompt: &[usize],
    count: usize,
    context: usize,
    decoding: &mut Decoding,
) -> Result<Vec<usize>, NnError> {
    if context == 0 {
        return Err(NnError::Zero { what: "context" });
    }
    if prompt.is_empty() {
        return Err(NnError::Zero {
            what: "prompt tokens",
        });
    }
    let mut tokens = prompt.to_vec();
    for _ in 0..count {
        let start = tokens.len().saturating_sub(context);
        let logits = model.forward(&tokens[start..])?.value();
        let last = logits.select(0, logits.shape()[0] - 1)?.to_vec();
        tokens.push(decoding.choose(&last)?);
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_predict_the_next_token() {
        let ids = [10, 11, 12, 13, 14];
        let (x, y) = next_token_window(&ids, 1, 3).unwrap();
        assert_eq!((x, y), (vec![11, 12, 13], vec![12, 13, 14]));
        let error = next_token_window(&ids, 2, 3).unwrap_err();
        let expected = NnError::NotEnoughExamples {
            requested: 6,
            available: 5,
        };
        assert_eq!(error, expected);
        assert!(next_token_window(&ids, 0, 0).is_err());
    }

    #[test]
    fn greedy_takes_the_first_largest_score() {
        assert_eq!(Decoding::Greedy.choose(&[1.0, 3.0, 3.0]), Ok(1));
        assert_eq!(
            Decoding::Greedy.choose(&[1.0, f64::NAN]),
            Err(NnError::NotFinite { what: "a score" })
        );
        assert_eq!(
            Decoding::Greedy.choose(&[]),
            Err(NnError::Zero { what: "scores" })
        );
    }
}
```

:::

## Step 3 — The final crate root {#lm-lib}

Declare `language` and re-export its items. This is the last version of `lib.rs` in the course.

::: code-group

```rust [crates/deriva-attention/src/lib.rs]
//! Attention and transformers on the tensor engine.
//!
//! ```
//! use deriva_attention::{Transformer, TransformerConfig};
//! use deriva_nn::Random;
//! let config = TransformerConfig {
//!     vocab: 5,
//!     dim: 8,
//!     heads: 2,
//!     layers: 1,
//!     hidden: 16,
//!     positions: true,
//! };
//! let model = Transformer::new(config, &mut Random::new(1))?;
//! // One row of next-token scores per input token.
//! assert_eq!(model.forward(&[0, 3, 1])?.shape(), [3, 5]);
//! # Ok::<(), deriva_nn::NnError>(())
//! ```

pub mod attention;
pub mod block;
pub mod embedding;
pub mod language;
pub mod model;
pub mod norm;
pub mod softmax;
pub mod tasks;
pub mod vocab;

pub use attention::{Head, MultiHeadAttention};
pub use block::TransformerBlock;
pub use embedding::{Embedding, select_rows, sinusoidal_positions};
pub use language::{Decoding, generate, next_token_window};
pub use model::{Transformer, TransformerConfig};
pub use norm::LayerNorm;
pub use softmax::{causal_mask, masked_softmax};
pub use tasks::k_back;
pub use vocab::{UnknownCharacter, Vocabulary};
```

:::

## Step 4 — First tests: the data file and sampling {#lm-first-tests}

This first version of `tests/language.rs` checks the data file (5,932 characters after trimming, its first and last line, 60 distinct characters, an exact encode-decode round trip) and the sampler: frequencies within 0.02 of $0.75$ at temperature 1 and $0.9$ at temperature 0.5 over 8,000 draws, the same tokens for the same seed, and errors for bad temperatures. Step 5 adds the generation tests.

::: code-group

```rust [crates/deriva-attention/tests/language.rs (milestone 1)]
//! The data file and sampling. Generation tests follow later in the lesson.

use deriva_attention::{Decoding, Vocabulary};
use deriva_nn::{NnError, Random};

fn text() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt");
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn the_data_file_has_the_expected_characters() {
    let text = text();
    let text = text.trim_end();
    assert_eq!(text.chars().count(), 5932);
    assert!(text.starts_with("In Congress, July 4, 1776\n"));
    assert!(text.ends_with("or to fall themselves by their Hands."));
    let vocab = Vocabulary::from_text(text);
    assert_eq!(vocab.len(), 60);
    assert_eq!(vocab.decode(&vocab.encode(text).unwrap()), text);
}

fn sample(temperature: f64, seed: u64) -> Decoding {
    Decoding::Sample {
        temperature,
        random: Random::new(seed),
    }
}

#[test]
fn sampling_follows_the_softmax_probabilities() {
    // Scores ln 1, ln 3: probabilities 1/4 and 3/4.
    let scores = [0.0, 3.0_f64.ln()];
    let mut decoding = sample(1.0, 5);
    let draws = 8000;
    let ones = (0..draws)
        .filter(|_| decoding.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.75).abs() < 0.02, "share {share}");
    // Temperature 0.5 squares the odds: 9 to 1.
    let mut sharp = sample(0.5, 6);
    let ones = (0..draws)
        .filter(|_| sharp.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.9).abs() < 0.02, "share {share}");
}

#[test]
fn the_same_seed_draws_the_same_tokens() {
    let scores = [0.1, 0.5, -0.3, 0.2];
    let draw = |seed| {
        let mut decoding = sample(1.0, seed);
        (0..20)
            .map(|_| decoding.choose(&scores).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(9), draw(9));
    assert_ne!(draw(9), draw(10));
}

#[test]
fn bad_temperatures_are_reported() {
    for t in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let error = sample(t, 1).choose(&[0.0, 1.0]).unwrap_err();
        assert!(matches!(error, NnError::InvalidSetting { .. }), "{t}");
    }
}
```

:::

### Milestone 1: the data and the sampler {#milestone-language}

```bash
cargo test -p deriva-attention --test language
```

::: code-group

```text [Output of (milestone 1): cargo test -p deriva-attention --test language]

running 4 tests
test bad_temperatures_are_reported ... ok
test the_same_seed_draws_the_same_tokens ... ok
test the_data_file_has_the_expected_characters ... ok
test sampling_follows_the_softmax_probabilities ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

```

:::

If `the_data_file_has_the_expected_characters` fails, compare your file's hash with the one above: a missing or extra line is the usual cause.

## Step 5 — tests/language.rs, complete {#lm-tests}

Two tests are added. One generates eight tokens greedily from a four-token prompt, with a context of 1 and then 3, and checks that every new token is the greedy choice for the `context` tokens before it, recomputed independently. (An earlier version with a shorter run did not notice when `generate` ignored the context; mutation testing found that gap.) The other checks that an empty prompt and a context of 0 are errors.

::: code-group

```rust [crates/deriva-attention/tests/language.rs]
//! The data file, sampling and generation.

use deriva_attention::{Decoding, Transformer, TransformerConfig, Vocabulary, generate};
use deriva_nn::{NnError, Random};

fn text() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt");
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn the_data_file_has_the_expected_characters() {
    let text = text();
    let text = text.trim_end();
    assert_eq!(text.chars().count(), 5932);
    assert!(text.starts_with("In Congress, July 4, 1776\n"));
    assert!(text.ends_with("or to fall themselves by their Hands."));
    let vocab = Vocabulary::from_text(text);
    assert_eq!(vocab.len(), 60);
    assert_eq!(vocab.decode(&vocab.encode(text).unwrap()), text);
}

fn sample(temperature: f64, seed: u64) -> Decoding {
    Decoding::Sample {
        temperature,
        random: Random::new(seed),
    }
}

#[test]
fn sampling_follows_the_softmax_probabilities() {
    // Scores ln 1, ln 3: probabilities 1/4 and 3/4.
    let scores = [0.0, 3.0_f64.ln()];
    let mut decoding = sample(1.0, 5);
    let draws = 8000;
    let ones = (0..draws)
        .filter(|_| decoding.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.75).abs() < 0.02, "share {share}");
    // Temperature 0.5 squares the odds: 9 to 1.
    let mut sharp = sample(0.5, 6);
    let ones = (0..draws)
        .filter(|_| sharp.choose(&scores) == Ok(1))
        .count();
    let share = ones as f64 / draws as f64;
    assert!((share - 0.9).abs() < 0.02, "share {share}");
}

#[test]
fn the_same_seed_draws_the_same_tokens() {
    let scores = [0.1, 0.5, -0.3, 0.2];
    let draw = |seed| {
        let mut decoding = sample(1.0, seed);
        (0..20)
            .map(|_| decoding.choose(&scores).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(9), draw(9));
    assert_ne!(draw(9), draw(10));
}

#[test]
fn bad_temperatures_are_reported() {
    for t in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let error = sample(t, 1).choose(&[0.0, 1.0]).unwrap_err();
        assert!(matches!(error, NnError::InvalidSetting { .. }), "{t}");
    }
}

fn model() -> Transformer {
    let config = TransformerConfig {
        vocab: 5,
        dim: 4,
        heads: 1,
        layers: 1,
        hidden: 8,
        positions: true,
    };
    Transformer::new(config, &mut Random::new(2)).unwrap()
}

#[test]
fn generation_appends_tokens_chosen_from_the_last_position() {
    let model = model();
    let prompt = [1, 2, 3, 4];
    for context in [1, 3] {
        let out = generate(&model, &prompt, 8, context, &mut Decoding::Greedy).unwrap();
        assert_eq!(out.len(), 12);
        assert_eq!(out[..4], prompt);
        // Each new token is the greedy choice for the `context` tokens before it.
        for end in 4_usize..12 {
            let window = &out[end.saturating_sub(context)..end];
            let logits = model.forward(window).unwrap().value();
            let last = logits.select(0, window.len() - 1).unwrap().to_vec();
            assert_eq!(
                Decoding::Greedy.choose(&last),
                Ok(out[end]),
                "context {context}"
            );
        }
    }
}

#[test]
fn generation_needs_a_prompt_and_a_context() {
    let model = model();
    let none = generate(&model, &[], 2, 3, &mut Decoding::Greedy).err();
    assert_eq!(
        none,
        Some(NnError::Zero {
            what: "prompt tokens"
        })
    );
    let blind = generate(&model, &[1], 2, 0, &mut Decoding::Greedy).err();
    assert_eq!(blind, Some(NnError::Zero { what: "context" }));
}
```

:::

```bash
cargo test -p deriva-attention --test language
```

The summary should read `test result: ok. 6 passed; 0 failed; 0 ignored`.

## Step 6 — Train, evaluate and generate {#lm-run}

The example reads the file, builds the vocabulary, and splits the ids: the first 90% for training, the last 10% for validation ([Theory 7 §4](/course/part-10/theory/07-training-language-models#split)). Validation is cut into 18 non-overlapping windows of 32 characters. It prints the counting baselines on exactly those targets, trains a model with width 32, two heads, one block, an MLP of 64 units and context 32 for 800 steps of 16 random training windows with Adam at learning rate 0.003, prints the validation loss and perplexity every 100 steps, and finally generates 120 characters after the prompt `He has `, greedily and by sampling at temperature 0.8 with seed 4.

| Primitive or library | Why here | Theory |
| --- | --- | --- |
| `concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt")` | The file's absolute path, fixed at compile time, so the example finds it from any working directory. | [Rust primitives for reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) |
| `read_to_string` then `trim_end` | Read the whole text; drop trailing newlines so the copy-button difference does not matter. | [Rust primitives for reading a data file](/course/part-8/research-foundations/held-out-evaluation#heldout-rust-io) |
| `vec![1.0; vocab * vocab]` | A flat count table for the bigram baseline, row = previous character, starting at 1 (add-one smoothing). | [Perplexity and baselines](/course/part-10/theory/07-training-language-models#perplexity) |
| `random.below(train.len() - CONTEXT)` | A random window start whose 33rd character still lies in the training part. | [Splitting a text honestly](/course/part-10/theory/07-training-language-models#split) |
| `Box<dyn std::error::Error>` | `main` meets I/O errors, `UnknownCharacter` and `NnError`. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |
| `{:?}` on the generated `String` | Prints newlines as `\n` and quotes the text, so the output stays one line per result. | [Formatting and error chains](/course/theory/08-rust-building-blocks#rust-error-formatting) |

**Alternatives not chosen.**

- *Random validation windows.* They would overlap training windows ([Theory 7 §4](/course/part-10/theory/07-training-language-models#split)).
- *Keeping the parameters of the best validation step.* That is early stopping chosen on the validation set; reporting its number as held-out evidence would be optimistic. The run is printed as it is, and the curve shows where it would have stopped.
- *A bigger model or more steps.* With 5,338 training characters a bigger model memorizes faster; the experiments let you measure that.

::: code-group

```rust [crates/deriva-attention/examples/attn_charlm.rs]
//! Train a small character-level language model on the opening of the
//! Declaration of Independence, then let it write.
use deriva_attention::{
    Decoding, Transformer, TransformerConfig, Vocabulary, generate, next_token_window,
};
use deriva_nn::{Adam, AdamSettings, NnError, Random};

const CONTEXT: usize = 32;
const STEPS: usize = 800;
const BATCH: usize = 16;

type Batch = Vec<(Vec<usize>, Vec<usize>)>;

/// Mean of -ln p over every target of `windows`, where p comes from
/// add-one-smoothed counts of the training text: of single characters
/// (unigram), or of each character after the one before it (bigram).
fn count_baselines(train: &[usize], windows: &Batch, vocab: usize) -> (f64, f64) {
    let mut single = vec![1.0; vocab];
    let mut pair = vec![1.0; vocab * vocab];
    for (i, &id) in train.iter().enumerate() {
        single[id] += 1.0;
        if i > 0 {
            pair[train[i - 1] * vocab + id] += 1.0;
        }
    }
    let total: f64 = single.iter().sum();
    let (mut unigram, mut bigram, mut count) = (0.0, 0.0, 0.0);
    for (tokens, targets) in windows {
        for (&previous, &next) in tokens.iter().zip(targets) {
            let row = &pair[previous * vocab..(previous + 1) * vocab];
            unigram -= (single[next] / total).ln();
            bigram -= (row[next] / row.iter().sum::<f64>()).ln();
            count += 1.0;
        }
    }
    (unigram / count, bigram / count)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/declaration.txt");
    let file = std::fs::read_to_string(path)?;
    let text = file.trim_end(); // the same text whatever newlines end the file
    let vocab = Vocabulary::from_text(text);
    let ids = vocab.encode(text)?;
    let split = ids.len() * 9 / 10;
    let (train, validation) = (&ids[..split], &ids[split..]);
    println!(
        "text: {} characters, {} distinct; train {}, validation {} (the last tenth)",
        ids.len(),
        vocab.len(),
        train.len(),
        validation.len()
    );
    let windows: Batch = (0..(validation.len() - 1) / CONTEXT)
        .map(|i| next_token_window(validation, i * CONTEXT, CONTEXT))
        .collect::<Result<_, NnError>>()?;
    let (unigram, bigram) = count_baselines(train, &windows, vocab.len());
    let uniform = (vocab.len() as f64).ln();
    println!(
        "validation loss of counting: uniform {uniform:.4}, unigram {unigram:.4}, bigram {bigram:.4}"
    );

    let config = TransformerConfig {
        vocab: vocab.len(),
        dim: 32,
        heads: 2,
        layers: 1,
        hidden: 64,
        positions: true,
    };
    let model = Transformer::new(config, &mut Random::new(1))?;
    let parameters = model.parameters();
    let count: usize = parameters.iter().map(|p| p.value().len()).sum();
    println!("model: 1 block, width 32, 2 heads, MLP 64, context {CONTEXT}; {count} parameters");
    let settings = AdamSettings {
        learning_rate: 0.003,
        ..AdamSettings::default()
    };
    let mut adam = Adam::new(parameters, settings)?;
    let mut random = Random::new(2);
    for step in 1..=STEPS {
        let batch: Batch = (0..BATCH)
            .map(|_| next_token_window(train, random.below(train.len() - CONTEXT), CONTEXT))
            .collect::<Result<_, NnError>>()?;
        let loss = model.train_step(&mut adam, &batch, 0)?;
        if step % 100 == 0 {
            let valid = model.mean_loss(&windows, 0)?;
            println!(
                "step {step}: batch loss {loss:.4}, validation loss {valid:.4}, perplexity {:.2}",
                valid.exp()
            );
        }
    }
    let prompt = vocab.encode("He has ")?;
    let greedy = generate(&model, &prompt, 120, CONTEXT, &mut Decoding::Greedy)?;
    println!("greedy: {:?}", vocab.decode(&greedy));
    let mut sampling = Decoding::Sample {
        temperature: 0.8,
        random: Random::new(4),
    };
    let sampled = generate(&model, &prompt, 120, CONTEXT, &mut sampling)?;
    println!(
        "sampled (temperature 0.8, seed 4): {:?}",
        vocab.decode(&sampled)
    );
    Ok(())
}
```

:::

This example runs in **release** mode:

```bash
cargo run --release --quiet --example attn_charlm
```

`--release` turns on the compiler's optimizations; it does not change the arithmetic. Rust does not reorder or fuse floating-point operations unless asked to, and the outputs below were checked to be identical in both builds. On the recording machine (Apple M3, other programs running) three release runs took 11.66, 12.23 and 11.85 seconds, and one debug run took 5 minutes 52 seconds. The first `--release` command also compiles the dependencies once in release mode.

::: code-group

```text [Output of (macOS): cargo run --release --quiet --example attn_charlm]
text: 5932 characters, 60 distinct; train 5338, validation 594 (the last tenth)
validation loss of counting: uniform 4.0943, unigram 3.0427, bigram 2.6357
model: 1 block, width 32, 2 heads, MLP 64, context 32; 12380 parameters
step 100: batch loss 2.4026, validation loss 2.5962, perplexity 13.41
step 200: batch loss 2.2212, validation loss 2.4867, perplexity 12.02
step 300: batch loss 2.1643, validation loss 2.4017, perplexity 11.04
step 400: batch loss 1.8988, validation loss 2.3927, perplexity 10.94
step 500: batch loss 1.9045, validation loss 2.3990, perplexity 11.01
step 600: batch loss 1.9132, validation loss 2.4365, perplexity 11.43
step 700: batch loss 1.6972, validation loss 2.4611, perplexity 11.72
step 800: batch loss 1.6379, validation loss 2.4545, perplexity 11.64
greedy: "He has se to them ane to the peoples to the powers of the powers of the powers of the powers of the powers of the powers of the"
sampled (temperature 0.8, seed 4): "He has nverent and of them feopesendes inforutent inatred legistte of Governmed.\nForlele, Sy le pindistos Nof taboluted inequby"
```

:::

## Read the result {#lm-read}

- **Baselines.** Guessing uniformly among 60 characters costs $\ln60=4.0943$. Knowing only character frequencies (unigram) brings that to 3.0427, and knowing the previous character (bigram) to 2.6357.
- **The model.** 12,380 parameters. The validation loss passes the bigram baseline by step 200 (2.4867), and also a bigram with tuned smoothing (2.5212, [Theory 7 §3](/course/part-10/theory/07-training-language-models#perplexity)) and is lowest at step 400, at 2.3927 (perplexity 10.94): the model uses more than the previous character, which only attention over the context provides here.
- **Overfitting.** After step 400 the validation loss rises, to 2.4545 at step 800, while the batch loss, noisy from batch to batch (1.8988, 1.9045, 1.9132, 1.6972, 1.6379 at steps 400 to 800), ends lower. The model is memorizing training sentences. With 5,338 training characters this is expected; the final validation number is worse than the best one, and choosing step 400 *because* of this curve would make the validation set part of training ([Theory 7 §4](/course/part-10/theory/07-training-language-models#split)).
- **Greedy text.** "He has se to them ane to the peoples to the powers of the powers of …": real words from the text, then a loop. Once "of the powers" is the most likely continuation of itself, greedy decoding repeats it forever.
- **Sampled text.** Word-sized pieces separated by spaces, "and", "of", "of Governmed." followed by a newline (as every grievance line ends), and many invented words. That is what 6 KB of text and a 12,000-parameter model can learn.

This is one seed and one split. The experiments vary them.

## Experiments

1. **Stop earlier.** Set `STEPS` to 400. Predict the last validation line before running ([Theory 7 knowledge check](/course/part-10/theory/07-training-language-models#knowledge-check)), then compare the greedy text.
2. **Temperature.** Generate with temperatures 0.5, 1.0 and 1.5 (same seed). Describe how the text changes, and relate it to how temperature reshapes the probabilities.
3. **Context.** Set `CONTEXT` to 8 and then 64. Which validation loss is best? Does the training time change as [Theory 7 §6](/course/part-10/theory/07-training-language-models#cost) predicts?
4. **Width.** Try `dim: 16` and `dim: 64` (heads 2, hidden twice the width). The `model:` line is fixed text, so it still says width 32; the parameter count shows the real size. Record the best validation loss and the step at which it occurs.
5. **Without positions.** Set `positions: false`. How close does the best validation loss come to the run above?

## Common mistakes and debugging

**A relative data path.** `std::fs::read_to_string("data/declaration.txt")` works under `cargo test` (which runs in the package directory) but `cargo run` from the workspace root fails with `Error: Os { code: 2, kind: NotFound, message: "No such file or directory" }`. Build the path from `CARGO_MANIFEST_DIR`, as the example does.

**Not trimming the text.** Without `trim_end`, even the byte-exact published file reads as 5,933 characters, because its last line ends with a newline: the final newline becomes part of the text, the split moves, and every number in the output changes. A copy with extra trailing newlines would move it further. Trimming gives 5,932 whatever newlines end the file, and the data test pins that length.

**Running the example without `--release`.** It works and prints the same output, after about six minutes instead of twelve seconds.

## Completion criteria

- [ ] `cargo test -p deriva-attention` passes, including all 6 tests in `tests/language.rs`.
- [ ] My data file's SHA-256 matches the one above.
- [ ] My run's best validation loss beats the bigram baseline, and on macOS the output matches the one above.
- [ ] I can explain why the validation loss rises after step 400 and what I would report.
- [ ] I can explain why greedy text loops and sampled text does not.

## Next

Work through the [Part X exercises](/course/part-10/practice/exercises), the [experiments](/course/part-10/practice/experiments) and the [checkpoint](/course/part-10/practice/checkpoint).
