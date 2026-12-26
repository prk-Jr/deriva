---
track: theory
lesson: Part X · Theory lesson 1
status: available
prerequisites:
  - text: Loss Functions
    link: /course/part-4/theory/05-loss-functions
  - text: Layers and Networks
    link: /course/part-4/theory/04-layers-and-networks
companions:
  - text: Tokens, Embeddings and Positions
    link: /course/part-10/implementation/01-tokens-and-embeddings
---

# Sequences and Tokens

<LessonMeta />

Every network in Parts IV to VIII took one fixed-size row of numbers per example: four flower measurements, two XOR inputs. Text is different. A sentence is a **sequence**: an ordered list whose length varies and whose meaning depends on the order. Before any network can read it, the text must become numbers. This lesson explains how, what the pieces are called, and which task we will train on: predicting the next piece of a sequence.

## Learning objectives

- Define sequence, token, vocabulary, token id and tokenization, and give an example of each.
- Explain why character tokens are the right choice for this course, and what word and subword tokens trade.
- Describe next-token prediction and why one sequence of length $T$ gives $T$ training examples.
- Explain why an MLP applied to each position separately cannot use the other positions.
- State which Rust primitives the vocabulary code uses and why.

## 1. What a sequence is {#sequence}

A **sequence** is an ordered list $x_0, x_1, \dots, x_{T-1}$. $T$ is its **length**, and the subscript $t$ (for "time", even when nothing is timed) is the **position**. Positions start at 0 here because Rust indices do.

Order carries meaning. "dog bites man" and "man bites dog" contain the same words. A model that sees only *which* items occur, and not *where*, cannot tell them apart. Length varies too: one sentence has four words, the next forty. A fixed-width input row cannot hold both without padding or cutting.

Sequences are everywhere in deep learning: characters of text, words of a sentence, notes of a melody, readings of a sensor, residues of a protein. This part uses text because it is easy to inspect: you can read what the model produces.

## 2. Tokens, vocabulary and ids {#tokens}

A **token** is the unit a model reads. **Tokenization** cuts text into tokens. The set of all distinct tokens is the **vocabulary**, and its size is written $V$. Each token gets a **token id**, a whole number from $0$ to $V-1$.

For the text `to be or not to be`, choosing single characters as tokens gives the vocabulary of the seven distinct characters, sorted: space, `b`, `e`, `n`, `o`, `r`, `t`. Their ids are 0 to 6 in that order, so the text becomes

$$[6, 4, 0, 1, 2, 0, 4, 5, 0, 3, 4, 6, 0, 6, 4, 0, 1, 2].$$

The first id is 6 because `t` is the seventh character in sorted order. Going back from ids to text is **decoding**. A token id is a *name*, like a class label in [classification](/course/part-4/theory/05-loss-functions#objective): token 6 is not "six times" token 1, and averaging ids means nothing. The next lesson turns ids into vectors that a network can compute with.

## 3. Choosing the unit {#choosing-tokens}

| Unit | Vocabulary size | Tokens per sentence | Unknown tokens |
| --- | --- | --- | --- |
| Character | tens to a few hundred | many | rare: only unseen characters |
| Word | tens of thousands or more | few | common: every new word, spelling or name |
| Subword (pieces learned from data) | thousands to about a hundred thousand | in between | rare: an unknown word splits into known pieces |

Large language models use subword tokens because they balance the two costs: fewer positions than characters, and no unknown words. Learning such a vocabulary is an algorithm of its own (byte-pair encoding is the best-known), with its own decisions about spaces, capitals and rare bytes.

This course uses **characters**. The text in [Implementation lesson 5](../implementation/05-character-language-model) has 60 distinct characters, so the vocabulary is tiny and printable, every token is visible in the output, and no tokenizer has to be trained or explained first. The price is length: a sentence of ten words is about sixty character positions, and the attention mechanism of [Theory lesson 3](./03-attention) costs time proportional to the square of the length ([Theory lesson 7](./07-training-language-models#cost)).

## 4. The task: predict the next token {#next-token}

A **language model** assigns probabilities to the next token given the ones before it. For a sequence $x_0,\dots,x_{T-1}$ it computes, at every position $t$,

$$P(x_{t+1}\mid x_0,\dots,x_t),$$

read "the probability of token $x_{t+1}$ given the tokens up to $x_t$". The vertical bar means "given". The model outputs $V$ **logits** per position, one per possible next token, exactly like a $V$-class classifier, and is trained with the [cross-entropy](/course/part-4/theory/05-loss-functions#cross-entropy) you already know.

The training data needs no labels written by people: the text is its own target. Take a **window** of $T+1$ consecutive tokens. The first $T$ are the input; the same window shifted by one is the target:

| position $t$ | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| input $x_t$ | `t` | `o` | ` ` | `b` | `e` |
| target $x_{t+1}$ | `o` | ` ` | `b` | `e` | ` ` |

So one window of length $T$ gives $T$ classification examples at once, one per position. The model must not cheat: when predicting the target at position 2 (`b`), it may use `t`, `o` and the space, but not the `b` at position 3, which *is* the answer. [Theory lesson 4](./04-softmax-stability-and-masking#causal-mask) enforces this with a mask.

## 5. Why the networks so far are not enough {#why-not-mlp}

One option is to apply the same MLP to every position separately: row $t$ of a $[T, \cdot]$ matrix goes through `Linear`, relu, `Linear`. That is cheap and shares weights across positions. But row $t$'s output then depends only on token $x_t$. Predicting the character after `o` is then the same decision whether the text was `to` or `no`. The best such a model can do is a table of "which character tends to follow this one": a **bigram** model. [Implementation lesson 5](../implementation/05-character-language-model) measures exactly that baseline.

Another option is to flatten the whole window into one long row and feed it to an MLP. Now every output depends on every input, but the weights for "the character two places back" are different at every position, so the model must learn the same pattern separately for each offset and cannot handle another length without retraining.

What is missing is a layer that lets position $t$ *look up* information from other positions, with weights shared across positions and a size that does not depend on $T$. That layer is **attention**, the subject of [Theory lesson 3](./03-attention). [Implementation lesson 4](../implementation/04-transformer-and-k-back-task) trains it on a task designed so that looking back is the only way to succeed.

## 6. Rust used by the vocabulary {#rust-vocabulary}

The vocabulary in [Implementation lesson 1](../implementation/01-tokens-and-embeddings) is a sorted `Vec<char>`.

- **`char`** is one Unicode scalar value, 4 bytes in memory. `str::chars()` walks a UTF-8 string character by character; a byte index would split multi-byte characters. Our text happens to be ASCII, but the code does not rely on it.
- **`sort_unstable` then `dedup`** sorts the characters and removes adjacent repeats, leaving each distinct character once. "Unstable" means equal elements may be reordered; for identical `char`s that is invisible, and it avoids the extra memory a stable sort uses. A `BTreeSet<char>` would also give sorted distinct characters, but the sorted vector is what we index by id anyway.
- **`binary_search`** finds a character's position in the sorted vector in $O(\log V)$ steps and returns `Ok(index)` or `Err(insertion point)`; `.ok()` turns that into an `Option`. A `HashMap<char, usize>` would answer in constant expected time; for $V=60$ the difference is irrelevant, and one sorted vector serves both directions (id to character is plain indexing).
- **Collecting `Result`s.** `iter.map(f).collect::<Result<Vec<_>, E>>()` stops at the first error and returns it, otherwise the vector of successes. [Collections, iterators and optional values](/course/theory/08-rust-building-blocks#rust-collections-and-options) introduced `Option` and iterator adapters; this is the same `collect`, with `Result` as the target type.

## Key ideas {#key-ideas}

- A sequence is an ordered list whose order carries meaning and whose length varies; a position $t$ counts from 0.
- Tokenization cuts text into tokens; the vocabulary is the set of distinct tokens, and each gets an id from 0 to $V-1$. An id is a name, not a quantity.
- This course uses character tokens: a tiny, readable vocabulary, at the price of long sequences.
- A language model predicts $P(x_{t+1}\mid x_0,\dots,x_t)$ at every position. A window of $T+1$ tokens gives $T$ examples, trained with cross-entropy, and position $t$ must not see its own answer.
- An MLP applied per position sees one token; a flattened MLP cannot share what it learns across offsets. Attention is the layer that lets positions look at each other with shared weights.

## Common misconceptions

- **"Token ids are numbers, so the network can use them directly."** They are labels. Feeding id 6 as the value 6.0 would claim that `t` is "more" than `r` (5), and that `o` (4) is closer to `r` than to `b` (1). Sorting by code point created those numbers; they mean nothing about the letters.
- **"A language model predicts one token per sequence."** It predicts at every position in one pass; that is why training on text is efficient.
- **"Characters are what real models use."** Large models use subword vocabularies. Characters are a teaching choice made for readability.
- **"Next-token prediction needs labelled data."** The targets are the text itself, shifted by one position.

## Knowledge check

**Conceptual.** Why does `dog bites man` versus `man bites dog` show that a model must know positions, not just which tokens occur?

**Mathematical.** A text has 5,932 characters. How many windows of length 32 (with their 33rd character as the last target) start at different positions? How many next-character examples does one such window contain?

**Programming.** `Vocabulary::from_text("hello")` sorts and deduplicates. List the vocabulary and encode `"hello"`.

**Investigation.** Count the distinct characters in a paragraph you wrote today, then the distinct words. Which vocabulary would you rather print in full?

::: details Answers

The two sentences contain the same tokens; only their order differs, and so does their meaning. A window of 33 characters can start at positions 0 to $5932-33=5899$, so 5,900 windows; each contains 32 examples (positions 0 to 31). For `hello`: vocabulary `e`, `h`, `l`, `o` (ids 0 to 3), encoding `[1, 0, 2, 2, 3]`; this is the unit test in `vocab.rs`. The investigation has no fixed answer; word vocabularies grow with every new word, character vocabularies stop growing quickly.
:::

## Completion criteria

- [ ] I can define sequence, token, vocabulary, id and tokenization with an example.
- [ ] I can explain why the course uses characters and what that costs.
- [ ] I can build the input and target of a next-token window by hand.
- [ ] I can explain why a per-position MLP is limited to bigram-like predictions.

## Next

[Embeddings](./02-embeddings) turns token ids into vectors. [Tokens, Embeddings and Positions](../implementation/01-tokens-and-embeddings) implements the vocabulary.

New terms from this lesson: [sequence](/glossary/s-z#sequence), [token](/glossary/s-z#token), [tokenization](/glossary/s-z#tokenization), [vocabulary](/glossary/s-z#vocabulary), [language model](/glossary/g-m#language-model), [next-token prediction](/glossary/n-r#next-token-prediction), [bigram model](/glossary/a-c#bigram-model).
