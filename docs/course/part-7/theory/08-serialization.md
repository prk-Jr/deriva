---
track: theory
lesson: Part VII · Theory lesson 8
status: available
prerequisites:
  - text: Mixed Precision
    link: /course/part-7/theory/07-mixed-precision
companions:
  - text: Model Serialization
    link: /course/part-7/implementation/05-model-serialization
---

# Serialization

<LessonMeta />

The values and operations that describe a model must outlive a single process to make model loading useful. **Serialization** encodes the data in a specified sequence of bytes. **Deserialization** validates that sequence and rebuilds a model. A forward model can consist of its architecture and parameter values. Continuing some trainers from the same step requires more information.

## Learning objectives

- Define the difference between a model file and a training checkpoint.
- Trace the bytes of a versioned dense-model format and identify what the loader validates.
- Explain why starting an optimizer fresh can change the next update.

## 1. Name what the file represents {#model-only}

The version-one format describes a sequence of dense layers with one declared hidden activation. Adjacent widths specify the input and output sizes of each layer. Parameters consist of each weight matrix and bias vector. The final layer gives logits as in Part IV. The byte format carries the supported architecture, tensor values and their encoding. It can construct a model for inference or supply starting parameter values to a new training call.

A **training checkpoint** would also represent state that influences future updates. Adam has moment buffers and running powers for bias correction. Momentum SGD carries velocities. Batch order can depend on separate random state. Training rules, preprocessing and the data stream can also affect the continuation. Part VII's model-only file defines an inference value and a starting point for training.

## 2. Define a version-one wire format {#wire-format}

A **wire format** is the interpretation of bytes shared by the writer and reader. The format begins with a magic number, a constant sequence of bytes that helps identify the kind of file. Here the eight-byte signature is `b"DRVAMDL\0"`. A one-byte version follows. An activation code and a width count each use another byte. Widths are little-endian unsigned 32-bit words. Write weights in logical row-major order followed by biases for each layer, then continue to the next layer. Every parameter is an eight-byte `f64` word.

**Little-endian** puts the least significant byte first. The integer 258 is hexadecimal `0102`, so a four-byte little-endian word is `02 01 00 00`. Using a declared byte order preserves interpretation when the source and destination machines handle integer memory words differently.

Let $m$ and $n$ be adjacent input and output widths. The layer stores $mn$ weights and $n$ biases, for $mn+n$ parameter words. A two-input, three-output layer therefore needs nine words or 72 bytes for its parameters. The allowed format fixes the overall field order and derives parameter counts from widths, so the reader does not need to trust another user-controlled tensor length.

## 3. Verify declarations before construction {#format-validation}

Check the signature and version before interpreting type-specific data. Reject unknown activation codes. Check that the declared count and widths are in the supported domain. After reading the bounded list of widths, use checked arithmetic to count parameters. Verify the expected payload length before allocating parameter buffers or constructing tensors. An attacker or malformed file may declare very large widths and carry only a short payload. A valid version-one encoding has exactly its expected length, which exposes truncated and trailing data.

The format accepts between two and seventeen widths and limits the total parameter count to $2^{20}$. It accepts finite values and preserves their exact representation, including the sign of zero. A Tensor containing NaN or infinity is rejected for serialization or loading so the error stays visible. A successful input byte check does not authenticate who wrote the file. If the caller reads from an untrusted stream, it should bound the input read before supplying a byte slice.

## 4. Encode with small Rust primitives {#rust-encoding}

`u32::to_le_bytes` and `f64::to_le_bytes` produce fixed-size arrays in the declared byte order. The corresponding `from_le_bytes` methods decode an array of exactly that size. A slice borrows an input byte sequence, `get` can guard a range, and a fixed-size array can be constructed from a slice of matching length. Iterating exact-size chunks lets the parser process one floating-point word at a time after validating expected length. `Vec<u8>` owns the result and can extend from small byte slices. `checked_add` and `checked_mul` return `None` when a size would not fit. [Rust f64 byte conversion](https://doc.rust-lang.org/std/primitive.f64.html#method.to_le_bytes)

A memory dump can expose pointer values, padding or host byte order. A text representation could ease inspection, with a parser and a specified policy for round trips and exceptional values. The small explicit binary format defines its persistent fields without depending on the in-memory representation of the Rust structs or adding a registry dependency.

## 5. Compare fresh and continuing updates {#fresh-optimizer}

Let $m$ be a momentum buffer, $\beta$ its persistence coefficient and $g$ the current gradient. One illustrative update uses $m_\mathrm{next}=\beta m+g$. With $\beta=0.9$, $m=2$ and $g=1$, the next buffer is $2.8$. If the same weights and gradient are loaded with fresh momentum $m=0$, the new buffer is $1$. The two runs can start with equal predictions and update the same weights differently.

The implementation demonstrates this distinction from actual runs and tests that the loaded parameters reproduce the saved predictions. Extending it to optimizer state requires deciding how to locate each parameter and version each optimizer's state. That extension belongs to practice.

## Key ideas {#key-ideas}

- A model-only file stores a dense architecture and its parameters, enough for inference or a training starting point. A training checkpoint would also hold state such as optimizer buffers and random state.
- The version-one wire format is the magic number `b"DRVAMDL\0"`, a version byte, an activation code, a width count, little-endian `u32` widths, then each layer's row-major weights and biases as `f64` words.
- A layer with widths $m$ and $n$ stores $mn+n$ parameter words, so the reader derives every count from the widths.
- The loader checks signature, version, activation code and widths, counts parameters with checked arithmetic and verifies the exact payload length before allocating. It accepts only finite values; a passing byte check does not authenticate the author.
- Encoding uses `to_le_bytes` and `from_le_bytes` with fixed-size arrays instead of dumping Rust structs from memory.
- Loading weights with a fresh optimizer gives the same predictions but can produce a different next update, as in $m_\mathrm{next}=\beta m+g$ with fresh $m=0$.

## Common misconceptions

- A readable byte length alone proves a model file is valid.
- An exact f64 model round trip guarantees exact training continuation.
- A magic number authenticates the author of a file.

## Knowledge check

**Conceptual.** Name one piece of information in a training checkpoint that is absent from this model format.

**Mathematical.** How many parameter bytes does a dense layer with input width 16 and output width 4 require?

**Programming.** Why compute checked sizes before constructing a Tensor?

**Investigation.** At the model save point, keep the data and gradient fixed and compare one more update with an old optimizer and a fresh one. Which outputs would you expect to match before the update?

::: details Answers

A momentum or Adam buffer is one example. There are $16\times4+4=68$ parameters, or $544$ bytes. A malformed width can otherwise cause overflow or an allocation disproportionate to the available bytes. The saved weights and corresponding predictions should match before the new step. An optimizer that uses its history can produce a different update from a fresh one.
:::

## Completion criteria

- [ ] I can describe the fields and their encodings.
- [ ] I can distinguish a model load from a training resume.
- [ ] I can explain the validation and exact-size rules.

## Next

Continue to [Execution Backend Abstraction](/course/part-7/implementation/01-execution-backend-abstraction).

Later, [Model Serialization](../implementation/05-model-serialization) implements the archive format.

New terms from this lesson: [Serialization](/glossary/s-z#serialization), [Wire format](/glossary/s-z#wire-format), [Magic number](/glossary/g-m#magic-number), [Model-only file](/glossary/g-m#model-only-file), [Training checkpoint](/glossary/s-z#training-checkpoint).
