---
track: theory
lesson: Part XI · Theory lesson 3
status: available
prerequisites:
  - text: Serialization
    link: /course/part-7/theory/08-serialization
  - text: Crates, Workspaces and API Surfaces
    link: /course/part-11/theory/01-crates-workspaces-and-api-surfaces
companions:
  - text: Saving and Loading Models
    link: /course/part-11/implementation/02-saving-and-loading-models
  - text: Loading Data
    link: /course/part-11/implementation/01-loading-data
---

# File Formats and Versioning

<LessonMeta />

Part VII saved one kind of model, a stack of dense layers, in a small binary format. Part XI needs files for three kinds of model, plus a text format for image datasets. Files also live longer than the programs that write them: a model saved today may be loaded by next year's program, and a file sent by a stranger may be damaged or hostile. This lesson builds on [Serialization](/course/part-7/theory/08-serialization). It covers how a file says what it is, how its layout evolves without breaking old readers or misleading new ones, and in what order a loader checks untrusted bytes so that a bad file cannot crash it, and what the loader can and cannot bound about the memory a model needs. It also covers what "loading gives the same model" means when the numbers are floating point.

## Learning objectives

- Explain the parts of a self-describing file: magic number, format version, kind, payload.
- Choose between a text and a binary format, and explain why Deriva uses one of each.
- Encode integers, floating-point numbers, strings and lists with fixed widths and length prefixes.
- Define backward and forward compatibility, and describe strategies for each.
- Order the checks of a loader so that untrusted input cannot cause a crash or a huge allocation.
- Define the round-trip property and explain why Deriva tests it bit for bit.

## 1. What a file must say about itself {#self-describing}

A file is just bytes. Before a program can use them, it must answer three questions: *is this my kind of file at all*, *which layout was it written in*, and *what does it contain*. Deriva's model files answer them in an 11-byte **header**, before any model data:

| Bytes | Field | Value |
| --- | --- | --- |
| 0–7 | [magic number](/glossary/g-m#magic-number) | `DRVAIO` followed by two zero bytes |
| 8–9 | format version | 1, as a little-endian 16-bit integer |
| 10 | kind | 1 tabular, 2 image, 3 text |
| 11… | payload | depends on the kind |

- The **magic number** identifies the family. A file that starts with anything else is not a Deriva model file, and the loader says so immediately instead of producing nonsense. Part VII's archive uses `DRVAMDL\0`; the Part XI container uses a different magic, so the two can never be confused.
- The **format version** selects the layout of everything after it. It is a 16-bit number rather than one byte, which leaves room for many revisions.
- The **kind** says which model follows. One container for three kinds means one reader for the header, and a clear error when a file of the wrong kind is given: `expected an image model, found a text model`. Without it, a language model given to `predict-images` would fail somewhere in the middle of the payload with a confusing message.

The **payload** follows. Its layout depends on the kind, and [Implementation lesson 2](../implementation/02-saving-and-loading-models) documents each one.

Other formats are designed the same way. The PNG image format, for example, starts with the 8-byte signature `89 50 4E 47 0D 0A 1A 0A` ([PNG Specification, Third Edition](https://www.w3.org/TR/png-3/), §5.2).

## 2. Text or binary {#text-or-binary}

| | Text format | Binary format |
| --- | --- | --- |
| Readable in an editor | yes | no |
| Size | larger: about 20 characters, comma included, for a noisy pixel in the Part XI image files | 8 bytes per `f64` |
| Exactness | only if numbers are printed with enough digits | exact: the bits are copied |
| Parsing | split lines and fields, parse decimal numbers | read fixed-width words |
| Typical use | data that people make, inspect and edit | data that programs make and read |

Deriva uses both. **Datasets are text.** You can open a CSV file or an image file in an editor, see what went wrong on line 412, and fix it. **Models are binary.** Nobody edits 12,380 transformer weights by hand, and binary storage makes exactness easy.

Text formats have one trap: how a number is printed. If `0.1` were printed as `0.100000` (six decimals), most `f64` values would come back slightly different. The image writer uses Rust's default formatting, `value.to_string()`, which prints a value such as `1/3` as `0.3333333333333333`. The tests check that reading the text gives back the same bits for awkward values (thirds, `1e-300`, negative zero) and for 640 random noise values. Rust's formatting is also independent of the user's settings. The [`std::fmt` documentation](https://doc.rust-lang.org/std/fmt/index.html) says it does not "have any concept of locale", so a German computer still writes `1.5`, not `1,5`. A comma inside a number would break a comma-separated file.

## 3. Encoding values in bytes {#encoding}

Every value in the binary payload has a fixed rule:

- **Unsigned sizes** (counts, widths, dimensions) are 32-bit little-endian integers, `u32::to_le_bytes`. **Little-endian** means the least significant byte comes first. The choice does not matter as long as it is fixed and written down; little-endian matches the processors the course runs on and Part VII's archive.
- **Real numbers** are 64-bit IEEE 754 `f64`s, also little-endian, `f64::to_le_bytes`. A finite `f64` comes back exactly, bit for bit, including the sign of zero.
- **Strings** (class names, the vocabulary) are a `u32` byte count followed by that many UTF-8 bytes. This is a **length prefix**: the reader knows how many bytes to take before it takes them, so strings may contain any character, including commas and newlines.
- **Lists** are a `u32` count followed by the items.
- **Parameters** are a count, then for each tensor its rank (one byte), its dimensions (`u32` each) and its numbers in row-major order.

Writing sizes as `u32` needs a check, because a Rust `usize` can be larger than 32 bits. The writer converts with `u32::try_from` and reports a value that does not fit instead of silently cutting it.

## 4. Compatibility across versions {#compatibility}

Formats change. A future Deriva might add a model kind or store dropout settings. Two directions of compatibility matter:

- **Backward compatibility**: a *new* reader can read files written by *older* writers. Users expect this; nobody wants to retrain because they upgraded.
- **Forward compatibility**: an *old* reader can read, or at least safely reject, files written by *newer* writers.

There are two broad strategies.

**Reject what you do not know.** The reader accepts exactly the versions it was written for, and refuses anything else with a clear message: `unsupported model file version 2`. Backward compatibility is then a promise the code keeps by still containing a reader for version 1 when version 2 exists. Forward compatibility is "fail safely": an old program never misreads a new file. Deriva uses this strategy. It is simple, and it is honest. A loader that guesses would be worse than one that refuses.

**Skip what you do not know.** The format is divided into tagged sections, each with a length prefix, so a reader can jump over sections it does not understand. PNG works this way. Its chunks are *critical* or *ancillary*, a decoder that meets an unknown ancillary chunk "can safely ignore the chunk", and an unknown critical chunk must be reported ([PNG Specification, Third Edition](https://www.w3.org/TR/png-3/), §5.4). This gives real forward compatibility, at the cost of more structure in every file and a rule, for every new feature, about whether ignoring it is safe. A model's weights can never be safely ignored, so for Deriva the extra structure would buy little.

### What a version number covers {#version-meaning}

A format version promises more than a byte layout. It also promises *how the model is computed* from those bytes. Deriva's text-model files store the transformer's sizes, but not the epsilon inside its layer normalization (1e-5) or the formula of its position codes. Those are fixed by Part X's code. **Format version 1 includes them by definition.** If a later Deriva changed the epsilon, files would load without error and quietly give different outputs, unless the change came with a new format version. This is the general rule: anything that changes what a stored model computes must change either the stored data or the version.

### Reusing an existing format {#reuse}

The tabular file does not invent a new encoding for the MLP. It stores Part VII's archive unchanged, as a length-prefixed block inside the payload. The MLP's layout stays defined in one place, and the Part VII reader validates it as before. The new container adds only what Part VII's file lacked for a product: class names and the scaling statistics (see [Theory 4 §6](./04-loading-and-validating-data#statistics-travel)). The cost is a dependency on the engine crate ([Theory 1 §3](./01-crates-workspaces-and-api-surfaces#graph)).

## 5. Loading untrusted bytes {#untrusted}

A loader must assume that any file can be **untrusted input**: truncated by a failed download, flipped by a disk error, or crafted on purpose. A careless loader can be made to panic, loop, or try to allocate memory it does not have. Deriva's loaders follow an order that rules this out.

1. **Check the header first.** Magic, version and kind are compared before anything else is read.
2. **Never read past the end.** Every read goes through one function, which uses `split_at_checked` and returns a `Truncated` error if the bytes are not there. No indexing that could panic.
3. **Bound every size before using it.** Each count is compared with a limit when it is read: at most 4,096 class names, 64 layers, image sides of 32, 2²² parameter numbers, 64 KiB per string.
4. **Compute derived sizes with [checked arithmetic](/glossary/a-c#checked-arithmetic).** The number of parameters of a CNN or a transformer is computed from the stored sizes with `checked_mul` and `checked_add`. An overflow is an error, not a wrapped-around small number.
5. **Compare the claim with the bytes before building.** If the architecture needs 1,316 parameter numbers, the file must still hold at least 1,316 × 8 bytes. A 40-byte file that claims a four-million-parameter network is rejected *before* four million numbers are allocated.
6. **Bound what the sizes imply.** Some memory is not counted by parameters. A convolution builds a constant selection matrix whose size depends on the image and window, not on any stored number. A file describing 64 small convolutions on 32 × 32 images has only 640 parameters, yet its matrices would hold about 600 million numbers (4.8 GB). The CNN loader therefore caps the matrices of all layers *together* at 2²⁴ entries.
7. **Check every number.** Only finite values are accepted. A NaN weight would make every prediction NaN.
8. **Check that the pieces fit.** The network must take as many inputs as the scaler has features and give one score per class. Every stored tensor must have exactly the shape the architecture needs.
9. **Reject trailing bytes.** A valid file ends exactly where its payload ends. Extra bytes mean the file is not what it claims to be.

Only then is a model returned.

**What is bounded, exactly.** Passing the load checks must also mean that *using* the model cannot demand unbounded memory, because a model with few parameters can still describe a huge computation. These are all the limits, and where they act:

| Limit | Value | Where | What it prevents |
| --- | --- | --- | --- |
| File size | 64 MiB | `deriva` reads every file with it | Reading an endless file such as `/dev/zero` |
| Parameter numbers | 2²² (32 MiB) | every model file | A huge model, before it is allocated |
| Window matrices, all layers together | 2²⁴ entries (128 MiB) | CNN | Many small convolutions, each building its own matrix |
| Filters per convolution | 1,024 | CNN | A layer that multiplies the data per image |
| Numbers per image between two layers, or in a patch matrix | 2¹⁶ (512 KiB) | CNN | A 1 × 1 convolution with a million filters turning one image into 64 million numbers |
| Numbers in one forward pass over a full context | 2²⁴ | transformer | Many heads over a long context: `heads · context²` attention weights per block |
| Context | 4,096 tokens | transformer | Generation never runs the model on more tokens than this, so `--length` costs time, not memory |

What the model file *cannot* bound is the number of inputs. Prediction memory for images grows with the images in the data file (at most 512 KiB per image per layer), and the data file is bounded only by the 64 MiB file limit. The tests check every limit at its boundary and the order of the checks. For each model kind, *every* proper prefix of a valid file must be rejected, and specific damage (a NaN, a wrong tag, a swapped vocabulary character) must give its specific error. For each model kind, *every* proper prefix of a valid file must be rejected, and specific damage (a NaN, a wrong tag, a swapped vocabulary character) must give its specific error.

Validation is not authentication. A file can pass every check and still hold weights someone tampered with. Checking where a file came from would need a cryptographic signature, which is outside this course. A checksum such as CRC-32 would detect accidental corruption that keeps every size valid, such as a flipped bit inside a weight, which the checks above cannot notice. Deriva's version 1 leaves it out to keep the format and its reader short; a checksum is the natural addition for a version 2.

## 6. Round trips {#round-trip}

The **round-trip property** of a format is: writing a value and reading it back gives the same value. For models, "the same" can mean different things:

- **Bit-identical outputs.** The loaded model computes exactly the same bits as the original for the same inputs. Deriva tests this for all three kinds (`a_reloaded_model_gives_bit_identical_scores`, `…_logits`). Because the parameters are copied bit for bit and the architecture is rebuilt the same way, the same floating-point operations happen in the same order.
- **Byte-identical files.** Saving a loaded model gives the same bytes again. Deriva tests this too: it shows the format has exactly one way to write each model.

Both are stronger than "the predictions are the same", and cheap to test, so there is no reason to settle for less. The end-to-end lesson goes one step further: the program trains, saves, exits, then a *new process* loads the file and generates text identical to Part X's in-memory run.

What is *not* saved: optimizer state, the random generator's position, training history. A Deriva model file is a [model-only file](/glossary/g-m#model-only-file), enough for prediction. It is not a [training checkpoint](/glossary/s-z#training-checkpoint) from which training could continue exactly.

## Key ideas {#key-ideas}

- A self-describing file starts with a header: a magic number for the family, a format version for the layout, and a kind for the content. Deriva's model files use an 11-byte header shared by three kinds.
- Datasets are text, so people can read and fix them; models are binary, exact and compact. Text numbers must be printed with enough digits to round-trip, and without locale.
- Fixed-width little-endian integers and `f64`s, length-prefixed strings and counted lists make a payload unambiguous.
- Backward compatibility lets new readers read old files; forward compatibility lets old readers read or safely refuse new files. Deriva refuses unknown versions. A version also fixes computation details the file does not store.
- Untrusted bytes are checked in order: header, bounded reads, bounded and checked sizes, claimed size against available bytes, finite numbers, fitting pieces, no trailing bytes. Only then is a model built.
- Saved models must give bit-identical outputs, and saving them again must give identical bytes. Validation does not authenticate.

## Common misconceptions

- **"A version number is only needed once the format changes."** The first file must already carry it, or a later reader cannot tell old files from new ones.
- **"If the loader does not crash, the file is fine."** It must also reject files that would load into a wrong or dangerous model: NaNs, mismatched shapes, trailing bytes.
- **"Checking the total file length is enough."** A file can have the right length and wrong internal counts. Every count must be checked where it is read.
- **"Text formats are always lossy for floating point."** Only if numbers are printed with too few digits. Rust's default formatting round-trips in the course's tests.
- **"Same predictions means the model was saved correctly."** Predictions are argmaxes, which hide small changes. Compare the scores, bit for bit.

## Knowledge check {#knowledge-check}

**Conceptual.** Why does the text-model format not need to store the layer-norm epsilon, and what must happen if a future version changes it?

**Mathematical.** A tabular file has 3 class names of 11, 15 and 14 bytes, 4 features, and an embedded Part VII archive of 559 bytes. How long is the file? (Use the payload layout: class count, then each name with its length; feature count; means; standard deviations; archive length; archive.)

**Programming.** Why does the reader compare `remaining()` with eight times the parameter count *before* building the network, even though reading the parameters would fail with `Truncated` anyway?

**Investigation.** Take a saved model, change its byte 8 from 1 to 2 with a hex editor (or a three-line Rust program), and run `deriva inspect` on it. Then restore it and delete its last byte. Which messages do you get?

::: details Answers

Version 1 is defined to mean Part X's layer normalization with epsilon 1e-5, so the number is implied by the version; a change must come with a new format version (or with the epsilon stored in the file), otherwise old files would load and compute something different. Header 11; class count 4; names 3·4 + 11 + 15 + 14 = 52; feature count 4; means and deviations 2·4·8 = 64; archive length 4; archive 559. Total 11 + 4 + 52 + 4 + 64 + 4 + 559 = 698 bytes, which is the size of the Iris model in the end-to-end lesson. Building the network allocates all its parameters (and, for a CNN, its selection matrices) first; a short file claiming a huge network would make the loader allocate memory for nothing, or fail to allocate. The early check rejects it at no cost. Byte 8 changed gives `unsupported model file version 2`; a missing last byte gives `the file ends too early`.
:::

## Completion criteria

- [ ] I can explain each header field and why the kind lives in the header.
- [ ] I can say why datasets are text and models are binary, and what text formats must get right.
- [ ] I can encode sizes, numbers, strings and lists, and say why sizes need a checked conversion.
- [ ] I can define backward and forward compatibility and compare the two strategies.
- [ ] I can list the loader's checks in order and say what each prevents.
- [ ] I can state the round-trip properties Deriva tests and what a model file leaves out.

## Next

Continue with [Loading and Validating Data](./04-loading-and-validating-data). The formats are implemented in [Loading Data](../implementation/01-loading-data) and [Saving and Loading Models](../implementation/02-saving-and-loading-models).

New terms from this lesson: [file header](/glossary/d-f#file-header), [format version](/glossary/d-f#format-version), [little-endian](/glossary/g-m#little-endian), [length prefix](/glossary/g-m#length-prefix), [backward compatibility](/glossary/a-c#backward-compatibility), [forward compatibility](/glossary/d-f#forward-compatibility), [untrusted input](/glossary/s-z#untrusted-input), [round trip](/glossary/n-r#round-trip).
