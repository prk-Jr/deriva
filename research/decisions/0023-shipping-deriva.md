## 0023: Ship Deriva as an umbrella crate, versioned data and model files, and a standard-library command-line program

- **Status:** Accepted
- **Release:** Part XI
- **Date:** 2026-12-28

### Context

After Part X the engine is ten crates, each named after the part that adds it. Only Part VII's MLP can be saved (`DRVAMDL\0` archive), the Part IX CNN and the Part X transformer cannot, and data come from code or from one file-specific parser (the Iris capstone). A Rust user would need to know which of ten crates holds which name; a non-programmer cannot use the engine at all. Part XI must not modify earlier crates or lessons, the product is generated from the lessons, and the course prefers minimal, explained dependencies.

### Decision

Add three crates and change no existing crate or lesson.

- **`crates/deriva-io`** (depends on `deriva-attention`, `deriva-engine`, `deriva-nn`, `deriva-tensor`, `deriva-vision`):
  - Readers: `parse_table` (CSV of numbers then a label; strict; line and field in every error; `\n`/`\r\n`; optional header; no quoting; sorted class order), a versioned text image format (`deriva-images 1`, `size H W`, `classes …`, rows; sides ≤ 32; header words split at spaces; labels on every row or on none, so prediction files need none), and `Corpus` (UTF-8, `\r\n`→`\n`, trailing whitespace removed).
  - One container for model files: 11-byte header (`DRVAIO\0\0`, `u16` version 1, kind byte 1/2/3), little-endian sizes and `f64`, length-prefixed strings, bounded checked reads, no trailing bytes.
  - Tabular files embed the Part VII archive unchanged, plus class names and the standardization statistics. Because Part IV's `Standardizer` keeps them private, `deriva-io` has a `Scaler` computed with the same operations (tested bit-identical).
  - The CNN is described by `CnnSpec` (closed `CnnLayer` enum) and always built from it; text models store `TransformerConfig`, the context length and the vocabulary. Both load by building with throwaway weights and overwriting every parameter with `Var::set_value` after a shape check. The parameter count is computed with checked arithmetic and compared with the remaining bytes before anything is built; the window matrices of all layers together are capped at 2²⁴ entries (found in review: a per-window cap let 64 small convolutions with 640 parameters build about 4.8 GB of matrices). Prediction memory per image is bounded too: at most 1,024 filters per convolution and 2¹⁶ numbers per image between layers or in a patch matrix; a text model's forward pass over its full context may hold at most 2²⁴ numbers (`heads · context²` attention weights plus block vectors), and the context is at most 4,096. "Too large" errors report the computed count (`usize::MAX` only on overflow).
  - Format version 1 of text models implies Part X's layer-norm epsilon (1e-5) and sinusoidal positions.
- **`crates/deriva`**: an umbrella crate with no code, re-exporting each course crate as a module (`numerical`, `autograd`, `tensor`, `nn`, `cpu`, `gpu`, `engine`, `vision`, `attention`, `io`) and a curated `prelude`.
- **`crates/deriva-cli`**: a library plus the binary `deriva`, depending only on `deriva`. Standard-library argument parsing; subcommands `train-tabular`, `predict-tabular`, `make-shapes`, `train-images`, `predict-images`, `train-text`, `generate`, `inspect`; results on standard output, messages on standard error; exit status 0/1/2. A broken pipe ends predict/generate/inspect with status 0; training reports are written best effort, so a closed pipe never stops training and status 0 always means the model was saved. `--help` counts only where an option can stand (not after `--` or as an option's value, not after an unknown subcommand). Every file is read with a 64 MiB limit. Default settings and seeds equal the Iris capstone, the Part IX `cnn` arm and the Part X character model.

### Alternatives

| Alternative | Trade-off |
| --- | --- |
| Modify earlier crates (accessors on `Standardizer`, a from-tensors constructor for `Transformer`, `Any` on `Layer`) | Less code here, but changes lessons that are published and verified; not allowed by the brief. |
| A new MLP encoding inside `deriva-io` | Avoids the dependency on `deriva-engine` (and so on `deriva-gpu`/`wgpu`), but duplicates a verified format. Reuse chosen; the GPU dependency is the cost. |
| Serde + `bincode` | Less hand-written encoding; requires derives the earlier types lack, hides the layout, and validation would still be hand-written. |
| `clap` | Generated help, suggestions, completions; extra dependencies and compile time for 8 subcommands. |
| `csv` crate | Full quoting and streaming; not needed for unquoted numeric tables. |
| Skippable tagged sections (PNG-style) | True forward compatibility; more structure, and weights can never be safely skipped. |
| Lenient readers (skip bad rows) | Friendlier failures, but silently train on different data. |
| Cargo features in the umbrella | Optional GPU; no effect while the engine always depends on the GPU crate. |

### Consequences

- Every model kind round-trips with bit-identical outputs and byte-identical re-saved files (tests for each kind). The program reproduces the Part VIII capstone (validation 27/30), the Part IX CNN (seen 0.900, unseen 0.835) and the Part X model (validation loss 2.4545 at step 800, identical greedy and sampled texts) through files and new processes, recorded as macOS outputs.
- `deriva-io`, `deriva` and `deriva-cli` need Rust 1.87 and compile `wgpu`, because of the engine.
- The CLI's end-to-end lesson runs in release mode (language model about 12 s on an Apple M3).
- Error enums are not `#[non_exhaustive]`, consistent with earlier parts; adding a variant is a breaking change if the crates are ever published.
- Model files are not authenticated and carry no checksum.
