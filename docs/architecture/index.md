# Architecture

Deriva is a product, a deep-learning engine in Rust, built together with the course that teaches it. The repository has four parts that evolve together but stay independent of each other.

| Part | Technology | Location | Status |
| --- | --- | --- | --- |
| **Course** | VitePress, Markdown | `docs/course/`, `docs/glossary/` | All eight parts available |
| **Visual Laboratory** | Vue 3, SVG | `docs/visual-lab/`, `docs/.vitepress/theme/` | Eight instruments available |
| **Research Lab** | Markdown | `research/`, `docs/research-notes/` | Journal started |
| **Product** (the Rust engine) | Rust (stable) | `deriva/`, generated from the lessons; each learner builds their own copy | Thirteen crates, from numerical derivatives to the execution engine (Parts I–VII), research experiments and the Iris capstone (Part VIII), convolution and attention (Parts IX–X), and data and model files, an umbrella crate and a command-line program (Part XI), and schedules, clipping, dropout and batch normalization (Part XII) |

## Boundaries

- **The product knows nothing about the documentation.** No Rust crate depends on anything in `docs/`.
- **The lessons are the product's source.** `npm run product:write` writes `deriva/` from the lessons' complete files, and CI's `npm run product:check` fails if the two differ, so the course and the product cannot drift apart ([decision 0019](/architecture/decisions)).
- **The published site runs independently of the engine.** The Visual Laboratory computes its examples in TypeScript and has its own tests.
- **Learner files live in the lessons.** `npm run verify:code` extracts complete-file blocks into a temporary workspace and builds and tests the workspace.
- **Snapshots bridge execution and inspection.** The [scalar autograd lesson](/course/part-2/implementation/06-building-the-scalar-autograd-engine) exports version-1 JSON graph snapshots that the [graph inspector](/visual-lab/computational-graph-inspector) validates and displays. The exchange format stays independent of the frontend.

Part VII adds a [forward executor](/course/part-7/implementation/02-graph-execution) over the CPU reference, Part V CPU kernels and checked Metal `f32` kernels. The [training wrapper](/course/part-7/implementation/06-integrated-training-engine) scopes CPU `f64` dispatch to the forward matmul and its two gradient products. Model serialization stores architecture and parameters. The training example pairs the loaded model with a newly initialized optimizer.

## Rust workspace

The product is one Cargo workspace, in `deriva/`. You build your own copy in your own project, outside the course repository: [implementation lesson 1](/course/implementation/01-numerical-derivatives) creates it and turns it into the initial workspace, and later lessons add crates incrementally:

```text
Cargo.toml                 workspace manifest
crates/
├── deriva-core/           Part I: numerical differentiation and descent
├── deriva-autograd/       Part II: scalar graphs and snapshots
├── deriva-tensor/         Part III: tensors and tensor autograd
├── deriva-nn/             Part IV: layers, losses, optimizers and training
├── deriva-cpu/            Part V: explicit sequential and parallel CPU kernels
├── deriva-gpu/            Part VI: f32 compute kernels (Metal, Vulkan, DX12)
├── deriva-engine/         Parts VII–VIII: execution, model loading, CPU training dispatch, Iris capstone
├── deriva-vision/         Part IX: convolution, pooling, MLP-versus-CNN capstone
├── deriva-attention/      Part X: attention, transformer block, character language model
├── deriva-io/             Part XI: data loaders and model files
├── deriva/                Part XI: the umbrella crate
├── deriva-cli/            Part XI: the deriva command-line program
└── deriva-train/          Part XII: schedules, clipping, dropout, batch normalization
examples/                  Part I examples package
```

Later parts put runnable examples inside each crate's `examples/` directory. Complete files and commands are in the implementation track. `npm run verify:code` replays the lessons in a temporary directory, checking every intermediate state a learner reaches, and the finished state is the product in `deriva/`.

| Crate | Responsibility | Course status |
| --- | --- | --- |
| `deriva-core` | Numerical derivatives, gradients and descent | Part I available |
| `deriva-autograd` | Scalar values, computational graphs, automatic differentiation | Part II available |
| `deriva-tensor` | Tensor representation, shapes, strides, operations and autograd | Part III available |
| `deriva-nn` | Layers, losses, optimizers and training | Part IV available |
| `deriva-cpu` | CPU execution kernels and parallelism | Part V available |
| `deriva-gpu` | Explicit GPU transfers, element-wise operations, reductions and matrix multiplication | Part VI available |
| `deriva-engine` | Forward graphs, CPU fusion, last-use release, model serialization and CPU matmul selection for training; the Iris capstone | Parts VII–VIII available |
| `deriva-vision` | Images as tensors, convolution as a selection-matrix product, average pooling | Part IX available |
| `deriva-attention` | Embeddings, scaled dot-product attention with masking, layer norm, transformer blocks | Part X available |
| `deriva-io` | Strict data loaders and versioned model files for every model type | Part XI available |
| `deriva` | The umbrella crate and prelude | Part XI available |
| `deriva-cli` | The `deriva` command-line program | Part XI available |
| `deriva-train` | Gather-based cross-entropy, learning-rate schedules, gradient clipping, training modes, dropout and batch normalization | Part XII available |

Future crate boundaries remain subject to evidence from implementation. The [decision records](/architecture/decisions) explain the choices made so far.

## Principles

- Correctness before performance. The CPU implementation is the reference that every faster backend is compared against.
- No dependency without a written reason. See the [decision records](/architecture/decisions).
- The workspace (the product and each learner's copy) uses stable Rust and forbids `unsafe` code through its workspace lint configuration.
- The workspace enables the `missing_docs` warning, and its Clippy check treats warnings as errors.
