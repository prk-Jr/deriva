# Architecture

Deriva has four parts that evolve together in one repository but stay independent of each other.

| Part | Technology | Location | Status |
| --- | --- | --- | --- |
| **Course** | VitePress, Markdown | `docs/course/`, `docs/glossary/` | All eight parts available |
| **Visual Laboratory** | Vue 3, SVG | `docs/visual-lab/`, `docs/.vitepress/theme/` | Eight instruments available |
| **Research Lab** | Markdown | `research/`, `docs/research-notes/` | Journal started |
| **Rust Engine** | Rust (stable) | `crates/`, created by the learner | Numerical, autograd, tensor, neural-network, CPU, GPU and systems crates taught in Parts I–VII, with research experiments in Part VIII |

## Boundaries

- **The engine knows nothing about the documentation.** No Rust crate depends on anything in `docs/`.
- **The published site runs independently of the engine.** The Visual Laboratory computes its examples in TypeScript and has its own tests.
- **Learner files live in the lessons.** `npm run verify:code` extracts complete-file blocks into a temporary workspace and builds and tests the workspace.
- **Snapshots bridge execution and inspection.** The [scalar autograd lesson](/course/part-2/implementation/06-building-the-scalar-autograd-engine) exports version-1 JSON graph snapshots that the [graph inspector](/visual-lab/computational-graph-inspector) validates and displays. The exchange format stays independent of the frontend.

Part VII adds a [forward executor](/course/part-7/implementation/02-graph-execution) over the CPU reference, Part V CPU kernels and checked Metal `f32` kernels. The [training wrapper](/course/part-7/implementation/06-integrated-training-engine) scopes CPU `f64` dispatch to the forward matmul and its two gradient products. Model serialization stores architecture and parameters. The training example pairs the loaded model with a newly initialized optimizer.

## Rust workspace

You build the engine in your own project, outside the course repository. [Implementation lesson 1](/course/implementation/01-numerical-derivatives) creates it and turns it into the initial workspace; later lessons add crates incrementally:

```text
Cargo.toml                 learner workspace manifest
crates/
├── deriva-core/           Part I: numerical differentiation and descent
├── deriva-autograd/       Part II: scalar graphs and snapshots
├── deriva-tensor/         Part III: tensors and tensor autograd
├── deriva-nn/             Part IV: layers, losses, optimizers and training
├── deriva-cpu/            Part V: explicit sequential and parallel CPU kernels
├── deriva-gpu/            Part VI: f32 compute kernels on Metal
└── deriva-engine/         Part VII: execution, model loading and CPU training dispatch
examples/                  Part I examples package
```

Later parts put runnable examples inside each crate's `examples/` directory. Complete files and commands are in the implementation track; the extracted workspace is verified in a temporary directory rather than added to this repository.

| Crate | Responsibility | Course status |
| --- | --- | --- |
| `deriva-core` | Numerical derivatives, gradients and descent | Part I available |
| `deriva-autograd` | Scalar values, computational graphs, automatic differentiation | Part II available |
| `deriva-tensor` | Tensor representation, shapes, strides, operations and autograd | Part III available |
| `deriva-nn` | Layers, losses, optimizers and training | Part IV available |
| `deriva-cpu` | CPU execution kernels and parallelism | Part V available |
| `deriva-gpu` | Explicit GPU transfers, element-wise operations, reductions and matrix multiplication | Part VI available |
| `deriva-engine` | Forward graphs, CPU fusion, last-use release, model serialization and CPU matmul selection for training | Part VII available |

Future crate boundaries remain subject to evidence from implementation. The [decision records](/architecture/decisions) explain the choices made so far.

## Principles

- Correctness before performance. The CPU implementation is the reference that every faster backend is compared against.
- No dependency without a written reason. See the [decision records](/architecture/decisions).
- The learner workspace uses stable Rust and forbids `unsafe` code through its workspace lint configuration.
- The learner workspace enables the `missing_docs` warning, and its Clippy check treats warnings as errors.
