# Architecture

Deriva has four parts that evolve together in one repository but stay independent of each other.

| Part | Technology | Location | Status |
| --- | --- | --- | --- |
| **Course** | VitePress, Markdown | `docs/course/`, `docs/glossary/` | Parts I–VI available |
| **Visual Laboratory** | Vue 3, SVG | `docs/visual-lab/`, `docs/.vitepress/theme/` | Eight instruments available |
| **Research Lab** | Markdown | `research/`, `docs/research-notes/` | Journal started |
| **Rust Engine** | Rust (stable) | `crates/`, created by the learner | Core, scalar autograd, tensor, neural-network, CPU and GPU crates taught in Parts I–VI; not stored in this repository |

## Boundaries

- **The engine knows nothing about the documentation.** No Rust crate depends on anything in `docs/`.
- **The documentation does not call the engine.** The Visual Laboratory reimplements the small amount of maths it needs, in TypeScript, and tests it against the same expectations as the Rust code.
- **Lesson code is verified, not stored.** `npm run verify:code` builds and tests the files printed in the implementation lessons in a temporary directory.
- **Snapshots bridge execution and inspection.** The [scalar autograd lesson](/course/part-2/implementation/06-building-the-scalar-autograd-engine) exports version-1 JSON graph snapshots that the [graph inspector](/visual-lab/computational-graph-inspector) validates and displays. The exchange format stays independent of the frontend.

CPU kernels are explicit alternatives over plain tensors. They do not replace Part III's autograd operations or automatically accelerate Part IV's trainer. Backend integration remains Part VII work.

## Rust workspace

The repository ships with the original `cargo new` scaffold. [Implementation lesson 1](/course/implementation/01-numerical-derivatives) creates the initial learner workspace; later lessons add crates incrementally:

```text
Cargo.toml                 learner workspace manifest
crates/
├── deriva-core/           Part I: numerical differentiation and descent
├── deriva-autograd/       Part II: scalar graphs and snapshots
├── deriva-tensor/         Part III: tensors and tensor autograd
├── deriva-nn/             Part IV: layers, losses, optimizers and training
├── deriva-cpu/            Part V: explicit sequential and parallel CPU kernels
└── deriva-gpu/            Part VI: f32 compute kernels on Metal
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

Future crate boundaries remain subject to evidence from implementation. The [decision records](/architecture/decisions) explain the choices made so far.

## Principles

- Correctness before performance. The CPU implementation is the reference that every faster backend is compared against.
- No dependency without a written reason. See the [decision records](/architecture/decisions).
- Stable Rust; `unsafe` code is forbidden by workspace lint.
- Every public item is documented; `missing_docs` is a workspace warning, and CI-style checks treat warnings as errors.
