# Deriva

**Understand. Visualize. Implement. Experiment.**

**Live course** · [https://prk-jr.github.io/deriva/](https://prk-jr.github.io/deriva/)

Deriva is a deep-learning engine written in Rust from first principles, and a course that teaches you to build it. This repository holds both:

- **The product**, [`deriva/`](deriva/): thirteen crates, from numerical derivatives and automatic differentiation to tensors, neural networks, parallel CPU kernels, GPU kernels (Metal on macOS, Vulkan or DX12 elsewhere), and an execution engine that trains, saves and reloads models, then convolutional networks, a small transformer, data and model files, a command-line program, and better training: learning-rate schedules, clipping, dropout and batch normalization.
- **The course**, in [`docs/`](docs/) and [live online](https://prk-jr.github.io/deriva/): theory lessons, implementation lessons that give every file in full, an interactive visual laboratory, a glossary and a research journal. You build your own Deriva by following it.

> **Course status: All twelve parts are available.** Mathematical foundations, scalar autograd, tensor computing, neural networks, CPU computing, GPU computing, deep learning systems, convolutional networks, attention, shipping the product and training better networks include theory, complete-file implementation lessons, practice and checkpoints. Part VII covers forward execution across CPU and Metal, CPU matmul dispatch in training and model serialization. Part VIII covers research methods, advanced theory, implementation experiments and independent projects. The Visual Laboratory has ten instruments and the benchmarking workshop is available. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Quick start

The course website needs Node.js 22.18 or newer.

```bash
cargo run-docs   # installs docs dependencies if needed, then serves http://localhost:5173
```

The same thing without Cargo: `cd docs && npm install && npm run dev`. `cargo build-docs` builds the static site. Both aliases live in `.cargo/config.toml` and run a small helper in `xtask/`; run them from the repository root.

Then open **Learning Journey** and follow the lessons in order.

To build the engine as you go, you need Rust 1.85 or newer for Parts I–V and 1.87 or newer from Part VI (the GPU crate), installed with [rustup](https://rustup.rs/). You build it in your own project, outside this clone: step 0 of the [first implementation lesson](docs/course/implementation/01-numerical-derivatives.md) creates it with `cargo new --lib deriva`, and step 1 turns it into a workspace. The finished product is [`deriva/`](deriva/): the same engine, generated from the lessons, so you can run it, read it, or compare with your own when you are stuck. Build your own first. To try the finished `deriva` program without Rust, download it for your platform from the [releases](https://github.com/prk-Jr/deriva/releases).

## Where to start

1. [Learning Journey](docs/course/index.md): the map of the course.
2. Theory: start with [Functions](docs/course/theory/01-functions.md) and [Derivatives](docs/course/theory/02-derivatives.md), then follow the Part I sidebar through numbers in a computer, floating-point precision, Rust building blocks, the chain rule, partial derivatives and gradients.
3. Implementation: [Numerical Derivatives in Rust](docs/course/implementation/01-numerical-derivatives.md).
4. Practice: [exercises](docs/course/practice/foundations-exercises.md), [experiments](docs/course/practice/numerical-accuracy-experiments.md) and the [Part I Checkpoint](docs/course/practice/part-1-checkpoint.md).

The site's sidebar shows the complete roadmap (Parts I–VIII, Visual Laboratory, Engineering Workshop, Reference Library, Research Journal), marking each item Available, Upcoming or Completed. You record completion yourself; the Learning Progress page summarises it.

## Documentation commands

```bash
cd docs
npm test              # visual-lab maths, progress and link-check tests
npm run build         # static site in docs/.vitepress/dist
npm run verify:code   # builds and tests the Rust code printed in the lessons (needs cargo)
npm run check:links   # after a build: every internal link and #anchor resolves
```

`scripts/build-docs.sh` runs `npm ci`, `npm test` and `npm run build` in one step.

## GitHub Pages

Read the course at [prk-jr.github.io/deriva](https://prk-jr.github.io/deriva/). GitHub Pages uses GitHub Actions as its source. The workflow builds, checks and deploys the site from `main` and can also be run manually.

Use `cd docs && npm run dev` for the usual root-path preview at `http://localhost:5173/`. To preview a Pages build from `docs/`, run:

```bash
export DOCS_BASE=/deriva/
npm run build
npm run check:links
npm run preview
```

Open `http://localhost:4173/deriva/` and use `unset DOCS_BASE` to return to the root-path default. Lesson completion is saved in this browser only. The Learning Progress page can export and import completion marks as a JSON file.

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/` | VitePress site: course, visual lab, glossary, architecture, research notes |
| `docs/scripts/verify-lesson-code.mjs` | Extracts the lessons' Rust files into a temporary project and checks them |
| `research/decisions/` | Technical decision records |
| `research/experiments/` | Research journal entries |
| `deriva/` | The product: the Deriva engine the course builds, generated from the lessons (`npm run product:write`); run or compare with it, do not edit it by hand |
| `docs/scripts/product.mjs` | Writes, checks or snapshots the product from the lessons |
| `.cargo/config.toml`, `xtask/` | `cargo run-docs` / `cargo build-docs` aliases and the helper they run (not part of the engine) |
| `PRD.md` | Product requirements and long-term roadmap |
| `AGENTS.md` | Working instructions for coding agents |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Deriva's code is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE). Lesson code blocks are MIT OR Apache-2.0, so learners can copy and adapt the code under either licence. The same choice applies to scripts, `xtask`, and the docs theme and tooling.

The course text and diagrams in `docs/` are available under [Creative Commons Attribution 4.0 International](LICENSE-docs). Copyright © 2026 prk-Jr.

The Iris data printed in the capstone lesson (`crates/deriva-engine/data/iris.csv` in `deriva/`) is not covered by the licences above. It is R. A. Fisher's Iris dataset from the UCI Machine Learning Repository ([doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
