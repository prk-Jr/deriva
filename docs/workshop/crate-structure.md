# Crate Structure

How the Deriva engine you build is organised into Cargo packages and crates, and why. For the vocabulary (crate, package, module, workspace), see [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

## Today: after implementation lesson 1

```text
deriva/
├── Cargo.toml                 virtual workspace manifest
├── rust-toolchain.toml        stable toolchain with rustfmt and clippy
├── crates/
│   └── deriva-core/           numerical utilities (finite differences)
│       ├── src/lib.rs         crate root: modules and re-exports
│       ├── src/differentiation.rs
│       └── tests/             integration tests
├── examples/                  the deriva-examples package
│   ├── Cargo.toml             registers each example by name
│   └── 01-foundations/
└── scripts/check.sh
```

The repository itself ships with the original `cargo new` scaffold; [step 1](/course/implementation/01-numerical-derivatives#step-1-—-turn-the-repository-into-a-workspace) of the lesson turns it into this layout.

## The planned crates

The PRD proposes these boundaries. **Only `deriva-core` exists so far.** Each crate is created by the lesson that first needs it, and the boundaries will be revisited when real code shows where they belong.

| Crate | Responsibility | Expected dependencies (not decided) | Arrives in |
| --- | --- | --- | --- |
| `deriva-core` | Foundational numerical utilities | — | Part I |
| `deriva-autograd` | Scalar values, computational graphs, automatic differentiation | `deriva-core` | Part II |
| `deriva-tensor` | Tensors: shapes, strides, operations | `deriva-core` | Part III |
| `deriva-nn` | Layers, losses, optimizers, training | `deriva-autograd`, `deriva-tensor` | Part IV |
| `deriva-cpu` | CPU backend and parallelism | `deriva-tensor` | Part V |
| `deriva-gpu` | GPU backend | `deriva-tensor` | Part VI |

## Rules for crate boundaries

1. **Dependencies point one way.** Lower-level crates never depend on higher-level ones, so `deriva-core` must not know that autograd exists.
2. **No empty crates.** A crate is created when it has code. Empty shells would misrepresent progress ([decision 0001](/architecture/decisions#_0001-workspace-layout-and-initial-crate-set)).
3. **Public APIs are small and documented.** Helpers stay private; `missing_docs` warns about undocumented public items.
4. **The documentation site never depends on the engine,** and the engine never depends on the site ([Project Architecture](/architecture/#boundaries)).

## Where things go

| You are adding… | Put it in… |
| --- | --- |
| A new numerical routine | a module in the crate that owns that responsibility |
| Tests of private helpers | a `#[cfg(test)] mod tests` block in the same file |
| Tests through the public API | `crates/<crate>/tests/` |
| A runnable learning example | `examples/<NN-part>/` plus an `[[example]]` entry in `examples/Cargo.toml` |
| A developer tool, such as the docs helper | its own workspace, like `xtask/` |
