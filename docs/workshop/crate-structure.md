# Crate Structure

How the Deriva engine you build is organised into Cargo packages and crates, and why. For the vocabulary (crate, package, module, workspace), see [Rust Building Blocks §1](/course/theory/08-rust-building-blocks#_1-how-cargo-organises-code).

## After the first Part I implementation lesson {#today-after-implementation-lesson-1}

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

Create the learner project separately from the course clone in [Step 0](/course/implementation/01-numerical-derivatives#create-learner-project). Apply [Step 1](/course/implementation/01-numerical-derivatives#step-1-—-turn-the-repository-into-a-workspace) from the learner project’s root. The later steps of that lesson add the examples package and the check script.

## Crates built in Parts I–VII {#the-planned-crates}

The tree above is the starting layout. The learner workspace's `crates/*` pattern adds each subsequent crate as you create it. The completed workspace also keeps the standalone `deriva-examples` package for Part I. Later lessons put examples in the crate they exercise. Part VIII adds experiments to the existing CPU and GPU crates.

The course repository holds the lessons and a separate docs tool in `xtask/`. Build the engine in the learner workspace. The table lists runtime dependencies from the learner manifests, excluding test and benchmark dependencies.

| Crate | Responsibility | Learner engine’s runtime dependencies | Arrives in |
| --- | --- | --- | --- |
| `deriva-core` | Foundational numerical utilities | — | Part I |
| `deriva-autograd` | Scalar values, computational graphs, automatic differentiation | Rust standard library only | Part II |
| `deriva-tensor` | Tensors: shapes, strides, operations and tensor autograd | Rust standard library only | Part III |
| `deriva-nn` | Layers, losses, optimizers, training | `deriva-tensor` | Part IV |
| `deriva-cpu` | CPU backend and parallelism | `deriva-tensor`, Rayon | Part V |
| `deriva-gpu` | GPU backend | `deriva-tensor`, wgpu, pollster | Part VI |
| `deriva-engine` | Forward graph execution, training dispatch and model archives | `deriva-tensor`, `deriva-cpu`, `deriva-gpu`, `deriva-nn` | Part VII |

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
| A runnable learning example | The Part I examples use the standalone `examples/` package. Later examples live in the relevant crate’s `examples/` directory. |
| A developer tool, such as the docs helper | its own workspace, like `xtask/` |
