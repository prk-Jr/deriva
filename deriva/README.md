# Deriva

Deriva is a small deep-learning engine written in Rust, from first principles. It goes from numerical derivatives to reverse-mode automatic differentiation, tensors, neural networks, parallel CPU kernels, GPU kernels through wgpu (Metal, Vulkan or DX12) and an execution engine that trains and saves models, then on to a convolutional network for images and a small transformer that generates text. It adds strict loaders for data files, versioned model files for all three kinds of model, and `deriva`, a command-line program that trains, saves, inspects and uses them from files, reproducing the earlier parts' results exactly. It ends with techniques for training better networks: learning-rate schedules, gradient clipping, dropout and batch normalization, with three new differentiable operations (`sqrt`, `max` and `gather`).

This folder is the finished product. The [Deriva course](https://prk-jr.github.io/deriva/) teaches you to build it yourself, one complete file at a time, and explains every concept, primitive and design decision along the way.

## What is in it

| Crate | What it does | Built in |
| --- | --- | --- |
| `deriva-core` | Finite differences, numerical gradients and gradient descent | Part I |
| `deriva-autograd` | Scalar computational graphs and reverse-mode automatic differentiation | Part II |
| `deriva-tensor` | N-dimensional `f64` tensors: strided views, broadcasting, reductions, matrix products and tensor autograd | Part III |
| `deriva-nn` | Layers, activations, losses, optimizers, training loops and evaluation | Part IV |
| `deriva-cpu` | Sequential, scoped-thread and Rayon CPU kernels with reproducible reductions and six matrix-product methods | Part V |
| `deriva-gpu` | GPU compute through wgpu (Metal on macOS, Vulkan on Linux, Vulkan or DX12 on Windows): checked `f32` transfers and forward kernels | Part VI |
| `deriva-vision` | Images as tensors, a `Conv2d` layer built from a constant patch-selection matrix, average pooling, seeded synthetic shape images and an MLP-versus-CNN capstone | Part IX |
| `deriva-attention` | Token embeddings, scaled dot-product attention with masking, layer norm, a transformer block, a k-back task and a character language model | Part X |
| `deriva-io` | Strict loaders for tabular CSV, image and text data, and versioned model files for the MLP, the CNN and the transformer | Part XI |
| `deriva` | The umbrella crate: every course crate under one name, with a `prelude` | Part XI |
| `deriva-cli` | The `deriva` command-line program: train, predict, generate and inspect for all three model types | Part XI |
| `deriva-train` | A gather-based cross-entropy, learning-rate schedules, gradient clipping, training and evaluation modes, dropout and batch normalization | Part XII |
| `deriva-engine` | Forward graphs over CPU and GPU backends, loop fusion, last-use memory release, model archives and training dispatch; the Iris capstone | Parts VII–VIII |

## Run it

From this folder, with Rust 1.87 or newer (see [Development Setup](../docs/workshop/development-setup.md)):

```bash
scripts/check.sh                                         # format check, clippy, every test
cargo run --quiet -p deriva-autograd --example micrograd_neuron
cargo run --quiet -p deriva-nn --example nn_xor
cargo run --quiet -p deriva-engine --example iris_capstone
cargo test --workspace -- --include-ignored              # also the GPU tests, on a machine with a supported GPU or driver
```

The `deriva` program trains, saves and uses all three model types from files (built in Part XI):

```bash
mkdir -p runs
cargo run --release --quiet -p deriva-cli -- train-tabular crates/deriva-engine/data/iris.csv --out runs/iris.model
cargo run --release --quiet -p deriva-cli -- predict-tabular runs/iris.model crates/deriva-engine/data/iris.csv
cargo run --release --quiet -p deriva-cli -- train-text crates/deriva-attention/data/declaration.txt --out runs/lm.model
cargo run --release --quiet -p deriva-cli -- generate runs/lm.model --prompt "He has " --length 120 --seed 4
cargo run --release --quiet -p deriva-cli -- --help
```

Without Rust: each [GitHub release](https://github.com/prk-Jr/deriva/releases) has the `deriva` program prebuilt for macOS (Apple Silicon and Intel), Linux (x86-64 and ARM64, glibc 2.35 or newer) and Windows, with `iris.csv` to try it on and `SHA256SUMS` to check the download ([decision 0024](../research/decisions/0024-release-binaries.md)). The macOS binaries are not notarized; if macOS refuses to open the program, run `xattr -d com.apple.quarantine ./deriva` once.

`Cargo.lock` records the dependency versions this product was last tested with.

## Build it yourself

The course is designed for you to type each file in your own project, outside this clone ([Numerical Derivatives, Step 0](../docs/course/implementation/01-numerical-derivatives.md#step-0--create-your-learner-project-create-learner-project)). Use this folder to compare when you are stuck, or to check a finished part.

Later parts replace earlier files (Part VII replaces Part III's `autograd.rs` and `backward.rs`, for example), so the finished product can differ from what you should have mid-course. To get the product as it stands after a given part, write a snapshot from the lessons. It needs only Node, and runs from the course's `docs/` folder (the commands below start from this folder):

```bash
cd ../docs
npm run product:snapshot -- --through III --out ../../deriva-after-part-3
```

Then compare it with your project, for example with `diff -r ../../deriva-after-part-3 /path/to/your/deriva`. Checkpoint and exercise solutions are not in the product; they stay on their own pages.

## Data and licence

The code is available under your choice of the [MIT License](../LICENSE-MIT) or the [Apache License, Version 2.0](../LICENSE-APACHE), like the lesson code it is generated from. `crates/deriva-engine/data/iris.csv` is R. A. Fisher's Iris dataset from the UCI Machine Learning Repository ([doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76)), unchanged and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), not under the code's licence.

## For maintainers: change the lessons, not these files

The course and the product cannot drift apart because the product is generated from the lessons. Every file here except this README and `Cargo.lock` is written by `npm run product:write` (from `docs/`). Pull-request CI and the deployment workflow run `npm run product:check`, which fails if this folder differs from the final state of the lessons; earlier parts' versions of replaced files are checked by `npm run verify:code`. To change the product, change the lesson that prints the file, then regenerate. See [decision 0019](../research/decisions/0019-the-product.md).
