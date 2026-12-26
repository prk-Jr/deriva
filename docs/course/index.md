# Start Here

Deriva takes you from basic mathematical intuition to a working deep-learning engine you have written yourself in Rust. Each piece is explained before it is built.

The sidebar shows the **whole journey**, eight parts from functions and derivatives to GPU kernels and deep-learning systems, so you can always see where you are heading. All eight parts are available, starting with mathematical foundations in Part I.

::: tip Who this is for
Programmers who are comfortable reading code but whose mathematics is rusty or was never formal. Every symbol is introduced before it is used, and every new term is collected in the [glossary](/glossary/).
:::

::: info Part VI platform and scope
The GPU path needs a GPU adapter: Metal on macOS, Vulkan on Linux, or Vulkan or DX12 on Windows. Its recorded results come from Metal on Apple M3, a CI job is set up to run its hardware tests on Linux through a software Vulkan driver, and DX12 has not been run. It runs forward operations on `f32` tensors. Autograd stays on the CPU. Without an adapter the crate builds, hardware tests are ignored by default, and `Gpu::new()` returns an error. After [Part VI lesson 6](/course/part-6/implementation/06-cpu-gpu-backend-comparison), `cargo run --quiet -p deriva-gpu --example gpu_compare -- --cpu` runs the CPU-only example. Part VII’s GPU path uses the Part VI backend. If Cargo reports that a dependency requires Rust 1.87, run `rustup update`.
:::

## What to do first

Begin Part I in this order:

1. [Understanding Functions](/course/theory/01-functions). Try the explorer embedded in the lesson.
2. [Understanding Derivatives](/course/theory/02-derivatives). Answer its knowledge checks.
3. [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) and [Floating-Point Precision](/course/theory/07-floating-point-precision).
4. [Rust Building Blocks](/course/theory/08-rust-building-blocks).
5. [Numerical Derivatives in Rust](/course/implementation/01-numerical-derivatives). Create each file, then run every command.
6. Read [The Chain Rule](/course/theory/03-the-chain-rule), [Partial Derivatives](/course/theory/04-partial-derivatives) and [Gradients](/course/theory/05-gradients).
7. Build [Numerical Gradients](/course/implementation/02-numerical-gradients) and [Gradient Descent](/course/implementation/03-gradient-descent).
8. Work through [Foundations Exercises](/course/practice/foundations-exercises) and [Numerical Accuracy Experiments](/course/practice/numerical-accuracy-experiments).
9. Test yourself with the [Part I Checkpoint](/course/practice/part-1-checkpoint).

Track what you have finished on [Learning Progress](/course/progress).

## The two tracks

- The **theory track** explains a concept: what it is, why it exists, what it is called and why, the notation, and the mistakes people commonly make.
- The **implementation track** builds the concept in Rust, file by file. It explains why each language feature and library is used, and which simpler alternatives were rejected and why. It shows how to run each step and what the output looks like.

Read [How to Use This Course](/course/how-to-use) for the learning cycle, lesson statuses and progress tracking. See the [Complete Roadmap](/course/roadmap) for every part and lesson.

::: info You write the code
You build the Rust engine yourself, in your own project, from the implementation lessons. The repository's `deriva/` folder holds the finished product, generated from those lessons, to run or to compare with when you are stuck. The lessons give every file in full along with the reasoning behind each choice. The lesson replay compiles the complete files, runs their portable tests and compares recorded deterministic outputs. The GPU lessons give separate commands for the opt-in Metal tests and identify the hardware used for their observations.
:::
