---
layout: home

hero:
  name: Deriva
  text: Build a deep-learning engine from first principles.
  tagline: Understand the mathematics. See it move. Implement it in Rust. Run the experiment yourself.
  image:
    src: /logo.svg
    alt: A curve with a tangent line touching it at one point
  actions:
    - theme: brand
      text: Start the learning journey
      link: /course/
    - theme: alt
      text: Open the derivative explorer
      link: /visual-lab/derivative-explorer

features:
  - title: Theory first
    details: Every idea starts with intuition, then notation. No mathematical background is assumed beyond arithmetic.
    link: /course/theory/01-functions
    linkText: Understanding Functions
  - title: See it move
    details: Interactive visualizations reveal one concept at a time, in step with the lessons.
    link: /visual-lab/
    linkText: Visual Laboratory
  - title: Implement in Rust
    details: You build each concept yourself from complete files, with the reasoning behind every choice. All lesson code is compiled, tested and its recorded output compared by a verification script.
    link: /course/implementation/01-numerical-derivatives
    linkText: Numerical Derivatives in Rust
  - title: Experiment and record
    details: Change the inputs, observe, and write down what you learn in the research journal.
    link: /research-notes/
    linkText: Research Notes
---

<div class="vp-doc home-body">

## The Deriva learning cycle

Every topic in Deriva follows the same eight steps, so you always know what comes next.

1. **Theory.** The mathematics, terminology and motivation.
2. **Visual exploration.** Interactive graphs and diagrams.
3. **Technology decisions.** Which tools we need, why, and what the alternatives are.
4. **Implementation.** Build it incrementally in Rust.
5. **Execution.** Run real programs with documented commands.
6. **Testing.** Check mathematical correctness and software behaviour.
7. **Inspection.** Look at what the implementation actually computed.
8. **Experimentation.** Change things, observe, and record results.

## What you will build

Deriva, a deep-learning engine in thirteen Rust crates. Each part of the course adds one, Part XI adds three that turn the engine into a product, and Part XII adds better training; the finished product is in the repository's [`deriva/`](https://github.com/prk-Jr/deriva/tree/main/deriva) folder.

| Crate | What it does | Part |
| --- | --- | --- |
| `deriva-core` | Finite differences, numerical gradients and gradient descent | [I](/course/implementation/01-numerical-derivatives) |
| `deriva-autograd` | Scalar computational graphs and reverse-mode automatic differentiation | [II](/course/part-2/implementation/01-building-a-scalar-value) |
| `deriva-tensor` | Tensors with strided views, broadcasting, reductions, matrix products and autograd | [III](/course/part-3/implementation/01-building-a-tensor-type) |
| `deriva-nn` | Layers, activations, losses, optimizers, training and evaluation | [IV](/course/part-4/implementation/01-linear-layer) |
| `deriva-cpu` | Sequential, scoped-thread and Rayon kernels with reproducible reductions | [V](/course/part-5/implementation/01-sequential-tensor-operations) |
| `deriva-gpu` | GPU compute through wgpu (Metal, Vulkan or DX12): checked transfers and forward kernels | [VI](/course/part-6/implementation/01-gpu-device-initialization) |
| `deriva-engine` | Forward graphs over CPU and GPU, fusion, memory release, model archives; the Iris capstone | [VII](/course/part-7/implementation/02-graph-execution)–[VIII](/course/part-8/implementation-experiments/iris-capstone) |
| `deriva-vision` | Convolution from a constant patch-selection matrix, pooling, and an MLP-versus-CNN capstone | [IX](/course/part-9/implementation/01-patches-as-a-matrix) |
| `deriva-attention` | Embeddings, masked scaled dot-product attention, a transformer block and a character language model | [X](/course/part-10/implementation/01-tokens-and-embeddings) |
| `deriva-io`, `deriva`, `deriva-cli` | Data and model files for all three model types, one crate to depend on, and the `deriva` command-line program | [XI](/course/part-11/implementation/01-loading-data) |
| `deriva-train` | Learning-rate schedules, gradient clipping, dropout with training modes, and batch normalization, on new `sqrt`, `max` and `gather` operations | [XII](/course/part-12/implementation/01-new-autograd-operations) |

## What exists today

All eight parts are available. Parts I–VII include theory, complete-file implementation lessons, practice and a checkpoint. Part VIII adds research foundations, advanced theory, implementation experiments and projects.

- **Mathematical foundations:** [numerical derivatives](/course/implementation/01-numerical-derivatives), gradients and gradient descent.
- **Automatic differentiation:** [scalar autograd](/course/part-2/implementation/01-building-a-scalar-value), backward propagation and graph snapshots.
- **Tensor computing:** [tensor representation](/course/part-3/implementation/01-building-a-tensor-type), broadcasting, matrix multiplication and tensor autograd.
- **Neural networks:** [linear layers](/course/part-4/implementation/01-linear-layer), activations, losses, optimizers and training experiments.
- **CPU computing:** [sequential and parallel kernels](/course/part-5/implementation/01-sequential-tensor-operations), reductions, matrix experiments and [benchmarking](/workshop/benchmarking).
- **GPU computing:** [compute shaders on Metal](/course/part-6/implementation/01-gpu-device-initialization), device transfers, element-wise operations, reductions and matrix multiplication.
- **Deep learning systems:** [forward graph execution](/course/part-7/implementation/02-graph-execution), loop fusion, last-use planning, model serialization and CPU matmul selection in training.
- **Research and advanced topics:** [research foundations](/course/part-8/research-foundations/reading-research-papers), advanced theory, [kernel experiments](/course/part-8/implementation-experiments/automatic-kernel-selection), an [end-to-end capstone on the Iris dataset](/course/part-8/implementation-experiments/iris-capstone) and independent projects.
- **Visual Laboratory:** [eight interactive instruments](/visual-lab/), from functions and derivatives to networks and execution models.

The [Complete Roadmap](/course/roadmap) shows every part and links to its lessons, exercises and projects. You build your own Deriva from the lessons; the repository holds the course and the finished product.

</div>

<style scoped>
.home-body {
  max-width: 1152px;
  margin: 3rem auto 0;
  padding: 0 24px;
}
@media (min-width: 640px) {
  .home-body {
    padding: 0 48px;
  }
}
@media (min-width: 960px) {
  .home-body {
    padding: 0 64px;
  }
}
</style>
