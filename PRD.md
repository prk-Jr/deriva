# Deriva — Product Requirements & Technical Specification

# Deriva

Understand. Visualize. Implement. Experiment.

Product specification · Version 1.0 · Initial development blueprint

Product type

Educational + Research

Primary language

Rust

Documentation

VitePress

Execution targets

CPU + GPU

Learning approach

Theory + Implementation

Visualization

Interactive laboratory

## 1. Product vision

Writing

# Deriva — Product Requirements Document

## 1\. Product Vision

Deriva is an educational and research-oriented project that aims to build a deep-learning engine from first principles using Rust.

The project has two equally important objectives:

1. Develop a deep understanding of the mathematics, algorithms, and systems behind modern deep learning.
2. Apply that understanding by implementing a functional, extensible deep-learning engine.

Deriva must not become merely a software library or a collection of tutorials.

It should function as an interactive textbook, a programming course, a visual laboratory, and a research environment.

The learning experience should take inspiration from Andrej Karpathy's Micrograd educational approach: explain a concept, build it incrementally, visualize the underlying operations, and progressively reveal how the system works.

The learner should never be required to blindly copy code without understanding why it exists.

## 2\. Product Objectives

### Primary objectives

- Understand calculus, differentiation, gradients, and optimization.
- Understand automatic differentiation and backpropagation.
- Understand computational graphs and tensor operations.
- Build a scalar automatic differentiation engine.
- Extend the engine to tensor operations.
- Understand CPU execution and parallel computing.
- Understand GPU architecture and GPU execution.
- Build neural-network components and training workflows.
- Develop an extensible CPU/GPU deep-learning engine.
- Conduct experiments and document research findings.

### Secondary objectives

- Develop strong Rust programming skills through practical implementation.
- Learn the terminology used in machine learning and numerical computing.
- Understand technology choices and their trade-offs.
- Develop the ability to read academic papers and translate ideas into implementations.

## 3\. Non-goals

Deriva is not initially intended to:

- Compete with PyTorch, TensorFlow, or other mature frameworks.
- Implement every known neural-network architecture.
- Optimize GPU kernels before establishing correctness.
- Introduce dependencies without understanding their purpose.
- Hide mathematical concepts behind abstractions.
- Prioritize benchmarks over learning and correctness.

The project should prioritize understanding, correctness, observability, and incremental engineering.

## 2. The fundamental learning experience

This is the most important part of the specification.

Every subject must follow the same educational structure.

## The Deriva learning cycle

1. Theory
   Learn the mathematics, terminology, concepts and motivation.
2. Visual exploration
   Interact with graphs, diagrams, equations and evolving computational models.
3. Technology decisions
   Understand what tools and libraries are needed, why, and what alternatives exist.
4. Implementation
   Build the concept incrementally in Rust.
5. Execution
   Run actual programs through documented terminal commands.
6. Testing
   Verify mathematical correctness and software behavior.
7. Inspection
   Examine the actual internal operations of the implementation.
8. Experimentation
   Change inputs, parameters and implementation choices. Observe and record results.

Writing

## 4\. Educational Content Requirements

Every major topic must have two primary tracks.

### 4.1 Theory Track

Theory lessons must explain:

1. What is the concept?
2. Why does the concept exist?
3. What problem does it solve?
4. What terminology is associated with it?
5. What is the mathematical foundation?
6. How does it relate to previously learned concepts?
7. Where is it used in deep learning?
8. What misconceptions should be avoided?
9. What should the learner be able to explain independently?

Theory lessons should start with intuition and progressively introduce formal mathematics.

Do not assume that familiarity with programming implies familiarity with mathematical notation.

Introduce every important term with a clear explanation and an example.

### 4.2 Implementation Track

Every implementation lesson must explicitly reference its associated theory lessons.

It must contain:

1. Learning objective.
2. Theory prerequisites.
3. What we are going to build.
4. Architecture and design decisions.
5. Technology and dependency decisions.
6. Step-by-step implementation.
7. Complete source-file references.
8. Terminal commands.
9. Expected program behavior.
10. Unit tests.
11. Integration tests where applicable.
12. Numerical correctness checks.
13. Experiments.
14. Common mistakes and debugging guidance.
15. Completion criteria.
16. Links to the next lessons.

Implementation lessons must never assume that the learner understands a technology merely because it is mentioned.

For example, when Rayon is introduced, explain:

- What parallelism means.
- Why parallelism is useful.
- What Rayon provides.
- How its execution model works.
- Why it is appropriate for the particular problem.
- What alternatives exist.
- What overheads and limitations it introduces.

The same rule applies to ndarray, BLAS, GPU libraries, CUDA, Vulkan, and other technologies.

### 4.3 Cross-referencing

Every implementation lesson must link to its theory prerequisites.

Every theory lesson must link to its implementation companion where one exists.

Use consistent navigation and terminology across both tracks.

### 4.4 Terminology

Maintain a centralized glossary.

Every important new term must be added to the glossary with:

- Definition.
- Intuitive explanation.
- Mathematical interpretation when relevant.
- Programming interpretation when relevant.
- Related concepts.
- First lesson where it is introduced.

### 4.5 Knowledge checks

Every module should have:

- Conceptual questions.
- Small mathematical exercises.
- Programming exercises.
- An experiment or investigation.
- Explicit completion criteria.

The learner should be encouraged to explain concepts in their own words, rather than simply reproduce definitions.

## 3. Progressive computational visualization

This deserves its own major subsystem.

We are not building a documentation website that happens to contain diagrams.

We are building an educational environment where visualizations are part of the teaching methodology.

Writing

## 5\. Visual Laboratory Requirements

### 5.1 Core principle

Visualizations must evolve progressively as lessons introduce new concepts.

Do not present a fully populated computational graph before explaining its components.

A visualization should reveal information only when the associated concept has been introduced.

### 5.2 Computational graph visualization

The graph viewer must support the following stages.

#### Stage A — Forward computation

Display nodes containing:

- Node identifier.
- Operation or input designation.
- Forward value.
- Input connections.

Operations must be represented inside their own nodes.

For example, the expression:

d = (a × b) + a

Should contain:

- Input node a.
- Input node b.
- Multiplication node.
- Addition node.

The operation must not be represented merely as floating text on an edge.

#### Stage B — Introduce gradients

Preserve the existing graph.

Add gradient fields to nodes.

Initially, gradients may be zero or uninitialized according to the lesson's teaching stage.

Explain what a gradient represents before displaying it.

#### Stage C — Initialize backward propagation

Highlight the output node.

Initialize its gradient to one.

Explain why the derivative of a variable with respect to itself is one.

#### Stage D — Backward propagation

Progressively execute the local derivative rules.

Highlight the currently executing node.

Show gradient propagation along edges.

Display intermediate gradient calculations.

#### Stage E — Gradient accumulation

Support nodes receiving contributions from multiple downstream operations.

Show that gradients accumulate rather than overwrite previous contributions.

For example:

d = (a × b) + a

With a = 2 and b = 3:

- d = 8
- ∂d/∂a = 4
- ∂d/∂b = 2

The viewer must make the accumulation visible.

#### Stage F — Complete execution

Allow the learner to:

- Play the explanation.
- Pause.
- Move to the next operation.
- Move to the previous operation.
- Restart.
- Inspect individual nodes.
- Inspect local derivatives.
- Inspect accumulated gradients.

### 5.3 Visual design

Each node should have a consistent structure:

- Operation symbol or variable name.
- Forward value.
- Gradient.
- Optional operation details.

Visual conventions should distinguish:

- Inputs.
- Arithmetic operations.
- Forward execution.
- Backward execution.
- Active nodes.
- Accumulated gradients.

Use smooth transitions and restrained colors.

The visualization should remain readable on mobile and desktop.

### 5.4 Visualization categories

Build reusable visualization components for:

1. Function plots.
2. Tangent lines.
3. Numerical derivative comparisons.
4. Computational graphs.
5. Gradient propagation.
6. Gradient accumulation.
7. Tensor dimensions.
8. Matrix operations.
9. Neural-network architectures.
10. CPU/GPU execution.

### 5.5 Actual execution integration

Initially, educational visualizations may use predefined examples.

As the Rust engine develops, the graph viewer must be capable of displaying real computation snapshots exported by the engine.

The visualization layer must not become part of the numerical computation engine itself.

### 5.6 Visualization technology

Use:

- Vue 3 for interactive components.
- SVG for initial mathematical and graph visualizations.
- Canvas or WebGL when graph complexity justifies it.
- JSON for initial graph snapshot exchange.
- A reusable visualization component architecture.

Do not introduce an elaborate visualization framework prematurely.

## 4. Technical architecture

The project should have three independent but connected parts.

Deriva Course

VitePress · Theory · Implementation · Glossary

Visual Laboratory

Vue · SVG · Interactive graph inspector

Research Lab

Experiments · Benchmarks · Findings

Rust Engine

Mathematics · Autograd · Tensors · CPU · GPU

Writing

## 6\. Technical Architecture Requirements

### 6.1 Repository strategy

Deriva should be an independent repository.

Do not modify the existing Trusted Server repository or mix Deriva code into that project.

Use a monorepo structure so the Rust engine, documentation, examples, tests, and research material evolve together.

### 6.2 Initial directory structure

text

```text
deriva/
│
├── README.md
├── PROJECT_STATUS.md
├── CONTRIBUTING.md
├── Cargo.toml
├── Cargo.lock
├── rust-toolchain.toml
├── .gitignore
│
├── crates/
│   ├── deriva-core/
│   ├── deriva-autograd/
│   ├── deriva-tensor/
│   ├── deriva-cpu/
│   ├── deriva-gpu/
│   └── deriva-nn/
│
├── examples/
│   ├── 01-foundations/
│   ├── 02-autograd/
│   ├── 03-tensors/
│   ├── 04-neural-networks/
│   └── README.md
│
├── tests/
│
├── benchmarks/
│
├── research/
│   ├── experiments/
│   ├── papers/
│   ├── decisions/
│   └── README.md
│
├── docs/
│   ├── package.json
│   ├── .vitepress/
│   │   ├── config.ts
│   │   └── theme/
│   │       └── components/
│   │
│   ├── index.md
│   ├── course/
│   ├── visual-lab/
│   ├── glossary/
│   ├── architecture/
│   └── research-notes/
│
└── scripts/
    ├── check.sh
    └── build-docs.sh
```

This is the intended eventual organization. Create empty future crates only if they serve a real workspace or dependency-management purpose. Do not implement future modules prematurely.

### 6.3 Rust workspace

Use a Cargo workspace.

Start with the smallest working crate set and expand as implementation responsibilities become clear.

Use stable Rust unless a documented technical requirement justifies a different toolchain.

The codebase must:

- Use idiomatic Rust.
- Have documented public APIs.
- Prefer explicit error handling.
- Maintain strong unit and integration test coverage.
- Avoid unnecessary dependencies.
- Support reproducible builds.

### 6.4 Proposed crate responsibilities

#### deriva-core

Foundational mathematical and numerical utilities.

#### deriva-autograd

Computational graphs, scalar values, gradient tracking and automatic differentiation.

#### deriva-tensor

Tensor representation, shapes, strides and tensor operations.

#### deriva-cpu

CPU execution backend and CPU-specific optimizations.

#### deriva-gpu

GPU execution backend and GPU-specific abstractions.

#### deriva-nn

Neural-network layers, loss functions, optimizers and training utilities.

These boundaries are provisional and must be revisited when implementation complexity provides evidence for changing them.

### 6.5 Execution targets

The eventual engine should support:

- CPU execution.
- GPU execution.

The CPU backend is the initial correctness reference.

GPU support should be introduced only after the tensor model and CPU execution semantics are sufficiently established.

### 6.6 Technology decision process

Every significant technology decision must have a written explanation.

Potential technologies to investigate:

| Technology | Potential purpose | When to investigate |
| --- | --- | --- |
| Rayon | CPU parallelism | CPU backend |
| ndarray | Multidimensional arrays | Tensor foundations |
| BLAS | Optimized linear algebra | Matrix operations |
| CUDA ecosystem | NVIDIA GPU computing | GPU backend |
| wgpu | Portable GPU abstraction | GPU backend |
| Criterion | Benchmarking | Performance studies |
| proptest | Property-based testing | Mathematical correctness |

These are candidates, not mandatory dependencies.

The course must explain each technology before requiring its use.

### 6.7 Visualization exchange format

Design a versioned graph snapshot format.

It should eventually contain:

- Graph identifier.
- Node identifiers.
- Operation type.
- Input node identifiers.
- Forward values.
- Gradient values.
- Execution stage.
- Optional metadata.

The format must be independent of the Vue frontend.

The Rust engine should export snapshots without depending on the documentation application.

## 5. Course roadmap

This is the complete proposed learning journey. It is deliberately ambitious, but only the first milestone should be generated in full initially.

Writing

## 7\. Course Curriculum

### Part I — Mathematical Foundations

Goal: Understand the mathematics required for automatic differentiation.

1. Functions.
2. Function composition.
3. Limits and continuity.
4. Slopes and rates of change.
5. Derivatives.
6. Differentiation rules.
7. Chain rule.
8. Partial derivatives.
9. Gradients.
10. Numerical differentiation.
11. Floating-point arithmetic.
12. Gradient descent.

Implementation milestones:

- Numerical derivative library.
- Multiple-variable numerical gradients.
- Basic gradient descent optimizer.

### Part II — Automatic Differentiation

Goal: Understand how derivatives can be computed automatically.

1. What is automatic differentiation?
2. Numerical vs symbolic vs automatic differentiation.
3. Computational graphs.
4. Forward-mode differentiation.
5. Reverse-mode differentiation.
6. Chain rule in computational graphs.
7. Gradient accumulation.
8. Topological ordering.
9. Backpropagation.
10. Memory and graph lifecycle.

Implementation milestones:

- Scalar value type.
- Arithmetic operation nodes.
- Graph construction.
- Topological traversal.
- Backward propagation.
- Gradient accumulation.
- Micrograd-style scalar autograd engine.

### Part III — Tensor Computing

Goal: Understand the numerical representations required for modern deep learning.

1. Scalars, vectors, matrices and tensors.
2. Tensor shapes.
3. Dimensions and axes.
4. Strides.
5. Memory layout.
6. Contiguous and non-contiguous tensors.
7. Broadcasting.
8. Element-wise operations.
9. Reductions.
10. Matrix multiplication.
11. Numerical precision.
12. Tensor differentiation.

Implementation milestones:

- Tensor representation.
- Tensor indexing.
- Element-wise operations.
- Broadcasting.
- Reductions.
- Matrix multiplication.
- Tensor autograd.

### Part IV — Neural Networks

Goal: Build trainable neural networks.

1. What is a neuron?
2. Weights and biases.
3. Activation functions.
4. Layers.
5. Multilayer perceptrons.
6. Loss functions.
7. Optimizers.
8. Training loops.
9. Batch processing.
10. Initialization.
11. Overfitting and regularization.
12. Model evaluation.

Implementation milestones:

- Linear layer.
- Activation functions.
- MLP.
- Mean squared error.
- Gradient descent optimizer.
- XOR training example.
- Small classification experiment.

### Part V — CPU Computing and Parallelism

Goal: Understand how numerical workloads execute efficiently on CPUs.

1. CPU architecture.
2. Cores and threads.
3. Cache hierarchy.
4. Memory bandwidth.
5. SIMD.
6. Parallel computation.
7. Data parallelism.
8. Work partitioning.
9. Synchronization.
10. Rayon.
11. BLAS.
12. Benchmarking.

Implementation milestones:

- Sequential tensor operations.
- Parallel tensor operations.
- Parallel reductions.
- Matrix multiplication experiments.
- Performance comparisons.

### Part VI — GPU Computing

Goal: Understand GPU execution and develop a GPU backend.

1. GPU architecture.
2. CPU vs GPU.
3. Threads and thread blocks.
4. Memory hierarchy.
5. GPU memory transfers.
6. Kernel execution.
7. Parallel reductions.
8. Matrix multiplication kernels.
9. Synchronization.
10. GPU precision.
11. GPU profiling.
12. Backend abstraction.

Implementation milestones:

- GPU device initialization.
- Data transfer.
- Element-wise kernel.
- Reduction kernel.
- Matrix multiplication.
- CPU/GPU numerical comparison.

### Part VII — Deep Learning Systems

Goal: Bring the engine together into a coherent software system.

1. Execution engines.
2. Static and dynamic computational graphs.
3. Graph optimization.
4. Operator fusion.
5. Memory planning.
6. Kernel selection.
7. Automatic differentiation integration.
8. Training performance.
9. Serialization.
10. Model loading and execution.

### Part VIII — Research and Advanced Topics

Goal: Learn to investigate and extend the engine.

Potential subjects:

- Higher-order differentiation.
- Sparse tensors.
- Mixed precision.
- Quantization.
- Custom GPU kernels.
- Graph compilation.
- Automatic kernel selection.
- Advanced memory optimization.
- Distributed training.

This part should remain research-driven rather than being treated as a fixed implementation commitment.

## 6. Development and testing standards

Every course milestone must leave behind executable artifacts.

Writing

## 8\. Engineering Requirements

### 8.1 Examples

Examples are first-class learning artifacts.

Each major implementation milestone must have at least one independently runnable example.

Use numbered examples where this helps establish learning order.

For example:

text

```text
examples/
├── 01-foundations/
│   ├── numerical_derivative.rs
│   └── gradient_descent.rs
│
├── 02-autograd/
│   ├── scalar_operations.rs
│   ├── computational_graph.rs
│   └── backward_pass.rs
│
└── 03-tensors/
    ├── tensor_creation.rs
    └── matrix_multiplication.rs
```

Every example must document:

- What it demonstrates.
- Which theory lessons it relates to.
- How to run it.
- Expected output.
- What to experiment with.

### 8.2 Testing

Use different levels of testing.

**Unit tests**

- Individual mathematical operations.
- Validation.
- Edge cases.

**Integration tests**

- Multiple components working together.
- Complete computational graphs.
- Tensor operation workflows.

**Numerical correctness tests**

- Analytical versus numerical derivatives.
- CPU versus GPU results.
- Gradient checking.

**Property-based tests**

- Mathematical invariants.
- Shape consistency.
- Operation properties.

**End-to-end tests**

- Training small neural networks.
- Complete forward and backward passes.

### 8.3 Benchmarking

Performance optimization must follow correctness.

Use Criterion or another justified benchmarking solution.

Compare:

- Baseline implementation.
- Optimized implementation.
- Sequential and parallel execution.
- CPU and GPU execution when available.

Do not claim performance improvements without measurements.

### 8.4 Required development commands

At the workspace root:

bash

```bash
cargo check --workspace

cargo test --workspace

cargo fmt --all -- --check

cargo clippy --workspace --all-targets --all-features

cargo run --example numerical_derivative
```

Documentation:

bash

```bash
cd docs

npm install

npm run dev

npm run build
```

The exact example commands should evolve with the project structure.

### 8.5 Continuous integration

Eventually configure GitHub Actions to verify:

- Rust compilation.
- Unit and integration tests.
- Formatting.
- Clippy.
- Documentation build.
- Example compilation.

GPU-specific tests should run only on suitable runners or be explicitly separated from the default CPU CI pipeline.

### 8.6 Definition of Done

A course implementation milestone is complete only when:

- Theory is documented.
- Implementation is documented.
- Cross-references work.
- Runnable examples exist.
- Tests pass.
- Documentation builds.
- Visualizations work where applicable.
- Technology decisions are explained.
- Completion criteria are documented.
- PROJECT\_STATUS.md is updated.

## 7. Visual design and documentation experience

I would give the site a polished educational textbook identity rather than a generic API documentation appearance.

How I Like to Work - Sarah Gerrard

Course experience

Interactive Derivatives & Integrals Demo

Mathematical laboratory

Connectome editor. Visual programming by neurons. | Hackaday.io

Graph inspector

Microten – AI Learning Dashboard by Sogee UIUX for Sogee on Dribbble

Learning dashboard

Writing

## 9\. Documentation and UX Requirements

### 9.1 Documentation technology

Use:

- VitePress.
- Vue 3.
- TypeScript.
- Markdown.
- Mermaid for static diagrams.
- SVG for mathematical visualizations.

Retain the existing ESLint and Prettier conventions where appropriate.

### 9.2 Site sections

The documentation must have:

1. Home.
2. Learning Journey.
3. Theory.
4. Implementation.
5. Visual Laboratory.
6. Glossary.
7. Architecture.
8. Research Notes.

### 9.3 Navigation

Navigation must make it obvious:

- Where the learner is.
- What they should learn first.
- Which theory lessons are prerequisites.
- Which implementation lessons depend on them.
- What comes next.

### 9.4 Learning progress

Track theory and implementation progress independently.

A learner must be able to complete a theory lesson without having completed its implementation companion.

Do not use fabricated progress percentages.

Initially, progress may be manually tracked or represented through lesson completion metadata.

Persist progress locally only if an explicit progress-tracking mechanism is implemented.

### 9.5 Code presentation

Code blocks must be readable and copyable.

Where appropriate, show:

- Source code.
- Terminal commands.
- Expected output.
- File paths.

Distinguish conceptual pseudocode from actual executable Rust code.

Never label unverified code as tested.

### 9.6 Visual consistency

Use a consistent design system:

- Typography.
- Spacing.
- Colors.
- Code blocks.
- Callouts.
- Interactive components.
- Graph node styling.

Support light and dark themes.

## 8. Initial implementation scope

We need to prevent the local coding agent from trying to implement the entire ambitious roadmap in one pass.

The first release should be a complete but small vertical slice.

Release 0.1 — Foundations

Initial scope

The first deliverable that the coding agent must actually complete.

- [ ]Create repository and Cargo workspace.
- [ ]Set up VitePress.
- [ ]Generate polished landing page.
- [ ]Generate course navigation.
- [ ]Write functions theory lesson.
- [ ]Write derivatives theory lesson.
- [ ]Build interactive derivative explorer.
- [ ]Implement numerical differentiation.
- [ ]Create runnable Rust example.
- [ ]Create unit and integration tests.
- [ ]Write implementation lesson.
- [ ]Create glossary.
- [ ]Create PROJECT\_STATUS.md.
- [ ]Verify documentation build.
- [ ]Verify Rust tests and quality checks.

Writing

## 10\. Release 0.1 Acceptance Criteria

The initial release is accepted when:

1. A clean checkout can build the Rust project.
2. The numerical derivative example runs successfully.
3. Unit tests pass.
4. Integration tests pass.
5. Formatting and Clippy checks pass.
6. The VitePress site builds successfully.
7. The site has working navigation.
8. Theory lessons explain functions and derivatives.
9. Implementation lessons reference the theory lessons.
10. The derivative visualizer responds to input changes.
11. The glossary contains the terms introduced in the first lessons.
12. The learner can follow documented commands without needing to invent missing steps.
13. The repository status accurately reflects completed work.
14. No future roadmap feature is presented as implemented when it is not.

Do not move on to the automatic differentiation implementation until this milestone has been validated.

# 9. How to use this specification with a local coding agent

This is where we make the document useful.

I recommend using an agent that can inspect your local filesystem, create files, run terminal commands, and iterate on build failures.

The PRD alone describes what to build. We also need to tell the agent how to work.

Create this file at the root of the repository:

`AGENTS.md`

Writing

# AGENTS.md — Deriva Development Instructions

## Project identity

You are working on Deriva, an educational and research-oriented deep-learning engine built using Rust.

The primary purpose is to help the project owner understand deep-learning systems from first principles while progressively implementing them.

The product requirements and long-term architecture are defined in `PRD.md`.

Read that document before making architectural or educational decisions.

## Core development philosophy

Follow this cycle:

Theory → Visualize → Implement → Inspect → Experiment.

Learning quality is as important as software functionality.

Do not generate large amounts of unexplained code.

Every significant implementation must have corresponding educational documentation.

## Working rules

1. Work incrementally.
2. Inspect existing files before modifying them.
3. Preserve existing working functionality.
4. Do not invent test results.
5. Do not claim commands succeeded unless they were executed successfully.
6. Explain dependencies before introducing them.
7. Prefer minimal dependencies.
8. Keep the project buildable after each milestone.
9. Do not implement future roadmap features prematurely.
10. Do not silently change architecture.
11. Record significant decisions in `research/decisions/`.
12. Update `PROJECT_STATUS.md` when work is completed.

## Educational requirements

Every subject must have a theory and implementation track.

Implementation lessons must link to relevant theory lessons.

Explain mathematical notation, terminology, algorithms and technology decisions.

Provide runnable examples and explicit commands.

Include tests and expected outputs.

## Visualization requirements

Progressively reveal concepts.

For computational graphs:

- Operations belong inside nodes.
- Forward values are visible.
- Gradients are introduced when the lesson reaches them.
- Backward propagation is shown progressively.
- Gradient accumulation must be visible.
- The graph must preserve previous information as new concepts are introduced.

Use educationally meaningful animations rather than decorative animations.

## Engineering requirements

Use idiomatic Rust.

Keep unit and integration tests separate.

Prefer mathematical correctness over optimization.

Do not add Rayon, GPU libraries, BLAS or other performance dependencies without a justified implementation milestone.

Keep documentation independent from the Rust computation engine.

## Working process

For every milestone:

1. Read the relevant PRD sections.
2. Inspect the repository.
3. Identify prerequisites.
4. Present a concise implementation plan.
5. Implement the milestone.
6. Run relevant commands.
7. Fix failures.
8. Verify documentation links.
9. Update project status.
10. Report completed work and outstanding issues.

If a requirement is ambiguous, ask before making an irreversible architectural decision.

## Completion report

Every milestone report must include:

- Files created.
- Files modified.
- Features implemented.
- Commands executed.
- Tests passed.
- Tests failed.
- Documentation status.
- Known limitations.
- Recommended next milestone.

Never claim that a milestone is complete when its acceptance criteria have not been met.

# 10. The actual prompt to give your coding agent

After saving `PRD.md` and `AGENTS.md`, give your coding agent this initial task.

Writing

Read `PRD.md` and `AGENTS.md` completely.

We are beginning Deriva, an educational and research-oriented deep-learning engine implemented in Rust.

Your task is to implement Release 0.1 — Mathematical Foundations.

Important: This is an educational project, not simply a request to scaffold a Rust library and generate documentation.

Follow the educational philosophy, visual requirements, architecture guidelines, and acceptance criteria defined in the PRD.

## Execution instructions

### Phase 1 — Repository inspection and planning

Inspect the existing directory.

If it is empty, initialize the project.

If it contains existing work, preserve it and report what you find.

Produce a short implementation plan before making substantial changes.

### Phase 2 — Project foundation

Set up:

- Rust workspace.
- Initial numerical differentiation library.
- Examples.
- Unit and integration tests.
- VitePress documentation.
- Documentation navigation.
- Project status tracking.

### Phase 3 — Educational content

Generate the first course module.

Include:

- Theory: Understanding Functions.
- Theory: Understanding Derivatives.
- Implementation: Numerical Derivatives in Rust.
- Cross-references between theory and implementation.
- Glossary entries.
- Learning objectives.
- Knowledge checkpoints.
- Experiments.
- Completion criteria.

Explain terminology progressively.

### Phase 4 — Visual Laboratory

Implement an interactive derivative explorer.

It must allow the learner to change x and observe:

- The function curve.
- The selected point.
- The tangent.
- The function value.
- The derivative.

Use Vue and SVG within VitePress.

The visualization must be responsive and work in light and dark themes.

### Phase 5 — Rust implementation

Implement:

- Forward difference.
- Central difference.
- Input validation.
- Unit tests.
- Integration tests.
- A runnable example.

Use only dependencies that are justified by this milestone.

### Phase 6 — Verification

Run:

- cargo check
- cargo test
- cargo fmt --all -- --check
- cargo clippy --workspace --all-targets --all-features
- Documentation build.

Fix any failures introduced by your changes.

Verify internal documentation links and example commands.

### Phase 7 — Final report

Update PROJECT\_STATUS.md.

Report all completed work, actual command results, known limitations, and remaining tasks.

Do not implement automatic differentiation, tensor computing, parallel execution or GPU support in this release.

Do not merely generate files. Verify that the project works.

The result should be a coherent first learning experience that a technically experienced programmer with limited mathematical background can follow independently.

# 11. How I would organize the actual development journey

One important recommendation: don't ask your coding agent to generate all eight parts of the course at once.

That would produce a lot of documentation, but likely shallow explanations and unverified implementation details.

Instead, work in releases.

| Release | Deliverable |
| --- | --- |
| 0.1 | Mathematical foundations |
| 0.2 | Chain rule, partial derivatives and gradients |
| 0.3 | Gradient descent and optimization |
| 0.4 | Scalar autograd engine |
| 0.5 | Backpropagation and graph inspector |
| 0.6 | Tensor engine |
| 0.7 | Neural networks |
| 0.8 | CPU parallelism |
| 0.9 | GPU backend |
| 1.0 | Integrated deep-learning engine |

Each release should have its own acceptance criteria and learning objectives.

## 12. One additional feature I'd strongly recommend: Research Journal

Don't just track what you've implemented. Track what you've discovered.

For example:

Research Journal

Example entry

Question: Does reducing the finite-difference step always improve derivative accuracy?

Hypothesis: Smaller steps should provide better approximations.

Experiment: Compare forward and central differences at different values of h.

Observation: Very small steps can increase floating-point cancellation errors.

Conclusion: Step-size selection involves a trade-off between truncation and floating-point errors.

This is an illustrative entry, not an experiment already performed.

This habit will eventually be incredibly valuable when you start researching CPU parallelism, tensor layouts, GPU kernels and optimization.

## My final recommendation

I would create these three files first:

PRD.md

Product vision, curriculum, architecture, visualization and acceptance criteria.

AGENTS.md

Persistent development and educational instructions for your coding agent.

Initial implementation prompt

The task that kicks off Release 0.1 locally.

One architectural principle I particularly want to emphasize: the documentation must be treated as a first-class product, not an afterthought to the Rust library.

The goal is that six months from now, when you look at Deriva, you can see not only a working engine, but also the complete intellectual journey of how you built it, why you made each decision, and what you learned along the way.