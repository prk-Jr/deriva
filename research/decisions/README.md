# Decision records

Each significant technical decision gets a numbered record: its context, the decision, the alternatives considered and the consequences. Records are never rewritten to describe later reality. A changed decision gets a new record that supersedes the old one.

| # | Decision | Status |
| --- | --- | --- |
| [0001](0001-workspace-layout.md) | Workspace layout and initial crate set | Accepted |
| [0002](0002-numerical-differentiation-api.md) | Numerical differentiation API | Accepted |
| [0003](0003-documentation-stack.md) | Documentation and visualization stack | Accepted |
| [0004](0004-information-architecture.md) | Information architecture and learner progress | Accepted |
| [0005](0005-graph-snapshots.md) | Visual Laboratory instruments read validated graph snapshots | Accepted |
| [0006](0006-gradients-and-descent.md) | Numerical gradients and gradient descent API | Accepted |
| [0007](0007-scalar-autograd-graph.md) | Scalar autograd graph representation | Accepted |
| [0008](0008-tensor-design.md) | Tensor storage and views | Accepted |
| [0009](0009-tensor-design-2.md) | Tensor autograd representation | Accepted |
| [0010](0010-neural-networks.md) | Neural-network composition and first-order training | Accepted |
| [0011](0011-cpu-execution.md) | Inspectable CPU kernels and controlled parallel comparisons | Accepted |
| [0012](0012-gpu-execution.md) | Native GPU compute and a bounded single-precision tensor boundary | Accepted; backends amended by 0020 |
| [0013](0013-github-pages.md) | GitHub Pages project deployment and browser-local progress | Accepted |
| [0014](0014-systems-execution.md) | Separate forward execution and CPU training dispatch | Accepted |
| [0015](0015-research-kernel-experiments.md) | Keep kernel experiments separate from default execution | Accepted |
| [0016](0016-reference-engine.md) | Ship a generated reference engine alongside the course | Accepted; naming superseded by 0019 |
| [0017](0017-capstone-dataset.md) | Use the UCI Iris dataset for the end-to-end capstone | Accepted |
| [0018](0018-lesson-milestones.md) | Runnable milestones inside long implementation lessons | Accepted |
| [0019](0019-the-product.md) | Present the engine as the product the course builds | Accepted |
| [0020](0020-gpu-portability.md) | Portable backend selection for the Part VI GPU code | Accepted |
| [0021](0021-attention-from-existing-ops.md) | Attention and transformers from existing operations (Part X) | Accepted |
| [0022](0022-convolution-from-selection-matrices.md) | Build convolution from constant selection matrices, without new autograd operations (Part IX) | Accepted |
| [0023](0023-shipping-deriva.md) | Ship Deriva as an umbrella crate, versioned data and model files, and a standard-library command-line program (Part XI) | Accepted |
| [0024](0024-release-binaries.md) | Release the `deriva` program as GitHub release binaries, not crates.io packages | Accepted |
| [0025](0025-training-better-networks.md) | Train better networks with a training crate, a shared mode handle and three new autograd operations (Part XII) | Accepted |

The documentation site includes these files on its [Decision records](../../docs/architecture/decisions.md) page.
