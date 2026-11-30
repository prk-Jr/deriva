# Visual Laboratory

In Deriva, visualizations are part of how concepts are taught, not decoration. Each one reveals information only after the concept behind it has been introduced.

## Available instruments

| Instrument | Concepts | Used in |
| --- | --- | --- |
| [Function Explorer](/visual-lab/function-explorer) | Functions, domains, graphs | [Functions](/course/theory/01-functions) |
| [Derivative Explorer](/visual-lab/derivative-explorer) | Secant and tangent lines, forward and central differences, truncation and rounding error | [Derivatives](/course/theory/02-derivatives), [Floating-Point Precision](/course/theory/07-floating-point-precision) |
| [Gradient Explorer](/visual-lab/gradient-explorer) | Partial derivatives, gradients, gradient descent and divergence | Part I, Mathematical Foundations |
| [Computational Graph Inspector](/visual-lab/computational-graph-inspector) | Forward values, gradient fields, the output seed | Part II, Automatic Differentiation |
| [Backpropagation Animator](/visual-lab/backpropagation-animator) | Local derivatives, contributions, gradient accumulation | Part II, Automatic Differentiation |
| [Tensor Explorer](/visual-lab/tensor-explorer) | Shapes, strides, views, broadcasting | Part III, Tensor Computing |
| [Neural Network Playground](/visual-lab/neural-network-playground) | Training, decision boundaries, loss curves | Part IV, Neural Networks |
| [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector) | Work partitioning, transfers, parallel reduction (a model, not a measurement) | Part V, CPU Computing; Part VI, GPU Computing |

Some instruments belong to later parts. You can open them at any time, but their concepts are explained in the part named in the table.

## How the lab relates to the Rust engine

The Function and Derivative Explorers compute in your browser, in TypeScript, using the same formulas and validation rules as the `deriva-core` crate you build in the [implementation lesson](/course/implementation/01-numerical-derivatives). The two never call each other. JavaScript numbers and Rust's `f64` use the same IEEE-754 double-precision format, so you see the same rounding behaviour. The final digits can still differ slightly, because the browser's `Math.sin` and the platform maths library used by Rust's `f64::sin` are not required to round identically.

The two graph instruments read snapshots in a versioned JSON format. The examples they come with are predefined; Part II teaches you to export the same format from your engine and open it here. The visualization layer stays separate from the numerical engine. See [Architecture](/architecture/).
