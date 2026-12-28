# Visual Laboratory

In Deriva, visualizations are part of how concepts are taught, not decoration. Each one reveals information only after the concept behind it has been introduced.

## Available instruments

| Instrument | Concepts | Used in |
| --- | --- | --- |
| [Function Explorer](/visual-lab/function-explorer) | Functions, domains, graphs | [Functions](/course/theory/01-functions) |
| [Derivative Explorer](/visual-lab/derivative-explorer) | Secant and tangent lines, forward and central differences, truncation and rounding error | [Derivatives](/course/theory/02-derivatives), [Floating-Point Precision](/course/theory/07-floating-point-precision) |
| [Gradient Explorer](/visual-lab/gradient-explorer) | Partial derivatives, gradients, gradient descent and divergence | Part I, Mathematical Foundations |
| [Computational Graph Inspector](/visual-lab/computational-graph-inspector) | Forward values, gradient fields, the output seed | [Computational Graphs](/course/part-2/theory/03-computational-graphs) |
| [Backpropagation Animator](/visual-lab/backpropagation-animator) | Local derivatives, contributions, gradient accumulation | [Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation), [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation) |
| [Tensor Explorer](/visual-lab/tensor-explorer) | Shapes, strides, views, broadcasting | Part III, Tensor Computing |
| [Neural Network Playground](/visual-lab/neural-network-playground) | Training, decision boundaries, loss curves | Part IV, Neural Networks |
| [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector) | Work partitioning, transfers, parallel reduction (a model, not a measurement) | Part V, CPU Computing; Part VI, GPU Computing |
| [Convolution Explorer](/visual-lab/convolution-explorer) | Filters, stride, padding, output size, receptive field, the selection matrix, average pooling | [Convolution and Cross-Correlation](/course/part-9/theory/02-convolution) |
| [Attention Explorer](/visual-lab/attention-explorer) | Queries, keys and values, scaled scores, the row-maximum shift, softmax weights, causal masking | [Attention](/course/part-10/theory/03-attention), [Softmax Stability and Masking](/course/part-10/theory/04-softmax-stability-and-masking) |

Some instruments belong to later parts. You can open them at any time, but their concepts are explained in the part named in the table.

## How the lab relates to the Rust engine

Both explorers compute in your browser, in TypeScript. The Function Explorer displays the function value. The Derivative Explorer also uses the finite-difference formulas and checks from the [implementation lesson](/course/implementation/01-numerical-derivatives). The browser and Rust implementations run separately. JavaScript’s `number` and Rust’s `f64` both use IEEE 754 binary64. JavaScript’s `Math.sin` uses an implementation-dependent approximation, and the precision of Rust’s `f64::sin` is unspecified, so the last digits can differ.

The two graph instruments read snapshots in a versioned JSON format. [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine) shows how to export that format from your engine. The visualization layer stays separate from the numerical engine. See [Architecture](/architecture/).
