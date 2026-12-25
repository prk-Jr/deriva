# Future Investigations

Questions and ideas that need code or knowledge from a later part. Each will become a [research question](/research-notes/questions) with an experiment when its part arrives.

## Raised by Part I

- **Automatic step selection.** Would a helper that picks $h$ from $x$ (for example $\sqrt{\varepsilon |x|}$, from finding F3) beat a fixed step across many functions? This needs a benchmark set of functions with known derivatives.
- **Richardson extrapolation.** Combining estimates at $h$ and $h/2$ can cancel more error terms. How far can it push accuracy before rounding wins?
- **`f32` versus `f64`.** An order-of-magnitude estimate near unit scale is $\sqrt{\varepsilon_{32}}\approx3.5\times10^{-4}$. The best step also depends on the function and point. Confirming it needs the code to be generic over the float type.

## Investigated in later parts

These questions were raised early and later investigated; the results are in [Findings](/research-notes/findings).

- **Gradient-checking tolerances (Part II).** Which tolerance separates a real autograd bug from finite-difference error?
- **Tensor layout (Part III).** How much do strides and contiguity cost in element-wise operations and reductions?
- **Parallel thresholds (Part V).** Below what size does parallelism cost more than it saves?
- **GPU transfers (Part VI).** At what size does the speed of the computation outweigh the cost of copying data to the GPU and back?
- **Fusion (Part VII).** Which operation chains benefit from fusion, and does it change numerical results?

Ideas here are not plans. They are kept so that a good question is not lost while the course builds the tools to answer it.
