# Derivative Explorer

Choose a function, then drag the point $x$ and the step $h$, or type an exact value in the box beside each slider (for example `0.05` or `1e-8`) and press Enter. The explorer draws:

- the **curve** $y = f(x)$ and the selected **point** $(x, f(x))$,
- the **forward secant** through $(x, f(x))$ and $(x + h, f(x + h))$, with its open marker at $x + h$,
- a line through the selected point with the **central secant’s slope**, $\frac{f(x+h) - f(x-h)}{2h}$. The display uses that slope at the selected point. The secant through the two sample points can be at a different height,
- the **tangent**, whose slope is the exact derivative $f'(x)$.

The table shows each estimate and its error against the exact derivative.

<DerivativeExplorer reveal="full" initial-function="square" />

## Guided experiments

Each experiment links to the theory that explains it.

1. **Secant becomes tangent.** With $x^2$ at $x = 1$, drag $h$ from `1e0` toward `1e-3`. The dashed secant rotates onto the tangent. *(Theory: [secant to tangent](/course/theory/02-derivatives#_3-shrinking-the-step-the-tangent-line).)*
2. **The central difference is exact for parabolas.** Stay on $x^2$. For $h$ from `1e0` down to about `1e-6`, the central error stays at or near zero while the forward error is about $h$. Below that, rounding error appears in both ([Floating-Point Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)). *(Theory: [why the central difference is usually better](/course/theory/02-derivatives#why-the-central-difference-is-usually-better).)*
3. **Orders of accuracy.** Switch to $\sin(x)$ and set $x = 1$. Move $h$ down one decade at a time, from `1e-1` to `1e-4`, and record both errors. At this point the forward error drops about 10× per step and the central error about 100×.
4. **Too small is worse.** Keep going down to `1e-12`. Below roughly `1e-8` (forward) or `1e-5` (central), the errors grow again. *(Theory: [why smaller is not always better](/course/theory/02-derivatives#why-smaller-is-not-always-better).)*
5. **A corner.** Choose $|x|$ and set $x = 0$. The exact row says there is no derivative. Forward gives $1$ and central gives $0$, and neither is "the" answer. *(Theory: [when the derivative does not exist](/course/theory/02-derivatives#_5-when-the-derivative-does-not-exist).)*
6. **Leaving the domain.** Choose $\sqrt{x}$ and set $x = 0$. The central difference needs $\sqrt{-h}$ and refuses with an explanation, while the forward difference still returns a number, $\sqrt{h}/h = 1/\sqrt{h}$, which grows without bound as $h$ shrinks. Compare with `NonFiniteEvaluation` in the [implementation lesson](/course/implementation/01-numerical-derivatives#validation).

## What the explorer does not show

- Its $h$ slider stops at 1, 2, …, 9 times each power of ten from `1e-12` to `1`. Type any other positive value in the box. The Rust example uses whole decades.
- Its numbers are computed in your browser, not by your Rust code. See [how the lab relates to the engine](/visual-lab/#how-the-lab-relates-to-the-rust-engine).
