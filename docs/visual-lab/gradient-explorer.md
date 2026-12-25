# Gradient Explorer

A function of two variables, $f(x, y)$, has a height above every point of a plane. This instrument looks straight down on that surface. Stronger colour indicates higher values. Each thin line approximates a **contour**, a set of points where $f$ has the same value.

- The **partial derivative** $\partial f/\partial x$ is the slope you meet when you change $x$ and hold $y$ fixed. $\partial f/\partial y$ does the same for $y$.
- The **gradient** $\nabla f = (\partial f/\partial x,\ \partial f/\partial y)$ collects both. At a differentiable point with a nonzero gradient, its direction gives the largest local increase per unit distance.
- **Gradient descent** repeatedly moves a little against the gradient: $p \leftarrow p - \eta\,\nabla f(p)$, where $p$ is the point and $\eta$ (eta) is the **learning rate**.

Partial derivatives and gradients are taught in the Part I lessons "Partial Derivatives" and "Gradients". Optimizers return in Part IV, Neural Networks.

<GradientExplorer />

Drag the point, focus it and use the arrow keys, or use the sliders. Each slider has a box beside it where you can type an exact value, such as `0.33` or `1e-8`, and press Enter. Moving the point or changing the learning rate restarts the descent.

## Guided experiments

1. **A partial derivative is an ordinary derivative.** Choose $x^2 + 3y^2$ and set $x = 1$, $y = 1$. The table shows $2$ and $6$. With $y$ fixed, the function is $x^2 + 3$, whose derivative is $2x$. *(Theory: [The derivative](/course/theory/02-derivatives#_4-the-derivative).)*
2. **Numerical against exact.** Choose Rosenbrock, leave the start at $(-1.5, 2)$, and change $h$. The exact $\partial f/\partial x$ is $-155$. At `1e-1` the central difference gives about $-161$, at `1e-2` it gives about $-155.06$, at `1e-5` it is within $10^{-6}$, and at `1e-12` it is worse again (about $-155.014$). *(Theory: [central differences](/course/theory/02-derivatives#why-the-central-difference-is-usually-better) and [why the best step is where it is](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is).)*
3. **Converging.** On $x^2 + 3y^2$ with its starting settings, press Step once. The point moves from $(-2.5, 1.5)$ to $(-2, 0.6)$. Check this by hand from the update rule. After 50 steps $f$ is about `1.3e-9`.
4. **Too large a rate.** Raise $\eta$ to `0.3`. The point jumps from side to side in $y$, but still converges. Raise it one notch to `0.4` and press Play: it diverges. Type `0.33` and then `0.34` to find the boundary: the first still converges, the second diverges. Along $y$ the update is $y \leftarrow (1 - 6\eta)\,y$, so it shrinks only when $|1 - 6\eta| < 1$, that is, $0 < \eta < \frac{1}{3}$.
5. **A curved valley.** On Rosenbrock with $\eta = 0.001$, the point drops into the valley at once, then creeps: after 100 steps $f$ is about $5.59$, and after 500 about $4.47$. Predict what a rate of `0.01` does, then try it.
6. **A zero gradient is not always a minimum.** On the saddle, put the start at $(1.5, 0)$. Descent approaches $(0, 0)$, where the gradient is zero. Now start at $(1.5, 0.01)$. The tiny $y$ grows and the point escapes.

## What the explorer does not show

- The arrow has the gradient's direction, but its length is compressed.
- The run stops after 500 steps. It can stop earlier if a coordinate exceeds one million in magnitude or if the point, value or gradient becomes non-finite.
- The numbers are computed in your browser, with the same central difference formula as the [implementation lesson](/course/implementation/01-numerical-derivatives).
