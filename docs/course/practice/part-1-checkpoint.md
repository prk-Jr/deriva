---
title: Part I Checkpoint
---

# Part I Checkpoint

A checkpoint asks whether you can work **without the course open**. Do it from memory first, then use the answers to find gaps. Revisit the lessons for any section you cannot complete.

::: info Scope
This checkpoint covers all of Part I: functions, derivatives, the chain rule, partial derivatives, gradients, floating point, Rust building blocks, numerical derivatives and gradients, and gradient descent.
:::

## 1. Explain without the documentation

Write a short answer to each, or say it aloud as if teaching someone.

1. What is a function? Why does its domain matter for numerical code?
2. What does $f'(x)$ mean geometrically, and how is it defined?
3. Why can't a computer compute a derivative by setting $h = 0$?
4. Why is the central difference usually more accurate than the forward difference?
5. Why does an extremely small $h$ make the estimate worse?
6. What is machine epsilon, and why does the spacing of `f64` values grow with their size?
7. Why does the implementation require `Fn` rather than `FnMut`, and why is that not a guarantee of purity?

::: details What a good answer includes
1. Exactly one output for each allowed input. Evaluating outside the domain can give a non-finite value. For example, Rust’s `f64::sqrt` returns NaN for negative inputs, so the finite-difference code checks each sample.
2. The slope of the tangent line; $\lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$.
3. $\frac{0}{0}$ is undefined. A limit describes a trend, which a single evaluation cannot capture.
4. Its symmetric samples cancel the error term proportional to $h$, leaving error proportional to $h^2$.
5. Catastrophic cancellation: $f(x+h)$ and $f(x)$ share most digits, so their difference is mostly rounding noise, which dividing by $h$ magnifies.
6. The gap between $1$ and the next `f64`, $2^{-52}$. A fixed number of significant bits means the absolute gap scales with the exponent.
7. A finite difference samples the function several times as if it were pure; `Fn` rejects closures that directly mutate their captures. Interior mutability (`Cell`, `RefCell`) and I/O still compile.
:::

Continue with the second half of Part I:

8. State the chain rule in words. Where is each local derivative evaluated?
9. Why do contributions from several paths add?
10. What does $\frac{\partial f}{\partial x}$ hold fixed, and how does a Rust closure express that?
11. What is the gradient, and why does it point in the direction of steepest ascent?
12. Write the gradient descent update and explain each symbol.
13. For $f(x) = \frac{c}{2}x^2$, which learning rates converge, and why?
14. Why does a large condition number slow gradient descent?
15. Why does backpropagation beat numerical gradients for large models?

::: details What a good answer includes
8. The slope of the outside, at the inside's value, times the slope of the inside. Each is evaluated at the value flowing into its own piece.
9. Moving the shared input moves every intermediate, and for small changes the output's change is the sum of their separate effects.
10. Every other input, at its current value. A captured variable is a held-fixed input.
11. The vector of partial derivatives. The slope along a unit vector $\mathbf{u}$ is $\nabla f \cdot \mathbf{u} = \lVert \nabla f\rVert\cos\theta$, largest at $\theta = 0$.
12. $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)$: the next point, the current point, the learning rate, and the gradient at the current point.
13. $0 < \eta < 2/c$, because each step multiplies $x$ by $1 - \eta c$, whose size must be below 1.
14. The steepest direction limits the rate, and that rate barely moves the shallow direction.
15. It reuses intermediate slopes, so all $n$ components cost a small constant multiple of one evaluation, against about $2n$ evaluations. It also has no step $h$, and so no truncation error.
:::

## 2. Implement independently

**Task A.** Without looking at the lesson, add a `backward_difference` function to `crates/deriva-core/src/differentiation.rs`:

$$
f'(x) \approx \frac{f(x) - f(x - h)}{h}
$$

Requirements:

- Same signature style and the same validation as `forward_difference`. The sample point is `x - h`.
- A documentation comment, so `missing_docs` stays quiet.
- Unit tests proving: (a) the exact result on $x^2$ at $x = 3$, $h = 0.5$ (work it out first); (b) first-order accuracy; (c) rejection of a step that does not change `x - h`.
- `scripts/check.sh` passes.

::: details Reference solution
The function, placed after `central_difference`:

```rust
/// Estimates `f'(x)` with the **backward difference** `(f(x) - f(x - h)) / h`.
///
/// The mirror image of [`forward_difference`]: the secant through `(x - h, f(x - h))`
/// and `(x, f(x))`. First-order accurate. Useful at the right edge of a domain.
///
/// # Errors
///
/// The same conditions as [`forward_difference`], checked at `x - h`.
pub fn backward_difference<F>(f: F, x: f64, h: f64) -> Result<f64, DerivativeError>
where
    F: Fn(f64) -> f64,
{
    validate(x, h)?;
    let left = sample_point(x, h, x - h)?;

    let f_here = evaluate(&f, x)?;
    let f_left = evaluate(&f, left)?;
    finite_result((f_here - f_left) / h)
}
```

The tests, added inside the `mod tests` block:

```rust
    #[test]
    fn backward_difference_on_a_parabola_undershoots_by_exactly_h() {
        // (x² - (x-h)²) / h = 2x - h.
        assert_eq!(backward_difference(square, 3.0, 0.5).unwrap(), 5.5);
    }

    #[test]
    fn backward_difference_is_first_order_accurate() {
        let exact = 1.0_f64.cos();
        let e1 = (backward_difference(f64::sin, 1.0, 1e-2).unwrap() - exact).abs();
        let e2 = (backward_difference(f64::sin, 1.0, 5e-3).unwrap() - exact).abs();
        let ratio = e1 / e2;
        assert!((1.8..2.2).contains(&ratio), "ratio was {ratio}");
    }

    #[test]
    fn backward_difference_rejects_a_vanishing_left_step() {
        // At x = -2 a step of 1.5e-16 does not change x - h (see the central test).
        assert!(matches!(
            backward_difference(square, -2.0, 1.5e-16),
            Err(DerivativeError::StepTooSmall { .. })
        ));
    }
```

This solution was checked by adding it to the lesson's code: all 17 unit tests passed, and `cargo clippy -D warnings` and `cargo fmt --check` were clean. It is not part of the lesson's files, so re-export it from `lib.rs` (`pub use differentiation::backward_difference;`) if you want to call it from outside the crate.

The count of 17 is for the code as it stands after implementation lesson 1.
:::

**Task B.** In `crates/deriva-core/src/gradient.rs`, write a `directional_derivative` that estimates the slope of `f` at `x` along a direction, whatever the direction's length:

$$
\left.\frac{d}{dt}\, f\!\left(\mathbf{x} + t\,\frac{\mathbf{d}}{\lVert\mathbf{d}\rVert}\right)\right|_{t=0}
$$

(The bar with $t = 0$ means "evaluated at $t = 0$".) Requirements:

- One call to `central_difference`. Do **not** compute the whole gradient.
- Return `Option<f64>`, with `None` for unusable input: mismatched lengths, a zero or non-finite direction, a non-finite point, or a failed difference. (`Option` keeps the exercise short. The library itself would use an error enum, to say why.)
- Tests showing that the slope along an axis is the partial derivative, along the gradient is the gradient's length, and along $(3, 4)$ is the dot product with $(0.6, 0.8)$.

::: details Reference solution
The function, placed before `enum Scheme`:

```rust
/// Estimates the rate of change of `f` at `x` along `direction`.
///
/// The direction is scaled to length 1 first, so only where it points matters.
/// This is the one-input derivative of `g(t) = f(x + t·u)` at `t = 0`.
///
/// # Returns
///
/// `None` when the lengths differ, a coordinate of `x` is not finite,
/// the direction has no usable length, or the central difference fails.
pub fn directional_derivative<F>(f: F, x: &[f64], direction: &[f64], h: f64) -> Option<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let length = norm(direction);
    let usable = length.is_finite() && length > 0.0;
    if x.len() != direction.len() || check_point(x).is_err() || !usable {
        return None;
    }
    let along = |t: f64| {
        let point: Vec<f64> = x
            .iter()
            .zip(direction)
            .map(|(x, d)| x + t * d / length)
            .collect();
        f(&point)
    };
    central_difference(along, 0.0, h).ok()
}
```

The tests, added inside `mod tests`:

```rust
    #[test]
    fn directional_derivative_along_an_axis_is_the_partial() {
        let along_x = directional_derivative(quadratic, &[1.0, 2.0], &[2.0, 0.0], 0.5);
        assert_eq!(along_x, Some(8.0));
    }

    #[test]
    fn directional_derivative_is_the_gradient_dot_the_unit_direction() {
        // Gradient (8, 11), unit direction (0.6, 0.8): 4.8 + 8.8 = 13.6.
        let slope = directional_derivative(quadratic, &[1.0, 2.0], &[3.0, 4.0], 1e-4).unwrap();
        assert!((slope - 13.6).abs() < 1e-8, "slope was {slope}");
    }

    #[test]
    fn directional_derivative_along_the_gradient_is_its_length() {
        let point = [1.0, 2.0];
        let gradient = central_gradient(quadratic, &point, 0.5).unwrap();
        let slope = directional_derivative(quadratic, &point, &gradient, 1e-4).unwrap();
        assert!((slope - norm(&gradient)).abs() < 1e-8, "slope was {slope}");
    }

    #[test]
    fn directional_derivative_rejects_unusable_directions() {
        let point = [1.0, 2.0];
        for direction in [&[0.0, 0.0][..], &[1.0][..], &[f64::NAN, 1.0][..]] {
            assert_eq!(
                directional_derivative(quadratic, &point, direction, 1e-4),
                None
            );
        }
    }
```

This solution was checked by adding it to the code of lesson 3: all 41 unit tests passed (37 plus these 4), and `cargo clippy -D warnings` and `cargo fmt --check` were clean.

`t * d / length` rescales the direction, and `check_point` is reused so that a NaN in the point is rejected before `f` is called.
:::

## 3. Debug an incorrect implementation

Each snippet below changes **one line** of the lesson's `differentiation.rs`. For each, say what is wrong and which kind of test should catch it. Then try it: make the change, run `cargo test --workspace --no-fail-fast`, compare, and revert.

**Bug A**, in `central_difference`:

```rust
finite_result((f_right - f_left) / h)
```

**Bug B**, in `forward_difference`:

```rust
finite_result((f_here - f_right) / h)
```

**Bug C**, in `validate`:

```rust
if h < 0.0 {
```

::: details Answers
**A. Missing the halving.** The estimate is twice the true derivative. Caught by 6 tests: the exactness and huge-step unit tests, plus the agreement, comparison, second-order and closure integration tests.

**B. Sign flipped.** The estimate is $-f'(x)$. Caught by 6 tests: the line and parabola unit tests, plus four integration tests, including first-order accuracy (the error stops shrinking with $h$).

**C. Validation too weak.** `h = 0`, `-0.0` and NaN pass, because `NaN < 0.0` is false. Caught only by the 2 validation tests (`rejects_zero_negative_and_non_finite_steps` and `invalid_inputs_are_rejected_by_both_methods`). No accuracy test notices, which is why validation needs tests of its own.

These counts come from running each change against the code of implementation lesson 1 with `--no-fail-fast`, which keeps running after the first failing test file. They count unit and integration tests, not doc tests. The later lessons reuse these functions, so with all of Part I in place more tests fail: 13, 10 and 3.
:::

Now four bugs in the code of lessons 2 and 3, each again a single changed line.

**Bug D**, in `with_coordinate` (`gradient.rs`):

```rust
point[0] = value;
```

**Bug E**, in `norm` (`gradient.rs`):

```rust
vector.iter().map(|v| v * v).sum::<f64>()
```

**Bug F**, in `descent_step` (`descent.rs`):

```rust
*coordinate += learning_rate * partial;
```

**Bug G**, in `gradient_descent` (`descent.rs`):

```rust
if slope[0].abs() <= settings.tolerance {
```

Finally, **bug H** weakens the check in `check_point` (`gradient.rs`):

```rust
if index == 0 && !coordinate.is_finite() {
```

::: details Answers
**D. The wrong input is moved.** Every component is computed by moving input 0. Caught by 10 tests, among them `with_coordinate_changes_one_entry_of_a_copy`, `other_inputs_are_held_fixed` and `analytic_gradients_pass_a_gradient_check`. One-input tests cannot see it.

**E. The square root is missing.** `norm` returns the squared length. Caught by 4 tests: `norm_is_the_euclidean_length`, `a_rate_of_one_quarter_halves_x_every_step` (descent stops too early), `halving_the_step_reveals_the_order_of_accuracy` (the ratio is squared) and `rosenbrock_is_solved_with_patience`.

**F. Climbing instead of descending.** Caught by 9 tests, including `step_moves_against_the_gradient` and `small_rates_decrease_the_function_at_every_step`.

**G. Convergence looks at input 0 only.** Caught by just 2 tests, both about divergence (`far_above_the_limit_the_numbers_overflow` and `a_diverging_descent_breaks_the_numerical_gradient_first`), and indirectly: $x$ settles while $y$ is still exploding, so the run claims convergence. No test aims at this bug. A direct one starts with input 0 already at its minimum:

```rust
    #[test]
    fn convergence_looks_at_every_coordinate() {
        // x starts at its minimum; only y still has somewhere to go.
        let gradient = |p: &[f64]| Ok(vec![0.0, 2.0 * p[1]]);
        let report = gradient_descent(|p| p[1] * p[1], gradient, &[0.0, 1.0], settings(0.25));
        assert_eq!(report.unwrap().steps(), 21);
    }
```

With the correct code it passes. With bug G it fails, reporting 0 steps instead of 21.

**H. Later coordinates are not checked.** Caught by exactly 1 test, `names_the_non_finite_coordinate_even_when_it_is_not_first`. The code still returns an error, but blames the wrong input.

These counts were observed the same way, against the code of lesson 3, with a clean build for each bug, and again exclude doc tests.
:::

## 4. Explain the architectural decisions

16. Why is Deriva a Cargo workspace already, when one crate would do for now?
17. Why does the library return `Result` instead of NaN or panicking?
18. Why does the caller choose `h`, instead of the library picking a default?
19. Why is there no `thiserror`, `approx` or `proptest` dependency?
20. Why does the central difference compute `/ h * 0.5` instead of `/ (2.0 * h)`?

::: details What a good answer includes
16. Later crates (autograd, tensors, neural networks) will depend on `deriva-core`; starting as a workspace avoids moving files later ([decision 0001](/architecture/decisions#_0001-workspace-layout-and-initial-crate-set)).
17. NaN spreads silently, and a panic takes the decision away from the caller. `Result` forces the caller to handle failure and says why ([Rust Building Blocks §5](/course/theory/08-rust-building-blocks#_5-handling-failure-result-enum-and)).
18. Choosing $h$ is the central experiment of the module; a hidden default would hide the trade-off ([decision 0002](/architecture/decisions#_0002-numerical-differentiation-api)).
19. Each would save a little code, but none is needed yet, and every dependency must be justified (PRD §6.6).
20. `2.0 * h` overflows when $h$ is near `f64::MAX`. Where `2.0 * h` is finite, the two forms give identical results, with two exceptions: when the result is subnormal (halving then rounds a second time, so `5e-324 * 2 / 1.5` halved gives `0` where dividing by `3` gives `5e-324`), and when the division by `h` itself overflows, where the halved form is infinite (and reported as `NonFiniteResult`) although the true answer may be finite.
:::

And for the second half of Part I:

21. Why does `gradient.rs` call `central_difference` through a closure instead of containing its own formula?
22. Why does `central_gradient` take `&[f64]` and return `Vec<f64>`?
23. Why does `gradient_descent` receive the gradient as a function?
24. Why is divergence a `StopReason` rather than a `DescentError`?
25. Why does `descent_step` use `&mut [f64]`, and why does it panic where `gradient_descent` returns an error?

::: details What a good answer includes
21. A partial derivative *is* an ordinary derivative of a one-input slice. Reuse keeps the formula and its validation in one place, at the price of $2n$ evaluations and one allocation per evaluation ([design notes](/course/implementation/02-numerical-gradients#design-notes)).
22. A slice accepts arrays and vectors without copying and cannot be modified; the result is new, and its length is known only at run time.
23. So numerical, hand-written and (later) automatic gradients all work, without changing the optimizer.
24. It is a legitimate outcome of the experiment, worth returning with its history. Errors mean the request could not be carried out.
25. The old point is not needed, so it updates in place without allocating. Mismatched lengths in a direct call are a programming bug; a gradient *function* supplied by the caller can misbehave at run time, so that is reported.
:::

## Completion criteria

- [ ] You answered sections 1 and 4 before opening the answers, and can now fill any gaps from memory.
- [ ] Your `backward_difference` and `directional_derivative` pass your own tests and `scripts/check.sh`.
- [ ] You correctly predicted what each bug in section 3 does.

## Next {#next}

Continue to [What Is Automatic Differentiation?](/course/part-2/theory/01-what-is-automatic-differentiation).
