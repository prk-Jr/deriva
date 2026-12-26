---
track: theory
lesson: Part I · Theory lesson 3
status: available
prerequisites:
  - text: Understanding Functions
    link: /course/theory/01-functions
  - text: Understanding Derivatives
    link: /course/theory/02-derivatives
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
  - text: Numerical Gradients
    link: /course/implementation/02-numerical-gradients
---

# The Chain Rule

<LessonMeta />

You can now find the slope of $x^2$ or $\sin x$. A neural network is neither: it is hundreds of small functions, each fed the output of the one before. The **chain rule** says how to get the slope of such a pipeline from the slopes of its pieces. Backpropagation, which Part II builds, is this one rule applied over and over.

## Learning objectives

By the end of this lesson you should be able to:

- Read and evaluate a composition such as $f(g(x))$, and split an expression into inner and outer functions.
- Explain in words why rates of change multiply.
- State the chain rule in prime notation and in Leibniz notation, and say where each piece is evaluated.
- Differentiate compositions of two, three or more functions, showing every intermediate value.
- Use the sum and product rules, and explain why paths add.
- Explain why the chain rule is the engine of backpropagation.

## 1. Function composition

Feeding one function's output into another is called **composition**. Let

$$
g(x) = 3x + 1 \qquad f(u) = u^2
$$

Start with $x = 2$. First $g$: $g(2) = 7$. Then $f$: $f(7) = 49$. The combined function is

$$
f(g(x)) = (3x + 1)^2
$$

Read $f(g(x))$ as "f of g of x". It is also written $(f \circ g)(x)$, where the small circle $\circ$ reads "composed with". $g$ runs first, so it is the **inner** function; $f$ runs last and is the **outer** function. The name $u = g(x)$ for the value passed between them is an **intermediate value**.

```text
x = 2 ──[ g: 3x + 1 ]──▶ u = 7 ──[ f: u² ]──▶ y = 49
```

As a programmer you compose functions all the time: `f(g(x))` is exactly this, and a Unix pipeline is a composition written left to right.

**Order matters.** $f(g(2)) = 49$, but $g(f(2)) = 3 \cdot 4 + 1 = 13$.

**Domains must fit.** $f(g(x))$ is defined only where $g(x)$ lands inside $f$'s [domain](/course/theory/01-functions#_3-domain-codomain-and-range). With $f(u) = \sqrt{u}$ and $g(x) = x - 5$, the composition needs $x \ge 5$.

### Taking a composition apart

Differentiating requires the opposite skill. Ask: *if I evaluated this on a calculator, what would I do last?* That last action is the outer function.

| Expression | Inner $u = g(x)$ | Outer $f(u)$ |
| --- | --- | --- |
| $(3x + 1)^2$ | $3x + 1$ | $u^2$ |
| $\sin(x^2)$ | $x^2$ | $\sin u$ |
| $(\sin x)^2$ | $\sin x$ | $u^2$ |
| $e^{-x^2}$ | $-x^2$ | $e^u$ |

Rows two and three use the same pieces in opposite orders. They are different functions with different derivatives.

## 2. Why rates multiply {#why-rates-multiply}

Imagine three meshed gears. When gear A turns once, gear B turns 3 times. When B turns once, C turns 2 times. Turn A once and C turns $2 \times 3 = 6$ times. The rates **multiply**; adding them would give 5, which is wrong.

A derivative is a rate of exactly this kind. If $g'(x) = 3$, a small nudge $\Delta x$ to the input becomes a nudge of about $3\,\Delta x$ to $u$. ($\Delta$, the Greek capital delta, means "a small change in".) If $f'(u) = 14$, that nudge to $u$ becomes a nudge of about $14 \times 3\,\Delta x = 42\,\Delta x$ to $y$. Try it on $(3x + 1)^2$ at $x = 2$ with $\Delta x = 0.01$:

| Quantity | Before | After | Change | Change divided by the previous change |
| --- | --- | --- | --- | --- |
| $x$ | $2$ | $2.01$ | $0.01$ | |
| $u = 3x + 1$ | $7$ | $7.03$ | $0.03$ | $3$ |
| $y = u^2$ | $49$ | $49.4209$ | $0.4209$ | $14.03$ |

The overall ratio is $0.4209 / 0.01 = 42.09 = 14.03 \times 3$. As $\Delta x$ shrinks, $14.03$ becomes $14 = 2u$ and the product becomes $42$.

## 3. The chain rule {#chain-rule-statement}

::: info Definition — chain rule
If $g$ is differentiable at $x$ and $f$ is differentiable at $g(x)$, then $y = f(g(x))$ is differentiable at $x$, and

$$
\frac{d}{dx}\, f(g(x)) = f'(g(x)) \cdot g'(x)
$$
:::

In words: *the derivative of the outside, evaluated at the inside, times the derivative of the inside.*

- $g'(x)$ is the slope of the inner function **at $x$**.
- $f'(g(x))$ is the slope of the outer function **at $u = g(x)$**, not at $x$. That is the point where the outer function is actually working.

Each factor is called a **local derivative**: the slope of one piece, at the value flowing into that piece, knowing nothing about the rest of the pipeline.

### Leibniz notation

With $u = g(x)$ and $y = f(u)$, the same rule reads

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

This notation is due to Gottfried Leibniz. It names the variables involved, so it extends to long chains without nesting parentheses. It also looks as if the $du$ cancels. That is a good memory aid, but [a derivative is not a fraction](/course/theory/02-derivatives#other-notations). The rule is a theorem, not cancellation.

### Where the rule comes from

Write the average rate of change, and multiply and divide by the change in $u$:

$$
\frac{f(g(x+h)) - f(g(x))}{h} = \frac{f(g(x+h)) - f(g(x))}{g(x+h) - g(x)} \cdot \frac{g(x+h) - g(x)}{h}
$$

These *are* ordinary fractions, so this step really is cancellation. As $h \to 0$, the second fraction approaches $g'(x)$. The inner change $g(x+h) - g(x)$ also approaches $0$, so the first fraction approaches $f'(g(x))$.

This argument has one gap. If $g(x+h) = g(x)$ for some arbitrarily small $h$, it divides by zero (a constant $g$ does so for every $h$). A full proof handles that case separately, and the rule still holds.

## 4. Worked examples {#worked-examples}

The recipe is always: name the intermediates, compute values forward, write the local derivatives, multiply.

**Example 1.** $y = (3x + 1)^2$ at $x = 2$.

| Aspect | Value | Local derivative | At this point |
| --- | --- | --- | --- |
| $u = 3x + 1$ | $7$ | $\frac{du}{dx} = 3$ | $3$ |
| $y = u^2$ | $49$ | $\frac{dy}{du} = 2u$ | $14$ |

$\frac{dy}{dx} = 14 \cdot 3 = 42$. Check without the rule: $(3x+1)^2 = 9x^2 + 6x + 1$, whose derivative $18x + 6$ is $42$ at $x = 2$.

**Example 2.** $y = \sin(x^2)$. Let $u = x^2$. Then $\frac{dy}{dx} = \cos(u) \cdot 2x = 2x\cos(x^2)$. At $x = 1$ that is $2\cos 1 \approx 1.0806046$. The lesson 1 library agrees: `central_difference(|x| (x * x).sin(), 1.0, 1e-5)` returns `1.0806046114975043`.

**Example 3.** $y = e^{-x^2}$. Let $u = -x^2$. Then $\frac{dy}{dx} = e^u \cdot (-2x) = -2x\,e^{-x^2}$.

**Example 4, three links.** $y = \sin\big((3x+1)^2\big)$. Let $u = 3x + 1$, $v = u^2$, $y = \sin v$:

$$
\frac{dy}{dx} = \frac{dy}{dv} \cdot \frac{dv}{du} \cdot \frac{du}{dx} = \cos(v) \cdot 2u \cdot 3 = 6(3x+1)\cos\big((3x+1)^2\big)
$$

A chain of any length is one product with one factor per link.

## 5. Sums, products, and paths that meet {#sums-and-products}

Two companion rules cover expressions that use $x$ more than once. Here $a(x)$ and $b(x)$ are any two differentiable functions.

| Rule | Statement |
| --- | --- |
| Constant multiple | $(c\,a)' = c\,a'$ |
| Sum rule | $(a + b)' = a' + b'$ |
| Product rule | $(a\,b)' = a'\,b + a\,b'$ |
| Power rule | $(x^n)' = n\,x^{n-1}$ for a positive whole number $n$ |

**Why the product rule has two terms.** Picture a rectangle with sides $a$ and $b$. Nudge $x$, and the sides grow by $\Delta a$ and $\Delta b$. The area grows by a strip $\Delta a \cdot b$, a strip $a \cdot \Delta b$, and a tiny corner $\Delta a \cdot \Delta b$. Divide by $\Delta x$ and shrink it: the corner vanishes and the two strips remain.

**Where the power rule comes from.** Repeat the product rule: $(x^2)' = 1 \cdot x + x \cdot 1 = 2x$, then $(x^3)' = (x^2 \cdot x)' = 2x \cdot x + x^2 \cdot 1 = 3x^2$, and so on.

**Division** needs no new rule: $\frac{a}{b} = a \cdot b^{-1}$. Since $(1/u)' = -1/u^2$, the chain rule gives $(b^{-1})' = -\frac{b'}{b^2}$, and the product rule gives $\left(\frac{a}{b}\right)' = \frac{a'b - ab'}{b^2}$ where $b \ne 0$.

The sum and product rules share a pattern. When $x$ reaches the output along several routes, each route contributes, and **contributions add**:

> Multiply along a path. Add across paths.

Take $y = u \cdot v$ with $u = x^2$ and $v = x + 1$, at $x = 2$, so $u = 4$, $v = 3$ and $y = 12$. The route through $u$ contributes $v \cdot 2x = 3 \cdot 4 = 12$. The route through $v$ contributes $u \cdot 1 = 4$. Together: $16$. Check: $y = x^3 + x^2$, and $3x^2 + 2x = 16$ at $x = 2$.

[Partial Derivatives §6](/course/theory/04-partial-derivatives#many-paths) makes "add across paths" precise.

## 6. Why this is the engine of backpropagation {#engine}

A network's output comes from layers applied in sequence, and training needs the slope of the final error with respect to each number inside it. Reuse example 4 and read the product from the output end:

```text
forward:   x ──▶ u = 3x+1 ──▶ v = u² ──▶ y = sin v
local:          du/dx = 3    dv/du = 2u    dy/dv = cos v

backward:  dy/dv = cos v
           dy/du = dy/dv · 2u
           dy/dx = dy/du · 3
```

Four properties make this powerful:

1. **Each piece only needs its local derivative.** To add an operation to an engine, you supply its value and its local slope. Nothing else changes.
2. **Every intermediate slope comes for free.** On the way to $\frac{dy}{dx}$ we computed $\frac{dy}{dv}$ and $\frac{dy}{du}$. Each step reuses the one before.
3. **Forward values are needed again.** $2u$ and $\cos v$ use values from the forward pass, so an engine must keep them. That is why training uses more memory than prediction.
4. **No step size.** The product uses exact local derivatives, so there is no $h$ and no truncation error. Rounding error remains.

Computing slopes from the output backward is called **backpropagation**. Part II, Automatic Differentiation, builds it. You can step through it now in the [Backpropagation Animator](/visual-lab/backpropagation-animator).

### When chains misbehave

Products of many numbers drift. With fifty links whose local derivatives are each $0.5$, the product is $0.5^{50} \approx 8.9 \times 10^{-16}$: the first link's effect has practically vanished. With fifty links of $1.5$ it is about $6.4 \times 10^8$. These are the **vanishing** and **exploding gradient** problems, and they follow directly from the chain rule being a product.

## 7. What the Rust implementation will use {#rust}

Composition of two Rust functions is a closure that captures both:

```rust
// Illustration
fn compose(f: impl Fn(f64) -> f64, g: impl Fn(f64) -> f64) -> impl Fn(f64) -> f64 {
    move |x| f(g(x))
}

let square_of_line = compose(|u| u * u, |x| 3.0 * x + 1.0);
square_of_line(2.0);            // 49.0
```

- **`impl Fn` in return position** means "some closure type the compiler knows and you need not name". Closure types have no name you could write.
- **`move`** makes the closure own `f` and `g` instead of borrowing them. Without it the closure would refer to variables that disappear when `compose` returns, and the compiler rejects it.
- **Alternative:** return `Box<dyn Fn(f64) -> f64>`. That is needed when the choice of function is made at run time, and costs a heap allocation and an indirect call ([Rust Building Blocks §4](/course/theory/08-rust-building-blocks#the-alternative-trait-objects-dyn-fn)).

The numerical-gradient lesson builds a one-input closure around a many-input function. That is composition too.

## Key ideas {#key-ideas}

- Composition feeds one function's output into another. In $f(g(x))$, $g$ is the inner function and runs first; $f$ is the outer function and runs last.
- Rates of change multiply: a nudge scaled by $g'(x)$ is scaled again by $f'(u)$.
- The chain rule is $\frac{d}{dx}\, f(g(x)) = f'(g(x)) \cdot g'(x)$, or $\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$. Each local derivative is evaluated at the value flowing into its own piece.
- A chain of any length is one product with one factor per link.
- When $x$ reaches the output along several routes, multiply along a path and add across paths. The sum and product rules follow this pattern.
- Backpropagation applies the chain rule from the output backward: each piece needs only its local derivative, every intermediate slope is reused, and forward values must be kept.

## Common misconceptions

- **"$(f(g(x)))' = f'(g'(x))$."** The outer derivative is evaluated at the inner *value* $g(x)$, then multiplied by the inner slope.
- **"Evaluate every local derivative at $x$."** Each is evaluated at the value flowing into its own piece.
- **"$(ab)' = a'b'$."** With $a = b = x$ that would make $(x^2)' = 1$. The product rule gives $2x$.
- **"The $du$ cancels."** It is a memory aid. The actual justification is the limit argument in §3.
- **"Backpropagation is a different kind of calculus."** It is this rule, evaluated in an efficient order.

## Knowledge check

**Conceptual**

1. Why do the rates in a chain multiply rather than add?
2. In $\sin(x^2)$ at $x = 3$, at what input is the cosine evaluated?
3. Why does backpropagation need to keep values from the forward pass?

::: details Answers
1. Each link scales the change it receives. Scaling by $3$ and then by $14$ scales by $42$.
2. At $x^2 = 9$, the value flowing into the sine.
3. Local derivatives such as $2u$ or $\cos v$ depend on the values that flowed in.
:::

**Mathematical**

4. Differentiate $(5x - 2)^3$ and evaluate it at $x = 1$.
5. Differentiate $(\sin x)^2$ and compare it with the derivative of $\sin(x^2)$.
6. Differentiate $x^2 e^{3x}$.
7. Find the derivative of $\sqrt{1 + x^2}$, using $(\sqrt u)' = \frac{1}{2\sqrt u}$.

::: details Answers
4. $3(5x-2)^2 \cdot 5 = 15(5x-2)^2$. At $x = 1$: $15 \cdot 9 = 135$.
5. $2 \sin x \cos x$, against $2x\cos(x^2)$. The order of composition matters.
6. Product rule, with the chain rule for $e^{3x}$: $2x\,e^{3x} + 3x^2 e^{3x}$.
7. $\frac{1}{2\sqrt{1+x^2}} \cdot 2x = \frac{x}{\sqrt{1 + x^2}}$.
:::

**Programming**

8. Write `chain(x)` that returns the value **and** the derivative of $(3x + 1)^2$, by computing forward values and then multiplying local derivatives. Do not expand the square.

::: details Answer
```rust
fn chain(x: f64) -> (f64, f64) {
    let u = 3.0 * x + 1.0;       // forward
    let y = u * u;
    let dy_du = 2.0 * u;         // local derivatives
    let du_dx = 3.0;
    (y, dy_du * du_dx)           // chain(2.0) is (49.0, 42.0)
}
```
:::

**Investigation**

9. Compare `chain` with `central_difference` on the same function for $h = 10^{-1}$ down to $10^{-10}$. Which one has an error that depends on $h$, and why?

## Completion criteria

You have finished this lesson when you can:

- [ ] Split an expression into inner and outer functions.
- [ ] State the chain rule in both notations and say where each factor is evaluated.
- [ ] Differentiate a three-link chain, writing every intermediate value.
- [ ] Derive the product rule from the rectangle picture.
- [ ] Explain "multiply along a path, add across paths".
- [ ] Explain, without notes, why the chain rule makes backpropagation possible.

## Next

Continue to [Partial Derivatives](/course/theory/04-partial-derivatives), which extends derivatives to functions with more than one input.

New terms from this lesson: [function composition](/glossary/d-f#function-composition), [intermediate value](/glossary/g-m#intermediate-value), [chain rule](/glossary/a-c#chain-rule), [Leibniz notation](/glossary/g-m#leibniz-notation), [local derivative](/glossary/g-m#local-derivative), [product rule](/glossary/n-r#product-rule), [vanishing gradient](/glossary/s-z#vanishing-gradient), [exploding gradient](/glossary/d-f#exploding-gradient).
