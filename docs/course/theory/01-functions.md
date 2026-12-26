---
track: theory
lesson: Part I · Theory lesson 1
prev:
  text: Start Here
  link: /course/
status: available
prerequisites: []
companions:
  - text: Numerical Derivatives in Rust
    link: /course/implementation/01-numerical-derivatives
---

# Understanding Functions

<LessonMeta />

Everything in deep learning is built from functions. A neural network is a function. The thing it is trained to make small, the *loss*, is a function. Derivatives, the subject of the next lesson, describe how functions change. This lesson makes sure the word "function" means one precise thing before we build on it.

## Learning objectives

By the end of this lesson you should be able to:

- Explain what a mathematical function is, in your own words.
- Read the notation $f(x)$, $f : A \to B$ and $y = f(x)$.
- Describe a function's domain, codomain and range, and explain why they matter.
- Read a function's graph and find $f(x)$ for a given $x$ on it.
- Explain how a mathematical function differs from a function in a program.
- Say where functions appear in deep learning.

## 1. The idea: a rule that turns each input into exactly one output

Picture a machine with one slot for input and one for output. You put a number in and a number comes out. The machine has two properties:

1. **It always gives an answer** for any input it accepts.
2. **It is consistent.** The same input always gives the same output.

That machine is a function.

::: info Definition — function
A **function** is a rule that assigns to **each** allowed input **exactly one** output.
:::

Some examples, with words first and symbols second:

| In words | In symbols | Input 3 gives |
| --- | --- | --- |
| "Square the number" | $f(x) = x^2$ | $9$ |
| "Double it, then add one" | $g(x) = 2x + 1$ | $7$ |
| "Convert °C to °F" | $F(c) = \tfrac{9}{5}c + 32$ | $37.4$ |
| "Always answer 5" | $k(x) = 5$ | $5$ |

The last example is still a function. Nothing requires the output to depend on the input; it only has to be exactly one value.

## 2. Reading the notation

Mathematical notation packs a lot into a few symbols. Here is each piece.

**$f(x) = x^2$** reads "$f$ of $x$ equals $x$ squared".

- $f$ is the **name** of the function. Any letter works: $g$, $h$, $L$ for a loss.
- $x$ is the **input**, also called the **argument** or **variable**. It is a placeholder: the rule is "whatever you put in, square it".
- $f(x)$ is the **output** for input $x$. The parentheses mean "apply $f$ to", not multiplication.

So $f(3) = 3^2 = 9$, and $f(-1.5) = 2.25$.

**$y = f(x)$** gives the output a name, $y$. You will see "$y$ as a function of $x$" a lot. It means the same thing.

**$f : \mathbb{R} \to \mathbb{R}$** reads "$f$ maps real numbers to real numbers". The symbol $\mathbb{R}$ stands for the **real numbers**: every number on the number line, including negatives, fractions and values like $\pi$. The arrow points from the kind of input to the kind of output. If you program, this is a type signature:

```rust
// Conceptual comparison only: Rust's f64 approximates ℝ, it is not ℝ.
fn f(x: f64) -> f64 {
    x * x
}
```

## 3. Domain, codomain and range

A function is not only its formula. It also says which inputs are allowed.

- The **domain** is the set of inputs the function accepts.
- The **codomain** is the set the outputs are declared to belong to (the right-hand side of the arrow).
- The **range** (also called the *image*) is the set of outputs that actually occur.

Example: $f(x) = x^2$ with $f : \mathbb{R} \to \mathbb{R}$.

- Domain: all real numbers. Any number can be squared.
- Codomain: all real numbers, because we declared it so.
- Range: only numbers $\ge 0$. A square is never negative.

Example: $s(x) = \sqrt{x}$, the square root.

- Domain: only $x \ge 0$. There is no real number whose square is $-4$.

Why this matters for us: a numerical method that evaluates $\sqrt{x}$ slightly to the left of $0$ steps outside the domain. In floating-point arithmetic the computer answers `NaN` ("not a number") instead of raising an alarm. The Rust implementation in this course checks for exactly this; see [the implementation lesson](/course/implementation/01-numerical-derivatives#validation).

## 4. Graphs: seeing a function

The **graph** of $f$ is the set of all points $(x, f(x))$, drawn on a plane. The horizontal position is the input and the vertical position is the output.

To read $f(a)$ from a graph: start at $a$ on the horizontal axis, move vertically to the curve, then read the height.

Try it below. Move the slider and watch the point slide along the curve. The readout shows $f(x)$, the height of the point.

<DerivativeExplorer reveal="function" initial-function="square" :functions="['square', 'cubic', 'sin', 'exp', 'sqrt']">
Only the curve and the selected point are shown here. Later lessons reveal more of this same picture.
</DerivativeExplorer>

Things to notice:

- With $f(x) = x^2$ the curve is symmetric: $f(-2) = f(2) = 4$. Two inputs can share an output. That is allowed.
- With $\sqrt{x}$ the curve starts at $x = 0$. There is nothing to the left, because those inputs are outside the domain.
- With $\sin(x)$ the outputs repeat forever but always stay between $-1$ and $1$. That interval is the range.

**The vertical line test.** Any vertical line crosses the graph of a function at most once. If some vertical line crossed twice, one input would have two outputs, and the rule would not be a function. A circle fails this test.

## 5. Functions in programs vs functions in mathematics

Programmers already use "function", but the word means something looser in code.

| A mathematical function | A program function can also… |
| --- | --- |
| Always gives the same output for the same input | Read a clock, a random number generator or a file, so the same call returns different results |
| Has no effects beyond producing its output | Print, write to disk or modify shared state ("side effects") |
| Is defined on its whole domain | Panic, loop forever, or return an error |

A program function that behaves like a mathematical one (same input, same output, no side effects) is called a **pure function**. Deriva's numerical methods take pure functions as input. In Rust we will pass them as **closures**: small anonymous functions written inline, such as `|x| x * x`. [Rust Building Blocks §2](/course/theory/08-rust-building-blocks#_2-closures-functions-you-write-inline) introduces closures properly.

## 6. Where functions appear in deep learning

You do not need to understand these yet. They are here so you can see why this lesson comes first.

- **A model is a function.** A network that classifies images maps pixel values to class scores. Training searches for the version of this function that makes good predictions.
- **A loss is a function.** It maps the model's parameters to a single number that measures how wrong the model is. Training makes this number small.
- **Activations are functions.** Simple functions such as $\max(0, x)$ are applied inside the network.
- **Composition builds networks.** A deep network is many simple functions applied one after another. That is *function composition*, the subject of [The Chain Rule](/course/theory/03-the-chain-rule#_1-function-composition).

Deep learning mostly uses functions with many inputs, not one. Everything in this lesson carries over. We start with one input because it can be drawn.

## Key ideas {#key-ideas}

- A function is a rule that assigns to each allowed input exactly one output. The output does not have to depend on the input.
- In $f(x)$, $f$ is the name, $x$ is the input, and the parentheses mean "apply $f$ to". $f : \mathbb{R} \to \mathbb{R}$ says which kind of input maps to which kind of output, like a type signature.
- The domain is the set of allowed inputs, the codomain is the declared set of outputs, and the range is the set of outputs that actually occur. Evaluating $\sqrt{x}$ slightly left of $0$, outside its domain, gives `NaN` in floating-point arithmetic.
- The graph of $f$ is the set of points $(x, f(x))$. Any vertical line crosses the graph of a function at most once.
- A program function that always gives the same output for the same input and has no side effects is a pure function. Deriva's numerical methods take pure functions, passed as closures.
- Models, losses and activations are all functions, and a deep network is many simple functions composed one after another.

## 7. Common misconceptions

- **"A function is a formula."** A formula is one way to describe a function. Tables, graphs and programs describe functions too. $|x|$ is often defined in two pieces: $x$ when $x \ge 0$, and $-x$ otherwise.
- **"Different inputs must give different outputs."** No. $x^2$ sends $2$ and $-2$ to $4$. Only the reverse is forbidden: one input with two outputs.
- **"$f(x)$ means $f$ times $x$."** In function notation the parentheses mean application.
- **"Every input is allowed."** Domains matter. Evaluating outside the domain is a real source of numerical bugs.
- **"`f64` is the real numbers."** A computer's `f64` stores a finite set of approximations. The next lesson and the implementation lesson show where this matters.

## Knowledge check

Try each question before opening the answer.

**Conceptual**

1. In your own words, what two conditions make a rule a function?
2. Why is $k(x) = 5$ a function, even though its output never changes?

::: details Answers
1. Every allowed input has an output, and each input has exactly one output.
2. Each input still gets exactly one output, which happens to be 5 every time. Nothing requires different inputs to give different outputs.
:::

**Mathematical**

3. For $g(x) = 2x + 1$, compute $g(0)$, $g(-2)$ and $g(0.5)$.
4. What is the domain of $h(x) = \sqrt{x - 1}$?
5. What is the range of $f(x) = x^2 + 3$?

::: details Answers
3. $g(0) = 1$, $g(-2) = -3$, $g(0.5) = 2$.
4. $x - 1 \ge 0$, so $x \ge 1$.
5. $x^2 \ge 0$, so $x^2 + 3 \ge 3$. The range is all numbers $\ge 3$.
:::

**Programming**

6. Is this Rust function a mathematical function of `x`? Why or why not?

```rust
fn noisy(x: f64) -> f64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos() as f64;
    x + t * 1e-12
}
```

::: details Answer
No. It reads the clock, so calling it twice with the same `x` can return different values. A numerical derivative of `noisy` would mostly measure clock changes, not how the output depends on `x`.
:::

**Investigation**

7. In the explorer above, choose $\sqrt{x}$ and drag $x$ to $0$. What happens to the readout? Now predict what `f64::sqrt(-0.0001)` returns in Rust. Check your prediction later in the implementation lesson.

## Completion criteria

You have finished this lesson when you can:

- [ ] Explain what a function is without using the word "formula".
- [ ] Read $f : \mathbb{R} \to \mathbb{R}$ and $y = f(x)$ aloud and say what each symbol means.
- [ ] Find the domain of $\sqrt{x}$ and explain why evaluating outside it is a problem for a computer.
- [ ] Read $f(a)$ off a graph.
- [ ] Explain what makes a program function "pure".

## Next

Continue to [Understanding Derivatives](/course/theory/02-derivatives). It asks how fast a function's output changes when its input changes.

New terms from this lesson: [function](/glossary/d-f#function), [input](/glossary/g-m#input), [output](/glossary/n-r#output), [domain](/glossary/d-f#domain), [codomain](/glossary/a-c#codomain), [range](/glossary/n-r#range), [real numbers](/glossary/n-r#real-numbers), [graph](/glossary/g-m#graph), [pure function](/glossary/n-r#pure-function), [NaN](/glossary/n-r#nan).
