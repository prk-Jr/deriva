---
track: theory
lesson: Part II · Theory lesson 1
status: available
prerequisites:
  - text: "Understanding Derivatives"
    link: /course/theory/02-derivatives
  - text: "Rust Building Blocks"
    link: /course/theory/08-rust-building-blocks
companions:
  - text: "Building a Scalar Value"
    link: /course/part-2/implementation/01-building-a-scalar-value
  - text: "Implementing Backward Propagation"
    link: /course/part-2/implementation/05-implementing-backward-propagation
---

# What Is Automatic Differentiation?

<LessonMeta />

A neural network is a program: numbers go in, arithmetic happens, one number (the *loss*, which measures how wrong the network is) comes out. Training needs the derivative of that one number with respect to every adjustable number inside. This part builds the machine that produces those derivatives, for any program made of simple operations, without anyone deriving a formula by hand.

## Learning objectives

By the end of this lesson you should be able to:

- Say what automatic differentiation is, and why it has that name.
- Break a formula into primitive operations and write its evaluation trace.
- Explain why knowing the derivatives of a few operations is enough.
- Name the two modes and say what each computes in one sweep.
- Say what "exact up to rounding" does and does not promise.

## 1. The problem

Take $d = ab + a$ at $a = 2$, $b = 3$. Then $d = 8$. Two questions matter: if $a$ changes slightly, how much does $d$ change? And if $b$ does?

With several inputs, "the derivative" has to say *which* input moves while the others stay fixed. That is a **partial derivative**, written with a rounded d:

$$
\frac{\partial d}{\partial a} \quad \text{("partial d, partial a")}
$$

It is the ordinary derivative of [Understanding Derivatives §4](/course/theory/02-derivatives#_4-the-derivative) with every other input treated as a constant. Here $\frac{\partial d}{\partial a} = b + 1 = 4$ and $\frac{\partial d}{\partial b} = a = 2$. The list of all partial derivatives of one output, here $(4, 2)$, is its **gradient**. ([Partial Derivatives](/course/theory/04-partial-derivatives) and [Gradients](/course/theory/05-gradients) treat both in full.)

For two inputs you can do this by hand. A network has thousands or billions.

## 2. The observation that solves it

For the trace below, we represent $ab + a$ as two elementary operations. Each is simple enough to differentiate on sight:

| Step | Operation | Value | Derivatives of this step alone |
| --- | --- | --- | --- |
| $v_1$ | $a$ | $2$ | input |
| $v_2$ | $b$ | $3$ | input |
| $v_3$ | $v_1 \times v_2$ | $6$ | $\frac{\partial v_3}{\partial v_1} = v_2 = 3$, $\frac{\partial v_3}{\partial v_2} = v_1 = 2$ |
| $v_4$ | $v_3 + v_1$ | $8$ | $\frac{\partial v_4}{\partial v_3} = 1$, $\frac{\partial v_4}{\partial v_1} = 1$ |

This table is an **evaluation trace**, also called a *Wengert list*. [R. E. Wengert’s 1964 paper](https://www.cs.princeton.edu/courses/archive/fall19/cos597C/files/wengert1964.pdf#page=1) shows how to decompose the function into elementary steps and differentiate those steps. The subscripts just number the steps.

However long the program, it is built from a small menu of primitives: $+$, $-$, $\times$, $\div$, powers, $\exp$, $\log$, $\tanh$ and a few more. If we know the derivative of each item on the menu, only one thing is missing: a rule for **combining** them.

## 3. The rule that combines them {#chain-rule-recap}

That rule is the **chain rule** ([Part I](/course/theory/03-the-chain-rule)). If $y$ depends on $u$ and $u$ depends on $x$:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

Read it as rates multiplying. If $u$ moves 3 times as fast as $x$, and $y$ moves 2 times as fast as $u$, then $y$ moves 6 times as fast as $x$.

When $x$ reaches $y$ along **several** routes, multiply along each route and **add the routes**. In our example $a$ reaches $d$ twice:

$$
\frac{\partial d}{\partial a} = \underbrace{1 \times 3}_{\text{through } v_3} + \underbrace{1}_{\text{directly}} = 4
$$

[The Chain Rule in Computational Graphs](/course/part-2/theory/06-the-chain-rule-in-computational-graphs) explains why the routes add.

::: info Definition — automatic differentiation
**Automatic differentiation** (AD, or *autodiff*) computes derivatives of a program by applying the chain rule to the elementary operations the program performs, using numbers rather than formulas.
:::

**Why the name.** *Automatic* because it is mechanical: no insight about the formula is needed. This course calls a program that computes gradients this way an **autograd engine**.

## 4. Two directions

Multiplication can be grouped from either end, which gives two modes:

- **Forward mode** starts at one input and carries "how fast does this move when that input moves?" along with each value. One sweep answers for **one input** and all outputs. ([Forward-Mode Differentiation](/course/part-2/theory/04-forward-mode-differentiation))
- **Reverse mode** starts at one output and carries "how strongly does the output react to this?" backwards. One sweep answers for **one output** and all inputs. ([Reverse-Mode Differentiation](/course/part-2/theory/05-reverse-mode-differentiation))

Deep learning has one output and very many inputs, so it uses reverse mode. That single sentence explains most of this part.

## 5. What "exact" means {#exactness}

Finite differences approximate a limit with a step $h$, so they carry truncation error even with perfect arithmetic ([Floating-Point Precision §2](/course/theory/07-floating-point-precision#_2-why-the-best-step-is-where-it-is)). AD has no $h$. It evaluates true derivative formulas, so its only error is floating-point rounding. We call that **exact up to rounding**.

Rounding can still matter. Our engine computes the derivative of $\tanh x$ as $1 - \tanh^2 x$. At $x = 20$, $\tanh x$ rounds to exactly $1.0$ and the engine reports $0$, while the true derivative is tiny but positive. [Experiment 3](/course/part-2/practice/experiments) measures this.

## 6. Relation to what you know, and where it is used

Part I gave you derivatives and a numerical way to estimate them. AD replaces the estimate. The old method keeps a vital job: checking the new one, which is called **gradient checking**.

Every mainstream deep-learning framework has an AD engine at its core. The same technique appears wherever derivatives of programs are needed, such as optimisation, physical simulation and probabilistic modelling.

## Key ideas {#key-ideas}

- A partial derivative is the ordinary derivative with every other input treated as a constant. The list of all partial derivatives of one output is its gradient.
- However long a program is, it is built from a small menu of primitive operations. Its evaluation trace lists each step, and each is simple enough to differentiate on sight.
- The chain rule combines the local derivatives: multiply along each route, and add the routes when an input reaches the output more than once.
- Automatic differentiation computes derivatives of a program by applying the chain rule to the elementary operations it performs, using numbers rather than formulas.
- Forward mode answers for one input and all outputs in one sweep; reverse mode answers for one output and all inputs. Deep learning has one output and very many inputs, so it uses reverse mode.
- AD has no step $h$, so it has no truncation error. Its only error is floating-point rounding: it is exact up to rounding.

## Common misconceptions

- **"AD is finite differences done carefully."** There is no step size anywhere in AD.
- **"AD manipulates formulas."** It carries numbers. It never builds the expression $b + 1$; it computes $4$.
- **"AD needs a formula, so loops and `if`s are a problem."** It differentiates the operations that actually ran. A loop is just more operations. (It does mean the result describes the branch that was taken.)
- **"Exact means no error."** It means no truncation error.

## Knowledge check

**Conceptual**

1. Why is a small menu of known derivatives enough for arbitrarily long programs?
2. Which mode suits a function with 3 inputs and 1000 outputs?

::: details Answers
1. Every program is a sequence of primitives, and the chain rule combines their derivatives without needing to know anything about the whole.
2. Forward mode: 3 sweeps, instead of 1000 reverse sweeps.
:::

**Mathematical**

3. Write the evaluation trace of $y = (a + b) \times b$ at $a = 1$, $b = 4$, with each step's derivatives. Then find $\frac{\partial y}{\partial b}$ by adding routes.

::: details Answer
$v_3 = a + b = 5$ (derivatives $1$, $1$). $y = v_3 \times b = 20$ (derivatives $4$ with respect to $v_3$, $5$ with respect to $b$). Routes from $b$: through $v_3$, $4 \times 1 = 4$; directly, $5$. Sum: $9$.
:::

**Programming**

4. List the primitive operations performed by `(x * x + 1.0).tanh() / x`.

::: details Answer
Multiply, add, tanh, divide: four operation steps, plus leaves for `x` and `1.0`.
:::

**Investigation**

5. Open any function you have written that does arithmetic. Count its primitive operations for one particular input. Does the count depend on the input? What would AD differentiate?

## Completion criteria

- [ ] I can define automatic differentiation without using the word "formula".
- [ ] I can write an evaluation trace for a small expression.
- [ ] I can combine local derivatives along several routes.
- [ ] I can say why deep learning uses reverse mode.

## Next

Continue to [Numerical vs Symbolic vs Automatic Differentiation](/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation).

New terms from this lesson: [Automatic differentiation](/glossary/a-c#automatic-differentiation), [Evaluation trace](/glossary/d-f#evaluation-trace), [Primitive operation](/glossary/n-r#primitive-operation), [Forward mode](/glossary/d-f#forward-mode), [Reverse mode](/glossary/n-r#reverse-mode), [Gradient checking](/glossary/g-m#gradient-checking).
