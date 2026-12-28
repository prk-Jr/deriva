---
track: theory
lesson: Part IV · Theory lesson 4
status: available
prerequisites:
  - text: Activation Functions
    link: /course/part-4/theory/03-activation-functions
companions:
  - text: Multilayer Perceptron
    link: /course/part-4/implementation/03-multilayer-perceptron
---

# Layers and Networks

<LessonMeta />

A layer turns one batch-shaped signal into another. A network composes layers: one layer's output becomes the next layer's input. This lets us describe an architecture without reimplementing the tensor operations or the chain rule.

## Learning objectives

- Distinguish input, hidden and output layers, width and depth.
- Explain why consecutive affine layers collapse into one affine layer.
- Read a multilayer perceptron's shapes and parameter count.
- Explain `Layer`, `Box<dyn Layer>`, shared parameter handles and temporary graphs.

## 1. Name the pieces {#architecture}

A **layer** is a reusable transformation. A dense layer applies an affine map. An activation layer applies a nonlinearity and, for our fixed activations, owns no parameters. A **hidden layer** is internal: its output is neither the original input nor the final model output. Its units become learned features for the next layer.

A **feedforward network** moves a signal from inputs toward outputs without a feedback loop in that computation. A **multilayer perceptron**, or **MLP**, is a feedforward network built from dense affine maps separated by nonlinear activations. "Perceptron" here names that family; it does not mean we train a discrete threshold function with the original perceptron learning rule.

**Width** is the number of units in a layer. **Depth** counts stages; conventions differ about whether activations or the input count as layers. State the architecture explicitly rather than relying on a depth number alone.

## 2. Composition adds expressiveness only with nonlinearities {#composition}

For row-vector input $x$, let $W_1,b_1$ be the first layer's weights and bias and $W_2,b_2$ the second layer's. Without an intervening activation,

$$ (xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2).$$

The combined weight is $W_1W_2$ and combined bias is $b_1W_2+b_2$. It is still one affine function. More matrix multiplications do not change that fact.

With an activation $\phi$ between them, the network is

$$h=\phi(xW_1+b_1),\qquad z=hW_2+b_2.$$

$h$ is the hidden activation vector; $z$ is the final score vector. A nonlinear $\phi$ prevents the same general collapse. This does not prove any given width can solve any task, nor that gradient descent will find suitable parameters.

## 3. XOR makes the need concrete {#xor}

**Exclusive OR**, **XOR**, returns class 1 when two binary inputs differ and class 0 when they match:

| Inputs | Class |
| --- | --- |
| $(0,0)$ | 0 |
| $(0,1)$ | 1 |
| $(1,0)$ | 1 |
| $(1,1)$ | 0 |

One affine score with a threshold cannot separate these diagonal pairs. Absorb the threshold into $c$ and write the score as $ax_1+bx_2+c$. If a zero score counts as class 0, the class-1 cases require $a+c>0$ and $b+c>0$, so $a+b+2c>0$. The class-0 cases require $c\le0$ and $a+b+c\le0$, so their sum gives $a+b+2c\le0$. If zero counts as class 1, reverse which pair of inequalities is strict and the contradiction still holds.

A hidden nonlinear layer can create different intermediate features for the corners. The [XOR implementation](../implementation/07-xor-experiment) tests learning such a mapping. Learning these four points is a correctness demonstration, not evidence about generalization to a large unseen dataset.

## 4. Read the architecture as shapes {#shape-trace}

For an MLP described by widths $[2,8,2]$, a batch of $B$ examples passes through:

| Stage | Parameter shapes | Output shape |
| --- | --- | --- |
| Input | none | $[B,2]$ |
| First affine map | $[2,8]$ weights, $[8]$ bias | $[B,8]$ |
| Tanh | none | $[B,8]$ |
| Final affine map | $[8,2]$ weights, $[2]$ bias | $[B,2]$ logits |

There are $(2\cdot8+8)+(8\cdot2+2)=42$ adjustable numbers. The final layer has no tanh or sigmoid because the classification loss accepts unrestricted logits. For regression, the final width and loss would be chosen for the target instead.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="mlp-shapes" viewBox="0 0 340 344" role="img" aria-labelledby="mlp-shapes-title mlp-shapes-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="mlp-shapes-title">The MLP with widths 2, 8, 2: layers, shapes and parameter counts</title>
    <desc id="mlp-shapes-desc">An MLP with widths 2, 8, 2. Two input units connect to all eight hidden units through weights of shape 2 by 8 and a bias of shape 8: 24 numbers. The hidden units apply tanh. All eight connect to two output units through weights 8 by 2 and bias 2: 18 numbers. A batch of B examples has shape B by 2, then B by 8, then B by 2 logits, with no activation after the last layer. Total 42 parameters.</desc>
    <path d="M60 121L160 56" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 82" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 108" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 134" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 160" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 186" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 212" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 121L160 238" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 56" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 82" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 108" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 134" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 160" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 186" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 212" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M60 173L160 238" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 56L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 56L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 82L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 82L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 108L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 108L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 134L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 134L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 160L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 160L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 186L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 186L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 212L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 212L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 238L280 121" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <path d="M180 238L280 173" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4" />
    <circle cx="50" cy="121" r="10" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="50" cy="173" r="10" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="56" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="82" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="108" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="134" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="160" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="186" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="212" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="170" cy="238" r="10" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="290" cy="121" r="10" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <circle cx="290" cy="173" r="10" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <text x="110" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">W₁ [2, 8], b₁ [8]</text>
    <text x="110" y="36" text-anchor="middle" font-size="12" fill="currentColor">24 numbers</text>
    <text x="230" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">W₂ [8, 2], b₂ [2]</text>
    <text x="230" y="36" text-anchor="middle" font-size="12" fill="currentColor">18 numbers</text>
    <text x="50" y="270" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">input</text>
    <text x="50" y="288" text-anchor="middle" font-size="13" fill="currentColor">[B, 2]</text>
    <text x="170" y="270" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">hidden</text>
    <text x="170" y="288" text-anchor="middle" font-size="13" fill="currentColor">[B, 8]</text>
    <text x="170" y="306" text-anchor="middle" font-size="12" fill="currentColor">tanh</text>
    <text x="290" y="270" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">logits</text>
    <text x="290" y="288" text-anchor="middle" font-size="13" fill="currentColor">[B, 2]</text>
    <text x="290" y="306" text-anchor="middle" font-size="12" fill="currentColor">no activation</text>
    <text x="170" y="334" text-anchor="middle" font-size="13" fill="currentColor">(2·8 + 8) + (8·2 + 2) = 42 parameters</text>
  </svg>
  <figcaption>Every line is one weight. A batch moves through the shapes below each column; the last layer leaves its logits unrestricted for the loss.</figcaption>
</figure>

`Sequential::mlp` inserts the configured activation between affine maps, never after the last one. `forward_all` preserves a handle to every intermediate result for inspection; ordinary `forward` only returns the last result. Keeping intermediate handles keeps their associated graphs alive, so inspection also has a storage cost.

## 5. Rust: one interface, different layer types {#rust-layers}

The `Layer` **trait** specifies shared behavior: `forward`, `parameters` and `describe`. A default `parameter_count` method totals the lengths of the returned parameter tensors. A trait gives an interface without requiring inheritance.

The [Rust Book's trait-object explanation](https://doc.rust-lang.org/book/ch18-02-trait-objects.html) describes how a pointer to `dyn Trait` can select implementations at runtime. Here `Vec<Box<dyn Layer>>` owns a heterogeneous sequence: an affine layer and an activation have different concrete types, but both satisfy `Layer`.

Read the type inside out:

- `dyn Layer` means an implementation of `Layer` chosen at runtime. Its concrete size can vary.
- `Box` owns a heap allocation and gives a pointer with a known size. It releases the owned layer when dropped.
- `Vec` owns the ordered list of those boxes.

Calling a trait-object method uses **dynamic dispatch**, choosing the implementation through a method table. There is pointer indirection and usually one allocation per boxed layer; that is acceptable for this teaching model, without a performance claim. An `enum` could represent a fixed set of layer kinds with `match`; adding a custom kind would require editing the enum. A generic sequence of one concrete type is simpler when all elements are alike, but cannot directly store both affine and activation types in the same `Vec`.

A trait used behind `dyn` must be **dyn-compatible**, historically called object-safe. Our methods use pointer receivers such as `&self`, have no method type parameters, and return concrete sized types (`Var`, `Vec<Var>`, `String` or `usize`). This permits calling them without knowing the implementation type. A generic method that accepted an arbitrary caller-chosen type would make `Layer` no longer dyn-compatible. Marking that method `where Self: Sized` keeps the trait dyn-compatible, but the method then cannot be called through `dyn Layer` at all.

The activation choices themselves form an `enum`: `Identity`, `Relu`, `LeakyRelu(slope)`, `Tanh`, `Sigmoid`. This is a small fixed set of scalar rules, so a `match` is clear. An enum and a trait object solve different levels of the design.

## 6. Ownership is not the graph {#ownership}

A `Sequential` owns its layer objects through boxes. Its affine layers hold `Var` handles to trainable leaves. The optimizer holds cloned handles to those same leaves. `Rc` sharing is single-threaded; introducing `Box` does not make autograd thread-safe.

Each forward call allocates a fresh graph of intermediate operations. Dropping an old output and loss lets that temporary graph be released when no handles still retain it. The parameters remain alive because the layer and optimizer still own handles. No forward graph should be kept in a history vector just to record a scalar training loss; store its `f64` value instead.

Parameter lists in this bounded implementation must contain distinct leaves. A user-written network that lists a tied parameter twice would update it twice and give it separate optimizer state. Tied weights need explicit identity deduplication and are outside this part's layer contract. Positive input and output widths are required; tensor counts are checked before allocation.

## 7. Inspect the hidden representation {#inspection}

In the [Neural Network Playground](/visual-lab/neural-network-playground), pause before training and identify the two input coordinates, hidden units and final probability. The playground uses one sigmoid output; the Rust XOR model uses two logits and a softmax cross-entropy. Both can express binary classification, but they are different computations and need not produce the same loss trajectory.

Start with a small hidden width and inspect how the boundary changes as you advance training. Then reset to the same seed and change only width. A changed width consumes a different number of random values, so the new model is not an identical initialization with extra unused units. Treat this as an architecture experiment rather than a perfectly controlled per-parameter comparison.

## Key ideas {#key-ideas}

- A layer is a reusable transformation. A hidden layer is internal, and its units become learned features for the next layer. A multilayer perceptron is a feedforward network of dense affine maps separated by nonlinear activations.
- Two affine layers with no activation between them collapse into one affine function, with weight $W_1W_2$ and bias $b_1W_2+b_2$. A nonlinear $\phi$ between them prevents that collapse.
- XOR cannot be separated by one affine score with a threshold. A hidden nonlinear layer can create different intermediate features for the corners.
- Read an architecture as shapes: widths $[2,8,2]$ give 42 adjustable numbers, and the final affine map returns logits with no activation after it.
- In Rust, the `Layer` trait gives one interface, and `Vec<Box<dyn Layer>>` owns a sequence of different layer types called through dynamic dispatch. A trait used behind `dyn` must be dyn-compatible.
- A `Sequential` owns its layers; the layers and the optimizer hold handles to the same parameter leaves. Each forward call builds a fresh temporary graph, so keep a training loss as an `f64`, not as its graph.

## Common misconceptions

- **More affine layers imply a nonlinear model.** Without nonlinearities, their composition remains affine.
- **Hidden units correspond to classes.** They are intermediate features; only the final scores are assigned a class interpretation.
- **A trait object creates shared ownership.** A `Box` owns one layer; parameter sharing comes from `Var`'s `Rc` handles.
- **Evaluation needs no graph automatically.** `forward` constructs a graph when its parameters require gradients; avoiding backward alone does not disable graph creation.

## Knowledge check

**Conceptual.** Why is an MLP more expressive than the same sequence with identity activations?

**Mathematical.** Count the parameters of widths $[3,4,2]$, and give the hidden activation shape for 7 examples.

**Programming.** Why does `Vec<Linear>` not directly hold both `Linear` and `Activation` values?

**Investigation.** Use `forward_all` in the [MLP lesson](../implementation/03-multilayer-perceptron) to predict and inspect each intermediate shape. Compare this information with only printing the final logits.

::: details Answers

Its nonlinear activations prevent general affine collapse. The count is $(3\cdot4+4)+(4\cdot2+2)=26$, and the hidden shape is $[7,4]$. A `Vec<T>` has one element type; boxed trait objects provide a uniform pointer type for different implementations. Intermediate shapes reveal exactly where a width mismatch occurs and show the representation transformed at each stage, while final logits alone cannot identify the responsible stage.
:::

## Completion criteria

- [ ] I can trace shapes and count parameters for an MLP.
- [ ] I can prove that two consecutive affine maps collapse.
- [ ] I can explain why one affine threshold cannot represent XOR.
- [ ] I can distinguish layer ownership, shared parameter identity and temporary graph lifetime.

## Next

[Loss Functions](./05-loss-functions) turns network outputs into a scalar objective. [Multilayer Perceptron](../implementation/03-multilayer-perceptron) implements the sequence and intermediate inspection.

New terms from this lesson: [layer](/glossary/g-m#layer), [hidden layer](/glossary/g-m#hidden-layer), [multilayer perceptron](/glossary/g-m#multilayer-perceptron), [dynamic dispatch](/glossary/d-f#dynamic-dispatch), [XOR](/glossary/s-z#xor).
