---
track: theory
lesson: Part IV · Theory lesson 1
status: available
prerequisites:
  - text: Tensor Differentiation
    link: /course/part-3/theory/10-tensor-differentiation
companions:
  - text: Linear Layer
    link: /course/part-4/implementation/01-linear-layer
---

# What Is a Neuron?

<LessonMeta />

A tensor operation becomes a learning system when some of its inputs are adjustable. A neuron is a small example: it combines measured inputs using adjustable numbers, then applies a function to the result. Nothing new happens to differentiation; we choose which leaves of the graph to train.

## Learning objectives

- Compute one neuron's output and distinguish its inputs, parameters and intermediate values.
- Explain what a feature, pre-activation and activation mean.
- Trace a loss gradient back to a weight and a bias.
- Explain what the biological analogy leaves out.

## 1. A programmable weighted sum {#weighted-sum}

Suppose two measurements help predict an outcome: hours studied and hours slept. These measured inputs are **features**. A feature is a number supplied to the model, not necessarily something the model learns. Which measurements are useful depends on the task and the data.

Call the inputs $x_1$ and $x_2$. The subscript says which input; it is not an exponent. Give each input a **weight**, $w_1$ or $w_2$, and add a **bias** $b$:

$$z = w_1x_1 + w_2x_2 + b.$$

The weights scale the inputs. The bias shifts the result even when both inputs are zero. The intermediate weighted sum $z$ is the **pre-activation**. It is called that because it comes before an activation function. For $x_1=2$, $x_2=-1$, $w_1=3$, $w_2=4$, $b=1$, we get $z=6-4+1=3$.

With $d$ input features, the same recipe is

$$z = \sum_{i=1}^{d} w_i x_i + b.$$

Here $d$ is the number of features, $i$ visits their positions from 1 to $d$, and $\sum$ means add the terms. This is the [dot product](/glossary/d-f#dot-product) plus a bias, using Part III's vector operations.

## 2. Why add an activation? {#activation}

An **activation function**, written $\phi$ ("phi"), transforms the pre-activation into the neuron's output $a$:

$$a = \phi(z).$$

For example, the rectified linear unit, **ReLU**, returns $z$ when positive and 0 otherwise. Our example gives $a=3$. With $b=-5$, the same inputs give $z=-3$ and ReLU gives $a=0$.

Without a nonlinear activation, compositions of weighted sums remain weighted sums. That limits which patterns a network can represent; [Layers and Networks](./04-layers-and-networks#composition) works through the algebra. The activation creates a change of behavior as inputs move through different regions.

A unit with the identity activation $\phi(z)=z$ is still a useful model. It is an **affine** function: a linear combination plus a shift. In strict mathematics a linear function must map zero to zero; a nonzero bias prevents that. Libraries often call an affine component a "linear layer" anyway.

## 3. One neuron is already a graph {#graph}

Build the graph in stages, using the concrete numbers above:

| Stage | Operation nodes and their forward values |
| --- | --- |
| Inputs and parameters | $x_1=2$, $x_2=-1$, $w_1=3$, $w_2=4$, $b=1$ |
| Products | $p_1=w_1x_1=6$, $p_2=w_2x_2=-4$ |
| Sum | $s=p_1+p_2=2$ |
| Bias | $z=s+b=3$ |
| Activation | $a=\operatorname{ReLU}(z)=3$ |

Each named operation is its own node, as in the [graph inspector](/visual-lab/computational-graph-inspector). We do not add a second differentiation system for neurons: Part III's tensor graph already knows multiplication, addition and ReLU.

Only after checking the forward values, introduce a target $t=1$ and the loss $L=(a-t)^2=4$. $t$ is the desired answer and $L$ measures error. Backward now introduces gradients while retaining those forward values:

1. Seed $\partial L/\partial L=1$.
2. The squared error contributes $\partial L/\partial a=2(a-t)=4$.
3. ReLU's slope at $z=3$ is 1, so $\partial L/\partial z=4$.
4. The three branches give $\partial L/\partial w_1=4x_1=8$, $\partial L/\partial w_2=4x_2=-4$ and $\partial L/\partial b=4$.

The signs say how increasing each parameter would initially change the loss. Learning takes a small step in the opposite direction. Inputs could also have gradients, but ordinary supervised training holds the supplied measurements fixed.

## 4. From one neuron to a layer {#layer-preview}

Several neurons can read the same feature vector. Each has its own weight vector and bias. Their outputs form another vector. A **dense layer** connects every input feature to every output unit; it is also called fully connected. Matrix multiplication computes all these weighted sums at once.

The [implementation](../implementation/01-linear-layer) therefore builds a layer rather than a separate `Neuron` object for every scalar. It stores a matrix of weights and a vector of biases in `Var` leaves. A batch of data is a constant tensor. This reuses tested broadcasting and matrix gradients and keeps the graph smaller than separate scalar nodes for every product.

## 5. What the name does and does not mean {#interpretation}

“Neuron” refers to a mathematical unit in this course. The analogy with biological signaling also appears in [McCulloch and Pitts’s 1943 model](https://doi.org/10.1007/BF02478259), which treated neural events as all-or-none. The weighted sum and activation taught here omit biological timing, chemistry and learning mechanisms. Calling a layer a network does not imply it reasons like a brain.

A learned feature can appear in a hidden layer: its output becomes an input to later layers. The network learns numerical transformations that help its objective. It does not assign a human interpretation to each unit automatically.

## Key ideas {#key-ideas}

- A neuron computes the pre-activation $z = \sum_{i=1}^{d} w_i x_i + b$: the weights scale the input features and the bias shifts the result. Features are supplied to the model; weights and the bias are adjustable.
- An activation function $\phi$ turns the pre-activation into the output, $a = \phi(z)$. Without a nonlinear activation, compositions of weighted sums remain weighted sums; with the identity activation the unit is affine.
- One neuron is already a graph of products, a sum, a bias addition and an activation. Part III's tensor graph differentiates it; no second differentiation system is needed.
- Backward from a loss gives each parameter's gradient. Its sign says how increasing that parameter would initially change the loss, and learning takes a small step in the opposite direction.
- A dense layer is several neurons reading the same feature vector, computed at once by matrix multiplication. Its weights are a matrix and its biases a vector, stored in `Var` leaves.
- "Neuron" names a mathematical unit. The weighted sum and activation omit biological timing, chemistry and learning mechanisms.

## Common misconceptions

- **A weight is the importance of a feature in isolation.** Rescaling the feature changes the needed weight. Other features and subsequent layers also affect its role.
- **A neuron must output 0 or 1.** ReLU and tanh are continuous on the whole real line. ReLU has a corner at zero, where it is continuous but has no two-sided derivative.
- **Training changes the input data.** Here it changes parameter leaves, while treating the supplied inputs and targets as constants.
- **A neuron needs a new derivative rule.** Its graph uses rules from Part III.

## Knowledge check

**Conceptual.** What distinguishes an input feature from a weight?

**Mathematical.** With $x=(1,2)$, $w=(-2,3)$ and $b=-1$, compute $z$ and its ReLU output.

**Programming.** Why can the implementation use one matrix instead of a vector of scalar neuron objects?

**Investigation.** In the [Neural Network Playground](/visual-lab/neural-network-playground), reset the seed, train briefly, then reset again. Predict which numbers repeat before running. The playground already shows a full network; identify only the input, weighted connections and hidden-unit outputs for now.

<NeuralNetworkPlayground />

::: details Answers

An input is supplied per example; a weight persists across examples and training adjusts it. The calculation is $z=-2+6-1=3$, so ReLU returns 3. Matrix multiplication computes the same weighted sums and Part III already provides its backward rule. Resetting to the same seed and settings repeats the browser model's initialization; repeating the same step sequence repeats its run. This is a browser demonstration, not execution of the Rust lesson.
:::

## Completion criteria

- [ ] I can calculate a neuron's weighted sum and activation.
- [ ] I can label parameter leaves and data leaves on its graph.
- [ ] I can trace the worked weight and bias gradients.
- [ ] I can explain the limit of the biological analogy.

## Next

[Weights and Biases](./02-weights-and-biases) turns scalar parameters into tensors and explains how a batch shares them. The [Linear Layer implementation](../implementation/01-linear-layer) builds that computation.

New terms from this lesson: [feature](/glossary/d-f#feature), [pre-activation](/glossary/n-r#pre-activation), [activation function](/glossary/a-c#activation-function), [affine function](/glossary/a-c#affine-function), [dense layer](/glossary/d-f#dense-layer).
