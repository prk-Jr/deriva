---
track: theory
lesson: Part II · Theory lesson 7
status: available
prerequisites:
  - text: "Reverse-Mode Differentiation"
    link: /course/part-2/theory/05-reverse-mode-differentiation
  - text: "The Chain Rule in Computational Graphs"
    link: /course/part-2/theory/06-the-chain-rule-in-computational-graphs
companions:
  - text: "Implementing Backward Propagation"
    link: /course/part-2/implementation/05-implementing-backward-propagation
  - text: "Building the Scalar Autograd Engine"
    link: /course/part-2/implementation/06-building-the-scalar-autograd-engine
---

# Backpropagation

<LessonMeta />

**Backpropagation** applies reverse-mode differentiation to a loss. Rumelhart, Hinton and Williams describe passing information about the output error backward through the network. This lesson turns that process into an algorithm and shows how the code stores each operation’s derivative rule.

## Learning objectives

By the end of this lesson you should be able to:

- Write the backpropagation algorithm in pseudocode, justifying each line.
- Trace it on paper, showing every intermediate gradient.
- Compare an `enum` of operations with stored closures, and say why Deriva uses the enum.
- Place backpropagation inside a training step.

## 1. The algorithm {#algorithm}

```text
backward(root):
    order = topological order of the graph ending at root    # inputs before users
    set the gradient of every computed (non-leaf) node to 0
    root.grad += 1                                           # the seed
    for node in reverse(order):                              # users before inputs
        for each input of node, with its local derivative:
            input.grad += node.grad * local derivative
```

- **Order.** A node's gradient must be complete before it is used ([Topological Sorting](/course/part-2/theory/08-topological-sorting)).
- **Reset computed nodes.** Their gradients belong to this pass alone ([Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation)).
- **Seed.** $\frac{\partial d}{\partial d} = 1$. It is **added**: a computed root was just reset to 0, but a root that is itself a leaf accumulates ([why](/course/part-2/theory/09-gradient-accumulation#across)).
- **`+=`.** Contributions from several users add ([why](/course/part-2/theory/06-the-chain-rule-in-computational-graphs#why-add)).

Each edge is handled exactly once, so the work is proportional to nodes plus edges.

## 2. A neuron by hand {#neuron}

A **neuron** multiplies each input by a **weight**, adds the products and a **bias**, and passes the sum through a squashing function. With two inputs:

$$
s = x_1 w_1 + x_2 w_2 + b, \qquad o = \tanh s
$$

Take $x_1 = 2$, $x_2 = 0$, $w_1 = -3$, $w_2 = 1$, $b = 6.7$. Forward: $s = -6 + 0 + 6.7 = 0.7$ and $o = \tanh 0.7 \approx 0.6044$.

Backward: $\bar o = 1$. Then $\bar s = 1 - o^2 \approx 0.6347$. Additions copy it to both products and to $b$. Each multiplication scales by the other input:

$$
\bar w_1 = 0.6347 \times 2 \approx 1.2695, \quad \bar x_1 = 0.6347 \times (-3) \approx -1.9042, \quad \bar w_2 = 0.6347 \times 0 = 0
$$

$\bar w_2 = 0$ because its input is $0$: no change to $w_2$ can matter. You will see these numbers printed in [Micrograd-Style Experiments](/course/part-2/implementation/07-micrograd-style-experiments).

## 3. Inside a training step

1. **Forward:** compute the loss, building the graph.
2. **Clear** old gradients.
3. **Backward:** fill in gradients.
4. **Update:** move each parameter $p$ a little against its gradient, $p \leftarrow p - \eta\,\bar p$. This is *gradient descent*. $\eta$ ("eta") is the **learning rate**, the size of the step, and $\leftarrow$ means "becomes".

Backpropagation is only step 3. It computes derivatives and learns nothing by itself.

## 4. Where does the derivative rule live? {#enum-or-closure}

Each node must know how to distribute its gradient. There are two common designs.

**A stored closure**, as in micrograd. Each operation creates a closure holding its inputs:

```rust
// Illustration: compiled and run
struct Node { data: f64, grad: Cell<f64>, backward: Box<dyn Fn(f64)> }

fn mul(x: &Rc<Node>, y: &Rc<Node>) -> Rc<Node> {
    let (x, y) = (x.clone(), y.clone());
    let data = x.data * y.data;
    let backward = Box::new(move |grad: f64| {
        x.grad.set(x.grad.get() + grad * y.data);
        y.grad.set(y.grad.get() + grad * x.data);
    });
    Rc::new(Node { data, grad: Cell::new(0.0), backward })
}
```

Every closure has its own type, so storing different ones in one field needs a trait object, `dyn Fn` ([Rust Building Blocks §4](/course/theory/08-rust-building-blocks#the-alternative-trait-objects-dyn-fn)), and `Box` gives it a fixed size. `move` transfers the captured handles into the closure. If the closure captured its **own** node, it would create a reference cycle and leak. Here it takes the gradient as a parameter instead.

**An enum of operations.** The node stores *which* operation it is, and one `match` holds every rule.

| Aspect | `Box<dyn Fn>` per node | `enum Op` |
| --- | --- | --- |
| Adding an operation | Anywhere, without touching the engine | Edit the enum and its `match`es |
| Forgetting a rule | Found when run | `forward` and `local_derivatives` end in a panic arm; `arity` and `name` fail to compile |
| Inspecting a node | Opaque: you can only call it | Name, inputs and rule are data |
| Testing a rule | Through a graph | Directly, on plain numbers |
| Storage | A heap allocation and a vtable pointer | A few bytes in the node |
| Cycles | Possible by accidental capture | Impossible |

**Deriva uses the enum.** Exporting snapshots requires knowing what each node *is*, and testing rules on plain numbers is the best defence against wrong derivatives. The price is that users of the crate cannot add operations.

## 5. Watching it happen

A **graph snapshot** is a JSON record of the nodes, values, gradients and steps of a pass. The engine exports one in [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine), and the [Backpropagation Animator](/visual-lab/backpropagation-animator) and [Computational Graph Inspector](/visual-lab/computational-graph-inspector) display the same format.

## 6. Relation and history

[Seppo Linnainmaa’s 1976 paper](https://papers.baulab.info/papers/also/Linnainmaa-1976.pdf#page=7) gives a reverse traversal for rounding-error analysis. In 1986, [Rumelhart, Hinton and Williams](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) showed how to use backpropagation to train a network and learn useful hidden representations.

## Key ideas {#key-ideas}

- Backpropagation takes a topological order, resets the gradients of computed nodes, adds the seed $1$ to the root, and visits nodes users-first, adding `node.grad * local derivative` to each input.
- Each edge is handled exactly once, so the work is proportional to nodes plus edges.
- In the neuron $o = \tanh(x_1 w_1 + x_2 w_2 + b)$, the backward pass gives $\bar s = 1 - o^2$. Additions copy it to both products and to $b$, each multiplication scales it by the other input, and $\bar w_2 = 0$ because its input is $0$.
- In a training step, backpropagation is only the backward step. It computes derivatives; the update $p \leftarrow p - \eta\,\bar p$ is gradient descent.
- A derivative rule can live in a stored closure or in an `enum` of operations. Deriva uses the enum, because snapshots need to know what each node is and rules can be tested directly on plain numbers.

## Common misconceptions

- **"Backpropagation is the learning algorithm."** It computes gradients. Gradient descent, or another optimiser, uses them.
- **"It propagates errors only."** It propagates derivatives of whatever the root is.
- **"The backward pass recomputes the forward pass."** It reuses stored values.
- **"Each layer needs a special backward rule."** Layers are built from operations that already have one.

## Knowledge check

**Conceptual**

1. Why is `=` in place of `+=` sometimes invisible?
2. Why can an engine with an enum export its graph more easily?

::: details Answers
1. If every node has fan-out 1 and gradients start at 0, nothing needs adding.
2. The operation is data that can be named and written out. A closure can only be called.
:::

**Mathematical**

3. Recompute §2 with $x_2 = 1$. Which gradients change?

::: details Answer
$s = 1.7$, $o \approx 0.9354$, $\bar s = 1 - o^2 \approx 0.1250$. All change, and $\bar w_2 \approx 0.1250$ is no longer $0$.
:::

**Programming**

4. Write the loop body of `backward` for one node, given `grad`, its inputs and local derivatives.

::: details Answer
```text
for (input, local) in zip(inputs, locals): input.grad += grad * local
```
:::

**Investigation**

5. Run the [Backpropagation Animator](/visual-lab/backpropagation-animator) on $(a \times b) + a$. Predict each step before showing it.

## Completion criteria

- [ ] I can write the algorithm from memory and justify every line.
- [ ] I can backpropagate through a neuron by hand.
- [ ] I can argue for both designs in §4.

## Next

Continue to [Topological Sorting](/course/part-2/theory/08-topological-sorting).

New terms from this lesson: [Backpropagation](/glossary/a-c#backpropagation), [Neuron](/glossary/n-r#neuron), [Weight](/glossary/s-z#weight), [Bias](/glossary/a-c#bias), [Learning rate](/glossary/g-m#learning-rate), [Graph snapshot](/glossary/g-m#graph-snapshot).
