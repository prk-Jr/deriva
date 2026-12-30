# Backpropagation Animator

**Backpropagation** computes the gradient of the output with respect to every node by walking the graph backward. Each step does three things:

1. It takes the gradient of the **active** node.
2. It multiplies that by a **local derivative**: the slope of the node's own operation with respect to one input.
3. It **adds** the product, called a **contribution**, to that input's gradient.

The multiplication follows the [chain rule](/course/theory/03-the-chain-rule). Part II derives the [backpropagation algorithm](/course/part-2/theory/07-backpropagation#algorithm). If the graph itself is new to you, start with the [Computational Graph Inspector](/visual-lab/computational-graph-inspector).

<BackpropagationAnimator />

These are **predefined examples**. After [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine), export a snapshot of your engine's backward pass from the learner workspace:

```bash
cargo run --quiet --example graph_snapshot > my-graph.json
```

Choose **Or open a snapshot file** to replay it.

## Guided experiments

1. **Predict every step.** For $d = (a \times b) + a$, with $a = 2$ and $b = 3$, write down each contribution before pressing Next. You should finish with $\partial d/\partial a = 4$ and $\partial d/\partial b = 2$.
2. **Watch the accumulation.** At step 3, $a$ receives $1$ from the addition. At step 4 it receives $3$ from the multiplication, and the node shows `1 + 3`. What would the answer be if the second contribution replaced the first? See [accumulation within one pass](/course/part-2/theory/09-gradient-accumulation#within).
3. **Check with a finite difference.** The animator has no control for $a$, so do this one on paper. Change $a$ from $2$ to $2.001$: $d$ becomes $2.001 \times 3 + 2.001 = 8.004$. The slope is $0.004 / 0.001 = 4$. *(Theory: [approximating derivatives](/course/theory/02-derivatives#_6-approximating-derivatives-with-a-computer).)*
4. **Negative contributions.** Choose $e = (a + b) \times (a - b)$ with $a = 3$ and $b = 2$. Here $b$ receives $-5$ and then $1$, giving $-4$. Since $e = a^2 - b^2$, the exact answer is $-2b = -4$. *(Theory: [derivatives worth knowing](/course/theory/02-derivatives#a-few-derivatives-worth-knowing).)*
5. **Order matters.** In the same example, why must `n0` and `n1` both wait for `e`? A node’s full gradient is ready once every contribution has arrived. For edges pointing from inputs to outputs, walking the graph in **reverse topological order** ensures consumers send their contributions before their inputs are processed.
6. **A neuron.** Choose the tanh example. The first local derivative is $1 - \tanh^2(0.7) \approx 0.6347$, and every later contribution carries that factor. If the factor were close to $0$, what would happen to all the weight gradients? Compare with [a neuron by hand](/course/part-2/theory/07-backpropagation#neuron).

## Reading the display

- The **active** node is the one whose local derivative is being applied. The moving dashes run from it to the input that receives the contribution.
- A sum under a node lists every contribution it has received, in order.
- Select a node at any time to see where each of its contributions came from.
- With reduced motion enabled in your system, the dashes do not move. Nothing else changes.
