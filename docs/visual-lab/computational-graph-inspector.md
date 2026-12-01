# Computational Graph Inspector

<script setup>
import { withBase } from 'vitepress'
</script>

A **computational graph** breaks an expression into steps. Each **node** is either an input or one operation, and each **edge** (arrow) carries a node's value to an operation that uses it. The inspector reveals the graph in three stages.

| Stage | What appears | What it means |
| --- | --- | --- |
| A | Nodes, operations and forward values | The calculation from inputs to output |
| B | A gradient field in each node, all 0 | A place to store how fast the output changes with that node |
| C | The output's gradient becomes 1 | The starting point of the backward pass |

<ComputationalGraphInspector />

The graphs listed above are **predefined examples**, stored as JSON files. After [Building the Scalar Autograd Engine](/course/part-2/implementation/06-building-the-scalar-autograd-engine), export your own graph from the learner workspace:

```bash
cargo run --quiet --example graph_snapshot > my-graph.json
```

Choose **Or open a snapshot file** to load it in your browser. The Inspector shows stages A–C. Open the same file in the [Backpropagation Animator](/visual-lab/backpropagation-animator) to replay the recorded backward steps.

## Guided experiments

1. **Compute before you look.** For $d = (a \times b) + a$ with $a = 2$ and $b = 3$, calculate each node on paper, then check stage A. *(Theory: [functions as rules](/course/theory/01-functions#_1-the-idea-a-rule-that-turns-each-input-into-exactly-one-output).)*
2. **One value, two uses.** Find the two arrows that leave $a$. They are two separate routes by which $a$ affects $d$. The [computational graphs lesson](/course/part-2/theory/03-computational-graphs#graph) calls this fan-out.
3. **What a gradient field means.** Move to stage B. The field in $b$ will hold $\partial d/\partial b$: the slope of $d$ when only $b$ changes. Zero here means "nothing added yet", not "the slope is zero". *(Theory: [the derivative](/course/theory/02-derivatives#_4-the-derivative).)*
4. **Why the seed is 1.** Move to stage C and explain why $\mathrm{d}d/\mathrm{d}d = 1$. Compare with the slope of $f(x) = x$. *(Theory: [slope of a line](/course/theory/02-derivatives#_1-slope-how-steep-is-a-line).)*
5. **A neuron.** Choose the tanh example. Find the weighted sum, the bias $b$ and the $\tanh$ node. Compare this with [a neuron by hand](/course/part-2/theory/07-backpropagation#neuron).

## The snapshot format

Predefined examples include <a :href="withBase('/snapshots/mul-add.json')" target="_self">mul-add.json</a>, <a :href="withBase('/snapshots/difference-of-squares.json')" target="_self">difference-of-squares.json</a> and <a :href="withBase('/snapshots/tanh-neuron.json')" target="_self">tanh-neuron.json</a>.

A version 1 snapshot lists nodes in **topological order** (every node after its inputs) and the steps of the backward pass in execution order. The inspector refuses a file, and says why, if:

- a field is missing or a number is not finite;
- a node appears before one of its inputs;
- a value does not follow from the node's operation;
- replaying the steps does not give the recorded gradients.
