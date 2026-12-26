---
track: theory
lesson: Part VII · Theory lesson 2
status: available
prerequisites:
  - text: Computational Graphs
    link: /course/part-2/theory/03-computational-graphs
companions:
  - text: Graph Execution
    link: /course/part-7/implementation/02-graph-execution
---

# Dynamic vs Static Computational Graphs

<LessonMeta />

Part III creates a graph while tensor operations run. Part VII also builds a list of operations before executing any of them. Both describe dependencies. The distinction is when the representation becomes available and what an executor can know ahead of the numerical calls.

## Learning objectives

- Contrast an eager autograd graph with an explicit forward plan.
- Validate an ordered list using indices and a selected output.
- Trace one plan with different inputs and identify the errors it can still produce.

## 1. Dynamic recording {#dynamic-recording}

An **eager** operation produces its numerical value at the call. A dynamic autograd graph records operations during the particular forward computation that ran. In Part III, `Var::matmul` returns the product and records two parent handles and the values needed by its backward rule. If Rust branches on a condition before calling that operation, only operations on the executed branch are recorded.

This suits experimentation and training code written with ordinary control flow. Every step can yield a different graph. Gradient traversal uses the graph from that step because its saved values belong to that execution.

## 2. An ordered plan {#ordered-plan}

A **static graph** fixes its operation nodes before the runner evaluates the named inputs. A **topological order** puts each producer before every operation that uses it. Part VII represents an already ordered directed acyclic graph as a zero-based list. An arithmetic operand names an earlier node by index. The output is a separate selected index.

| Index | Operation | Values read |
| --- | --- | --- |
| 0 | Input for position 0 | External input 0 |
| 1 | Input for position 1 | External input 1 |
| 2 | Matrix product | Nodes 0, 1 |
| 3 | ReLU | Node 2 |

If node index $i$ reads node index $j$, validation requires $j<i$. Every backward walk along dependencies therefore decreases the integer index, which makes a dependency cycle impossible. The runner can evaluate each node in list order and return the value at the selected index.

External input positions are different from node indices. The graph can reference the same external input more than once. The validation done at construction establishes the ordering and output index. Execution with actual tensors still has to check whether an input exists and whether the shapes make a particular operation valid.

## 3. Represent the plan in Rust {#rust-plan-types}

An enum carries both an operation label and the operands belonging to that variant. Use `usize` for locations in a Rust vector and a `Vec` because the caller chooses the number of nodes at runtime. Pattern matching binds the relevant operand indices for each operation. Return a `Result` from checked construction and evaluation so a missing value or a backend failure is visible to the caller. Vector lookup with `get` can distinguish a missing input from a valid entry.

A graph with arbitrary edges could first run a separate topological sort, as in [Topological Sorting](/course/part-2/theory/08-topological-sorting). Requiring an ordered list makes an index check sufficient for this lesson. Holding explicit Rust references between nodes would tie the representation to living objects. Indices let a validated list be stored and traversed without pointer lifetimes between elements.

## 4. One plan, several executions {#execution-contract}

A plan can be reused for different tensor values or a different compatible backend. A fixed list of operations does not mean shapes must be fixed at compile time. It also does not automatically establish arithmetic agreement between backends. Each invocation validates the inputs and obtains a numerical result under the selected precision contract.

This runner evaluates the ordered list even when a node is not reachable from the selected output. An error in such a node is visible. Deleting a node just because its result is unused could change that behavior. This choice gives the [Graph Optimization lesson](./03-graph-optimization#safe-rewrite) an explicit contract to preserve.

## Key ideas {#key-ideas}

- An eager operation produces its value at the call. A dynamic autograd graph records only the operations that actually ran, so each step can yield a different graph.
- A static graph fixes its operations before the runner evaluates the inputs. Part VII stores it as a zero-based list in topological order, with a separately selected output index.
- If node $i$ reads node $j$, validation requires $j<i$, which makes cycles impossible and lets the runner evaluate nodes in list order.
- External input positions differ from node indices. Execution still checks that each input exists and that shapes suit each operation.
- In Rust the plan is a `Vec` of enum variants that name operands by `usize` index, so a validated list needs no references between nodes.
- One plan can run with different tensors or a compatible backend. The runner evaluates every node, even one not reachable from the selected output, so its errors stay visible.

## Common misconceptions

- A static graph requires input values to be known during graph construction.
- A topological order puts producers after consumers.
- A forward plan automatically records everything needed for training backward.

## Knowledge check

**Conceptual.** When are the actual operands known in the ordered plan?

**Mathematical.** If node 4 reads node 2 and node 6, which relation fails?

**Programming.** Why distinguish the input position from the node index?

**Investigation.** Replace the mathematical values in the table's two external inputs. Which parts of the plan stay the same, and which checks still matter?

::: details Answers

The tensor operands are available as their nodes execute, starting at input binding. The edge to node 6 violates $j<i$ for $i=4$. Input positions bind values supplied to the call, while node indices identify operations and their outputs. The order and operation list stay the same. The actual matrix ranks and inner dimensions must still agree.
:::

## Completion criteria

- [ ] I can describe eager recording and explicit plan execution.
- [ ] I can validate the dependency order by hand.
- [ ] I can identify checks that wait until graph execution.

## Next

[Graph Optimization](./03-graph-optimization) continues the course.

New terms from this lesson: [Eager execution](/glossary/d-f#eager-execution), [Static graph](/glossary/s-z#static-graph), [Ordered execution plan](/glossary/n-r#ordered-execution-plan).
