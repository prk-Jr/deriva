---
track: theory
lesson: Part VII · Theory lesson 3
status: available
prerequisites:
  - text: Dynamic vs Static Computational Graphs
    link: /course/part-7/theory/02-dynamic-vs-static-computational-graphs
companions:
  - text: Operator Fusion Experiments
    link: /course/part-7/implementation/03-operator-fusion-experiments
  - text: Memory Optimization
    link: /course/part-7/implementation/04-memory-optimization
---

# Graph Optimization

<LessonMeta />

Once a graph is available before execution, the engine can inspect the whole plan. It can change how a computation is performed, provided the changed behavior satisfies the declared contract. This is a graph optimization. Start by defining that contract, then consider the cost of rewriting.

## Learning objectives

- Identify the observable behavior that a rewrite must preserve.
- Count uses before removing a materialized intermediate.
- Explain why a real-number identity may fail for floating-point values or tensor errors.

## 1. Define what must stay observable {#safe-rewrite}

A **rewrite** replaces part of a plan with an alternative description of its execution. An allowed rewrite preserves the selected result, shapes and relevant failures for the supported inputs. This Part VII runner evaluates all declared nodes. Its execution can observe errors in an unselected branch. An optimization that removes that branch changes the contract.

For example, a plan that tries a matrix product on incompatible dimensions and then selects an earlier input still produces a shape error. **Dead-code elimination** removes work whose result cannot affect the observable computation. Applying it here would first require agreeing that failures from the removed work are outside observable behavior.

A second policy concerns numbers. Arithmetic on reals permits equalities that may change floating-point results. Multiplying by zero can yield NaN when the other operand is infinity. NaN must remain visible. Treating `x * 0` as zero would erase that case and can change signed-zero behavior. The evidence for one optimized plan should include test fixtures that cover these cases.

## 2. Count uses by edges {#use-counts}

Let $u_i$ denote the number of appearances of node $i$ as an operand. Count repeated operands separately. If $q=p+p$, the add has two edges from $p$, so it contributes two uses. An output may also need to stay available after its operation's last consumer, even if it has zero operand uses.

A one-use intermediate might be eligible for evaluation directly in its sole consumer. An intermediate that is read by two consumers would require the replacement either to materialize a shared result or to redo work. Removing a selected output would change the value the API returns. These are independent questions. A safety predicate handles operation kind, operand order, adjacency, use count and output selection.

## 3. Keep analysis simple and checkable {#rewrite-cost}

The list has $V$ nodes and $E$ edges, where an edge is one operand reference. To count uses, visit each node and inspect each operand once. The analysis takes work proportional to $V+E$ and keeps one count per node. Reading the list again can select adjacent patterns. This avoids repeatedly scanning the entire graph to answer each candidate's use question.

In Rust, a small vector indexed by the same IDs as the node vector provides that count table. A local pattern match recognizes an operation pair. A deterministic scan makes the rewrite easy to reproduce. An extensive optimizer with pattern priorities and dozens of rules would require more interaction tests. An ad hoc shortcut in a numerical kernel knows the operation but has no view of the intermediate's other graph uses.

## 4. Verify both success and refusal {#rewrite-evidence}

Positive tests compare optimized and unoptimized execution on a graph with the rewrite's preconditions. Negative tests put the product in two operand positions, select it as the output, or give it a second consumer. These variants should exercise the rule refusing the rewrite. Compare errors using incompatible shapes, and include numerical cases that catch changed evaluation order and accidental NaN removal.

The engine can use this analysis to avoid materializing a result and the memory planner can use it to release a result after its last read. One analysis supports two decisions with distinct preconditions.

## Key ideas {#key-ideas}

- A rewrite must preserve the selected result, shapes and relevant failures. Because this runner evaluates all declared nodes, removing an unselected branch would change its contract.
- Real-number identities can change floating-point results: treating `x * 0` as zero would erase NaN from infinity and can change signed-zero behavior.
- Use counts $u_i$ count operand edges, with repeated operands counted separately. An output may need to stay available even with zero operand uses.
- One scan computes all use counts in work proportional to $V+E$, stored in a vector indexed by node ID.
- Test both sides: positive tests compare optimized and unoptimized results, and negative tests check that the rule refuses when its preconditions fail.
- The same use analysis lets the engine skip materializing a result and lets the memory planner release a result after its last read.

## Common misconceptions

- The word dead follows from a value having zero operand uses even when it is the selected output.
- Real-number simplification rules are enough tests for graph rewrites.
- A pattern match is sufficient evidence when later consumers are unknown.

## Knowledge check

**Conceptual.** Why does this runner retain an unused node with a potential error?

**Mathematical.** How many uses of $p$ appear in $q=p+p$, then $r=q+p$?

**Programming.** What does a count table offer over scanning for each candidate?

**Investigation.** Construct a finite test and a NaN test that distinguish evaluating $x\times0$ from replacing it with zero.

::: details Answers

The error is part of the runner's declared behavior. There are three operand uses of $p$. A count table uses one scan and gives each candidate a direct lookup. Use `x = -2.0` and the multiplier `+0.0`. The computed product is `-0.0`. Calling `to_bits()` distinguishes it from a substituted `+0.0`. With $x$ equal to NaN or infinity the original product produces NaN while the replacement yields zero.
:::

## Completion criteria

- [ ] I can state the rewrite's observable contract.
- [ ] I can count repeated operand uses and separate output selection.
- [ ] I can design a negative test for a proposed optimization.

## Next

[Operator Fusion](./04-operator-fusion) continues the course.

New terms from this lesson: [Graph rewrite](/glossary/g-m#graph-rewrite), [Dead-code elimination](/glossary/d-f#dead-code-elimination), [Use count](/glossary/s-z#use-count).
