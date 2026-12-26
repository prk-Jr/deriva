---
track: theory
lesson: Part II · Theory lesson 8
status: available
prerequisites:
  - text: "Computational Graphs"
    link: /course/part-2/theory/03-computational-graphs
  - text: "Backpropagation"
    link: /course/part-2/theory/07-backpropagation
companions:
  - text: "Implementing Topological Traversal"
    link: /course/part-2/implementation/04-implementing-topological-traversal
---

# Topological Sorting

<LessonMeta />

Backpropagation needs an order in which every node comes after all of its users. Finding one is a classic graph problem with a short, elegant solution and a few traps.

## Learning objectives

By the end of this lesson you should be able to:

- Define a topological order and check whether a list is one.
- Run depth-first post-order by hand.
- Explain the visited set, hashing, and their costs.
- Describe Kahn's algorithm and the recursion limit of the simple method.

## 1. The definition {#definition}

A **topological order** lists the nodes of a DAG so that **every node comes after all its inputs**. Producing one is **topological sorting**. "Topological" refers to the shape of the connections: the order depends only on which nodes are linked, not on their values.

Everyday version: socks before shoes, shirt before jacket. Several orders are valid, and socks and shirt may go either way.

For $d = (a \times b) + a$, both $a, b, n, d$ and $b, a, n, d$ are valid. $a, n, b, d$ is not, because $n$ comes before its input $b$.

**Backward order is the reverse**: every node comes after all its *users*. A graph with a cycle has no topological order at all. Ours cannot have one ([why](/course/part-2/theory/03-computational-graphs#weak)).

## 2. Why a simpler order is not enough {#why-not-simpler}

"Start at the root and explore" seems natural. It fails when a node can be reached by a short route and a long one. Let $c = ab$, $e = c + b$, $d = e + c$. Starting from $d$ and taking the last-found node first gives $d, c, b, a, e$. Node $c$ would pass on its gradient before receiving the contribution from $e$.

Worse, it can work **by luck**. Write $d = c + e$ instead and the same exploration gives $d, e, b, c, a$, where $c$ happens to come after $e$. A test using only that version would pass.

## 3. Depth-first post-order {#dfs}

**Depth-first search** (DFS) follows one route as deep as possible before trying another. **Post-order** means a node is listed *after* everything below it is finished.

```text
visit(node):
    if node already visited: return
    mark node visited
    for each input: visit(input)
    append node to the order
```

**Why it is correct.** A node is appended only after `visit` returned for every input. Each input was then either appended during that call or had been appended before. The only other possibility, "visited but still in progress", would mean the input leads back to the node: a cycle.

Trace for $d = n + a$, $n = a \times b$:

| Call | Action | Order so far |
| --- | --- | --- |
| visit $d$ | visit $n$ first | |
| visit $n$ | visit $a$, append | $a$ |
| | visit $b$, append | $a, b$ |
| | append $n$ | $a, b, n$ |
| back in $d$ | visit $a$: already visited | $a, b, n$ |
| | append $d$ | $a, b, n, d$ |

**Cost.** Each node is processed once and each edge followed once, written $O(V + E)$: proportional to $V$ nodes ("vertices") plus $E$ edges.

## 4. The visited set: `HashSet` {#hash-set}

A **set** stores distinct items and answers whether an item is present. Rust’s `HashSet<T>` uses a hash to help locate items. Equal items must give the same hash under the same hasher. Lookups and insertions have expected constant cost, apart from resizing and the cost of hashing and comparing items. `insert` returns `true` if the item was new.

We store node **ids**, not values: two different nodes may hold equal numbers. The primitive `f64` implements neither `Eq` nor `Hash`, both of which this set requires for insertion and lookup. `HashMap<K, V>` is the same idea with a value attached to each key. The snapshot exporter uses one.

| Alternative | Trade-off |
| --- | --- |
| `BTreeSet` | Sorted, lookups take logarithmic time. We do not need sorting |
| `Vec<bool>` indexed by id | Fast and simple, but ids count every node ever made on the thread, so the vector may dwarf the graph |
| A "visited" flag in the node | No set at all, but it must be reset, and it is hidden shared state |

Without a visited set, the cost is the *tree* size: over two million visits for 20 doublings.

`HashSet` iterates in an unpredictable order. We only test membership, so our output stays deterministic.

## 5. Kahn's algorithm {#kahn}

Published by A. B. Kahn in 1962, this method counts instead of recursing:

1. For every node, count its inputs not yet listed.
2. Put all nodes with count 0 (the leaves) into a queue.
3. Take a node from the queue, list it, and subtract 1 from each of its **users'** counts. Any that reach 0 join the queue.

It needs no recursion, and it detects cycles (some nodes are never listed). But it needs links from nodes to their **users**, which our graph does not store. We choose DFS because it follows the links we have.

## 6. The recursion limit {#recursion-limit}

Each call to `visit` uses a **stack frame**, a piece of the call stack, a memory region of limited size. A very deep graph exhausts it, and the program aborts with a **stack overflow**.

Measured on Apple Silicon, Rust 1.99.1, main thread with an 8 MB stack, on a chain of additions (your limits will differ):

| Operation | Debug build | Release build |
| --- | --- | --- |
| Build the chain, 320,000 deep | worked | worked |
| Topological order | 80,000 worked, 160,000 overflowed | 80,000 worked, 160,000 overflowed |
| **Dropping** the graph | 10,000 worked, 20,000 overflowed | 160,000 worked, 320,000 overflowed |

Dropping overflows too, because freeing a node frees its inputs, which free theirs, recursively. In the debug build, dropping is the tighter limit, so a non-recursive sort alone would not make deep graphs safe. The networks in this part are a few dozen nodes deep. [Part II Checkpoint](/course/part-2/practice/checkpoint) asks you to write the iterative sort.

## 7. Where else it appears

Build systems, package managers, spreadsheets and instruction schedulers all sort dependencies this way. In deep learning the order also decides what may run in parallel.

## Key ideas {#key-ideas}

- A topological order lists the nodes of a DAG so that every node comes after all its inputs. Usually several orders are valid; the backward order is the reverse.
- Simply exploring from the root fails when a node can be reached by a short route and a long one, and it can pass tests by luck.
- Depth-first post-order appends a node only after visiting all its inputs, which gives a valid order in $O(V + E)$.
- A `HashSet` of node ids records visited nodes. Without it, the cost is the tree size.
- Kahn's algorithm counts inputs instead of recursing, but needs links from nodes to their users, which Deriva's graph does not store, so Deriva uses DFS.
- Each recursive call uses a stack frame, so a very deep graph can overflow the stack, both when sorting and when dropping the graph.

## Common misconceptions

- **"There is one topological order."** Usually there are many.
- **"Sorting by value or id is the same thing."** Values are irrelevant. Creation order *is* valid in our engine, but only because inputs are always created first.
- **"Pre-order reversed is fine."** Pre-order lists a node before its inputs are finished, so shared nodes go wrong.
- **"If the tests pass, the order is right."** See §2.

## Knowledge check

**Conceptual**

1. Why does a cyclic graph have no topological order?
2. Why mark a node visited before visiting its inputs?

::: details Answers
1. Each node in the cycle would have to come after the previous one, all the way round, and so after itself.
2. To ensure one visit per node. In a DAG it makes no difference whether the mark is placed before or after the inputs, but marking first also stops infinite recursion if a cycle ever appeared.
:::

**Mathematical**

3. List every topological order of $n = a \times b$, $m = a + b$, $d = n \times m$.

::: details Answer
$a, b$ in either order, then $n, m$ in either order, then $d$: four orders.
:::

**Programming**

4. Write a function (pseudocode) that checks whether a list is a topological order.

::: details Answer
```text
seen = empty set
for node in list:
    if any input of node is not in seen: return false
    add node to seen
return true
```
:::

**Investigation**

5. Creation ids are increasing. Would sorting reachable nodes by id give a valid order? What assumption does that rely on?

## Completion criteria

- [ ] I can check whether a list is a topological order.
- [ ] I can trace post-order DFS and argue that it is correct.
- [ ] I can explain hashing and the cost of a lookup.
- [ ] I can say why deep graphs overflow, in two places.

## Next

Continue to [Gradient Accumulation](/course/part-2/theory/09-gradient-accumulation).

New terms from this lesson: [Topological order](/glossary/s-z#topological-order), [Depth-first search](/glossary/d-f#depth-first-search), [Post-order](/glossary/n-r#post-order), [Hash set](/glossary/g-m#hash-set), [Stack overflow](/glossary/s-z#stack-overflow).
