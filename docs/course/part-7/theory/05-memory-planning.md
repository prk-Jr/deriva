---
track: theory
lesson: Part VII · Theory lesson 5
status: available
prerequisites:
  - text: Operator Fusion
    link: /course/part-7/theory/04-operator-fusion
companions:
  - text: Memory Optimization
    link: /course/part-7/implementation/04-memory-optimization
---

# Memory Planning

<LessonMeta />

An executor may hold every intermediate until an invocation ends. Many of those values are useful for only a few subsequent calls. A **memory plan** specifies when an executor needs ownership of each materialized result. A first policy can release values after their last consumers without implementing an allocator.

## Learning objectives

- Trace value liveness through an ordered graph.
- Release an intermediate only after its final read while preserving the selected output.
- Separate logical live slots, shared storage and device completion.

## 1. Live values and last use {#last-use}

A value is **live** when a later operation or the caller still needs it. Consider a graph with $p=ab$, $q=p+c$, and $r=\operatorname{ReLU}(q)$, with $r$ selected. Each pending edge count starts at the number of uses in the entire execution list. Read both operands of a consumer, create its result, and then subtract one occurrence for each operand consumed. After computing $q$, the engine can release its ownership of $p$ if its remaining count has reached zero. The last use of $q$ occurs in the ReLU step.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="last-use" viewBox="0 0 340 300" role="img" aria-labelledby="last-use-title last-use-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="last-use-title">Live values while running p = ab, q = p + c, r = ReLU(q)</title>
    <desc id="last-use-desc">The plan lists nodes in order: 0 a, 1 b, 2 c (inputs), 3 p = a times b, 4 q = p plus c, 5 r = ReLU of q, the selected output. Each bar spans the steps during which a value is held, ending at the step that reads it for the last time. a is held from step 0 to step 3, b from 1 to 3, c from 2 to 4, p from 3 to 4, q from 4 to 5, and r from step 5 on, kept for the caller. Values held after inserting each step's result, before releasing: 1, 2, 3, 4, 3, 2. Values held after the releases: 1, 2, 3, 2, 1, 1. The largest peak is 4; retaining every value would hold 6.</desc>
    <text x="8" y="16" font-size="12" font-weight="600" fill="currentColor">step</text>
    <text x="8" y="34" font-size="12" font-weight="600" fill="currentColor">computes</text>
    <text x="92" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">0</text>
    <text x="92" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">a</text>
    <text x="136" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">1</text>
    <text x="136" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">b</text>
    <text x="180" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">2</text>
    <text x="180" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">c</text>
    <text x="224" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">3</text>
    <text x="224" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">p</text>
    <text x="268" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">4</text>
    <text x="268" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">q</text>
    <text x="312" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">5</text>
    <text x="312" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">r</text>
    <text x="8" y="71" font-size="13" font-weight="600" fill="currentColor">a</text>
    <path d="M70 80L334 80" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="73" y="57" width="170" height="18" rx="4" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="8" y="99" font-size="13" font-weight="600" fill="currentColor">b</text>
    <path d="M70 108L334 108" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="117" y="85" width="126" height="18" rx="4" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="8" y="127" font-size="13" font-weight="600" fill="currentColor">c</text>
    <path d="M70 136L334 136" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="161" y="113" width="126" height="18" rx="4" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="8" y="155" font-size="13" font-weight="600" fill="currentColor">p</text>
    <path d="M70 164L334 164" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="205" y="141" width="82" height="18" rx="4" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="246" y="154" text-anchor="middle" font-size="12" fill="currentColor">a·b</text>
    <text x="8" y="183" font-size="13" font-weight="600" fill="currentColor">q</text>
    <path d="M70 192L334 192" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="249" y="169" width="82" height="18" rx="4" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="290" y="182" text-anchor="middle" font-size="12" fill="currentColor">p + c</text>
    <text x="8" y="211" font-size="13" font-weight="600" fill="currentColor">r · out</text>
    <path d="M70 220L334 220" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <rect x="293" y="197" width="38" height="18" rx="4" fill="var(--vp-c-brand-soft)" stroke="currentColor" stroke-width="1.2" />
    <text x="287" y="210" text-anchor="end" font-size="12" fill="currentColor">ReLU(q)</text>
    <path d="M70 52L70 220" fill="none" stroke="var(--vp-c-divider)" stroke-width="1" />
    <text x="8" y="242" font-size="12" font-weight="600" fill="currentColor">peak</text>
    <text x="8" y="262" font-size="12" font-weight="600" fill="currentColor">after</text>
    <text x="92" y="242" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <text x="92" y="262" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <text x="136" y="242" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <text x="136" y="262" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <text x="180" y="242" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <text x="180" y="262" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <text x="224" y="242" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">4</text>
    <text x="224" y="262" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <text x="268" y="242" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <text x="268" y="262" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <text x="312" y="242" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <text x="312" y="262" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <text x="170" y="290" text-anchor="middle" font-size="13" fill="currentColor">largest peak 4; keeping every value: 6</text>
  </svg>
  <figcaption>Each bar ends at the step that reads the value for the last time, and the value is released once that step's result exists; r, the selected output, is kept for the caller. The peak row counts held values after inserting each result and before releasing, as <code>execute_planned</code> does; the after row counts them once the releases are done. The inputs come first in this order; another valid order can change the peak.</figcaption>
</figure>

Store the selected output separately as a protected ID, or count its later return as a synthetic use. Otherwise the planner sees zero consumers and can drop it immediately after computing it. Nodes with zero consumers still execute under the plan contract. A *successfully computed* unselected value with no remaining uses can release its slot as soon as nothing needs to read it.

## 2. Account for both operand edges {#edge-accounting}

Stay alert to a node that uses one result twice. For $q=p+p$, $p$ must survive both reads during the add. It has two remaining uses before the operation. Decrease the count twice after the operation has obtained its inputs. Decrease counts on the consumers that actually read values, even when multiple edges land on one index.

The release point follows the read, while peak liveness can include the consumer's newly created value and the producer values still held during that step. Define the observation point when reporting a peak. One measurement that counts only *retained slots at step boundaries* can miss a transient peak during allocation. A count computed for the actual execution list is easier to understand than one inferred from the final graph picture alone.

## 3. Store optional owned slots {#rust-slots}

A vector of `Option<Value>` lets the same index name a retained value (`Some`) or a slot with no owned value (`None`). Borrow operand values for the backend call. When the call returns, replace or take entries whose counts reached zero. `Option::take` returns the old value and leaves `None`. Dropping the old entry ends the executor's ownership. `take` on the selected slot can move the result out without cloning. Build non-`Copy` slots with an iterator or `resize_with` rather than requiring a clone of a live backend value. [Rust Option](https://doc.rust-lang.org/std/option/enum.Option.html#method.take)

Keeping every entry costs less bookkeeping and is the baseline. A general buffer pool could recycle compatible storage, but it would need rules about layout, capacity, aliasing and device execution. This lesson releases dead handles and retains the existing allocators. Holding an extra cloned CPU tensor handle can keep shared backing storage alive, even after the executor releases one slot.

## 4. Describe what a count can measure {#slot-metrics}

A slot count describes values owned by the plan. It does not count different sizes, bytes shared by views, allocator caches, or separate copies held by callers. On Metal the device can still be executing previously submitted work after the runner relinquishes its own handle. A reported fall in live plan slots is evidence about planner ownership. Showing lower allocation pressure or earlier physical reuse would require separate measurements.

Autograd poses an additional lifetime: a forward value can be needed later by a backward rule. The liveness policy in this lesson applies to a forward-only plan. The training graph keeps its existing saved tensors and differentiates them on the CPU.

## Key ideas {#key-ideas}

- A value is live while a later operation or the caller still needs it. Each pending count starts at the node's number of uses and drops by one per operand consumed; at zero the engine can release its ownership.
- Protect the selected output, either as a separate ID or with a synthetic use, so it is not dropped as soon as it is computed.
- A node used twice by one consumer, as in $q=p+p$, survives both reads, and its count decreases by two after the operation.
- A report of peak liveness must state its observation point, because counting slots at step boundaries can miss a transient peak.
- Slots are a `Vec<Option<Value>>`: `Option::take` releases a value and leaves `None`, keeping every other node's index.
- A live-slot count measures planner ownership only, not bytes or allocations. This policy applies to a forward-only plan; the training graph keeps its saved tensors for backward.

## Common misconceptions

- Zero remaining forward consumers means that the requested output should be dropped.
- One live handle equals one unique allocation.
- A forward planner can discard tensors that autograd still needs for backward.

## Knowledge check

**Conceptual.** When can the runner release an intermediate with one consumer?

**Mathematical.** For $q=p+p$, how does the remaining use count change?

**Programming.** Why use Option slots rather than removing list entries?

**Investigation.** Try checking a selected output that also has a later consumer. What must survive until the call returns?

::: details Answers

It releases the intermediate after the consuming call has read it and returned. The count decreases by two. An optional slot preserves every other node's index. The selected value survives its last ordinary use and is returned even if later operations execute.
:::

## Completion criteria

- [ ] I can count uses and protect a selected output.
- [ ] I can explain how an optional slot releases one owner.
- [ ] I can state the scope of a live-slot count.

## Next

[Kernel Selection](./06-kernel-selection) continues the course.

New terms from this lesson: [Memory planning](/glossary/g-m#memory-planning), [Value liveness](/glossary/s-z#value-liveness), [Last-use release](/glossary/g-m#last-use-release).
