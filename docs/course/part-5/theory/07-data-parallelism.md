---
track: theory
lesson: Part V · Theory lesson 7
status: available
prerequisites:
  - text: Parallelism vs Concurrency
    link: /course/part-5/theory/06-parallelism-vs-concurrency
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/03-parallel-reductions
---

# Data Parallelism

<LessonMeta />

The mathematical expression tells us what depends on what. When every output reads only immutable inputs, assigning different outputs to different workers is straightforward. When all inputs contribute to one output, we need an explicit combination rule.

## Learning objectives

- Separate independent output mapping from dependent reductions.
- Explain broadcasting before parallel arithmetic.
- Specify reduction order and nonfinite behavior explicitly.

## 1. Map and zip independent positions {#map-and-zip}

**Data parallelism** applies one operation to different data regions. A map computes $y_i=f(x_i)$. A zipped binary map computes $z_i=f(x_i,y_i)$. With immutable inputs and distinct output slots, no iteration needs another iteration's output. This is the useful independence, not the fact that the loop syntax looks simple.

For $x=[1,2,3]$ and $f(x)=x^2$, the outputs are $[1,4,9]$. Any assignment order gives those values if `f` depends only on its argument. A closure that reads an atomic counter can be thread-safe yet give different values depending on scheduling. We require pure deterministic closures for element-wise equivalence claims; `Fn + Sync` alone proves neither property.

Tensor broadcasting happens before matching flat positions. For shapes `[2, 1]` and `[1, 3]`, broadcast shape is `[2, 3]`. Values `[[10], [20]]` and `[[1, 2, 3]]` add to `[[11,12,13],[21,22,23]]`. A broadcast view may use zero strides: several logical positions read the same physical input. Shared reads are fine. A writable broadcast output would be a different problem because logical positions could alias the same location. We allocate distinct output positions.

## 2. Reductions introduce a tree {#reductions}

A **reduction** combines a collection, such as $S=\sum_{i=0}^{N-1}x_i$. Each worker can compute a private partial, then a final stage combines partials. Real addition is associative, meaning regrouping does not change the mathematical sum. Floating-point addition rounds and is not associative: $(10^{16}+(-10^{16}))+1$ gives 1 in `f64`, while $10^{16}+((-10^{16})+1)$ gives 0.

Consequently a fast parallel `sum` with an unspecified reduction tree need not match a sequential fold. This part defines fixed contiguous chunk boundaries, applies the existing pairwise summation routine inside each chunk, collects partials in chunk order, and applies that same pairwise routine to the partials. Both sequential and parallel implementations use this two-stage definition. Worker scheduling chooses who computes a node; it does not choose the tree.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="reduction-tree" viewBox="0 0 340 368" role="img" aria-labelledby="reduction-tree-title reduction-tree-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="reduction-tree-title">A left fold versus a fixed two-stage reduction tree on four floating-point values</title>
    <desc id="reduction-tree-desc">Input 1e16, 1, minus 1e16, 1, whose exact sum is 2. A left fold keeps one running total: 1e16, then 1e16 again because adding 1 rounds away, then 0, then 1. Result 1. The fixed two-stage tree sums chunks of two: chunk 0 gives 1e16 and chunk 1 gives minus 1e16, each losing its 1; summing the partials in chunk order gives 0. Any worker may compute either chunk, but the grouping and the result are fixed.</desc>
    <text x="170" y="16" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">x = [1e16, 1, −1e16, 1]; exact sum 2</text>
    <text x="10" y="44" font-size="13" font-weight="600" fill="currentColor">left fold: one running total</text>
    <rect x="10" y="54" width="70" height="42" rx="6" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="45" y="71" text-anchor="middle" font-size="13" fill="currentColor">+ 1e16</text>
    <text x="45" y="89" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">1e16</text>
    <path d="M80 75L92 75" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M87.8 78.5L92 75L87.8 71.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="93" y="54" width="70" height="42" rx="6" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="128" y="71" text-anchor="middle" font-size="13" fill="currentColor">+ 1</text>
    <text x="128" y="89" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">1e16</text>
    <path d="M163 75L175 75" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M170.8 78.5L175 75L170.8 71.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="176" y="54" width="70" height="42" rx="6" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="211" y="71" text-anchor="middle" font-size="13" fill="currentColor">+ (−1e16)</text>
    <text x="211" y="89" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">0</text>
    <path d="M246 75L258 75" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M253.8 78.5L258 75L253.8 71.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="259" y="54" width="70" height="42" rx="6" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="294" y="71" text-anchor="middle" font-size="13" fill="currentColor">+ 1</text>
    <text x="294" y="89" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">1</text>
    <text x="10" y="118" font-size="13" fill="currentColor">result 1: the first 1 is rounded away</text>
    <text x="10" y="150" font-size="13" font-weight="600" fill="currentColor">fixed tree: chunks of 2, then the partials</text>
    <rect x="10" y="160" width="70" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="45" y="180" text-anchor="middle" font-size="13" fill="currentColor">1e16</text>
    <rect x="93" y="160" width="70" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="128" y="180" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="176" y="160" width="70" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="211" y="180" text-anchor="middle" font-size="13" fill="currentColor">−1e16</text>
    <rect x="259" y="160" width="70" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="294" y="180" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <path d="M45 190L78.5 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M73.1 211.8L78.5 211L76.8 205.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M128 190L94.5 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M96.2 205.8L94.5 211L99.9 211.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M211 190L244.5 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M239.1 211.8L244.5 211L242.8 205.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M294 190L260.5 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M262.2 205.8L260.5 211L265.9 211.8" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="31.5" y="212" width="110" height="30" rx="6" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="86.5" y="232" text-anchor="middle" font-size="13" fill="currentColor">chunk 0: 1e16</text>
    <rect x="197.5" y="212" width="110" height="30" rx="6" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252.5" y="232" text-anchor="middle" font-size="13" fill="currentColor">chunk 1: −1e16</text>
    <path d="M86.5 242L160 263" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M155 265.2L160 263L156.9 258.4" fill="none" stroke="currentColor" stroke-width="1.5" />
    <path d="M252.5 242L180 263" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M183.1 258.4L180 263L185 265.2" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="110" y="264" width="120" height="30" rx="6" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="170" y="284" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">partials: 0</text>
    <text x="10" y="318" font-size="13" fill="currentColor">result 0: each chunk loses its 1</text>
    <text x="10" y="340" font-size="13" fill="currentColor">Any worker may compute either chunk;</text>
    <text x="10" y="358" font-size="13" fill="currentColor">the grouping, and so the result, is fixed.</text>
  </svg>
  <figcaption>A four-value variant of the example above: two groupings of the same <code>f64</code> values. The chunk length is shrunk to 2 for the picture; the implementation's <code>CHUNK</code> is 4096, and <code>pairwise_sum</code> folds blocks of up to 32 values from zero.</figcaption>
</figure>

**Deterministic reduction** here means a stable arithmetic grouping for a fixed input, build and platform. It does not mean exact real arithmetic, cross-platform transcendental reproducibility, or equality with Part III's differently grouped whole-array sum. Changing chunk length is a numerical-policy change as well as a performance setting. Small whole-number tests alone cannot expose all grouping defects; use mixed magnitudes and cancellation cases.

## 3. Identities, errors and nonfinite values {#reduction-policy}

An empty sum is 0, the additive identity. An empty mean has no denominator and is an error. This course also reports an error for an empty public maximum rather than pretending there was a largest input. An internal maximum fold can use negative infinity as an identity while its wrapper checks emptiness.

NaN must remain visible. Explicitly test `is_nan()` rather than using a maximum operation that can choose the non-NaN operand. Infinities follow the arithmetic: a sum containing both positive and negative infinity becomes NaN. NaN classification is part of the contract; NaN payload bits and their precise propagation are not.

Positive and negative zero compare equal numerically. For the maximum policy, equal values retain the first logical occurrence, so `[-0.0, +0.0]` returns negative zero. An arbitrary tree can reorder equal candidates. Ordered partial collection followed by a left-to-right maximum fold preserves this policy across chunks. Use `to_bits` or sign checks when testing this distinction; `assert_eq!(-0.0, 0.0)` cannot detect it. Sum zero signs follow its stated arithmetic grouping rather than a separate first-occurrence policy.

## 4. Axis reductions preserve position {#axis}

For a `[2,3]` matrix, summing axis 1 gives one result per row, shape `[2]`; summing axis 0 gives one per column, shape `[3]`. Each output lane is independent, but each lane's internal additions must follow the selected order. A scratch `Vec<f64>` gathers strided lane values before the pairwise routine. This trades a copy for reuse of a clear reference algorithm. A direct strided reducer could avoid that copy but would need its own order and validation proof.

## 5. Reveal partials progressively {#inspect}

In the [inspector](/visual-lab/cpu-gpu-execution-inspector), first map ten elements with four CPU workers and check that outputs are disjoint. Then switch to reduction, retaining inputs and watching private partials before combination. Its balanced 3,3,2,2 assignment is a schematic example, not the fixed chunk tree of our Rust implementation. Replace small integers on paper with mixed-magnitude values to see why the grouping policy matters. The [reduction implementation](../implementation/03-parallel-reductions) makes that policy executable.

## Key ideas {#key-ideas}

- A map $y_i=f(x_i)$ with immutable inputs and distinct output slots has independent iterations. Any assignment order gives the same values if `f` depends only on its argument; equivalence claims require pure, deterministic closures.
- Broadcasting happens before matching flat positions. A broadcast input may be read from several logical positions, but each output position is allocated separately.
- A reduction combines a collection through private partials and a combine stage. Floating-point addition is not associative, so the reduction tree is part of the numerical result.
- This part fixes contiguous chunk boundaries, sums each chunk pairwise, collects partials in chunk order and sums them pairwise again. Scheduling chooses who computes a node, not the tree.
- The reduction policy is explicit: an empty sum is 0, an empty mean and an empty public maximum are errors, NaN stays visible, and the maximum keeps the first of equal values, including signed zeros.
- An axis reduction produces one independent output per lane, and each lane's additions still follow the selected order.

## Common misconceptions

- Thread-safe closures are necessarily pure. Atomics and locks allow observable side effects.
- All sum implementations must match bit for bit. The grouping is part of the numerical algorithm.
- Equal zeros cannot matter. Their signs can be observable even though equality says true.

## Knowledge check

**Conceptual.** Why are maps easier to partition than reductions?

**Mathematical.** Explain the two sums of `[1e16,-1e16,1]` with different parentheses.

**Programming.** How do ordered partials preserve a first-equal maximum policy?

**Investigation.** Why do exact sums of small positive integers provide weak reduction-order tests?

::: details Answers

A map has independent outputs; a reduction needs a combine stage. The groupings yield 1 and 0 because rounding can lose the 1. Retaining logical chunk order and folding with first-equal wins keeps the earliest equal candidate. Small integer sums may be exactly representable in every tree, hiding a change that mixed magnitudes reveal.
:::

## Completion criteria

- [ ] I can separate independent output mapping from dependent reductions.
- [ ] I can explain broadcasting before parallel arithmetic.
- [ ] I can specify reduction order and nonfinite behavior explicitly.

## Next

[Work Partitioning](/course/part-5/theory/08-work-partitioning) continues the theory. [The implementation companion](/course/part-5/implementation/03-parallel-reductions) makes these contracts executable.

New terms from this lesson: [data parallelism](/glossary/d-f#data-parallelism), [deterministic reduction](/glossary/d-f#deterministic-reduction).
