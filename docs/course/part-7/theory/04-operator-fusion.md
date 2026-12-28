---
track: theory
lesson: Part VII · Theory lesson 4
status: available
prerequisites:
  - text: Graph Optimization
    link: /course/part-7/theory/03-graph-optimization
companions:
  - text: Operator Fusion Experiments
    link: /course/part-7/implementation/03-operator-fusion-experiments
---

# Operator Fusion

<LessonMeta />

Two element-wise operations can make two passes over the same data. If an intermediate has a single consumer, that consumer may calculate each intermediate element as it needs it. **Operator fusion** combines work from multiple operations into one execution step. The approach can reduce memory traffic without changing which arithmetic operations are applied.

## Learning objectives

- Estimate how much logical element traffic one fusion can remove.
- Decide whether an adjacent multiply and add can share a loop.
- Explain the numerical difference between loop fusion and fused multiply-add.

## 1. Trace an intermediate {#intermediate-traffic}

Let $a_i$, $b_i$, and $c_i$ be elements at the same index $i$ in equally shaped tensors. A two-pass program first writes $p_i=a_ib_i$ and then writes $q_i=p_i+c_i$. The two passes read $a_i$, $b_i$, $p_i$ and $c_i$, and write $p_i$ and $q_i$. A one-pass program computes $p_i$ in a local scalar before producing $q_i$. It reads the same three inputs but avoids writing and rereading a tensor of intermediate elements.

For $N$ elements with 8-byte words, the unfused expression accounts for $6\times8N$ bytes of logical array traffic and the fused expression for $4\times8N$. The difference is $16N$ bytes, an accounting estimate. Caches and memory controllers determine how much traffic reaches any particular memory interface. Shape checks, work scheduling and allocation have costs too. The expression alone does not establish a speedup.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="fusion-traffic" viewBox="0 0 340 314" role="img" aria-labelledby="fusion-traffic-title fusion-traffic-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="fusion-traffic-title">Array traffic of q = a·b + c in two passes and in one fused pass</title>
    <desc id="fusion-traffic-desc">Unfused, two passes: the first reads arrays a and b and writes array p; the second reads p and c and writes q. That is four reads and two writes, 6 times 8N bytes for N eight-byte elements. Fused, one pass: read a, b and c, keep the product p in a local scalar, add c and write q: three reads and one write, 4 times 8N bytes. The difference is 16N bytes of logical array traffic.</desc>
    <text x="10" y="16" font-size="13" font-weight="600" fill="currentColor">two passes</text>
    <rect x="10" y="28" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="30" y="48" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">a</text>
    <rect x="60" y="28" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="48" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">b</text>
    <circle cx="160" cy="43" r="14" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <text x="160" y="48" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">×</text>
    <path d="M100 43L145 43" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M140.8 46.5L145 43L140.8 39.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="122" y="37" text-anchor="middle" font-size="12" fill="currentColor">read</text>
    <path d="M174 43L229 43" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M224.8 46.5L229 43L224.8 39.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="202" y="37" text-anchor="middle" font-size="12" fill="currentColor">write</text>
    <rect x="230" y="28" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="250" y="48" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">p</text>
    <rect x="10" y="78" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="30" y="98" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">p</text>
    <rect x="60" y="78" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="80" y="98" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">c</text>
    <circle cx="160" cy="93" r="14" fill="var(--vp-c-bg-soft)" stroke="currentColor" stroke-width="1.5" />
    <text x="160" y="98" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">+</text>
    <path d="M100 93L145 93" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M140.8 96.5L145 93L140.8 89.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="122" y="87" text-anchor="middle" font-size="12" fill="currentColor">read</text>
    <path d="M174 93L229 93" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M224.8 96.5L229 93L224.8 89.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <text x="202" y="87" text-anchor="middle" font-size="12" fill="currentColor">write</text>
    <rect x="230" y="78" width="40" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="250" y="98" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">q</text>
    <text x="10" y="132" font-size="13" fill="currentColor">reads a, b, p, c; writes p, q</text>
    <text x="10" y="150" font-size="13" font-weight="600" fill="currentColor">6 array accesses: 6 × 8N bytes</text>
    <text x="10" y="184" font-size="13" font-weight="600" fill="currentColor">one pass</text>
    <rect x="10" y="196" width="34" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="27" y="216" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">a</text>
    <rect x="50" y="196" width="34" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="67" y="216" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">b</text>
    <rect x="90" y="196" width="34" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="107" y="216" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">c</text>
    <path d="M128 211L147 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M142.8 214.5L147 211L142.8 207.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="148" y="190" width="120" height="42" rx="6" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="208" y="206" text-anchor="middle" font-size="12" fill="currentColor">p = a·b (a local)</text>
    <text x="208" y="223" text-anchor="middle" font-size="12" fill="currentColor">q = p + c</text>
    <path d="M268 211L289 211" fill="none" stroke="currentColor" stroke-width="1.5" /><path d="M284.8 214.5L289 211L284.8 207.5" fill="none" stroke="currentColor" stroke-width="1.5" />
    <rect x="290" y="196" width="34" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="307" y="216" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">q</text>
    <text x="10" y="260" font-size="13" fill="currentColor">reads a, b, c; writes q</text>
    <text x="10" y="278" font-size="13" font-weight="600" fill="currentColor">4 array accesses: 4 × 8N bytes</text>
    <text x="10" y="304" font-size="13" fill="currentColor">difference 16N bytes of logical traffic</text>
  </svg>
  <figcaption>The fused loop still rounds twice, product then sum; it only skips the intermediate array. The byte counts are an accounting model, not a measured speedup.</figcaption>
</figure>

## 2. The single-consumer rule {#single-consumer}

The teaching rule examines an adjacent CPU multiply and add. A consumer is an operation that reads another node's result. The multiply must occur immediately before the add, have exactly one operand use across the plan, and be different from the selected output. If a different node reads the product, skipping its tensor would hide that value. If the add uses the product twice, the two operand positions are already two uses.

Preserve whether the product is the left or right add operand, and preserve both operands of the multiply. Keep the equal-shape contract. Validate the multiplication shape before the addition shape so the same erroneous step is reported first. Requiring adjacency avoids moving fallible work past intervening operations.

## 3. Keep two rounding operations {#rounding-order}

Write $\operatorname{round}(z)$ for the floating-point representation used for the exact number $z$ under rounding. A separate multiply followed by add behaves as $\operatorname{round}(\operatorname{round}(ab)+c)$. A fused multiply-add evaluates the mathematical result with a single final rounding. Rust's `f64::mul_add` provides that different operation. The name **fused multiply-add**, or FMA, refers to rounded arithmetic, not to how many arrays a loop traverses. One loop can preserve a separately rounded product and add. [Rust documentation for mul_add](https://doc.rust-lang.org/std/primitive.f64.html#method.mul_add)

For a witness in `f64`, choose $a=1+2^{-27}$, $b=1-2^{-27}$, and $c=-1$. The exact product is $1-2^{-54}$, halfway between $1$ and the next representable number below $1$. Round-to-nearest with ties to even gives $1$, then subtracting $1$ gives zero. An FMA retains $-2^{-54}$ in its result. Replacing separate arithmetic with FMA would therefore change this graph's reference behavior.

## 4. Express the fused loop in Rust {#rust-fusion}

A loop or iterator combination walks the logical tensor elements, forms the product and then adds the third element into an output value. Rust's `zip` stops when its shortest iterator ends, so it must follow shape validation. Traversing logical elements makes cropped or transposed views behave like their values. Indexing the backing slice directly would confuse positions in a view with positions in storage. A vector collects the output in the plan's logical order. Part III explains [logical indexing](/course/part-3/theory/03-memory-layout-and-strides) and [iterating element-wise](/course/part-3/theory/06-element-wise-operations).

As alternatives, two calls to existing tensor kernels minimize specialized code but allocate the intermediate. A general graph compiler could fuse more patterns but would need shape, failure-order and rounding tests for every rule. The Part VII experiment implements one CPU pattern and leaves Metal on its original separate kernels.

## Key ideas {#key-ideas}

- Operator fusion combines work from several operations into one execution step. Fusing $p_i=a_ib_i$ and $q_i=p_i+c_i$ keeps $p_i$ in a local scalar instead of writing and rereading a tensor.
- For $N$ elements of 8 bytes the logical traffic drops from $6\times8N$ to $4\times8N$ bytes. This is an accounting estimate, not proof of a speedup.
- The rule fuses an adjacent CPU multiply and add only when the product has exactly one operand use and is not the selected output. It keeps operand order and validates the multiply shape before the add shape.
- Loop fusion keeps two roundings, $\operatorname{round}(\operatorname{round}(ab)+c)$. A fused multiply-add rounds once and can give a different result, as the witness $a=1+2^{-27}$, $b=1-2^{-27}$, $c=-1$ shows.
- The fused Rust loop walks logical elements with `zip` after shape validation, so views behave like their values. Metal keeps its original separate kernels.

## Common misconceptions

- A fused loop must use one rounded FMA.
- An avoided tensor necessarily saves the estimated bytes at main memory.
- A producer with two operand edges has one use when both edges enter the same operation.

## Knowledge check

**Conceptual.** What is the selected fusion's policy when the intermediate is the requested output?

**Mathematical.** For $N=250$ elements, how much logical array traffic is avoided in the model?

**Programming.** Why does checking equal shape belong before zipping iterators?

**Investigation.** Try a rounding witness, a shared use, and an input with NaN to test a candidate fusion.

::: details Answers

The rule retains the intermediate as an ordinary node. The model avoids $16\times250=4000$ bytes. A zip could truncate a mismatched input and suppress a shape error. The witness above distinguishes two rounding operations from FMA. Shared use should refuse the rule, and a NaN input should remain visible in both CPU paths.
:::

## Completion criteria

- [ ] I can trace the traffic model and say what it omits.
- [ ] I can list the rewrite's guards.
- [ ] I can distinguish loop fusion from FMA.

## Next

[Memory Planning](./05-memory-planning) continues the course.

New terms from this lesson: [Operator fusion](/glossary/n-r#operator-fusion), [Fused multiply-add](/glossary/d-f#fused-multiply-add), [Single-consumer intermediate](/glossary/s-z#single-consumer-intermediate).
