---
track: theory
lesson: Part V · Theory lesson 3
status: available
prerequisites:
  - text: Cores and Threads
    link: /course/part-5/theory/02-cores-and-threads
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/04-optimized-matrix-multiplication
---

# Cache Hierarchy

<LessonMeta />

Suppose a cook keeps frequently used ingredients on a nearby counter and bulk supplies in a storeroom. The counter helps only while the next recipe uses those ingredients before they are replaced. CPU caches play a related role: they retain copies of memory data near execution resources. The analogy explains reuse, not exact hardware timing.

## Learning objectives

- Explain cache lines, hits, misses and locality.
- Relate loop order and working set to tensor access.
- Distinguish a storage-size calculation from a cache measurement.

## 1. A hierarchy of copies {#hierarchy}

A **cache hit** finds requested data in a cache; a **cache miss** needs another level. Many processors have several cache levels, commonly called L1, L2 and L3, with different capacities and access costs. Which levels exist, which cores share them, line size and replacement behavior depend on the actual processor. Main memory is farther down the conceptual hierarchy; registers hold the immediate operands of instructions. Neither the names nor a sketch imply universal capacities or latencies.

Caches move data in **cache lines**, fixed-size regions on a particular implementation. Spatial locality means nearby addresses are used close together in time; temporal locality means the same address is reused. Part III introduced [row-major layout](/course/part-3/theory/03-memory-layout-and-strides). Walking one row uses consecutive values; walking a column generally skips values. A miss can fetch neighbors that a row walk will soon use, while a column walk may leave most of them unused.

64-byte data cache lines are common on x86 processors. The Apple M3 used in this course reports a 128-byte cache line. Check your own machine before choosing a line size for a calculation. [Intel optimization manual, cache parameters](https://cdrdv2-public.intel.com/814199/356477-Optimization-Reference-Manual-V2-002.pdf#page=33)

- On macOS, run `sysctl hw.cachelinesize hw.l1icachesize hw.l1dcachesize hw.l2cachesize` for the reported line size and cache capacities. On Apple silicon with multiple core types, inspect the `hw.perflevel` entries with `sysctl -a | grep '^hw\.perflevel'` before attributing a capacity to every core. [Apple XNU hardware queries](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_mib.c)
- On Linux, run `lscpu --caches` to see cache capacities and topology. With glibc, `getconf LEVEL1_DCACHE_LINESIZE` queries the L1 data line size in bytes when available. Check whether the reported size is for one cache or a summary across shared caches. [util-linux lscpu manual](https://man7.org/linux/man-pages/man1/lscpu.1.html) · [glibc getconf source](https://github.com/bminor/glibc/blob/master/posix/getconf.c)

## 2. Count a working set {#working-set}

The **working set** is the data actively reused during a phase. Let $r$ and $c$ denote tile rows and columns. An `f64` tile occupies $8rc$ bytes of values. A $4\times8$ tile therefore contains 32 numbers and 256 bytes. This does not establish how many physical cache lines it occupies: starting alignment, actual line size and simultaneous other data matter.

For a hypothetical cache line of $L=64$ bytes, an aligned consecutive row of eight `f64` values occupies one line. Selecting eight values 64 bytes apart touches eight lines, despite using the same 64 bytes of useful values. The chosen $L$ is a teaching assumption, not a measured property of your computer. Wider strides can reduce useful work per fetched line.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="cache-lines" viewBox="0 0 340 332" role="img" aria-labelledby="cache-lines-title cache-lines-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="cache-lines-title">Cache lines touched by a row walk and by a column walk</title>
    <desc id="cache-lines-desc">An 8 by 8 matrix of f64 values stored row-major. Each row is 8 values of 8 bytes, 64 bytes, so with an assumed aligned 64-byte cache line each row is one line, labelled line 0 to line 7. Row 2 is outlined: its 8 values touch 1 line. Column 5 is outlined with a dashed line: its 8 values are 64 bytes apart and touch 8 lines, for the same 64 bytes of useful values.</desc>
    <text x="170" y="16" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">8 × 8 f64 matrix, row-major; lines of L = 64 bytes</text>
    <rect x="20" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="53" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="34" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="53" font-size="12" fill="currentColor">line 0</text>
    <rect x="20" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="81" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="62" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="81" font-size="12" fill="currentColor">line 1</text>
    <rect x="20" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="109" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="90" width="28" height="28" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="109" font-size="12" fill="currentColor">line 2</text>
    <rect x="20" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="137" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="118" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="137" font-size="12" fill="currentColor">line 3</text>
    <rect x="20" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="165" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="146" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="165" font-size="12" fill="currentColor">line 4</text>
    <rect x="20" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="193" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="174" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="193" font-size="12" fill="currentColor">line 5</text>
    <rect x="20" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="221" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="202" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="221" font-size="12" fill="currentColor">line 6</text>
    <rect x="20" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="48" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="76" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="104" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="132" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="160" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="174" y="249" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">•</text>
    <rect x="188" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <rect x="216" y="230" width="28" height="28" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="252" y="249" font-size="12" fill="currentColor">line 7</text>
    <rect x="22" y="92" width="220" height="24" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.5" />
    <rect x="163" y="37" width="22" height="218" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="5 3" />
    <text x="10" y="284" font-size="13" fill="currentColor">solid outline, row 2: 8 values, 64 bytes, 1 line</text>
    <text x="10" y="304" font-size="13" fill="currentColor">dashed outline, column 5: 8 values 64 bytes</text>
    <text x="10" y="322" font-size="13" fill="currentColor">apart, 8 lines for the same 64 bytes</text>
  </svg>
  <figcaption>The 64-byte line is the text's teaching assumption, not your processor's: the Apple M3 reports 128 bytes. Walking a row uses every fetched byte; walking a column fetches a whole line for each value.</figcaption>
</figure>

A block containing 256 by 64 `f64` values occupies $256\cdot64\cdot8=131072$ bytes, or 128 KiB, where one KiB is 1024 bytes. This is a payload-size calculation. It does not prove the block fits a particular cache, remains resident, or is the best block size.

## 3. Reuse changes loop design {#reuse}

For $C_{ij}=\sum_p A_{ip}B_{pj}$, a textbook row-major loop over $i$, then $j$, then $p$ walks a column of $B$. Reordering to $i,p,j$ lets the inner loop visit consecutive entries of a row of $B$ and $C$, reusing one $A_{ip}$. Each individual $C_{ij}$ can still receive products in increasing $p$ order. This distinguishes changing interleaving between outputs from changing addition order within an output.

**Blocking** restricts work to submatrices before moving on, seeking reuse before eviction. **Packing** copies a selected panel into a layout suitable for a small kernel. Both appear in [matrix multiplication](./11-blas#packing). Packing adds reads, writes and buffer space; reuse must repay that cost. A simple loop may win for a tiny matrix. Cache-friendly code is a hypothesis to benchmark, not proof of an optimization.

## 4. Separate ownership from cache coherence {#false-sharing}

Different workers may legally write different `f64` elements that reside on one physical cache line. **Cache coherence** keeps participating cores' views of shared memory consistent. Repeated ownership transfers of a line can cost time even when the workers never touch the same element. This is **false sharing**: sharing a line without intentionally sharing a variable. Large contiguous output chunks often reduce boundary sharing compared with alternating individual output elements, but the effect depends on layout and execution.

Safe borrowing rules prevent data races; they do not promise absence of false sharing. Adding a mutex does not improve this access pattern. Better partitioning can address it without introducing shared writes.

## 5. Inspect what the picture omits {#inspect}

The [execution inspector](/visual-lab/cpu-gpu-execution-inspector) leaves caches out. Select element-wise CPU work and identify adjacent output chunks. Sketch a hypothetical line crossing one chunk boundary, then another layout where workers alternate elements. Explain why both assignments can be race-free but have different line-sharing behavior. Do not interpret animation steps as cache misses. The [matrix experiment](../implementation/04-optimized-matrix-multiplication) measures complete methods; a hardware counter study would be needed to attribute a difference specifically to misses.

## Key ideas {#key-ideas}

- Caches keep copies of memory data near execution resources. A hit finds the data in a cache; a miss needs another level. Levels, sizes and line size depend on the actual processor.
- Caches move data in cache lines. In row-major layout a row walk uses consecutive values, while a column walk generally skips values and can waste most of each fetched line.
- The working set is the data actively reused during a phase. An `f64` tile of $r$ by $c$ values holds $8rc$ bytes, but that payload size alone does not show how it fits or stays in a cache.
- Loop order changes reuse: for $C_{ij}=\sum_p A_{ip}B_{pj}$, the $i,p,j$ order walks rows of $B$ and $C$ and reuses one $A_{ip}$. Blocking and packing seek more reuse, and must be benchmarked.
- Workers writing different elements on one cache line can still slow each other through cache coherence (false sharing). Safe borrowing prevents data races, not false sharing; better partitioning can reduce it.

## Common misconceptions

- A cache miss is a correctness error. It is a request served from elsewhere.
- A 128 KiB tile must fit L2. Capacity and competing data are machine-specific.
- Disjoint mutable slices cannot false-share. Language regions and physical cache lines have different boundaries.

## Knowledge check

**Conceptual.** Distinguish spatial and temporal locality.

**Mathematical.** How many bytes of values are in a 16 by 16 `f64` tile?

**Programming.** Why can changing i-j-p to i-p-j help row-major access?

**Investigation.** Draw two disjoint worker slices sharing a hypothetical line. Would the borrow checker reject them?

::: details Answers

Spatial locality reuses neighbors; temporal locality reuses the same location. The tile payload is 2048 bytes. The j-inner loop reads consecutive B and C values and reuses A. Borrowing permits disjoint elements even when a hardware line spans their boundary. Only measurement establishes whether false sharing matters in a run.
:::

## Completion criteria

- [ ] I can explain cache lines, hits, misses and locality.
- [ ] I can relate loop order and working set to tensor access.
- [ ] I can distinguish a storage-size calculation from a cache measurement.

## Next

[Memory Bandwidth](/course/part-5/theory/04-memory-bandwidth) continues the theory. [The implementation companion](/course/part-5/implementation/04-optimized-matrix-multiplication) makes these contracts executable.

New terms from this lesson: [cache](/glossary/a-c#cache), [cache hit](/glossary/a-c#cache-hit), [cache miss](/glossary/a-c#cache-miss), [temporal locality](/glossary/s-z#temporal-locality), [working set](/glossary/s-z#working-set), [cache coherence](/glossary/a-c#cache-coherence), [false sharing](/glossary/d-f#false-sharing).
