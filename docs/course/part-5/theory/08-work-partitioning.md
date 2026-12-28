---
track: theory
lesson: Part V · Theory lesson 8
status: available
prerequisites:
  - text: Data Parallelism
    link: /course/part-5/theory/07-data-parallelism
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/02-parallel-tensor-operations
---

# Work Partitioning

<LessonMeta />

A parallel loop needs more than a worker count. It needs a rule assigning every output exactly once. Good partitioning is both a correctness argument and a performance choice.

## Learning objectives

- Compute balanced partitions and ceiling-sized chunks.
- Use mutable slice borrowing to prove unique output ownership.
- Distinguish chunk size, task size and worker count.

## 1. Cover the work without overlap {#partitions}

Let $N$ be the element count and $P>0$ the requested workers. A balanced partition uses quotient $q=\lfloor N/P\rfloor$ and remainder $r=N\bmod P$. The floor means round down; the remainder is what remains after dividing into equal integer groups. Give $q+1$ elements to the first $r$ workers and $q$ to the rest. For $N=10,P=4$, $q=2,r=2$, producing lengths 3,3,2,2.

Another valid strategy chooses chunk size $c=\max(1,\lceil N/P\rceil)$, where the ceiling rounds up. Consecutive chunks then have at most $c$ elements: 10 elements with 4 requested workers give lengths 3,3,3,1. The scoped Rust lesson uses this simpler slice-chunk strategy. The visual lab uses balanced lengths. Both cover positions 0 through 9 once; they are different partition algorithms, so do not use the diagram as a trace of that function.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="partitions" viewBox="0 0 340 236" role="img" aria-labelledby="partitions-title partitions-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="partitions-title">Ten elements over four workers: balanced lengths versus ceiling chunks</title>
    <desc id="partitions-desc">Ten positions, 0 to 9, over four workers. Balanced partition with quotient 2 and remainder 2: worker 0 gets [0,3), worker 1 [3,6), worker 2 [6,8), worker 3 [8,10): lengths 3, 3, 2, 2. Ceiling chunks of size 3: [0,3), [3,6), [6,9), [9,10): lengths 3, 3, 3, 1. Thick lines mark chunk boundaries; both cover every position exactly once.</desc>
    <text x="15" y="20" font-size="13" font-weight="600" fill="currentColor">balanced: q = 2, r = 2 (the visual lab)</text>
    <rect x="15" y="30" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="30.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="46" y="30" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="61.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="77" y="30" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <path d="M15 26L15 64" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="61.5" y="78" text-anchor="middle" font-size="12" fill="currentColor">[0,3)</text>
    <text x="61.5" y="94" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w0</text>
    <rect x="108" y="30" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="123.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="139" y="30" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="154.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">4</text>
    <rect x="170" y="30" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="185.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">5</text>
    <path d="M108 26L108 64" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="154.5" y="78" text-anchor="middle" font-size="12" fill="currentColor">[3,6)</text>
    <text x="154.5" y="94" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w1</text>
    <rect x="201" y="30" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="216.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">6</text>
    <rect x="232" y="30" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="247.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">7</text>
    <path d="M201 26L201 64" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="232" y="78" text-anchor="middle" font-size="12" fill="currentColor">[6,8)</text>
    <text x="232" y="94" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w2</text>
    <rect x="263" y="30" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="278.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">8</text>
    <rect x="294" y="30" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="309.5" y="50" text-anchor="middle" font-size="13" fill="currentColor">9</text>
    <path d="M263 26L263 64" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="294" y="78" text-anchor="middle" font-size="12" fill="currentColor">[8,10)</text>
    <text x="294" y="94" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w3</text>
    <path d="M325 26L325 64" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="15" y="140" font-size="13" font-weight="600" fill="currentColor">ceiling chunks: c = 3 (the scoped Rust lesson)</text>
    <rect x="15" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="30.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">0</text>
    <rect x="46" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="61.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">1</text>
    <rect x="77" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="92.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">2</text>
    <path d="M15 146L15 184" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="61.5" y="198" text-anchor="middle" font-size="12" fill="currentColor">[0,3)</text>
    <text x="61.5" y="214" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w0</text>
    <rect x="108" y="150" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="123.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">3</text>
    <rect x="139" y="150" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="154.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">4</text>
    <rect x="170" y="150" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="185.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">5</text>
    <path d="M108 146L108 184" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="154.5" y="198" text-anchor="middle" font-size="12" fill="currentColor">[3,6)</text>
    <text x="154.5" y="214" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w1</text>
    <rect x="201" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="216.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">6</text>
    <rect x="232" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="247.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">7</text>
    <rect x="263" y="150" width="31" height="30" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="278.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">8</text>
    <path d="M201 146L201 184" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="247.5" y="198" text-anchor="middle" font-size="12" fill="currentColor">[6,9)</text>
    <text x="247.5" y="214" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w2</text>
    <rect x="294" y="150" width="31" height="30" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="309.5" y="170" text-anchor="middle" font-size="13" fill="currentColor">9</text>
    <path d="M294 146L294 184" fill="none" stroke="currentColor" stroke-width="2.5" />
    <text x="309.5" y="198" text-anchor="middle" font-size="12" fill="currentColor">[9,10)</text>
    <text x="309.5" y="214" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">w3</text>
    <path d="M325 146L325 184" fill="none" stroke="currentColor" stroke-width="2.5" />
  </svg>
  <figcaption>Two valid partitions of the same ten positions. Thick lines mark chunk boundaries and <code>w0</code> to <code>w3</code> name the chunks; which thread runs a chunk, and when, is not part of either.</figcaption>
</figure>

For $N=0$ there are no nonempty chunks. The `.max(1)` prevents a zero chunk argument because slice chunk iterators reject size zero; it does not invent an output element. With fewer elements than workers, launching only nonempty chunks avoids workers with nothing to do.

## 2. Borrow disjoint outputs {#disjoint-slices}

Rust allows many shared references to input data or one exclusive mutable reference to a particular output region. `split_at_mut(mid)` safely partitions a mutable slice into two non-overlapping regions. `chunks_mut(c)` generalizes this into consecutive non-overlapping pieces, with a shorter last piece when needed. The references borrow existing memory rather than copy it.

Moving one chunk reference into each scoped closure gives each worker its own `&mut [f64]`. Workers share only read-only input slices and `&f`. This is a static ownership proof: there is no need for one output mutex or a lock per element. Index arithmetic over one shared mutable vector would obscure the proof, and raw pointers would introduce avoidable unsafe reasoning.

In Rayon's `par_chunks_mut(c)`, the iterator provides the same disjoint-region contract while its scheduler decides how chunks become jobs. For paired input/output chunks, validate full lengths first; even indexed `zip` is correspondence, not necessarily a full-length assertion. `chunks_exact_mut` excludes a remainder; use it only when divisibility is proven or process the remainder separately.

`zip` pairs output chunk $k$ with input chunk $k$, so each task writes one disjoint region of the output. Each snippet is a complete program. Rayon snippets need a package that depends on `rayon = "1.12.0"`, as `deriva-cpu` does from [the parallel lesson](../implementation/02-parallel-tensor-operations); save one as `examples/try_it.rs` there and run `cargo run -p deriva-cpu --example try_it`. In the course workspace, Cargo also warns `missing documentation for the crate`, because the workspace enables the `missing_docs` lint; a first line such as `//! Trying out a primitive.` silences it.

```rust
use rayon::prelude::*;

fn main() {
    let input: Vec<f64> = (0..10).map(f64::from).collect();
    let mut output = vec![0.0; input.len()];
    // Chunk k of the output pairs with chunk k of the input: lengths 4, 4, 2.
    output
        .par_chunks_mut(4)
        .zip(input.par_chunks(4))
        .for_each(|(out, inp)| {
            for (o, &x) in out.iter_mut().zip(inp) {
                *o = 2.0 * x;
            }
        });
    println!("{output:?}");
}
```

It prints `[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]`. Ten elements in chunks of 4 give chunks of 4, 4 and 2 on both sides; the last pair is shorter but still matched.

## 3. Grain size controls overhead {#grain-size}

**Grain size** describes useful work per scheduled unit. A chunk is a data region; a task is schedulable work; a worker executes tasks. One worker can execute many chunks, and one Rayon job may process multiple iterator items. Setting chunk length to 4096 does not request 4096 threads.

Tiny tasks make scheduling and synchronization a large fraction of time. Very large tasks can leave workers idle when one expensive chunk remains. **Load balance** concerns equal work, not just equal element counts: a mapping closure with input-dependent cost can make equal-sized chunks unequal in time. Work stealing helps only while enough independent tasks remain.

A simplified model is $T\approx W/P+Kh+T_{\text{tail}}$, where $W$ is useful one-worker work, $K$ task count, $h$ average task overhead and $T_{\text{tail}}$ time lost to imbalance and other residual work. These are explanatory quantities, not measured constants. Increasing $K$ can improve balance while increasing $Kh$.

## 4. Partition by outputs in matrix products {#matrix-rows}

Different output rows can be computed independently while sharing inputs. Assigning contiguous row blocks limits shared writes and supports reusable packed inputs. Splitting one output dot product among workers instead requires partial sums and a merge, changing its addition tree. The [matrix lesson](./11-blas#numerical-contract) chooses output-row tasks to preserve increasing depth order within each dot product.

`usize` counts sizes and indices. Arithmetic for buffer sizes must use checked operations where overflow would invalidate allocation or slicing. Saturating work estimates can be appropriate only for a dispatch comparison: if an estimate exceeds representable size, treating it as huge still selects the large-work branch. Saturation must not replace checked allocation sizes.

## 5. Predict before revealing {#inspect}

In the [inspector](/visual-lab/cpu-gpu-execution-inspector), predict the balanced lengths for 11 elements and 4 CPU workers before stepping. Then compute the ceiling-chunk assignment separately. Mark each interval as half-open, such as `[0,3)`: it includes 0,1,2 and excludes 3. Both constructions should form a complete, non-overlapping cover. Their execution order remains unspecified.

## Key ideas {#key-ideas}

- A partition must assign every output exactly once. A balanced partition gives $q+1$ elements to the first $r$ workers and $q$ to the rest; ceiling chunks use size $c=\max(1,\lceil N/P\rceil)$.
- `split_at_mut` and `chunks_mut` split one mutable slice into non-overlapping regions. Giving each worker its own `&mut [f64]` is a static proof of unique output ownership, with no locks.
- Rayon's `par_chunks_mut` keeps the same disjoint-region contract while its scheduler decides how chunks become jobs. Validate full lengths before pairing chunks with `zip`.
- Chunk, task and worker are different things. Grain size trades scheduling overhead against load balance, as in the simplified model $T\approx W/P+Kh+T_{\text{tail}}$.
- Matrix products partition by output rows, which keeps the increasing depth order inside each dot product. Buffer-size arithmetic must use checked operations.

## Common misconceptions

- Chunk size is worker count. Chunks describe data; workers execute jobs.
- Equal elements guarantee equal time. Per-element cost may vary.
- A correct division formula makes overflow irrelevant. Allocation and indexing still need validated arithmetic.

## Knowledge check

**Conceptual.** What two properties must output partitions satisfy?

**Mathematical.** Partition 11 elements over 4 workers using both rules.

**Programming.** Why is `chunks_mut` useful for safe parallel writes?

**Investigation.** Test lengths just below, at and above a chunk boundary. What defects can those expose?

::: details Answers

Partitions must cover all outputs and not overlap. Balanced sizes are 3,3,3,2; ceiling chunks also give 3,3,3,2 for this case, although 10 elements distinguish the rules. `chunks_mut` supplies disjoint exclusive borrows. Boundary tests expose lost tails, duplicate writes and zero-size mistakes; include 0 and worker counts larger than length as well.
:::

## Completion criteria

- [ ] I can compute balanced partitions and ceiling-sized chunks.
- [ ] I can use mutable slice borrowing to prove unique output ownership.
- [ ] I can distinguish chunk size, task size and worker count.

## Next

[Synchronization](/course/part-5/theory/09-synchronization) continues the theory. [The implementation companion](/course/part-5/implementation/02-parallel-tensor-operations) makes these contracts executable.

New terms from this lesson: [work partitioning](/glossary/s-z#work-partitioning), [grain size](/glossary/g-m#grain-size), [load balance](/glossary/g-m#load-balance).
