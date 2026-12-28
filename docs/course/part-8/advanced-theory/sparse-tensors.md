---
track: theory
lesson: Part VIII · Advanced theory 2
status: available
prerequisites:
  - text: Memory Layout and Strides
    link: /course/part-3/theory/03-memory-layout-and-strides
companions:
  - text: Independent Research Projects
    link: /course/part-8/research-projects/independent-research-projects
---

# Sparse Tensors

<LessonMeta />

Packed dense storage reserves a slot for every logical position, including zeros. A sparse representation can store selected positions and recover the others by a rule, usually an implicit zero. The space saved by omitting zeros competes with index storage and less regular memory access.

## Learning objectives

- Encode and read a matrix in compressed sparse row storage, including empty rows.
- Compare the storage and arithmetic costs of sparse and dense execution.
- Identify numerical and gradient contracts that change when a kernel skips implicit zeros.

## 1. Separate values from positions {#sparse-structure}

A strided dense view computes an offset from its shape, offset and strides. A sparse representation carries coordinates or indexes that identify the entries it stores. **Sparsity** refers to the presence and pattern of omitted entries. A useful numerical summary is the fraction of logical positions that are zero. Avoid equating it with stored size when a format permits explicitly stored zeros or duplicate coordinates.

A coordinate list stores each selected value with its indexes. Its simple append operation suits construction, while row operations would need to search it or depend on sorting. **Compressed sparse row** (CSR) storage instead groups a two-dimensional matrix's entries by row. One array holds values and another holds corresponding column indexes. A row-offset array marks where each row begins and ends. It has one more entry than there are rows. [Netlib Templates, Compressed Row Storage](https://netlib.org/linalg/html_templates/node91.html)

## 2. Read a CSR example {#csr-example}

Use zero-based indexes and the matrix

$$
A=\begin{bmatrix}0&2&0&0\\0&0&0&0\\3&0&4&0\end{bmatrix}.
$$

The arrays are `values = [2, 3, 4]`, `columns = [1, 0, 2]` and `offsets = [0, 1, 1, 3]`. For row $i$, visit entries with stored indexes from `offsets[i]` up to but excluding `offsets[i+1]`. Row 0 owns the stored index 0. Row 1 has equal boundaries and contributes no terms. Row 2 owns stored indexes 1 and 2. With vector $x=(1,2,3,4)$, those rows yield $2(2)=4$, $0$ and $3(1)+4(3)=15$.

<figure style="margin: 1.5rem 0">
  <svg data-course-diagram="csr-arrays" viewBox="0 0 340 384" role="img" aria-labelledby="csr-arrays-title csr-arrays-desc" style="display: block; width: 100%; max-width: 340px; height: auto; margin: 0 auto" font-family="system-ui, sans-serif">
    <title id="csr-arrays-title">A 3 by 4 matrix and its compressed sparse row arrays</title>
    <desc id="csr-arrays-desc">The 3 by 4 matrix with rows 0, 2, 0, 0; 0, 0, 0, 0; and 3, 0, 4, 0. Its three nonzero entries are stored in row order: values 2, 3, 4 at stored indexes 0, 1, 2, with columns 1, 0, 2. The offsets are 0, 1, 1, 3: row 0 owns stored index 0, row 1 starts and ends at 1 so it is empty, and row 2 owns stored indexes 1 and 2. With eight-byte values and four-byte indexes and offsets, dense storage takes 96 bytes and the CSR arrays 52.</desc>
    <text x="136" y="18" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <text x="168" y="18" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <text x="200" y="18" text-anchor="middle" font-size="12" fill="currentColor">2</text>
    <text x="232" y="18" text-anchor="middle" font-size="12" fill="currentColor">3</text>
    <text x="112" y="18" text-anchor="end" font-size="12" fill="currentColor">column</text>
    <text x="112" y="47" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">row 0</text>
    <rect x="120" y="26" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="136" y="47" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="152" y="26" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="168" y="47" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">2</text>
    <rect x="184" y="26" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="200" y="47" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="216" y="26" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="232" y="47" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <text x="112" y="79" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">row 1</text>
    <rect x="120" y="58" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="136" y="79" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="152" y="58" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="168" y="79" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="184" y="58" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="200" y="79" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="216" y="58" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="232" y="79" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <text x="112" y="111" text-anchor="end" font-size="12" font-weight="600" fill="currentColor">row 2</text>
    <rect x="120" y="90" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="136" y="111" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">3</text>
    <rect x="152" y="90" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="168" y="111" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="184" y="90" width="32" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="200" y="111" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">4</text>
    <rect x="216" y="90" width="32" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="232" y="111" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <text x="102" y="142" text-anchor="end" font-size="12" fill="currentColor">stored index</text>
    <text x="142" y="142" text-anchor="middle" font-size="12" fill="currentColor">0</text>
    <text x="206" y="142" text-anchor="middle" font-size="12" fill="currentColor">1</text>
    <text x="270" y="142" text-anchor="middle" font-size="12" fill="currentColor">2</text>
    <text x="102" y="171" text-anchor="end" font-size="13" font-weight="600" fill="currentColor">values</text>
    <rect x="110" y="150" width="64" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="142" y="171" text-anchor="middle" font-size="14" fill="currentColor">2</text>
    <rect x="174" y="150" width="64" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="206" y="171" text-anchor="middle" font-size="14" fill="currentColor">3</text>
    <rect x="238" y="150" width="64" height="32" fill="var(--vp-c-brand-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="270" y="171" text-anchor="middle" font-size="14" fill="currentColor">4</text>
    <text x="102" y="203" text-anchor="end" font-size="13" font-weight="600" fill="currentColor">columns</text>
    <rect x="110" y="182" width="64" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="142" y="203" text-anchor="middle" font-size="14" fill="currentColor">1</text>
    <rect x="174" y="182" width="64" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="206" y="203" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="238" y="182" width="64" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="270" y="203" text-anchor="middle" font-size="14" fill="currentColor">2</text>
    <path d="M113 222L171 222" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="142" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">row 0</text>
    <path d="M177 222L299 222" fill="none" stroke="currentColor" stroke-width="2" />
    <text x="238" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">row 2</text>
    <path d="M174 216L174 244" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="3 2" />
    <text x="174" y="258" text-anchor="middle" font-size="12" fill="currentColor">row 1: empty, starts and ends here</text>
    <text x="102" y="295" text-anchor="end" font-size="13" font-weight="600" fill="currentColor">offsets</text>
    <rect x="110" y="274" width="48" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="134" y="295" text-anchor="middle" font-size="14" fill="currentColor">0</text>
    <rect x="158" y="274" width="48" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="182" y="295" text-anchor="middle" font-size="14" fill="currentColor">1</text>
    <rect x="206" y="274" width="48" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="230" y="295" text-anchor="middle" font-size="14" fill="currentColor">1</text>
    <rect x="254" y="274" width="48" height="32" fill="var(--vp-c-bg-soft)" stroke="var(--vp-c-divider)" stroke-width="1.5" />
    <text x="278" y="295" text-anchor="middle" font-size="14" fill="currentColor">3</text>
    <text x="170" y="332" text-anchor="middle" font-size="13" fill="currentColor">row i owns stored indexes offsets[i] up to,</text>
    <text x="170" y="350" text-anchor="middle" font-size="13" fill="currentColor">but not including, offsets[i + 1]</text>
    <text x="170" y="374" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">dense 96 bytes; these CSR arrays 52 bytes</text>
  </svg>
  <figcaption>The matrix from the text in compressed sparse row form. Shaded cells are the stored entries; the equal offsets 1, 1 are how CSR records an empty row.</figcaption>
</figure>

Let $m$ be the row count, $n$ the column count, and $k$ the count of stored values. With eight-byte values, four-byte indexes and four-byte offsets, dense storage uses $8mn$ bytes and CSR uses $12k+4(m+1)$ bytes for the three arrays. Here that gives 96 bytes versus 52 bytes. This comparison excludes shapes, allocation overhead and padding. A format restricted to four-byte offsets must also validate that its sizes and offsets fit.

## 3. Understand when sparse execution helps {#sparse-tradeoffs}

Dense matrix-vector work visits all $mn$ positions. A CSR loop visits the $k$ stored entries and walks $m$ row boundaries. It reads `x[column]` at indirect locations. Dense kernels can exploit regular address patterns and contiguous memory. Sparse traversal can spend more time on indexing, and rows of uneven length can make worker loads unequal. Converting formats or updating the stored pattern can cost enough to erase a benefit from one multiplication.

A block-sparse format records nonempty blocks and exploits dense arithmetic within each block. It can waste work on zeros inside retained blocks, so the pattern matters alongside the zero count. Neural network pruning is one way to create a sparse parameter pattern. Sparse embeddings and graph workloads can instead start with an uneven access or connectivity pattern. Measure a target operation at several densities and patterns before choosing a representation. [Memory Bandwidth](/course/part-5/theory/04-memory-bandwidth) · [Work Partitioning](/course/part-5/theory/08-work-partitioning)

## 4. Define numerical and derivative behavior {#sparse-contract}

A sparse implementation must validate equal value and column counts, monotonic row offsets, ownership of all stored entries, and in-range columns. If duplicate coordinates are permitted, state whether construction rejects them or merges them with a declared accumulation order. A Rust implementation could use checked count arithmetic and slices per row to express these constraints before entering a numeric loop.

Skipping implicit zeros preserves ordinary matrix-vector multiplication over finite real numbers. Under floating-point arithmetic, a dense term such as `0.0 * infinity` produces NaN, while skipping it can hide that NaN. Two possible contracts are to reject non-finite inputs or to define how omitted terms propagate them. For a bitwise comparison, also check signed zeros and the order of floating-point additions. The forward operation also does not decide which zeros are fixed structural absences and which could acquire a nonzero gradient during training. Those choices belong to a sparse autograd design. Deriva uses dense tensor storage.

## Common misconceptions

- Zero counts determine memory use independently of index widths and row overhead.
- A lower product count guarantees a faster kernel.
- Skipping an implicit zero preserves all dense floating-point behavior.

## Knowledge check

**Conceptual.** Why does CSR retain one extra offset after the last row?

**Mathematical.** For the layout above, how many array bytes would CSR use for a $4$ by $4$ matrix with $10$ stored values? Compare with dense.

**Programming.** What should an importer do with offsets `[0, 3, 2]`?

**Investigation.** How could two matrices with equal stored counts stress a parallel row scheduler differently?

::: details Answers

The final offset gives the exclusive end of the last row. CSR uses $12(10)+4(5)=140$ bytes while dense uses $8(4)(4)=128$. Reject decreasing offsets before using them as slice boundaries. Concentrating most entries in one row can leave other workers idle even when an evenly distributed matrix gives each worker much more similar work.
:::

## Completion criteria

- [ ] I can reconstruct rows and compute a matrix-vector product from CSR arrays.
- [ ] I can estimate storage including the index arrays.
- [ ] I can explain why non-finite data and changing sparsity complicate an implementation.

## Next

[Quantization](./quantization) changes how values are encoded rather than which positions carry explicit storage.

Experiment: [Sparse Matrix Products](/course/part-8/implementation-experiments/sparse-matrix-products) builds CSR storage and compares its product with the dense one, bit for bit.

New terms from this lesson: [Sparsity](/glossary/s-z#sparsity), [Compressed sparse row](/glossary/a-c#compressed-sparse-row).
