---
track: theory
lesson: Part V · Theory lesson 1
status: available
prerequisites:
  - text: Numerical Precision in Tensor Computing
    link: /course/part-3/theory/09-numerical-precision-in-tensor-computing
companions:
  - text: Implementation companion
    link: /course/part-5/implementation/01-sequential-tensor-operations
---

# How a CPU Works

<LessonMeta />

A tensor expression such as `y = x * 2` describes a result. A processor needs a sequence of concrete actions to produce that result. Start with one element: read its value, multiply it and store the answer. Repeating this simple story is the foundation of this part.

## Learning objectives

- Trace a tensor operation from Rust source to loads, arithmetic and stores.
- Distinguish an instruction, register and kernel.
- Explain the slice-based sequential reference before optimizing it.

## 1. Instructions act on stored values {#instructions}

A **CPU**, central processing unit, executes machine instructions. An instruction is an operation encoded for an instruction set architecture, or **ISA**: the contract between machine code and a processor that implements it. Rust source is not that encoding. The compiler translates source, chooses instructions and optimizes the translation.

A **register** is a small named storage location used by instructions. A conceptual iteration loads `x[i]` from memory into a register, multiplies it by 2, then stores the result to `y[i]`. A load reads memory; a store writes it. The actual compiler can combine or rearrange actions while preserving the language's permitted behavior. The ISA describes visible behavior; a particular processor's internal implementation is its **microarchitecture**. Pipelines overlap stages of different instructions, so this conceptual sequence is not a promise of one action per clock tick. [Intel's architecture manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html) distinguish the programming environment and instruction reference from optimization guidance; this course does not assume that every CPU is an Intel processor.

Deep-learning operations use this machinery repeatedly: activations transform elements, reductions combine them and matrix products reuse them. A high clock frequency alone does not determine their running time. Dependencies between instructions and movement of data can prevent arithmetic units from staying busy.

## 2. Count work before timing it {#work}

Let $N$ be the number of elements and $y_i=2x_i$ the output at position $i$, with $0\le i<N$. The subscript selects an element; it is not multiplication. The mathematical work is $N$ multiplications. With eight-byte `f64` inputs and outputs, a simple logical traffic count is $8N+8N=16N$ bytes. For three elements, these counts are 3 multiplications and 48 bytes. They are derived counts, not observed memory-controller traffic or measured time.

The distinction matters: caches can serve repeated reads; stores can incur additional traffic; loop control also executes instructions. Later lessons use such counts to form hypotheses rather than to manufacture benchmark results.

## 3. Rust makes the kernel boundary explicit {#rust-kernels}

A **kernel** here is a small computation over numeric buffers, not an operating-system kernel. The sequential lesson uses `map_into(out, input, f)`: read corresponding inputs and write existing output slots. It separates arithmetic from tensor allocation and shape handling.

| Primitive | Meaning and reason here | Alternative and cost |
| --- | --- | --- |
| `&[f64]` | Shared borrowed slice: pointer plus length, without copying values | Owning a new vector would copy or transfer ownership unnecessarily · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `&mut [f64]` | Exclusive borrowed output region | Returning a vector is convenient but includes allocation in every call · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |
| `Vec<f64>` | Owned growable contiguous storage used by the wrapper | A fixed array needs a compile-time length |
| `F: Fn(f64) -> f64` | A generic callable invoked through shared access | A function pointer cannot capture settings; a trait object adds runtime dispatch · [Function pointers and type arguments](/course/theory/08-rust-building-blocks#rust-function-pointers) |
| `iter_mut().zip(input)` | Pair mutable outputs and input references | Indexing is valid, but makes correspondence and bounds more manual · [References and lifetimes](/course/theory/08-rust-building-blocks#references-and-lifetimes) |

`zip` stops at the shorter input. The kernel therefore checks lengths before writing: pairing is not validation. `&x` in a pattern copies the `f64` out of its reference; it does not clone a tensor. `*slot = ...` writes the referenced output. Generic `F` lets the compiler specialize for each closure type, but specialization is not a guarantee of inlining or SIMD. `Fn` is a calling capability, not a promise that the callable has no side effects.

The tensor wrapper must first respect logical order. A transposed or broadcast tensor is not necessarily a flat slice of distinct consecutive logical values. Materializing contiguous values is a deliberate cost; pretending all views are contiguous is an incorrect shortcut. Part V adds CPU functions over plain tensors; it does not automatically replace the Part III autograd backend.

## 4. Inspect at the right level {#inspect}

Open the [CPU/GPU Execution Inspector](/visual-lab/cpu-gpu-execution-inspector). Select CPU and element-wise work, then begin with one worker. Trace one element from input to its output. The diagram assigns work; it does not show real instructions, caches, registers or measured execution. Changing any control restarts the diagram from its first step, so write down the one-worker outputs before you add workers, then check that every run with more workers ends with the same values. The [sequential lesson](../implementation/01-sequential-tensor-operations) supplies the runnable reference; correctness comes before changing execution strategy.

<CpuGpuExecutionInspector cpu-only />

## 5. Test the numerical contract deliberately {#test-primitives}

The implementation's tests use a small deterministic input generator so failures can be replayed. Part IV's [random primitives](/course/part-4/theory/09-weight-initialization#rust-random) explain wrapping integer arithmetic, shifts and XOR. Here `wrapping_add` and `wrapping_mul` explicitly compute modulo $2^{64}$ on `u64`, even in debug builds. `>>` shifts bits right; `^` XORs corresponding bits. Keeping the top 53 bits gives an integer $v$ with $0\le v<2^{53}$. Converting that integer to `f64` is exact; dividing by $2^{53}$ places it on a finite grid in $[0,1)$. Scaling then supplies varied finite test values. This is reproducible test data, not a claim of cryptographic quality or a perfect continuous distribution. `powi(e)` raises a float to an integer exponent, useful for mixed-magnitude cases; its result must still be checked for overflow or rounding where relevant.

`to_bits()` reinterprets an `f64` representation as `u64`; unlike `as u64`, it does not numerically convert the value. It distinguishes signed zeros. Tests compare NaN classification with `is_nan()` instead of requiring a particular NaN payload. A `HashSet<u64>` can count distinct finite result encodings across configurations. A hash set records distinct keys without promising iteration order. [The f64 bit-conversion API](https://doc.rust-lang.org/std/primitive.f64.html#method.to_bits) defines the representation conversion.

`#[track_caller]` on a test assertion helper reports the helper's caller as the failure location; it makes failures easier to locate without changing numerical behavior.

The parallel lessons' tests also record which threads ran a callback and catch a panic raised inside a worker. Those tools need threads and locks first, so they are explained in [Rayon §5](/course/part-5/theory/10-rayon#parallel-test-primitives).

## Key ideas {#key-ideas}

- A CPU executes machine instructions defined by an ISA. The compiler translates Rust source into instructions and may combine or rearrange them.
- Conceptually, `y = x * 2` loads `x[i]` into a register, multiplies it and stores the result to `y[i]`. Clock frequency alone does not set the running time; dependencies and data movement matter too.
- Count work before timing it: $y_i=2x_i$ over $N$ `f64` elements is $N$ multiplications and $16N$ logical bytes. These are derived counts, not measurements.
- A kernel here is a small computation over numeric buffers. `map_into` reads borrowed input slices and writes an existing output slice, separate from allocation and shape handling.
- The tensor wrapper must respect logical order: a transposed or broadcast view may need to be materialized as contiguous values before the slice kernel runs.
- Tests use a deterministic input generator so failures can be replayed. `to_bits()` reinterprets an `f64` as its `u64` representation, which distinguishes signed zeros; NaN is checked with `is_nan()`.

## Common misconceptions

- Rust source corresponds one-to-one to instructions. Compiler choices and the ISA intervene.
- A kernel must run on a GPU. The term also names small CPU numerical routines.
- A contiguous backing allocation makes every tensor view contiguous. Logical strides still matter.

## Knowledge check

**Conceptual.** Why separate a slice kernel from a tensor wrapper?

**Mathematical.** How many logical bytes does mapping 10 `f64` elements read and write?

**Programming.** Why check lengths before using `zip`?

**Investigation.** Compare a contiguous tensor and its transposed view in the sequential example. Which stage may need a copy?

::: details Answers

The kernel isolates arithmetic and permits reusable output; the wrapper owns layout and allocation. The derived count is 160 bytes. `zip` truncates and could silently leave outputs unwritten. A non-contiguous logical view may require materialization before the slice kernel; the inspector cannot measure that cost.
:::

## Completion criteria

- [ ] I can trace a tensor operation from Rust source to loads, arithmetic and stores.
- [ ] I can distinguish an instruction, register and kernel.
- [ ] I can explain the slice-based sequential reference before optimizing it.

## Next

[Cores and Threads](/course/part-5/theory/02-cores-and-threads) continues the theory. [The implementation companion](/course/part-5/implementation/01-sequential-tensor-operations) makes these contracts executable.

New terms from this lesson: [cpu](/glossary/a-c#cpu), [instruction](/glossary/g-m#instruction), [instruction set architecture](/glossary/g-m#instruction-set-architecture), [microarchitecture](/glossary/g-m#microarchitecture), [register](/glossary/n-r#register), [kernel](/glossary/g-m#kernel).
